"""Build a versioned evidence catalogue inspired by public platform schemas."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

from cardio_mechanism_system.evidence_store import (
    gene_entity, load_ldl_task, make_assertions, stable_id, validate_screen_roles, validate_tables,
)
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json

ROOT=Path(__file__).resolve().parents[1]
COHORT_DATA=ROOT/'data/processed/cardio_public_cohorts/cohort_review_20261030_v1'
COHORT_OUT=ROOT/'outputs/cardio_public_cohorts/cohort_review_20261030_v1'


class Store:
    """Normalize source and analysis identity without changing prediction methods."""

    def __init__(self, config: Path) -> None:
        self.config=config.resolve();self.c=yaml.safe_load(self.config.read_text(encoding='utf-8'))
        self.parent=ROOT/self.c['parent_processed'];self.parent_out=ROOT/self.c['parent_output']
        self.data=ROOT/self.c['processed'];self.out=ROOT/self.c['output']
        self.tables: dict[str,pd.DataFrame]={};self.contracts: dict[str,dict[str,Any]]={}
        self.logger=configure_logger()

    def old(self, name: str) -> pd.DataFrame:
        """Read a sealed parent table."""
        return pd.read_parquet(self.parent/(name+'.parquet'))

    def inputs(self) -> list[Path]:
        """Freeze documentation, parent seal, code and all actually used data."""
        paths=list(self.parent.glob('*.parquet'))+[self.parent_out/'completion_manifest.json',
            self.parent_out/'protocol.json',self.parent_out/'summary.json',self.config,Path(__file__),
            ROOT/'src/cardio_mechanism_system/evidence_store.py',ROOT/'tests/cardio_system/test_evidence_store.py',
            ROOT/'src/cardio_mechanism_system/public_cohorts.py',ROOT/'tests/cardio_system/test_public_cohorts.py',
            ROOT/'scripts/run_cardio_public_cohorts.py',ROOT/'scripts/acquire_cardio_mesa_public.py',
            ROOT/self.c['references'],ROOT/self.c['documentation'],ROOT/self.c['node_map'],
            ROOT/self.c['private_gateway'],ROOT/'AGENTS.md',ROOT/'pyproject.toml']
        paths+=list((ROOT/self.c['documentation']).parent.glob('*.txt'))
        paths+=list(COHORT_DATA.glob('*.parquet'))+list(COHORT_OUT.glob('*'))
        paths+=list((ROOT/'data/raw/public_cohort_review/cohort_review_20261030_v1').glob('*'))
        return sorted(set(p.resolve() for p in paths if p.is_file()))

    def freeze(self) -> dict[str,dict[str,Any]]:
        """Check the prior release remains sealed and freeze the new release."""
        self.out.mkdir(parents=True,exist_ok=True);self.data.mkdir(parents=True,exist_ok=True)
        result=subprocess.run([sys.executable,'scripts/run_cardio_data_line.py','--verify-only'],cwd=ROOT,capture_output=True,text=True)
        if result.returncode:raise ValueError('Parent seal verification failed: '+result.stderr)
        if not (COHORT_OUT/'summary.json').exists():raise ValueError('Build actual public cohorts first')
        records={p.relative_to(ROOT).as_posix():{'sha256':file_hash(p),'bytes':p.stat().st_size} for p in self.inputs()}
        path=self.out/'input_freeze.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=records:raise ValueError('Frozen release input changed')
        write_json(path,records)
        return records

    def add(self, name: str, frame: pd.DataFrame, key: list[str], description: str,
            foreign: list[dict[str,Any]] | None=None) -> None:
        """Register a dimension or fact with machine-checkable relationships."""
        self.tables[name]=frame.reset_index(drop=True)
        self.contracts[name]={'primary_key':key,'foreign_keys':foreign or [],'description':description}

    def fk(self, columns: list[str], table: str, target: list[str] | None=None, *, nullable: bool=False) -> dict[str,Any]:
        """Describe an explicit foreign key."""
        return {'columns':columns,'table':table,'target_columns':target or columns,'nullable':nullable}

    def build(self) -> None:
        """Build source evidence, independent observations and safe benchmark views."""
        self.freeze()
        candidates=self.old('candidate_dimension');ledger=self.old('source_ledger');observations=self.old('assay_observations')
        nodes=pd.read_parquet(ROOT/self.c['node_map'])
        entities=nodes[['node_id','node_type','node_name']].rename(columns={'node_id':'entity_id','node_type':'category','node_name':'label'}).copy()
        entities.loc[entities.category.eq('gene'),'entity_id']=entities.loc[entities.category.eq('gene'),'entity_id'].map(gene_entity)
        disease=ledger[['disease_id','disease_name']].drop_duplicates('disease_id').rename(columns={'disease_id':'entity_id','disease_name':'label'})
        disease['category']='disease';entities=pd.concat([entities,disease],ignore_index=True)
        genes=set(ledger.gene_id.dropna())|set(observations.gene_id.dropna())
        seen=set(entities.entity_id)
        extra=pd.DataFrame([{'entity_id':gene_entity(g),'category':'gene','label':None} for g in sorted(genes) if gene_entity(g) not in seen])
        entities=pd.concat([entities,extra],ignore_index=True).drop_duplicates('entity_id')
        entities['in_prediction_graph']=entities.entity_id.isin(set(nodes.loc[nodes.node_type.ne('gene'),'node_id'])|set(nodes.loc[nodes.node_type.eq('gene'),'node_id'].map(gene_entity)))
        self.add('catalog/entities',entities,['entity_id'],'统一知识实体，图外原始基因也保留')
        gene_dimension=candidates[['gene_id','gene_symbol','type_of_gene']].copy()
        gene_dimension['entity_id']=gene_dimension.gene_id.map(gene_entity)
        self.add('catalog/genes',gene_dimension,['gene_id'],'冻结候选目录',[self.fk(['entity_id'],'catalog/entities')])
        assets=self.old('input_asset_registry')[['path','sha256','bytes','asset_role','usable_evidence']].copy()
        assets['source_id']=[stable_id('SOURCE',p,h) for p,h in zip(assets.path,assets.sha256)]
        self.add('catalog/source_assets',assets,['source_id'],'源文件与快照指纹，不将所有源文件视作生物学证据')
        sources=assets.set_index('path').source_id.to_dict()
        assays=self.old('assay_registry');studies=self.old('study_registry')
        studies['doi']=studies.study_id.map(assays.drop_duplicates('study_id').set_index('study_id').doi)
        studies['publication_id']='DOI:'+studies.doi
        pubs=studies[['publication_id','doi']].drop_duplicates()
        self.add('catalog/publications',pubs,['publication_id'],'功能研究出版物元数据')
        studies=studies.drop(columns=['assay_ids','raw_assets'])
        studies['independence_status']='not_verified_shared_samples_or_knowledge'
        self.add('catalog/studies',studies,['study_id'],'研究与暴露状态',[self.fk(['publication_id'],'catalog/publications')])
        study_assets=[]
        for r in self.old('study_registry').itertuples():
            for path in r.raw_assets:study_assets.append({'study_id':r.study_id,'source_id':sources[path]})
        self.add('catalog/study_assets',pd.DataFrame(study_assets),['study_id','source_id'],'研究到原始全表',[self.fk(['study_id'],'catalog/studies'),self.fk(['source_id'],'catalog/source_assets')])
        context=assays[['study_id','cell_context']].drop_duplicates().copy()
        context['model_id']=[stable_id('MODEL_CONTEXT',s,c) for s,c in zip(context.study_id,context.cell_context)]
        context['identity_scope']='study_cell_background_not_authenticated_culture_or_patient'
        context['shared_cell_batch_verified']=False
        self.add('catalog/model_contexts',context,['model_id'],'研究内细胞背景，不伪造相同培养批次',[self.fk(['study_id'],'catalog/studies')])
        screens=assays.merge(context[['study_id','cell_context','model_id']],on=['study_id','cell_context'],validate='many_to_one')
        screens['condition_id']=[stable_id('CONDITION',m,p,c) for m,p,c in zip(screens.model_id,screens.perturbation,screens.condition)]
        conditions=screens[['condition_id','model_id','perturbation','condition']].drop_duplicates()
        self.add('catalog/conditions',conditions,['condition_id'],'实验条件与扰动',[self.fk(['model_id'],'catalog/model_contexts')])
        screens['screen_id']=[stable_id('SCREEN',s,a,h) for s,a,h in zip(screens.study_id,screens.id,screens.all_rows_sha256)]
        screens['assay_id']=screens.id
        screens['endpoint_id']=screens.target.map(self.c['endpoint_mapping'])
        if screens.endpoint_id.isna().any():raise ValueError('Endpoint not mapped')
        screens['source_id']=screens.all_rows_path.map(sources)
        screens['primary_LDL_task']=screens.role.str.startswith('core_')
        endpoints=screens[['endpoint_id','target']].drop_duplicates()
        self.add('catalog/endpoints',endpoints,['endpoint_id','target'],'不同原始读数终点，不等同血清方向')
        self.add('catalog/screens',screens[['screen_id','assay_id','study_id','condition_id','endpoint_id','target',
            'rule','rule_text','effect_scale','source_id','previously_exposed','primary_LDL_task','role']],['screen_id'],'17项实验条件与读数定义',[
            self.fk(['study_id'],'catalog/studies'),self.fk(['condition_id'],'catalog/conditions'),self.fk(['source_id'],'catalog/source_assets'),
            self.fk(['endpoint_id','target'],'catalog/endpoints')])
        screen_lookup=screens.set_index('assay_id').screen_id.to_dict()
        obs=observations.copy();obs['screen_id']=obs.assay_id.map(screen_lookup)
        obs['observation_id']=[stable_id('OBSERVATION',a,int(i),h) for a,i,h in zip(obs.assay_id,obs.source_ordinal,obs.source_sha256)]
        obs['gene_entity_id']=obs.gene_id.map(lambda v:gene_entity(v) if pd.notna(v) else None)
        self.add('functional/observations',obs[['observation_id','screen_id','gene_id','gene_entity_id','eligible','exclusion_reason',
            'assay_hit','hit_decreases_readout','hit_increases_readout','effect_signed','fdr_decreases','fdr_increases',
            'assay_q','author_min_fdr','L2FC','delta_beta','vehicle_beta','lovastatin_beta','reported_top3_average']],['observation_id'],'每个原实验行一条记录，保留排除与原始量纲',[
            self.fk(['screen_id'],'catalog/screens'),self.fk(['gene_entity_id'],'catalog/entities',['entity_id'],nullable=True)])
        trace=obs[['observation_id','assay_id','source_ordinal','source_position_field','source_position','source_symbol',
                   'source_artifact','source_sha256','source_sheet','source_page','source_version','mapping_status']].copy()
        self.add('audit/observation_lineage',trace,['observation_id'],'每条记录还原既有父表及原始行位置',[self.fk(['observation_id'],'functional/observations')])
        self.add('audit/excluded_observations',obs.loc[~obs.eligible,['observation_id','screen_id','gene_id','exclusion_reason']],['observation_id'],'未用行完整审计',[self.fk(['observation_id'],'functional/observations')])

        assertions=make_assertions(ledger)
        assertions['source_id']=assertions.processed_artifact.map(sources)
        if assertions.source_id.isna().any():
            # Parent source ledger references source tables frozen by its parent, not always the first-level asset registry.
            missing=assertions.loc[assertions.source_id.isna(),['processed_artifact','processed_sha256']].drop_duplicates()
            extra_assets=[]
            for r in missing.itertuples():
                path=ROOT/r.processed_artifact
                if file_hash(path)!=r.processed_sha256:raise ValueError('Referenced annotation artifact changed')
                source=stable_id('SOURCE',r.processed_artifact,r.processed_sha256);sources[r.processed_artifact]=source
                extra_assets.append({'source_id':source,'path':r.processed_artifact,'sha256':r.processed_sha256,
                                     'bytes':path.stat().st_size,'asset_role':'ancestor_processed','usable_evidence':True})
            self.tables['catalog/source_assets']=pd.concat([assets,pd.DataFrame(extra_assets)],ignore_index=True)
            assertions['source_id']=assertions.processed_artifact.map(sources)
        self.add('knowledge/assertions',assertions[['evidence_id','record_id','subject_id','predicate','object_id',
            'knowledge_level','primary_knowledge_source','aggregator_knowledge_source','publication_ids',
            'gene_association_study_id','gene_association_study_verified','source_id','raw_artifact','raw_sha256',
            'recovered_raw_lines','original_disease_id','original_hpo_id','original_gene_id','frequency_weight','association_type']],
            ['evidence_id'],'原始注释断言；出版物、数据库与研究独立性分开',[
                self.fk(['subject_id'],'catalog/entities',['entity_id']),self.fk(['object_id'],'catalog/entities',['entity_id']),self.fk(['source_id'],'catalog/source_assets')])
        evidence_lookup=assertions.set_index('record_id').evidence_id.to_dict()
        derived=self.old('direct_hpo_gene_edges').copy()
        derived['association_id']=[stable_id('DERIVED_HPO_GENE',h,g) for h,g in zip(derived.hpo_id,derived.gene_id)]
        derived['derivation']='disease_mediated_projection_not_direct_cellular_experiment'
        self.add('knowledge/derived_hpo_gene',derived,['association_id'],'三分支159条疾病介导投影边')
        contributions=self.old('phenotype_disease_gene_lineage').copy()
        support=[]
        for r in contributions.itertuples():
            association=stable_id('DERIVED_HPO_GENE',r.hpo_id,r.gene_id)
            for kind,record_ids in [('disease_phenotype',r.phenotype_record_ids),('disease_gene',r.gene_record_ids)]:
                for rid in record_ids:support.append({'association_id':association,'disease_id':r.disease_id,
                    'support_kind':kind,'evidence_id':evidence_lookup[rid]})
        support=pd.DataFrame(support).drop_duplicates()
        self.add('knowledge/association_support',support,['association_id','disease_id','support_kind','evidence_id'],'投影边到两段原始断言',[
            self.fk(['association_id'],'knowledge/derived_hpo_gene'),self.fk(['evidence_id'],'knowledge/assertions')])
        genetic=self.old('l2g_record_lineage').copy()
        genetic['genetic_evidence_id']=[stable_id('L2G',s,l,g,int(i)) for s,l,g,i in zip(genetic.study_id,genetic.study_locus_id,genetic.gene_id,genetic.source_record_number)]
        genetic['same_publication_as_CAD2022_PoPS_ST29']=genetic.pmid.astype(str).eq('36474045')
        self.add('knowledge/l2g_priority_records',genetic,['genetic_evidence_id'],'遗传优先级，不冒充功能标签或独立实验')
        external=self.old('external_gene_evidence');self.add('analysis/external_baseline_scores',external,['gene_id'],'旧固定查询HiPhive/PoPS/L2G汇总分数')
        self.add('audit/shared_publication_groups',pd.DataFrame([
            {'channel':'PoPS','publication_id':'PMID:36474045','shared_group':'CAD2022','independent_validation':False},
            {'channel':'ST29','publication_id':'PMID:36474045','shared_group':'CAD2022','independent_validation':False},
            {'channel':'L2G_subset','publication_id':'PMID:36474045','shared_group':'CAD2022','independent_validation':False}]),['channel','publication_id'],'已知同篇支持，未知共享队列不强行判独立')

        subjects=self.old('participant_signals')[['participant_id','cycle']].copy()
        subjects['cohort_id']='NHANES_2015_2018_public'
        self.add('cohort/subjects',subjects,['participant_id'],'公共输入参与者')
        m=self.old('participant_measurement_links')
        measured_cols=['participant_id','feature','cycle','source_variable','source_component','source_file','value_raw','unit',
                       'value_2017_scale','below_detection_limit','observation_status','harmonization_status','WTSAF2YR','SDMVSTRA','SDMVPSU']
        measurements=m[measured_cols].copy()
        measurements['measurement_id']=[stable_id('MEASUREMENT',p,f) for p,f in zip(m.participant_id,m.feature)]
        measurements['measurement_time']=pd.Series(pd.NA,index=m.index,dtype='string')
        measurements['time_status']='cycle_only_exact_sampling_time_not_public'
        self.add('cohort/measurements',measurements,['measurement_id'],'定量测量，研究编码另存',[self.fk(['participant_id'],'cohort/subjects')])
        encoding=m[['participant_id','feature','reference_cdf','research_signal','hpo_candidate_id','hpo_asserted',
                    'clinical_calibration_approved','research_proxy_used_for_network']].copy()
        encoding['measurement_id']=measurements.measurement_id
        encoding['encoding_version']='nhanes_network_20261027_v1'
        self.add('cohort/research_encodings',encoding,['measurement_id'],'研究代理，不作为临床表型断言',[self.fk(['measurement_id'],'cohort/measurements')])
        self.add('cohort/participant_signals',self.old('participant_signals'),['participant_id'],'既有三输入信号',[self.fk(['participant_id'],'cohort/subjects')])
        mortality=pd.read_parquet(COHORT_DATA/'nhanes_paired_mortality_registry.parquet')
        self.add('cohort/nhanes_outcomes',mortality,['participant_id'],'新登记同人死亡结局，不在输入特征中',[self.fk(['participant_id'],'cohort/subjects')])
        mesa_resources=[]
        for path in sorted(COHORT_DATA.glob('mesa_*.parquet')):
            schema=pq.read_metadata(path)
            mesa_resources.append({'resource_id':path.stem,'path':path.relative_to(ROOT).as_posix(),'sha256':file_hash(path),
                                   'rows':schema.num_rows,'columns':schema.num_columns,'cohort_id':'MESA_GSE56045_public',
                                   'paired_with_NHANES_people':False})
        self.add('cohort/mesa_resources',pd.DataFrame(mesa_resources),['resource_id'],'大型矩阵一次存储，通过样本号联接本队列表型')

        bridge=self.old('phenotype_semantic_bridge')
        queries=bridge[['branch','hpo_id','feature']].copy();queries['query_id']='QUERY:'+queries.branch
        queries['scope']='fixed_single_branch_research_profile_not_patient_specific'
        self.add('analysis/queries',queries,['query_id'],'每条分支的真实HPO与查询范围')
        ranking=self.old('branch_mechanism_ranking');ranking['query_id']='QUERY:'+ranking.branch
        ranking['run_id']='branch_modules_20261027_v1'
        self.add('analysis/branch_scores',ranking,['branch','gene_id'],'既有机制传播支持；不混入实验读数',[self.fk(['query_id'],'analysis/queries'),self.fk(['gene_id'],'catalog/genes')])
        modules=self.old('module_registry').copy();modules['module_key']='MODULE:'+modules.branch+':'+modules.module_id
        modules=modules.drop(columns=['gene_ids','stable_core_gene_ids','node_indices'])
        self.add('analysis/modules',modules,['module_key'],'38模块及稳定性门槛')
        membership=self.old('module_gene_membership');membership['module_key']='MODULE:'+membership.branch+':'+membership.module_id
        self.add('analysis/module_members',membership,['module_key','gene_id'],'模块成员；功能标签另外联接',[
            self.fk(['module_key'],'analysis/modules'),self.fk(['gene_id'],'catalog/genes')])
        self.add('analysis/module_source_sensitivity',self.old('module_source_sensitivity'),['branch','module_id','removed_disease'],'来源删除的既有诊断')
        self.add('analysis/node_sensitivity',self.old('historical_node_sensitivity'),['branch','gene_id'],'历史主模块节点敏感性及边界')
        paths=self.old('historical_explanation_paths').copy();paths['path_record_id']=[stable_id('PATH',b,g,i) for i,(b,g) in enumerate(zip(paths.branch,paths.gene_id))]
        self.add('analysis/explanation_paths',paths,['path_record_id'],'实际图路径，不标记因果')

        protocol=pd.DataFrame([{'protocol_id':'LDL_retro_v1','endpoint_id':'ENDPOINT:cellular_LDL_uptake',
            'scope':'hepatic_LDL_uptake_study_separated_retrospective','main_universe':'17208_four_core_conditions_common_genes',
            'outcome_direction':'explicit_per_readout','untouched_holdout_studies':0,'clinical_validation':False,
            'knowledge_overlap':'unresolved','module_selection_using_assay_outcomes':False}])
        self.add('benchmark/protocols',protocol,['protocol_id'],'任务协议，指标增益尚未运行')
        assignments=screens[['screen_id','role']].copy();assignments['protocol_id']='LDL_retro_v1';assignments=assignments.rename(columns={'role':'split_role'})
        validate_screen_roles(self.tables['catalog/screens'],assignments)
        self.add('benchmark/screen_assignments',assignments,['protocol_id','screen_id'],'研究角色属于具体任务协议',[
            self.fk(['screen_id'],'catalog/screens'),self.fk(['protocol_id'],'benchmark/protocols')])
        features=candidates[['gene_id','type_of_gene']].rename(columns={'type_of_gene':'gene_type'}).merge(
            ranking.loc[ranking.branch.eq('lipid'),['gene_id','score','rank','scored']].rename(columns={
                'score':'lipid_support_score','rank':'lipid_support_rank','scored':'lipid_support_scored'}),on='gene_id',validate='one_to_one')
        self.add('benchmark/candidate_features',features,['gene_id'],'固定白名单特征，无实验标签',[self.fk(['gene_id'],'catalog/genes')])
        outcomes=obs.loc[obs.eligible & obs.assay_id.isin(screens.loc[screens.primary_LDL_task,'assay_id']),[
            'gene_id','screen_id','observation_id','assay_hit','hit_decreases_readout','hit_increases_readout','effect_signed']].copy()
        self.add('benchmark/ldl_outcomes',outcomes,['screen_id','gene_id'],'仅四项主线实测结果，不直接作为特征',[self.fk(['observation_id'],'functional/observations')])
        self.add('benchmark/common_gene_universe',self.old('core_common_universe')[['gene_id']],['gene_id'],'预先固定四条件共同背景',[self.fk(['gene_id'],'catalog/genes')])
        self.add('audit/gaps',self.old('prioritized_gaps'),['gap_id'],'继承未解决的科学和数据缺口')
        self.add('audit/phenotype_semantic_bridges',bridge,['feature'],'语义代理及尚未验证的方向')
        migration=pd.DataFrame([{'parent_table':p.stem,'parent_path':p.relative_to(ROOT).as_posix(),
            'status':'sealed_parent_preserved_all_tables_accessible','reorganized_release':self.c['release_id']}
            for p in sorted(self.parent.glob('*.parquet'))])
        self.add('audit/parent_table_inventory',migration,['parent_table'],'所有父表保留，不删除未提升为核心表的历史材料')
        checks=validate_tables(self.tables,self.contracts)
        for name,frame in self.tables.items():
            path=self.data/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True);frame.to_parquet(path,index=False)
        schemas={name:{**contract,'rows':len(self.tables[name]),'columns':{c:str(t) for c,t in self.tables[name].dtypes.items()}}
                 for name,contract in self.contracts.items()}
        write_json(self.out/'table_contracts.json',schemas)
        write_json(self.out/'validation.json',{'checks':checks,'tables':len(checks),
            'assay_input_rows':len(observations),'assay_output_rows':len(obs),'excluded_rows':int((~obs.eligible).sum()),
            'unresolved_gene_rows':int(obs.gene_id.isna().sum()),'all_rows_preserved':len(obs)==len(observations),
            'original_model_runs_unchanged':True,'runtime':runtime_versions()})
        demo=[]
        for s in screens.loc[screens.primary_LDL_task].itertuples():
            outcome='native_effect' if s.rule=='continuous_only' else 'decreases'
            task=load_ldl_task(self.data,s.screen_id,outcome=outcome)
            demo.append({'assay_id':s.assay_id,**task.metadata,'feature_columns':list(task.features),
                         'nonmissing_outcomes':int(task.outcomes.outcome.notna().sum())})
        write_json(self.out/'task_reader_verification.json',demo)
        summary={'release_id':self.c['release_id'],'tables':len(self.tables),'source_assertions':len(assertions),
            'functional_source_rows':len(obs),'screens':len(screens),'studies':len(studies),
            'entities':len(entities),'common_genes':len(self.tables['benchmark/common_gene_universe']),
            'model_retrained':False,'graph_rebuilt':False,'new_accuracy_claimed':False,
            'public_cohorts':json.loads((COHORT_OUT/'summary.json').read_text(encoding='utf-8'))}
        write_json(self.out/'summary.json',summary)
        self.report(summary)
        self.logger.info('evidence_store_built_pending_tests_and_seal')

    def report(self,s: dict[str,Any]) -> None:
        """Give the user one navigable entry for the reorganized data."""
        lines=['# 平台对照后的数据重组交付','',
            '日期：2026年10月30日。'+s['release_id'],'',
            '**已执行重组，并实际接入两条同人/同样本可连接的公开数据线。没有训练新算法或宣称精度提升。**','',
            '[相近平台的组织方法与我们的差异]('+str((ROOT/self.c['references']).as_posix())+')','',
            '[大型公开队列：实际字段、接入结果与选择理由]('+str((COHORT_OUT/'大型公开队列筛选与实际接入.md').as_posix())+')','',
            '## 重组后的数据目录','',f'`{self.data.as_posix()}`','',
            '| 分层 | 表数 | 用途 |','| --- | --- | --- |']
        for layer in ['catalog','cohort','knowledge','functional','analysis','benchmark','audit']:
            names=[n for n in self.tables if n.startswith(layer+'/')]
            lines.append('| '+layer+' | '+str(len(names))+' | '+'、'.join(n.split('/')[1] for n in names)+' |')
        lines+=['','原始数据、上一版数据包和历史结果均保留；此次新版本提供正式主键、外键约束、证据编号和任务读取器。旧脚本未被批量迁移，后续比较可从本版本读取器开始。','',
            '## 现在能直接读取的任务','',
            '在项目环境中：','',
            '```python','from pathlib import Path','import pandas as pd','from cardio_mechanism_system.evidence_store import load_ldl_task',
            f'store = Path("{self.data.as_posix()}")','screens = pd.read_parquet(store / "catalog/screens.parquet")',
            'screen_id = screens.loc[screens.assay_id.eq("LDL_rich"), "screen_id"].iloc[0]',
            'task = load_ldl_task(store, screen_id, universe="common", outcome="decreases")',
            'X = task.features  # 白名单特征，不含实验命中或效应',
            'y = task.outcomes  # 对应17,208基因的指定实验读数，单独保存','```','',
            '连续终点例如Lucero用`outcome="native_effect"`；请求没有定义的二元标签会被拒绝。现有固定传播特征仍受共享知识限制，读取器不能凭空消除泄漏，也不把回顾性比较变成新的最终验证。','',
            'MESA的表达矩阵、探针/基因映射、配套plaque/CAC和模块覆盖已物理存放一次，`cohort/mesa_resources.parquet`给出路径和哈希。1,202名MESA参与者与NHANES是不同人，不能在两个队列间按行配对。','',
            'NHANES结局单独保存为`cohort/nhanes_outcomes.parquet`，不会混入`cohort/participant_signals`或`benchmark/candidate_features`。同人结局已可用，机制真值和IVUS仍未获得。','',
            '## 与draft的关系','',
            '保留LDL-C、尿酸和hs-CRP入口；用知识关联和既有图做持续约束传播；模块、成员、贡献与路径保持为计算层；外部实验和同人结局进入验证层。可靠模块到关键贡献排序、三表型语义校准和未见同终点研究等缺口未被重组掩盖。','',
            '## 校验与重跑','',
            '构建：`.venv/python.exe scripts/run_cardio_evidence_store.py`；全量测试并封存：加`--finalize`；只读校验：加`--verify-only`。','',
            '`table_contracts.json`给出每张表的含义、主键、外键和类型；`validation.json`记录行数、未解析记录与约束检查；`task_reader_verification.json`记录四项真实实验的读取核对；`completion_manifest.json`在全测试通过后生成。','']
        (self.out/'数据平台对照与重组结果.md').write_text('\n'.join(lines),encoding='utf-8')
        (ROOT/'CARDIO_DATA_HUB.md').write_text('# 数据总入口\n\n'+
            '[平台对照与数据重组报告]('+(self.out/'数据平台对照与重组结果.md').as_posix()+')\n\n'+
            '[大型公开队列筛选与实际接入]('+(COHORT_OUT/'大型公开队列筛选与实际接入.md').as_posix()+')\n\n'+
            f'当前结构化目录：`{self.data.as_posix()}`。人体化验以NHANES为主，机制与病变表型以MESA公开子集为配套；两队列各自同人连接。\n\n'+
            '旧入口`CARDIO_DATA_LINE_ENTRY.md`属于已封存父版本，保留用于历史复核。私有入口继续使用`docs/cardio_cohort_gateway.md`。\n',encoding='utf-8')

    def finalize(self) -> None:
        """Run required full tests in the installed Windows environment and seal."""
        inputs=self.freeze()
        if not (self.out/'summary.json').exists():raise ValueError('Build first')
        env=os.environ.copy();prefix=Path(sys.executable).parent
        dlls=[str(prefix/'Library/bin'),str(prefix/'Scripts'),str(prefix)]
        env['PATH']=os.pathsep.join(dlls+[env.get('PATH','')]);env['PYTHONIOENCODING']='utf-8'
        command=[sys.executable,'-m','pytest','-q','-p','no:cacheprovider']
        completed=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
        log=self.out/'pytest_full.txt';log.write_text(completed.stdout+completed.stderr,encoding='utf-8')
        write_json(self.out/'pytest_receipt.json',{'command':command,'returncode':completed.returncode,
            'runtime_PATH_prefix':dlls,'log_sha256':file_hash(log),'last_lines':completed.stdout.strip().splitlines()[-4:]})
        if completed.returncode:raise RuntimeError('Full tests failed')
        files=[p for p in self.data.rglob('*') if p.is_file()]+[
            p for p in self.out.rglob('*') if p.is_file() and p.name!='completion_manifest.json']+[ROOT/'CARDIO_DATA_HUB.md']
        write_json(self.out/'completion_manifest.json',{'release_id':self.c['release_id'],'status':'complete',
            'created_utc':datetime.now(timezone.utc).isoformat(),'inputs':inputs,
            'outputs':{p.relative_to(ROOT).as_posix():{'sha256':file_hash(p),'bytes':p.stat().st_size} for p in files}})
        self.verify()

    def verify(self) -> None:
        """Verify every frozen asset and require a passing full-suite receipt."""
        seal=json.loads((self.out/'completion_manifest.json').read_text(encoding='utf-8'))
        for section in ['inputs','outputs']:
            for name,record in seal[section].items():
                p=ROOT/name
                if not p.is_file() or p.stat().st_size!=record['bytes'] or file_hash(p)!=record['sha256']:
                    raise ValueError('Release asset changed: '+name)
        if set(seal['inputs'])!={p.relative_to(ROOT).as_posix() for p in self.inputs()}:raise ValueError('Input membership changed')
        if json.loads((self.out/'pytest_receipt.json').read_text(encoding='utf-8'))['returncode']!=0:raise ValueError('Tests not passed')
        self.logger.info(json.dumps({'status':'verified','inputs':len(seal['inputs']),'outputs':len(seal['outputs'])}))


def main() -> None:
    """Build a new version, seal a checked version, or verify it read-only."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/cardio_evidence_store.yaml')
    p.add_argument('--finalize',action='store_true');p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    store=Store(a.config)
    if a.verify_only or (store.out/'completion_manifest.json').exists():store.verify()
    elif a.finalize:store.finalize()
    else:store.build()


if __name__=='__main__':main()
