"""Audit phenotype-gene source dependence and connect trait-matched genetics."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
from threadpoolctl import threadpool_limits
import yaml

from cardio_mechanism_system.candidate_specificity import normalized_gene_support
from cardio_mechanism_system.connection_audit import curate_genetic_facts, intervene_contributions, link_candidates
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.connection_audit_ranking import audited_ranking
from cardio_mechanism_system.source_compare import association_relations, batched_clamped, harmonic_kernel
from cardio_mechanism_system.source_repair import aggregate_contributions
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from run_cardio_candidate_specificity import RELATIONS, verify_record

LOGGER = configure_logger()


class ConnectionAudit:
    """Freeze known-development rules before new source-deletion calculations."""

    def __init__(self) -> None:
        self.config = ROOT / 'configs/cardio_connection_audit_v2.json'
        self.c = json.loads(self.config.read_text(encoding='utf-8'))
        self.b = yaml.safe_load((ROOT / self.c['baseline']).read_text(encoding='utf-8'))
        self.q = json.loads((ROOT / self.c['queries']).read_text(encoding='utf-8'))['queries']
        self.out, self.proc = [ROOT / self.c[k] for k in ['output','processed']]
        self.parent, self.genetic = [ROOT / self.c[k] for k in ['parent','genetic']]
        self.graph = ROOT / self.b['graph_dir']

    def save(self, name: str, frame: pd.DataFrame, *, csv_output: bool = False) -> list[Path]:
        path = self.proc / (name + '.parquet')
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        files = [path]
        if csv_output:
            path = self.out / (name + '.csv')
            frame.to_csv(path, index=False, encoding='utf-8-sig')
            files.append(path)
        return files

    def done(self, stage: str) -> bool:
        path = self.out / (stage + '_complete.json')
        if not path.exists():
            return False
        verify_record(path)
        return True

    def checkpoint(self, stage: str, files: list[Path]) -> None:
        write_json(self.out / (stage + '_complete.json'), {'status':'complete',
            'outputs':{str(p.resolve()):file_hash(p) for p in files}})
        LOGGER.info('connection_audit stage=%s outputs=%s',stage,len(files))

    def freeze(self) -> None:
        self.out.mkdir(parents=True,exist_ok=True)
        self.proc.mkdir(parents=True,exist_ok=True)
        parent = self.parent / 'completion_manifest.json'
        verify_record(parent)
        previous = ROOT / 'outputs/cardio_candidate_specificity/candidate_specificity_20261105_v1/completion_manifest.json'
        verify_record(previous)
        genetic_parent = ROOT / self.c['genetic_output']
        for name in ['genetic_recovery_complete.json','genetic_quality_fallback_complete.json','data_chain_complete.json']:
            verify_record(genetic_parent / name)
        files = [self.config, Path(__file__), ROOT / self.c['plan'], ROOT / self.c['baseline'],
            ROOT / self.c['queries'], ROOT / 'AGENTS.md', ROOT / 'docs/cardio_cohort_gateway.md',
            Path(self.b['draft_file']), parent, previous,
            self.parent / 'candidate_evidence_final.csv', ROOT / self.c['contributions'],
            ROOT / self.c['source_ledger'], ROOT / self.c['source_graph_decision'],
            self.graph / 'node_map.parquet', ROOT / 'data/raw/hpo/phenotype.hpoa',
            ROOT / 'data/raw/hpo/genes_to_disease.txt',
            ROOT / 'data/processed/cardio_candidate_specificity/candidate_specificity_20261105_v1/focus_path_disease_contributions.parquet',
            ROOT / 'data/processed/cardio_repair_program/repair_program_20261102_v1/organized/trait_locus_gene_fact.parquet',
            self.genetic / 'exact_trait_study_inventory_v2.parquet',
            ROOT / 'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet',
            ROOT / 'tests/cardio_system/test_connection_audit.py',
            ROOT / 'tests/cardio_system/test_connection_audit_ranking.py',
            ROOT / self.c['technical_repair'],
            ROOT / 'configs/cardio_connection_audit.json',
            ROOT / 'scripts/run_cardio_connection_audit.py',
            ROOT / 'outputs/cardio_connection_audit/connection_audit_20261105_v1/protocol.json',
            ROOT / 'outputs/cardio_connection_audit/connection_audit_20261105_v1/technical_failure.json',
            ROOT / 'src/phenotype_network_v0/graph/graph_builder.py']
        files += [genetic_parent / n for n in ['genetic_recovery_complete.json','genetic_quality_fallback_complete.json','data_chain_complete.json']]
        files += [self.graph / ('A_' + r + '.npz') for r in RELATIONS]
        files += [ROOT / 'src/cardio_mechanism_system' / (n + '.py') for n in
            ['connection_audit','connection_audit_ranking','candidate_specificity','io','ranking','source_compare','source_repair']]
        files += [ROOT / 'data/processed/cardio_full_program/full_program_20261102_v1/potentials' / q['name'] / 'N0_original.parquet' for q in self.q]
        hashes = {str(p.resolve()):file_hash(p) for p in files}
        path = self.out / 'protocol.json'
        if path.exists():
            if verify_record(path)['inputs'] != hashes:
                raise ValueError('Frozen connection-audit inputs changed; create a new run')
        else:
            write_json(path, {'inputs':hashes, 'created_utc':datetime.now(timezone.utc).isoformat(),
                'existing_outcomes_exposed':True, 'new_source_deletion_outcomes_inspected':False,
                'new_genetics_written_to_graph':False, 'new_independent_validation':False,
                'runtime':runtime_versions(), 'config':self.c})

    def sources(self) -> None:
        if self.done('sources'):
            return
        ledger = pd.read_parquet(ROOT / self.c['source_ledger'])
        links = pd.read_parquet(ROOT / 'data/processed/cardio_candidate_specificity/candidate_specificity_20261105_v1/focus_path_disease_contributions.parquet')
        ids = {str(x) for field in ['phenotype_record_ids','gene_record_ids'] for xs in links[field] for x in xs}
        source = ledger.loc[ledger.record_id.isin(ids)].copy()
        if set(source.record_id) != ids:
            raise ValueError('Path source records cannot all be recovered')
        raw_records = []
        for raw_name, group in source.groupby('raw_artifact'):
            required = {int(n) for xs in group.recovered_raw_lines for n in xs}
            recovered = {}
            with (ROOT / raw_name).open(encoding='utf-8-sig',newline='') as stream:
                for number, fields in enumerate(csv.reader(stream,delimiter='\t'),start=1):
                    if number in required:
                        recovered[number] = fields
            if set(recovered) != required:
                raise ValueError('Missing historical physical source line')
            for row in group.itertuples(index=False):
                for number in row.recovered_raw_lines:
                    fields = recovered[int(number)]
                    if row.original_disease_id not in fields:
                        raise ValueError('Physical row disease mismatch')
                    endpoint = str(row.original_hpo_id) if row.relation_kind=='phenotype' else str(row.original_gene_id).removeprefix('NCBIGene:')
                    if endpoint not in [str(f).removeprefix('NCBIGene:') for f in fields]:
                        raise ValueError('Physical row endpoint mismatch')
                    raw_records.append({'record_id':row.record_id, 'disease_id':row.disease_id,
                        'relation_kind':row.relation_kind, 'raw_artifact':raw_name, 'physical_row':int(number),
                        'raw_fields_json':json.dumps(fields,ensure_ascii=False), 'verified_exact_endpoint':True})
        cards = []
        for spec in self.c['focus']:
            rows = source.loc[source.disease_id.eq(spec['disease_id'])]
            names = rows.disease_name.dropna().astype(str).unique().tolist()
            ph = rows.loc[rows.relation_kind.eq('phenotype')]
            cards.append({**spec, 'disease_names':names, 'phenotype_publication_ids':sorted({p for ps in ph.explicit_phenotype_pmids for p in ps}),
                'phenotype_source_records':int(rows.relation_kind.eq('phenotype').sum()),
                'gene_source_records':int(rows.relation_kind.eq('gene').sum()),
                'gene_relationship_study_id':'unknown_not_provided',
                'disease_is_independent_study':False,
                'context':'familial_hypercholesterolemia' if spec['query']=='lipid' else 'rare_HUPRA_syndrome_not_general_urate_population',
                'same_disease_database_duplicates_not_independent':True})
        files = self.save('path_original_sources',source,csv_output=True)
        files += self.save('verified_physical_records',pd.DataFrame(raw_records),csv_output=True)
        files += self.save('disease_context_cards',pd.DataFrame(cards),csv_output=True)
        qc = self.out / 'source_qc.json'
        write_json(qc,{'ledger_input_rows':len(ledger),'requested_records':len(ids),
            'output_records':len(source),'unresolved_records':0,'physical_records_verified':len(raw_records),
            'unchosen_ledger_rows':len(ledger)-len(source),'independent_gene_study_ids_available':0})
        self.checkpoint('sources',files+[qc])

    def sensitivity(self) -> None:
        if self.done('sensitivity'):
            return
        contributions = pd.read_parquet(ROOT / self.c['contributions'])
        nodes = pd.read_parquet(self.graph / 'node_map.parquet')
        relations = {r:load_npz(self.graph / ('A_'+r+'.npz')).tocsr() for r in RELATIONS}
        if nodes.node_index.tolist()!=list(range(len(nodes))):
            raise ValueError('Noncanonical graph node order')
        cap = json.loads((ROOT / self.c['source_graph_decision']).read_text())['vectorized_counts']['clip_cap']
        full_edges, _ = aggregate_contributions(contributions,.99,fixed_cap=cap)
        hg, gh = association_relations(nodes,full_edges)
        for matrix, name in [(hg,'hpo_gene'),(gh,'gene_hpo')]:
            error = matrix-relations[name]
            if error.nnz and np.max(np.abs(error.data))>1e-12:
                raise ValueError('Source reconstruction does not reproduce historical graph')
        genes = nodes.loc[nodes.node_type.eq('gene')]
        gix = genes.node_index.to_numpy(int)
        hix = nodes.loc[nodes.node_type.eq('phenotype')].set_index('node_id').node_index.to_dict()
        seeds = np.zeros((len(nodes),len(self.q)))
        for column, q in enumerate(self.q):
            for hpo, weight in zip(q['hpo_ids'],q['weights'],strict=True):
                seeds[hix[hpo],column]=weight
        candidates = pd.read_csv(self.parent / 'candidate_evidence_final.csv',dtype={'gene_id':str})
        arms = [('original',None,None)]
        for spec in self.c['focus']:
            arms += [(spec['query']+'_edge_removed',None,(spec['hpo_id'],spec['path_gene_id'])),
                (spec['query']+'_disease_removed',spec['disease_id'],None)]
        results, diagnostics, candidate_parts, removed_parts, files, changes = [],[],[],[],[],[]
        baseline = {}
        for arm, disease, edge in arms:
            if arm=='original':
                changed = relations
                removed_count = 0
            else:
                reduced, removed = intervene_contributions(contributions,disease_id=disease,edge=edge)
                removed_count = len(removed)
                removed['arm']=arm
                removed_parts.append(removed)
                edges, counts = aggregate_contributions(reduced,.99,fixed_cap=cap)
                h, g = association_relations(nodes,edges)
                changed = {**relations,'hpo_gene':h,'gene_hpo':g}
                folder = self.proc / 'graph_interventions' / arm
                folder.mkdir(parents=True,exist_ok=True)
                for name in ['hpo_gene','gene_hpo']:
                    path = folder / ('A_'+name+'.npz'); save_npz(path,changed[name]); files.append(path)
                changes.append({'arm':arm,'input_contributions':len(contributions),'retained_contributions':len(reduced),
                    'removed_contributions':removed_count,'unresolved_ids':0,'fixed_cap':cap,'IC_refitted':False,**counts})
            kernel = harmonic_kernel(compose_transition_matrix(changed,self.b['relation_budget']))
            with threadpool_limits(limits=2):
                scores, diag = batched_clamped(kernel,seeds,**self.b['diffusion'])
            if diag['free_equation_max_residual']>1e-8 or diag['boundary_error']>1e-12:
                raise ValueError('Propagation numerical gate failed')
            diagnostics.append({'arm':arm,**diag})
            for column,q in enumerate(self.q):
                name=q['name']; values=scores[:,column]
                ranking = audited_ranking(genes.node_id.tolist(),values[gix])
                ranking['normalized_gene_support']=normalized_gene_support(ranking.score.to_numpy(float))
                ranking['arm'],ranking['query']=arm,name
                if arm=='original':
                    parent = pd.read_parquet(ROOT / 'data/processed/cardio_full_program/full_program_20261102_v1/potentials' / name / 'N0_original.parquet')
                    if parent.node_index.tolist()!=nodes.node_index.tolist() or not np.allclose(values,parent.potential,atol=1e-9,rtol=1e-7):
                        raise ValueError('Historical baseline potentials did not reproduce')
                    baseline[name]=ranking.copy()
                reference=baseline[name].set_index('gene_id')
                ranking['original_rank']=ranking.gene_id.map(reference['rank'])
                ranking['original_score']=ranking.gene_id.map(reference.score)
                ranking['original_normalized_gene_support']=ranking.gene_id.map(reference.normalized_gene_support)
                ranking['rank_change']=ranking['rank']-ranking.original_rank
                ranking['potential_relative_change']=np.divide(ranking.score-ranking.original_score,ranking.original_score,
                    out=np.full(len(ranking),np.nan),where=ranking.original_score.to_numpy()>0)
                ranking['normalized_support_relative_change']=np.divide(
                    ranking.normalized_gene_support-ranking.original_normalized_gene_support,
                    ranking.original_normalized_gene_support,out=np.full(len(ranking),np.nan),
                    where=ranking.original_normalized_gene_support.to_numpy()>0)
                oldtop=set(reference.index[reference.sequential_rank.le(300)])
                newtop=set(ranking.loc[ranking.sequential_rank.le(300),'gene_id'])
                results.append({'arm':arm,'query':name,'top300_shared_genes':len(oldtop&newtop),
                    'top300_jaccard':len(oldtop&newtop)/len(oldtop|newtop),'removed_contribution_rows':removed_count})
                files += self.save('rankings/'+arm+'/'+name,ranking)
                files += self.save('potentials/'+arm+'/'+name,pd.DataFrame({'node_index':nodes.node_index,'potential':values}))
                keep=set(candidates.loc[candidates['query'].eq(name),'gene_id'])
                candidate_parts.append(ranking.loc[ranking.gene_id.isin(keep)].copy())
            LOGGER.info('connection_audit arm=%s queries=%s removed=%s',arm,len(self.q),removed_count)
        candidate_effects = pd.concat(candidate_parts,ignore_index=True)
        if len(candidate_effects)!=len(candidates)*len(arms):
            raise ValueError('Candidate intervention coverage incomplete')
        original = candidate_effects.loc[candidate_effects.arm.eq('original')]
        check=original.merge(candidates[['query','gene_id','original_network_rank']],on=['query','gene_id'],validate='one_to_one')
        if not check['rank'].eq(check.original_network_rank).all():
            raise ValueError('Original candidate ranks not reproduced')
        focus = pd.DataFrame(self.c['focus'])[['query','gene_id','symbol']].merge(candidate_effects,on=['query','gene_id'],validate='one_to_many')
        files += self.save('candidate_source_sensitivity',candidate_effects,csv_output=True)
        files += self.save('focus_source_sensitivity',focus,csv_output=True)
        files += self.save('graph_source_sensitivity',pd.DataFrame(results),csv_output=True)
        files += self.save('removed_contribution_audit',pd.concat(removed_parts,ignore_index=True))
        files += self.save('intervention_transformation_counts',pd.DataFrame(changes))
        diagpath=self.out/'propagation_diagnostics.json'
        write_json(diagpath,{'arms':diagnostics,'new_query_propagations':len(arms)*len(self.q),
            'candidate_family_size':len(candidates),'original_gene_count':len(genes),'graph_node_count':len(nodes),
            'unresolved_ids':0,'validation_facts_added_to_graph':0,'source_deletion_is_causal_experiment':False})
        self.checkpoint('sensitivity',files+[diagpath])

    def genetics(self) -> None:
        if self.done('genetics'):
            return
        facts=pd.read_parquet(ROOT/'data/processed/cardio_repair_program/repair_program_20261102_v1/organized/trait_locus_gene_fact.parquet')
        studies=pd.read_parquet(self.genetic/'exact_trait_study_inventory_v2.parquet')
        candidates=pd.read_csv(self.parent/'candidate_evidence_final.csv',dtype={'gene_id':str})
        catalog=pd.read_parquet(ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
        unique,audit,qc=curate_genetic_facts(facts,studies,set(catalog.gene_id.astype(str)))
        query_traits={'lipid':['lipid'],'urate':['urate'],'inflammation':['inflammation'],
            'lipid_inflammation':['lipid','inflammation']}
        cards,links=link_candidates(candidates,unique,query_traits,threshold=self.c['review_priority_l2g'])
        symbols=catalog.set_index('gene_id').gene_symbol.to_dict()
        cards['symbol']=cards.gene_id.map(symbols)
        if cards.symbol.isna().any():
            raise ValueError('Unresolved candidate display symbols')
        sensitivity=pd.read_parquet(self.proc/'candidate_source_sensitivity.parquet')
        reduced=sensitivity.loc[sensitivity.arm.ne('original')].copy()
        worst=reduced.groupby(['query','gene_id'],as_index=False).agg(
            worst_potential_relative_change=('potential_relative_change','min'),
            largest_rank_drop=('rank_change','max'))
        cards=cards.merge(worst,on=['query','gene_id'],validate='one_to_one')
        cards['sensitive_to_examined_sources']=cards.worst_potential_relative_change.lt(-self.c['source_sensitivity_fraction'])
        # Exact study/publication matching is descriptive; missing gene-study metadata prevents an independence claim.
        ledger=pd.read_parquet(ROOT/self.c['source_ledger'])
        graph_pmids={p for xs in ledger.explicit_phenotype_pmids for p in xs}
        unique['explicit_phenotype_PMID_overlap_with_graph']=unique.pmid.astype(str).isin(graph_pmids)
        source_audit=unique.groupby(['trait','study_id','pmid'],as_index=False).agg(
            mapped_locus_gene_facts=('fact_id','size'),loci_with_predictions=('canonical_locus_id','nunique'),
            phenotype_PMID_overlap=('explicit_phenotype_PMID_overlap_with_graph','any'),
            prioritization_eligible=('prioritization_eligible_source','all'))
        source_audit['gene_association_publication_metadata_complete']=False
        source_audit['independence_established']=False
        source_audit['L2G_training_knowledge_overlap_excluded']=False
        files=self.save('curated_genetic_facts',unique)
        files+=self.save('genetic_exclusion_audit',audit,csv_output=True)
        files+=self.save('candidate_trait_links',links,csv_output=True)
        files+=self.save('candidate_connection_cards',cards,csv_output=True)
        files+=self.save('genetic_study_independence_audit',source_audit,csv_output=True)
        focus=pd.DataFrame(self.c['focus'])[['query','gene_id']].merge(cards,on=['query','gene_id'],validate='one_to_one')
        files+=self.save('focus_connection_cards',focus,csv_output=True)
        # Expose every trait for the two focus genes, including mismatches, without treating them as supporting the query.
        all_focus=unique.loc[unique.gene_id.isin(focus.gene_id)].copy()
        files+=self.save('focus_all_trait_genetic_records',all_focus,csv_output=True)
        qc.update(candidate_input_rows=len(candidates),candidate_output_rows=len(cards),
            removed_candidates=0,query_trait_link_rows=len(links),
            review_priority_candidates=int(cards.genetic_function_review_priority.sum()),
            internally_supported_candidates=int(cards.internally_supported_programs.gt(0).sum()),
            validated_mechanisms=0,independent_validation=False)
        path=self.out/'genetic_qc.json';write_json(path,qc)
        self.checkpoint('genetics',files+[path])

    def report(self) -> None:
        if self.done('report'):
            return
        focus=pd.read_parquet(self.proc/'focus_connection_cards.parquet')
        effects=pd.read_parquet(self.proc/'focus_source_sensitivity.parquet')
        qc=json.loads((self.out/'genetic_qc.json').read_text())
        lines=['# 表型到基因连接：本轮改进与实际结果','',
            '这轮将疾病来源、遗传位点、细胞功能和原网络路径按同一基因编号连接，并实际删除来源检验依赖程度。只使用公开数据，继续沿draft的表型持续约束、细胞/模块、关键节点及真实路径、功能复核主线。','',
            '## 两个重点候选的实际变化','',
            '| 候选与查询 | 操作 | 原排名→新排名 | 网络势能变化 |',
            '|---|---|---:|---:|']
        for row in effects.itertuples(index=False):
            if row.arm.startswith(row.query+'_'):
                action='删除路径投影边' if row.arm.endswith('edge_removed') else '删除对应疾病全部投影贡献'
                lines.append(f'| {row.symbol} / {row.query} | {action} | {row.original_rank}→{row.rank} | {row.potential_relative_change:+.1%} |')
        lines+=['','排名和势能变化是计算图对来源的敏感性，不是疾病效应或准确率。本轮完整比较5组图、4个查询，共20次传播；141个原实测组合全部保留。','',
            '## 公开遗传证据现在怎么使用','',
            '| 候选 | 匹配当前查询的最高合格L2G | 内部细胞功能 | 当前定位 |',
            '|---|---:|---|---|']
        for row in focus.itertuples(index=False):
            score=f'{row.matched_genetic_max_l2g:.4f}' if pd.notna(row.matched_genetic_max_l2g) else '当前来源未报告'
            role='匹配遗传和内部功能的复核优先候选' if row.genetic_function_review_priority else '保留内部功能线索，缺匹配遗传支持'
            lines.append(f'| {row.symbol} / {row.query} | {score} | 有 | {role} |')
        lines+=['',
            'HMGCR的LDL记录来自GCST90479662（MVP，PMID:39024449），原性状是最低LDL-C经逆正态变换，并非原始临床浓度；PCSK9在同研究也有较高L2G。它们是同一研究不同位点的模型支持，不能称为两项独立验证。',
            '',
            'TARS2在本地完整尿酸来源GCST90319904中未提供匹配记录；其CRP来源GCST90029070有L2G约0.0534，性状与尿酸不同，且低于本轮工作排序阈值。未报告不是实验证实无效。普通CRP也没有被当成已校准的hsCRP。','',
            f'遗传输入{qc["input_rows"]:,}条，保留{qc["output_unique_facts"]:,}条唯一事实；排除或合并{qc["removed_or_merged_rows"]}条，其中未解析基因{qc["unresolved_ids"]}条，逐条原因已保存。141个候选组合均有证据卡；联合查询逐性状展示，不从单一性状推断协同。','',
            '## 路径为什么需要区别对待','',
            '- 血脂路径：LDL表型→PCSK9→HMGCR。投影来源MONDO:0011369是家族性高胆固醇血症，另有匹配LDL的公开遗传旁证。',
            '- 尿酸路径：高尿酸表型→SARS2→TARS2。投影来源MONDO:0013458是HUPRA罕见综合征，包含肾衰、肺动脉高压等情况；它不能直接代表一般人群的尿酸调节。PPI相连不等于TARS2导致高尿酸。',
            '- 已恢复5条原始来源记录及物理行号。SARS2的两条疾病基因数据库记录仍归同一疾病事实，不计两次独立研究；表型PMID不填充缺失的基因关联论文来源。','',
            '## 项目里实际改了什么','',
            '新增可复用的性状匹配、遗传事实去重、缺失与冲突审计、来源删除及候选证据卡。分数不跨位点叠加，CRP支持不借给尿酸，细胞功能证据不写进预测图。研究优先标记只帮助安排复核，不能越过原模块与针对性门槛。','',
            '现阶段HMGCR更适合保留为已知脂质候选的机制复核对象；TARS2保留为细胞功能探索线索，暂停作为已获得尿酸机制支持的对象展示。两者的完整机制通过数仍为0。','',
            '本轮提升了连接依据的清晰度和错误外推的防护，没有取得预测准确率提升证据。现有L2G来源此前已查看，且其模型训练使用已知知识；原图疾病基因关联缺乏完整研究来源，因此新增表中的independent_validation始终为False。相同数据类型之外的旁证不自动构成独立盲测。','',
            '## 接续方向与边界','',
            '优先围绕具有匹配遗传和内部功能证据的HMGCR脂质支线，设计新研究来源上的固定终点验证。尿酸支线应先补足一般人群尿酸遗传与合适细胞背景的连接；本轮没有为了生成阳性结果人工加边或改算法权重。私有接口docs/cardio_cohort_gateway.md继续保留，同人化验、组学与IVUS链条仍待临床数据。','',
            '## 文件与运行','',
            'v1因一个并列基因的排名口径差异停止；v2统一旧min并列名次，另保留确定的顺序排名用于严格top300。旧失败协议和输出完整保留，未更改科学规则。详见docs/cardio_connection_audit_technical_repair_20261105.md。','',
            f'[重点候选卡]({(self.out/"focus_connection_cards.csv").as_posix()}) · [来源删除对比]({(self.out/"focus_source_sensitivity.csv").as_posix()}) · [全部141候选]({(self.out/"candidate_connection_cards.csv").as_posix()}) · [原始记录行号]({(self.out/"verified_physical_records.csv").as_posix()})','',
            '执行`.venv/python.exe -X utf8 scripts/run_cardio_connection_audit_v2.py`，中断后同命令接续，封存后只读核验。全项目软件测试及文件散列以pytest_receipt.json和completion_manifest.json为准。','',
            '方法语义参考：[Open Targets L2G](https://platform-docs.opentargets.org/gentropy/locus-to-gene-l2g)、[ClinGen PCSK9](https://search.clinicalgenome.org/CCID:005746)、[NCBI HUPRA疾病记录](https://www.ncbi.nlm.nih.gov/clinvar/RCV000396569.5/)。实际分数与图变化来自本地冻结文件和本轮计算。','']
        path=self.out/'summary_zh.md';path.write_text('\n'.join(lines),encoding='utf-8')
        self.checkpoint('report',[path])

    def finish(self) -> None:
        receipt=self.out/'pytest_receipt.json'
        if receipt.exists():
            verify_record(receipt)
        else:
            path=self.out/'pytest_full.log'
            with path.open('w',encoding='utf-8') as stream:
                result=subprocess.run([str(ROOT/'.venv/python.exe'),'-m','pytest','-q','-p','no:cacheprovider'],
                    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
            found=re.search(r'(\d+) passed',path.read_text(encoding='utf-8'))
            if result.returncode or not found:
                raise RuntimeError('Full tests failed: '+str(path))
            write_json(receipt,{'tests_passed':int(found.group(1)),'exit_code':0,
                'command':'.venv/python.exe -m pytest -q -p no:cacheprovider',
                'outputs':{str(path.resolve()):file_hash(path)}})
        protocol=verify_record(self.out/'protocol.json')
        for stage in ['sources','sensitivity','genetics','report']:
            if not self.done(stage):
                raise ValueError('Incomplete stage: '+stage)
        entry=ROOT/'CARDIO_CONNECTION_AUDIT_ENTRY.md'
        entry.write_text('# 表型到基因连接：当前来源复核\n\n2026年11月5日，已完成。\n\n'
            f'[通俗结果]({(self.out/"summary_zh.md").as_posix()}) · [来源删除对比]({(self.out/"focus_source_sensitivity.csv").as_posix()})\n\n'
            '五组图共20次实际传播、141候选证据卡、原始行号、匹配性状遗传旁证及全项目测试均已落表。'
            'HMGCR为匹配遗传及内部功能的复核优先线索；TARS2不具当前尿酸来源支持。'
            '独立与完整机制验证仍未建立，默认算法按已有决策保留。\n\n'
            '执行`.venv/python.exe -X utf8 scripts/run_cardio_connection_audit_v2.py`，封存后只读核验。\n',encoding='utf-8')
        current=ROOT/'CARDIO_CURRENT_ENTRY.md'
        text=current.read_text(encoding='utf-8')
        update=('2026-11-05 [表型到基因连接的来源与遗传复核完成]'
            '(D:/projects/phenotype-network-v0/CARDIO_CONNECTION_AUDIT_ENTRY.md)：实际删除路径边及疾病来源，'
            '按性状衔接公开L2G与内部功能证据，141候选完整落表；最新解释优先阅读本条。\n\n')
        if update not in text:
            current.write_text(text.replace('\n\n','\n\n'+update,1),encoding='utf-8')
        outputs={str(p.resolve()):file_hash(p) for folder in [self.proc,self.out] for p in folder.rglob('*')
            if p.is_file() and p.name!='completion_manifest.json'}
        outputs[str(entry.resolve())]=file_hash(entry)
        path=self.out/'completion_manifest.json'
        write_json(path,{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
            'inputs':protocol['inputs'],'outputs':outputs,'automatic_default_replacement':False,
            'validated_mechanisms':0,'independent_validation':False,'clinical_validation':False})
        verify_record(path)
        LOGGER.info('connection_audit complete sealed_outputs=%s',len(outputs))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--analysis-only',action='store_true')
    args=parser.parse_args()
    run=ConnectionAudit()
    seal=run.out/'completion_manifest.json'
    if seal.exists():
        record=verify_record(seal)
        LOGGER.info('connection_audit verified_read_only outputs=%s',len(record['outputs']))
        return
    if args.verify_only:
        raise ValueError('Connection audit has not completed')
    run.freeze()
    run.sources()
    run.sensitivity()
    run.genetics()
    run.report()
    if not args.analysis_only:
        run.finish()


if __name__=='__main__':
    main()
