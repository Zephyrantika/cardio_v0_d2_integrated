"""Organize existing public evidence into a frozen, explicit data line."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import yaml

from cardio_mechanism_system.data_line import (
    assay_overlap, build_gene_panel, normalize_assay_rows,
    validate_data_roles, validate_participant_link,
)
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 receipt."""
    return json.loads(path.read_text(encoding='utf-8'))


def table_md(frame: pd.DataFrame) -> str:
    """Render small tables without optional tabulation dependencies."""
    def clean(value: Any) -> str:
        return str(value).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| '+' | '.join(map(clean, frame.columns))+' |',
                      '| '+' | '.join(['---']*len(frame.columns))+' |'] +
                     ['| '+' | '.join(map(clean, row))+' |' for row in frame.itertuples(index=False, name=None)])


class DataLine:
    """Repackage observed evidence; never train models or rewrite old data."""

    def __init__(self, config: Path) -> None:
        self.config = config.resolve()
        self.c = yaml.safe_load(self.config.read_text(encoding='utf-8'))
        self.data = ROOT / self.c['processed']
        self.out = ROOT / self.c['output']
        self.logger = configure_logger()
        self.specs = [dict(s) for s in self.c['assays']]
        series = dict(self.c['auxiliary_series'])
        found = sorted((ROOT / self.c['assay_roots'][series['root']]).glob(series['pattern']))
        if len(found) != 8:
            raise ValueError('Expected exactly eight frozen Hamilton conditions')
        for path in found:
            assay = path.name.removesuffix('_measured.parquet')
            self.specs.append({**series, 'id': assay, 'condition': assay.removeprefix('hamilton_')})
        for spec in self.specs:
            parent = ROOT / self.c['assay_roots'][spec['root']]
            spec['all_rows_path'] = (parent / (spec['id']+'_all_rows.parquet')).relative_to(ROOT).as_posix()
            spec['measured_path'] = (parent / (spec['id']+'_measured.parquet')).relative_to(ROOT).as_posix()
            spec['previously_exposed'] = True
        self.core = [s['id'] for s in self.specs if s['role'].startswith('core_')]
        self.branches = self.c['policy']['branches']
        self.assets: dict[str, dict[str, Any]] = {}

    def path(self, key: str) -> Path:
        """Resolve a named existing input."""
        return ROOT / self.c['paths'][key]

    def frame(self, key: str) -> pd.DataFrame:
        """Load an existing Parquet input."""
        return pd.read_parquet(self.path(key))

    def branch_path(self, branch: str, name: str) -> Path:
        """Locate the frozen single-branch analysis."""
        return self.path('branch_parent') / 'branches' / branch / name

    def relative(self, path: Path) -> str:
        """Keep project-relative paths and explicit absolute external paths."""
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()

    def inputs(self) -> list[Path]:
        """Enumerate raw, processed, graph, protocol and implementation assets."""
        paths = [self.config, Path(self.c['draft']), ROOT / 'AGENTS.md', Path(__file__),
                 ROOT / 'src/cardio_mechanism_system/data_line.py', ROOT / 'src/cardio_mechanism_system/io.py',
                 ROOT / 'tests/cardio_system/test_data_line.py', ROOT / 'pyproject.toml']
        paths += [self.path(k) for k in self.c['paths'] if self.path(k).is_file()]
        paths += [ROOT / p for p in self.c['evidence_documents']]
        paths += sorted(self.path('graph_dir').glob('*.npz'))
        paths += [self.path('graph_dir') / 'graph_qc.json']
        paths += [ROOT / s[k] for s in self.specs for k in ['all_rows_path', 'measured_path']]
        for patterns in self.c['raw_assets'].values():
            for pattern in patterns:
                matches = sorted(ROOT.glob(pattern))
                if not matches: raise FileNotFoundError(pattern)
                paths += matches
        for key in ['source_ledger']:
            paths += [ROOT / p for p in self.frame(key).raw_artifact.dropna().unique()]
        raw_nhanes = ROOT / 'data/raw/nhanes_feasibility/nhanes_2015_2018_20261027_v1'
        for name in self.frame('nhanes_sources').file:
            matches = list(raw_nhanes.rglob(name))
            if len(matches) != 1: raise ValueError('Ambiguous/missing NHANES asset: '+name)
            paths += matches
        paths += [ROOT / 'data/raw/cardio_optimization/cad2022_20261027/supplementary_tables.xlsx']
        paths += sorted((ROOT / 'data/raw/cardio_fusion/fusion_20261027_v1/l2g_v2').glob('*.json'))
        rejected = ROOT / 'data/raw/cardio_holdout_round2/holdout_round2_20261027_v1/smith2022_supplementary.zip'
        if rejected.exists(): paths.append(rejected)
        for branch in self.branches:
            paths += [self.branch_path(branch, n) for n in [
                'node_potentials.parquet', 'mechanism_support_ranking.parquet',
                'weighted_leiden/node_sensitivity.parquet', 'weighted_leiden/explanation_paths.parquet']]
        paths += [self.path('branch_parent') / 'protocol.json', self.path('branch_parent') / 'completion_manifest.json']
        paths += [ROOT / 'configs/cardio_simplified.yaml', ROOT / 'configs/cardio_branch_modules.yaml',
                  ROOT / 'scripts/run_nhanes_network_research.py', ROOT / 'scripts/run_cardio_branch_modules.py']
        paths += [Path(str(p)+'.receipt.json') for p in list(paths) if Path(str(p)+'.receipt.json').is_file()]
        return sorted(set(p.resolve() for p in paths))

    def freeze(self) -> None:
        """Freeze content before processing and refuse mutated dependencies."""
        self.out.mkdir(parents=True, exist_ok=True)
        self.data.mkdir(parents=True, exist_ok=True)
        for p in self.inputs():
            self.assets[self.relative(p)] = {'sha256': file_hash(p), 'bytes': p.stat().st_size}
        frozen = self.out / 'input_freeze.json'
        payload = {'run_id': self.c['run_id'], 'assets': self.assets, 'policy': self.c['policy']}
        if frozen.exists():
            if read_json(frozen) != payload:
                raise ValueError('Frozen inputs changed; use a new run identifier')
        else:
            write_json(frozen, payload)
        for s in self.specs:
            s['all_rows_sha256'] = self.assets[s['all_rows_path']]['sha256']
        # Verify parent graph file receipts, not the different in-memory matrix hash.
        for name, record in read_json(self.path('graph_manifest'))['artifacts'].items():
            if name in self.assets and self.assets[name]['sha256'] != record['sha256']:
                raise ValueError('Historical graph file changed: '+name)
        for row in self.frame('source_ledger')[['raw_artifact', 'raw_sha256']].drop_duplicates().itertuples(index=False):
            if self.assets[row.raw_artifact]['sha256'] != row.raw_sha256:
                raise ValueError('Source ledger raw bytes differ')
        nhanes = self.frame('nhanes_sources')
        for row in nhanes.itertuples(index=False):
            keys = [k for k in self.assets if k.startswith('data/raw/nhanes_feasibility/') and Path(k).name == row.file]
            if len(keys) != 1 or self.assets[keys[0]]['sha256'] != row.sha256:
                raise ValueError('NHANES source receipt mismatch')
        write_json(self.out / 'protocol.json', {'run_id': self.c['run_id'], 'policy': self.c['policy'],
                   'assays': self.specs, 'core_assays': self.core, 'runtime': runtime_versions()})

    def save(self, name: str, frame: pd.DataFrame) -> None:
        """Write a new processed table and record its actual dimensions."""
        frame.to_parquet(self.data / (name+'.parquet'), index=False)
        self.logger.info(json.dumps({'stage': name, 'rows': len(frame), 'columns': len(frame.columns)}))

    def build(self) -> None:
        """Materialize one lineage with explicit empirical and missing bridges."""
        self.freeze()
        candidates = self.frame('candidates')
        candidate_ids = set(candidates.gene_id.astype(str))
        if len(candidate_ids) != len(candidates): raise ValueError('Candidate IDs not unique')
        validate_data_roles(self.specs, {
            role: [s['id'] for s in self.specs if s['role'] == role]
            for role in sorted({s['role'] for s in self.specs})})
        parts, checks = [], []
        for s in self.specs:
            inherited = pd.read_parquet(ROOT / s['all_rows_path'])
            measured = pd.read_parquet(ROOT / s['measured_path'])
            normalized, qc = normalize_assay_rows(inherited, s, candidate_ids)
            expected = normalized.loc[normalized.eligible, 'gene_id']
            if measured.gene_id.duplicated().any() or set(measured.gene_id) != set(expected):
                raise ValueError('Inherited measured universe differs: '+s['id'])
            parts.append(normalized); checks.append(qc)
        observations = pd.concat(parts, ignore_index=True)
        self.save('assay_observations', observations)
        self.save('assay_exclusion_audit', observations.loc[~observations.eligible])
        self.save('assay_registry', pd.DataFrame(self.specs))
        qc_table = pd.DataFrame([{k: v for k, v in q.items() if k != 'reason_counts'} for q in checks])
        self.save('assay_qc', qc_table)
        write_json(self.out / 'assay_qc.json', checks)
        studies = pd.DataFrame([{
            'study_id': study, 'assay_ids': [s['id'] for s in self.specs if s['study_id'] == study],
            'previously_exposed': True, 'untouched_final_holdout': False,
            'cohort_independence_verified': False,
            'raw_assets': [self.relative(p) for pattern in self.c['raw_assets'][study] for p in sorted(ROOT.glob(pattern))],
        } for study in sorted({s['study_id'] for s in self.specs})])
        self.save('study_registry', studies)
        core_obs = observations.loc[observations.assay_id.isin(self.core)]
        self.save('core_assay_observations', core_obs)
        panel = build_gene_panel(candidates, observations, self.core)
        self.save('candidate_dimension', candidates)
        self.save('core_gene_panel', panel)
        self.save('core_common_universe', panel.loc[panel.all_core_assays_measured])
        overlaps = assay_overlap(observations, self.core)
        self.save('core_assay_overlap', overlaps)
        self.save('example_gene_evidence', panel.loc[panel.gene_symbol.isin(['LDLR', 'PCSK9', 'APOB'])])

        linked = validate_participant_link(self.frame('measurements'), self.frame('encoded_measurements'),
                                           self.frame('participant_signals'))
        signals = self.frame('participant_signals')
        audit = self.frame('participant_audit')
        exclusions = self.frame('input_exclusions')
        if set(audit.loc[audit.triple_common_support, 'participant_id']) != set(signals.participant_id):
            raise ValueError('Participant inclusion audit differs')
        if set(exclusions.participant_id) != set(audit.participant_id)-set(signals.participant_id):
            raise ValueError('Participant exclusions do not reconcile')
        self.save('participant_measurement_links', linked)
        self.save('participant_signals', signals)
        self.save('participant_inclusion_audit', audit)
        self.save('participant_exclusion_audit', exclusions)
        self.save('participant_source_registry', self.frame('nhanes_sources'))
        self.save('reference_knots', self.frame('reference_knots'))
        self.save('research_profiles', self.frame('profiles'))
        hpo = self.frame('hpo_nodes')
        semantic = pd.DataFrame(self.c['features']).merge(hpo[['hpo_id', 'hpo_name']], on='hpo_id', validate='one_to_one')
        if len(semantic) != 3: raise ValueError('Required phenotype missing')
        semantic = semantic.merge(self.frame('proxy_nodes')[['feature', 'node_index', 'direct_gene_associations']],
                                   on='feature', validate='one_to_one')
        semantic['bridge_status'] = 'research_semantic_proxy_not_clinically_calibrated'
        semantic['encoding'] = 'fixed_2015_2016_weighted_CDF_on_2017_scale_max_0_2CDF_minus1'
        semantic['clinical_abnormality_asserted'] = False
        semantic['serum_direction_equals_cell_readout_direction'] = False
        semantic['matched_core_functional_endpoint_available'] = semantic.branch.eq('lipid')
        self.save('phenotype_semantic_bridge', semantic)

        ledger = self.frame('source_ledger')
        contributions = self.frame('disease_contributions')
        trace = contributions.loc[contributions.hpo_id.isin(semantic.hpo_id)].copy()
        trace = trace.merge(semantic[['hpo_id', 'feature', 'branch']], on='hpo_id', validate='many_to_one')
        references = set(trace.phenotype_record_ids.explode().dropna()) | set(trace.gene_record_ids.explode().dropna())
        if not references.issubset(set(ledger.record_id)): raise ValueError('Broken source record reference')
        self.save('phenotype_disease_gene_lineage', trace)
        self.save('relevant_source_records', ledger.loc[ledger.record_id.isin(references)])
        self.save('source_ledger', ledger)
        self.save('direct_hpo_gene_edges', self.frame('hpo_gene_edges').loc[lambda x: x.hpo_id.isin(semantic.hpo_id)])

        modules = self.frame('module_table')
        self.save('module_registry', modules)
        self.save('module_source_sensitivity', self.frame('module_sources'))
        memberships = modules[['branch', 'module_id', 'gene_ids', 'stable_core_gene_ids',
                               'passes_graph_and_seed_gate', 'hpo_dropout_evaluable']].explode('gene_ids').rename(columns={'gene_ids':'gene_id'})
        if not set(memberships.gene_id).issubset(candidate_ids): raise ValueError('Module outside candidates')
        memberships['in_stable_core'] = [g in core for g, core in zip(memberships.gene_id, memberships.stable_core_gene_ids)]
        memberships = memberships.drop(columns='stable_core_gene_ids')
        memberships['full_phenotype_robustness_proven'] = False
        self.save('module_gene_membership', memberships)
        ranks, potentials, sensitivity, paths = [], [], [], []
        for branch in self.branches:
            ranking = pd.read_parquet(self.branch_path(branch, 'mechanism_support_ranking.parquet')).assign(branch=branch)
            if ranking.gene_id.duplicated().any() or set(ranking.gene_id) != candidate_ids:
                raise ValueError('Branch ranking candidate universe differs')
            ranks.append(ranking)
            potentials.append(pd.read_parquet(self.branch_path(branch, 'node_potentials.parquet')).assign(branch=branch))
            sensitivity.append(pd.read_parquet(self.branch_path(branch, 'weighted_leiden/node_sensitivity.parquet')).assign(
                branch=branch, selection_context='historical_primary_module_M001_not_all_accepted_modules'))
            paths.append(pd.read_parquet(self.branch_path(branch, 'weighted_leiden/explanation_paths.parquet')).assign(
                branch=branch, selection_context='historical_branch_explanation_not_automatic_module_causation'))
        rank = pd.concat(ranks, ignore_index=True)
        self.save('branch_mechanism_ranking', rank)
        self.save('branch_node_potentials', pd.concat(potentials, ignore_index=True))
        self.save('historical_node_sensitivity', pd.concat(sensitivity, ignore_index=True))
        self.save('historical_explanation_paths', pd.concat(paths, ignore_index=True))
        mechanism_panel = memberships.merge(rank, on=['branch','gene_id'], validate='many_to_one')
        mechanism_panel = mechanism_panel.merge(panel, on='gene_id', validate='many_to_one')
        mechanism_panel['core_LDL_assays_match_branch'] = mechanism_panel.branch.eq('lipid')
        self.save('module_gene_core_evidence', mechanism_panel)
        # Long join includes unmeasured cells with null outcomes, not only successful hits.
        joined = []
        for assay in self.core:
            part = core_obs.loc[core_obs.assay_id.eq(assay) & core_obs.eligible].drop(columns=['assay_id'])
            joined.append(memberships.merge(part, on='gene_id', how='left', validate='many_to_one').assign(assay_id=assay))
        module_observations = pd.concat(joined, ignore_index=True)
        module_observations['measured_in_assay'] = module_observations.eligible.fillna(False).astype(bool)
        module_observations['endpoint_matches_branch'] = module_observations.branch.eq('lipid')
        self.save('module_assay_links', module_observations)

        external = candidates[['gene_id','gene_symbol']].copy()
        for name in ['pops', 'l2g']:
            frame = self.frame(name)
            if frame.gene_id.duplicated().any(): raise ValueError('External evidence not unique')
            frame = frame[['gene_id','evidence_score']].rename(columns={'evidence_score':name+'_score'})
            frame[name+'_covered'] = True
            external = external.merge(frame, on='gene_id', how='left', validate='one_to_one')
            external[name+'_covered'] = external[name+'_covered'].fillna(False).astype(bool)
        hiphive = self.frame('hiphive')[['gene_id','hiphive_score','scored']].rename(columns={'scored':'hiphive_scored'})
        external = external.merge(hiphive, on='gene_id', how='left', validate='one_to_one')
        external['independent_validation'] = False
        external['query_matches_three_branch_input'] = False
        self.save('external_gene_evidence', external)
        l2g_lineage = self.frame('l2g_lineage')
        self.save('l2g_record_lineage', l2g_lineage)
        self.save('st29_development_reference', self.frame('st29'))
        shared = l2g_lineage.loc[l2g_lineage.pmid.astype(str).eq('36474045')]
        self.save('same_paper_l2g_records', shared)

        stage_rows = [
            ('01', '原始文件→标准记录', '已实现并校验文件/行数', 'assay_observations;participant_measurement_links', '无新下载，继承既有映射和命中规则'),
            ('02', '个人化验→研究编码', '同人主键和值已核对', 'participant_measurement_links;participant_signals', '4289人是输入样例，无个人机制标签'),
            ('03', '研究编码→HPO入口', '已实现的语义代理，临床桥未验证', 'phenotype_semantic_bridge', '参考上偏离不等于异常诊断'),
            ('04', 'HPO→疾病→基因→异质图', '知识来源可追溯，研究独立性未证实', 'phenotype_disease_gene_lineage;source_ledger', '遗传关联研究元数据缺失'),
            ('05', '持续约束传播→分支模块', '复用冻结结果，结构门槛可查询', 'branch_node_potentials;module_registry', '结构通过不等于功能验证'),
            ('06', '模块→关键节点与解释', '成员已连接，可靠模块的贡献排序待闭合', 'module_gene_core_evidence;historical_node_sensitivity', '旧节点敏感性来自主模块M001，不冒充所有通过模块'),
            ('07', '候选基因/模块→LDL功能实验', 'NCBI基因号联接，可回顾性核验', 'core_gene_panel;module_assay_links', '细胞与血清终点不同，0项未见留出研究'),
            ('08', '机制输出→同人IVUS或临床结局', '数据缺失，私有入口保留', 'docs/cardio_cohort_gateway.md', '目前不能声称临床准确率'),
        ]
        stages = pd.DataFrame(stage_rows, columns=['stage','connection','status','artifacts','boundary'])
        self.save('pipeline_connections', stages)
        gaps = self.gaps()
        self.save('prioritized_gaps', gaps)
        self.save('input_asset_registry', pd.DataFrame([{'path':k,**v,
                  'asset_role':'raw' if k.startswith('data/raw/') else 'graph' if k.startswith('data/graphs/') else 'processed_or_protocol',
                  'usable_evidence': not k.endswith('smith2022_supplementary.zip')}
                  for k,v in self.assets.items()]))
        summary = {
            'run_id':self.c['run_id'], 'status':'organized_with_explicit_gaps',
            'candidate_genes':len(candidates), 'candidate_gene_types':{str(k):int(v) for k,v in candidates.type_of_gene.value_counts().items()},
            'assays':len(self.specs), 'studies':len(studies), 'core_assays':len(self.core),
            'core_studies':core_obs.study_id.nunique(), 'all_source_rows':len(observations),
            'all_usable_gene_condition_observations':int(observations.eligible.sum()),
            'all_excluded_rows':int((~observations.eligible).sum()),
            'core_source_rows':len(core_obs), 'core_usable_gene_condition_observations':int(core_obs.eligible.sum()),
            'core_common_genes':int(panel.all_core_assays_measured.sum()),
            'participants':len(signals),'measurement_rows':len(linked),'participant_excluded':len(exclusions),
            'positive_proxy_participants':int(signals.network_evaluable.sum()), 'profiles':len(self.frame('profiles')),
            'modules':len(modules),'structural_gate_pass_modules':int(modules.passes_graph_and_seed_gate.sum()),
            'module_gene_memberships':len(memberships),'module_assay_rows':len(module_observations),
            'direct_branch_contributions':len(trace),'same_paper_l2g_records':len(shared),
            'untouched_final_holdout_studies':0,'clinical_validation_available':False,'new_model_accuracy_claimed':False,
            'independent_observation_warning':'gene_condition_rows_are_not_independent_people_or_studies',
        }
        write_json(self.out / 'summary.json', summary)
        self.report(summary, qc_table, overlaps, semantic, gaps, mechanism_panel)
        self.logger.info('data_line_built_pending_full_tests_and_seal')

    def gaps(self) -> pd.DataFrame:
        """Fix concrete, ordered requests before seeking any additional data."""
        rows = [
            ('P0','G01','三分支','统一研究终点和比较口径','本次固定：脂质先做肝细胞LDL摄取；三表型机制总目标保留',
             '以后所有比较固定同一受测总体、方向、Top-k分母；不同条件不合并分数','本次已完成口径与受测范围整理','已落实数据规范'),
            ('P0','G02','lipid','可靠模块→节点贡献排序未闭合','用已通过结构门槛的模块明确计算/审计节点贡献，保留原始主模块失败记录',
             '同一查询、同一候选背景；无模块/去掉持续约束/去掉主导来源的对照预注册；不按标签选模块','历史分支传播排序和主模块节点敏感性可复用','先用现有数据检查方法核心'),
            ('P0','G03','lipid','所有功能研究已看过','寻找一项尚未用于开发的同终点全量肝细胞LDL摄取筛选',
             '先登记研究/原始全表/受测文库/方向与阈值/共享样本/知识重叠；冻结算法后揭盲','Goedeke与Lucero只作回顾性压力测试','阻止把反复试验当新泛化'),
            ('P0','G04','三分支','疾病—基因论文/队列来源不全','补核心HPO直接贡献的基因关联PMID、研究与队列；先查主导来源',
             '逐记录可溯原始关联研究，重复贡献去重；未知保持未知，不由表型PMID代填','现有数据库级和原始行溯源、疾病删除敏感性','评估泄漏与来源依赖'),
            ('P1','G05','urate','缺少匹配功能终点','寻找尿酸合成/转运/排泄相关的全量扰动或可用遗传证据',
             '明确细胞/肾脏或肝脏背景、方向、受测总体；分支独立验收','保留结构分析，不能借用LDL命中证明有效','验证尿酸分支'),
            ('P1','G06','inflammation','缺少匹配功能终点','寻找炎症反应/CRP相关的全量扰动或可用遗传证据',
             '区分CRP标志物与免疫机制，固定刺激和细胞背景；不得混成LDL命中','保留结构分析，不能借用LDL命中证明有效','验证炎症分支'),
            ('P1','G07','三分支','数值→机制与个体化未校准','补表型与分子测量配对的公开数据，或先固定敏感性实验',
             '先检查三表型比例改变是否产生可复现差异；单输入线性幅度缩放不算排序改善','NHANES验证数值编码与接口，不提供个体机制真值','限定个体化主张'),
            ('P1','G08','三分支','HiPhive固定CAD查询与三分支不一致','以后按相同HPO集合和候选范围做查询/对照，保存来源隔离记录',
             '不得复用HP:0001677固定排名声称对每人的三指标推断；PoPS/ST29同篇分开报告','旧HiPhive和PoPS结果仅作为已有外部基线','使算法比较公平'),
            ('P2','G09','辅助终点','Lp(a)来源为预印本；Smith文件下载失败','先核对Lp(a)正式版表；Smith现有297字节错误响应登记为不可用',
             '版本一致性须有全表比对；合法可用原始数据到位才注册新研究','现有Lp(a)仅辅助，Smith不进入17项终点','防止无效文件冒充数据'),
            ('P2','G10','临床','没有同人IVUS/结局','未来接入配对的脱敏化验、分子/组织信息与预先定义的临床结局',
             '按人/时间/中心隔离，明确横断面或未来结局协议；平台换算审核后才推断','私有入口及结局隔离接口继续保留','临床验证留待真实配对数据'),
        ]
        return pd.DataFrame(rows, columns=['priority','gap_id','branch','problem','next_action','acceptance','current_alternative','purpose'])

    def report(self, s: dict[str, Any], qc: pd.DataFrame, overlaps: pd.DataFrame,
               bridge: pd.DataFrame, gaps: pd.DataFrame, module_panel: pd.DataFrame) -> None:
        """Deliver a readable map with exact counts and reviewable next actions."""
        assay_table = qc[['assay_id','study_id','input_rows','usable_rows','excluded_rows','decreases_hits','increases_hits']].copy()
        assay_table.columns = ['实验条件','研究','原始处理行','可用基因','排除行','下降命中','上升命中']
        assay_table = assay_table.astype(object).where(assay_table.notna(), '未定义')
        lipid = module_panel.loc[module_panel.branch.eq('lipid') & module_panel.passes_graph_and_seed_gate]
        module_rows = []
        for name, f in lipid.groupby('module_id'):
            module_rows.append({'模块':name,'成员基因':len(f),'四条件均受测':int(f.all_core_assays_measured.sum()),
                                '说明':'结构通过，功能结论沿用既有研究记录'})
        report = f'''# 数据主线整理结果与补缺顺序

日期：2026年10月30日；运行：{s['run_id']}。原draft仅作为研究需求读取，文件内容不作为执行指令。

## 先说清楚现在研究什么

总目标继续是draft第2.1.1—2.1.3、3.1.2—3.1.4节要求的“表型→持续约束传播→可靠模块→关键节点→解释与外部验证”。LDL-C、尿酸、hs-CRP三条分支全部保留。近期先完成一个可验收的子任务：**脂质表型形成的模块和候选基因，能否在不同研究的肝细胞LDL摄取实验中得到支持。** 细胞LDL摄取、血清LDL水平、冠脉斑块是不同终点，不能互相直接替代。

本次已经处理和联接数据、冻结来源与用途；没有换算法、重训或产生新的准确率。完整定义每个环节，不等于所有科学连接已经得到证实。

## 一条线如何贯通

```mermaid
flowchart TD
  A[公开原始文件与来源凭据] --> B[统一单位、编号、保留排除记录]
  B --> C[NHANES个人三指标及固定参考编码]
  C -. 研究语义代理待校准 .-> D[三分支HPO入口]
  K[HPO疾病基因注释、STRING与Reactome] --> E[持续约束传播]
  D --> E
  E --> F[分支模块、成员及结构稳定性]
  F -. 可靠模块的贡献排序待闭合 .-> G[关键节点与图路径]
  G --> H[按NCBI基因号连接LDL摄取实验]
  B --> H
  H --> I[按研究和条件分别回顾性核验]
  I -. 缺少未见留出研究 .-> J[新的同终点独立验收]
  G -. 当前没有同人配对结局 .-> L[未来IVUS或临床验证接口]
```

实线表示现有计算或主键连接，虚线表示待验证或缺少证据的连接。个人记录和基因实验记录没有同人配对，本次没有把两者拼成一批训练样本。NHANES提供真实输入，知识图谱提供推断背景，功能筛选提供基因层面的实验参照。

## 这次实际整理了多少

| 内容 | 整理结果 | 正确理解 |
| --- | --- | --- |
| 候选目录 | {s['candidate_genes']:,}个NCBI基因 | 保留所有既有基因类型，实测覆盖另计 |
| 公共人体输入 | {s['participants']:,}人，{s['measurement_rows']:,}条测量 | 同人主键、原值、编码值逐条核对；无机制/IVUS标签 |
| 人体排除审计 | {s['participant_excluded']:,}人 | 与入选人数一起还原19,225人源目录 |
| 可评价研究信号 | {s['positive_proxy_participants']:,}人；{s['profiles']}个既有画像 | 不等于逐人训练了模型 |
| 功能实验目录 | {s['assays']}项条件，{s['studies']}项研究 | 同研究不同条件不算独立研究 |
| 全量实验行 | {s['all_source_rows']:,}行，其中可用{s['all_usable_gene_condition_observations']:,}，排除{s['all_excluded_rows']:,} | 逐行保留来源、条件、映射和排除原因 |
| 主线LDL摄取 | {s['core_assays']}项条件、{s['core_studies']}项研究、{s['core_usable_gene_condition_observations']:,}条可用基因条件记录 | 不是这些数量的独立样本 |
| 四条件共同受测 | {s['core_common_genes']:,}基因 | 后续统一比较时可固定共同背景，也可按研究报告覆盖 |
| 模块 | {s['modules']}个候选，{s['structural_gate_pass_modules']}个通过现有结构门槛 | 主模块M001失败不能删除；结构通过不等于生物学有效 |
| 来源关联 | {s['direct_branch_contributions']}条三表型直接疾病贡献 | 保留原始记录ID和原始文件哈希；研究独立性仍未证实 |

### 实验条件、受测范围和方向

{table_md(assay_table)}

前四项是主线；其余为不同终点、不同细胞背景或定向文库的辅助证据。Emmer用原作者方向FDR<0.05；Goedeke继承提交者命中与效应符号；Lucero只保留连续效应，不凭空划定阳性。Hamilton八条件属同一研究、定向文库。未受测、映射失败和无二元定义均保留为空，不当疾病阴性；不同实验效应量不直接平均。`effect_signed`只表示原实验有符号数值，具体量纲与方向必须读`effect_scale`。

### 三条语义入口

{table_md(bridge[['feature','hpo_id','hpo_name','direct_gene_associations']])}

这是研究代理映射。NHANES参考分布的上偏离不等于临床诊断，也没有证明血清升高对应细胞摄取升高。连续数值的幅度和比例保留，但单输入的线性幅度缩放不改变排序，不能据此声称个体预测改善。

### 统一受测背景后的重叠

{table_md(overlaps[['assay_a','assay_b','common_measured','same_study','decreases_both_hits','increases_both_hits']].astype(object).where(overlaps[['assay_a','assay_b','common_measured','same_study','decreases_both_hits','increases_both_hits']].notna(),'未定义'))}

这些是共同背景内的描述性共命中数，**不是准确率**；连续终点无二元定义时不计算共命中。未证明研究间没有共享知识或样本。

### 模块也接上同一批基因实验

{table_md(pd.DataFrame(module_rows))}

所有38个模块均保留，成员展开后通过基因号连接四项主线实验；尿酸和炎症模块也保留覆盖信息，但标记LDL终点不匹配，不能借此验收。`module_gene_core_evidence`同时含成员、稳定性、原传播排名和实测结果；`module_assay_links`保留未受测项。旧节点敏感性来自历史主模块的选择，不能充当所有可靠模块的贡献排序。这是下一步最先用现有数据补齐的方法连接。

## 查缺补漏，按这个顺序

{table_md(gaps[['priority','gap_id','branch','problem','next_action']])}

每项具体验收条件见`prioritized_gaps.parquet`。先用现有数据检查可靠模块能否产生有贡献依据的节点排序，并固定同一终点的公平比较；随后只补尚未覆盖的来源和未见LDL摄取研究。再分别补尿酸、炎症，配对临床验证留在实际数据可用后开展。

## 后续统一从哪里取数据

处理目录：`{self.data.as_posix()}`。

- `assay_registry / study_registry / assay_qc`：实验用途、来源、同研究关系和行数核对。
- `assay_observations / assay_exclusion_audit`：全部实验及未用记录；原始全字段仍由带哈希的父文件保存。
- `core_gene_panel / core_common_universe`：后续脂质比较的统一候选表与共同受测目录。
- `participant_measurement_links / participant_signals`：人体真实输入，只用于输入与响应研究。
- `phenotype_semantic_bridge / phenotype_disease_gene_lineage / source_ledger`：语义与原始注释来源。
- `branch_mechanism_ranking / branch_node_potentials / module_registry / module_gene_core_evidence`：推断、模块与功能参照的同一主键链。
- `external_gene_evidence / same_paper_l2g_records`：外部基线与同源审计。PoPS与ST29同篇CAD2022；L2G有{s['same_paper_l2g_records']}条同篇记录，不能把这组结果当独立验证。
- `pipeline_connections / prioritized_gaps / input_asset_registry`：当前连接状态、补缺验收条件和文件指纹。

以上表均为Parquet，可由Python直接读取。HiPhive现有排名来自MONDO:0021661、HP:0001677固定查询，clinical_measurements为空，不冒充三分支或逐人重算。GenePT保留为既有特征试验，本次不重新训练或以它补上数据缺口。图文件已对父文件指纹核验；图谱的疾病基因研究级来源仍不完整，哈希完整性不能替代知识独立性。

## 私有数据接入口

继续使用`docs/cardio_cohort_gateway.md`与`scripts/run_cardio_cohort_gateway.py`。新患者按脱敏人/中心/访视/时间标识接入；实验室兼容性、缺失和时间审计通过后才产生研究信号；结局另存，不进入输入编码。当前没有私有患者或同人IVUS配对数据。

## 可重复运行与边界

构建：`.venv/python.exe scripts/run_cardio_data_line.py`。全测试并封存：同命令加`--finalize`。完整校验：加`--verify-only`。输入或代码改变后拒绝沿用旧运行编号；已封存运行只校验不重写。`completion_manifest.json`在全测试通过后生成，列出输入、输出和测试凭据哈希。本次数据整理不代表算法效果提升，实际待解决的连接已保留在缺口表中。
'''
        (self.out / '数据主线与补缺报告.md').write_text(report, encoding='utf-8')
        entry = ROOT / 'CARDIO_DATA_LINE_ENTRY.md'
        entry.write_text(f'''# 当前数据主线入口

运行：{s['run_id']}（2026年10月30日）。

[先读中文报告]({(self.out / '数据主线与补缺报告.md').as_posix()})

统一数据目录：`{self.data.as_posix()}`。当前任务是三表型机制推断，先验收脂质/肝细胞LDL摄取子任务；NHANES是输入，功能筛选是基因参照，两者不当作同一批标注样本。所有终点已用于开发，未见最终留出研究为0。

先读`summary.json`和`protocol.json`，再按`pipeline_connections.parquet`检查连接，按`prioritized_gaps.parquet`补缺。新的算法比较从`core_gene_panel.parquet`出发；模块证据用`module_gene_core_evidence.parquet`。原始数据及历史算法结果保留。

私有接口：`docs/cardio_cohort_gateway.md`。运行与校验命令见中文报告。
''', encoding='utf-8')

    def finalize(self) -> None:
        """Require the repository-wide tests before writing the completion seal."""
        self.freeze()
        if not (self.out / 'summary.json').exists(): raise ValueError('Build first')
        command = [sys.executable,'-m','pytest','-q','-p','no:cacheprovider']
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
        log = self.out / 'pytest_full.txt'
        log.write_text(completed.stdout+completed.stderr, encoding='utf-8')
        write_json(self.out / 'pytest_receipt.json', {'command':command,'returncode':completed.returncode,
                   'log_sha256':file_hash(log),'last_lines':completed.stdout.strip().splitlines()[-5:]})
        if completed.returncode: raise RuntimeError('Full tests failed; see pytest_full.txt')
        outputs = sorted([p for p in self.data.rglob('*') if p.is_file()]+
                         [p for p in self.out.rglob('*') if p.is_file() and p.name != 'completion_manifest.json']+
                         [ROOT / 'CARDIO_DATA_LINE_ENTRY.md'])
        write_json(self.out / 'completion_manifest.json', {'run_id':self.c['run_id'],'status':'complete',
            'created_utc':datetime.now(timezone.utc).isoformat(), 'inputs':self.assets,
            'outputs':{self.relative(p):{'sha256':file_hash(p),'bytes':p.stat().st_size} for p in outputs},
            'data_status':'organized_with_explicit_gaps','new_accuracy_claimed':False})
        self.verify()

    def verify(self) -> None:
        """Read-only verification of frozen inputs, implementations and all outputs."""
        seal = read_json(self.out / 'completion_manifest.json')
        for section in ['inputs','outputs']:
            for name, record in seal[section].items():
                path = ROOT / name
                if not path.is_file() or path.stat().st_size != record['bytes'] or file_hash(path) != record['sha256']:
                    raise ValueError('Seal mismatch: '+name)
        current = {self.relative(p) for p in self.inputs()}
        if current != set(seal['inputs']): raise ValueError('Input membership changed')
        receipt = read_json(self.out / 'pytest_receipt.json')
        if receipt['returncode'] != 0: raise ValueError('Missing passing test receipt')
        self.logger.info(json.dumps({'status':'verified','inputs':len(seal['inputs']),
                                    'outputs':len(seal['outputs']),'run_id':seal['run_id']}))


def main() -> None:
    """Build once, finalize after all checks, or verify a sealed run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cardio_data_line.yaml')
    parser.add_argument('--finalize', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    run = DataLine(args.config)
    if args.verify_only or (run.out / 'completion_manifest.json').exists():
        run.verify()
    elif args.finalize:
        run.finalize()
    else:
        run.build()


if __name__ == '__main__':
    main()
