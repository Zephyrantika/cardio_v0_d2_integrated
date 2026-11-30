"""Resume one public-data candidate-specificity cycle; sealed runs verify only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits
import yaml

from cardio_mechanism_system.candidate_specificity import (
    normalized_gene_support, empirical_candidate_comparison,
    deduplicate_functional_facts, qualify_candidates,
)
from cardio_mechanism_system.io import configure_logger, file_hash, write_json, runtime_versions
from cardio_mechanism_system.source_compare import batched_clamped, harmonic_kernel, ontology_closure
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix

RELATIONS = ('hpo_hpo', 'hpo_gene', 'gene_hpo', 'gene_gene', 'gene_pathway', 'pathway_gene', 'pathway_pathway')
LOGGER = configure_logger()


def verify_record(path: Path) -> dict:
    """Hash registered inputs and outputs without mutating a completed artifact."""
    record = json.loads(path.read_text(encoding='utf-8'))
    for collection in ('inputs', 'outputs'):
        for name, digest in record.get(collection, {}).items():
            if not Path(name).is_file() or file_hash(Path(name)) != digest:
                raise ValueError('Registered artifact changed: ' + name)
    return record


class Cycle:
    """Freeze before comparisons; never fit with functional target outcomes."""

    def __init__(self, config: Path) -> None:
        self.config = config.resolve()
        self.c = json.loads(config.read_text(encoding='utf-8'))
        self.b = yaml.safe_load((ROOT / self.c['baseline_config']).read_text(encoding='utf-8'))
        self.q = json.loads((ROOT / self.c['query_config']).read_text(encoding='utf-8'))['queries']
        self.out, self.proc = [ROOT / self.c[k] for k in ('output', 'processed')]
        self.gdir = ROOT / self.b['graph_dir']
        self.parent = ROOT / self.c['parent_output']
        self.func = ROOT / self.c['functional_processed']
        self.out.mkdir(parents=True, exist_ok=True)
        self.proc.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()

    def checkpoint(self, stage: str, files: list[Path]) -> None:
        write_json(self.out / (stage + '_complete.json'), {'status': 'complete',
            'outputs': {str(p.resolve()): file_hash(p) for p in files}})
        LOGGER.info('candidate_specificity stage=%s status=complete outputs=%s', stage, len(files))

    def done(self, stage: str) -> bool:
        path = self.out / (stage + '_complete.json')
        if path.exists():
            verify_record(path)
            return True
        return False

    def save(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.proc / (name + '.parquet')
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return path

    def freeze(self) -> None:
        files = [self.config, Path(__file__), ROOT / self.c['plan'], ROOT / self.c['baseline_config'],
            ROOT / self.c['query_config'], ROOT / self.c['private_gateway'], Path(self.c['draft']),
            ROOT / self.c['source_contributions'], self.gdir / 'node_map.parquet',
            ROOT / 'data/processed/hpo_edges.parquet', ROOT / 'data/processed/hpo_nodes.parquet',
            self.parent / 'completion_manifest.json', self.parent / 'supported_candidate_actual_paths.parquet',
            self.parent / 'supported_candidate_path_edges.parquet',
            self.func / 'module_internal_split_support.parquet', self.func / 'module_evidence_summary.parquet']
        files += [self.gdir / f'A_{name}.npz' for name in RELATIONS]
        files += [ROOT / self.c['null_pool'] / (query['name'] + '.parquet') for query in self.q]
        files += [ROOT / self.c['baseline_processed'] / f'potentials/{query["name"]}/N0_original.parquet'
                  for query in self.q]
        files += [ROOT / 'src/cardio_mechanism_system' / (name + '.py') for name in
            ['candidate_specificity', 'io', 'source_compare', 'mechanism_cohorts']]
        files += [ROOT / 'src/phenotype_network_v0/graph/graph_builder.py',
                  ROOT / 'tests/cardio_system/test_candidate_specificity.py']
        inputs = {str(path.resolve()): file_hash(path) for path in files}
        path = self.out / 'protocol.json'
        if path.exists():
            if verify_record(path)['inputs'] != inputs:
                raise ValueError('Frozen protocol differs; use a new run for a scientific change')
        else:
            verify_record(self.parent / 'completion_manifest.json')
            write_json(path, {'created_utc': datetime.now(timezone.utc).isoformat(),
                'inputs': inputs, 'config': self.c, 'existing_outcomes_exposed': True,
                'prior_graph_selection_bias_resolved': False, 'clinical_validation': False,
                'new_training_labels_in_graph': False, 'runtime': runtime_versions()})

    def load_graph(self) -> None:
        self.nodes = pd.read_parquet(self.gdir / 'node_map.parquet')
        if self.nodes.node_index.tolist() != list(range(len(self.nodes))):
            raise ValueError('Graph node order is not canonical')
        self.graph = {name: load_npz(self.gdir / f'A_{name}.npz').tocsr() for name in RELATIONS}
        if any(m.shape != (len(self.nodes), len(self.nodes)) for m in self.graph.values()):
            raise ValueError('Graph dimensions disagree')
        self.genes = self.nodes.loc[self.nodes.node_type.eq('gene')].reset_index(drop=True)
        self.gix = self.genes.node_index.to_numpy(int)
        self.hix = self.nodes.loc[self.nodes.node_type.eq('phenotype')].set_index('node_id').node_index.to_dict()
        self.kernel = harmonic_kernel(compose_transition_matrix(self.graph, self.b['relation_budget']))

    def solve(self, profiles: pd.DataFrame) -> tuple[np.ndarray, dict]:
        seeds = np.zeros((len(self.nodes), len(profiles)))
        for column, profile in enumerate(profiles.itertuples(index=False)):
            ids, weights = list(profile.hpo_ids), list(profile.weights)
            if len(ids) != len(set(ids)) or len(ids) != len(weights):
                raise ValueError('Malformed HPO query')
            for hpo, weight in zip(ids, weights, strict=True):
                if hpo not in self.hix:
                    raise ValueError('Unmapped HPO: ' + hpo)
                seeds[self.hix[hpo], column] = float(weight)
        scores, diagnostics = batched_clamped(self.kernel, seeds, **self.b['diffusion'])
        if diagnostics['free_equation_max_residual'] > 1e-8 or diagnostics['boundary_error'] > 1e-12:
            raise ValueError('Numerical gate failed')
        return scores, diagnostics

    def comparisons(self) -> None:
        if self.done('comparisons'):
            return
        self.load_graph()
        ontology = pd.read_parquet(ROOT / 'data/processed/hpo_edges.parquet').rename(
            columns={'child_hpo_id': 'child', 'parent_hpo_id': 'parent'})
        forbidden = ontology_closure({h for q in self.q for h in q['hpo_ids']}, ontology)
        hpo_nodes = pd.read_parquet(ROOT / 'data/processed/hpo_nodes.parquet').set_index('hpo_id')
        outputs, qcs = [], []
        for query in self.q:
            qname = query['name']
            stage = 'query_' + qname
            result_path = self.proc / f'comparisons/{qname}.parquet'
            if self.done(stage):
                outputs.append(result_path)
                qcs.append(json.loads((self.out / f'{qname}_qc.json').read_text(encoding='utf-8')))
                continue
            started = time.monotonic()
            pool = pd.read_parquet(ROOT / self.c['null_pool'] / (qname + '.parquet'))
            evaluation = pool.loc[pool.role.eq('evaluation')].reset_index(drop=True)
            calibration = pool.loc[pool.role.eq('calibration')]
            if len(evaluation) != self.c['null_draws'] or evaluation.hpo_ids.map(tuple).duplicated().any():
                raise ValueError('Incomplete or duplicate evaluation controls')
            eval_ids = {h for terms in evaluation.hpo_ids for h in terms}
            cal_ids = {h for terms in calibration.hpo_ids for h in terms}
            if eval_ids & (cal_ids | forbidden) or any(h not in self.hix for h in eval_ids):
                raise ValueError('Control roles overlap or contain a query-related HPO')
            if any(bool(hpo_nodes.loc[h, 'is_obsolete']) for h in eval_ids):
                raise ValueError('Obsolete evaluation HPO')
            if any(len(ids) != len(query['hpo_ids']) for ids in evaluation.hpo_ids):
                raise ValueError('Mismatched control query length')
            if any(not np.allclose(weights, query['weights'], rtol=0, atol=0)
                   for weights in evaluation.weights):
                raise ValueError('Mismatched control weights')
            observed, obs_qc = self.solve(pd.DataFrame([query]))
            prior = pd.read_parquet(ROOT / self.c['baseline_processed'] / f'potentials/{qname}/N0_original.parquet')
            column = next((name for name in ['original_potential', 'potential', 'score'] if name in prior), None)
            if column is None or len(prior) != len(self.nodes):
                raise ValueError('Unexpected baseline potential table')
            error = float(np.max(np.abs(observed[:, 0] - prior[column].to_numpy(float))))
            if error > 1e-9:
                raise ValueError('Original baseline no longer reproduced')
            observed_support = normalized_gene_support(observed[self.gix, 0])
            controls = []
            residuals = [obs_qc['free_equation_max_residual']]
            checkpoints = []
            for offset in range(0, len(evaluation), self.c['batch_size']):
                batch_path = self.proc / f'control_batches/{qname}_{offset:03d}.parquet'
                receipt = batch_path.with_suffix('.json')
                expected = evaluation.iloc[offset:offset+self.c['batch_size']]
                if receipt.exists():
                    meta = verify_record(receipt)
                    frame = pd.read_parquet(batch_path)
                    if meta['draws'] != expected.draw.astype(int).tolist():
                        raise ValueError('Control checkpoint uses different draws')
                else:
                    values, diagnostics = self.solve(expected)
                    support = normalized_gene_support(values[self.gix])
                    frame = pd.DataFrame(support, columns=['draw_' + str(int(x)) for x in expected.draw])
                    frame.insert(0, 'gene_id', self.genes.node_id.astype(str).to_numpy())
                    batch_path.parent.mkdir(parents=True, exist_ok=True)
                    frame.to_parquet(batch_path, index=False)
                    meta = {'draws': expected.draw.astype(int).tolist(), 'solver': diagnostics,
                            'outputs': {str(batch_path.resolve()): file_hash(batch_path)}}
                    write_json(receipt, meta)
                if frame.gene_id.tolist() != self.genes.node_id.astype(str).tolist():
                    raise ValueError('Control gene order differs')
                controls.append(frame.drop(columns='gene_id').to_numpy(float))
                residuals.append(meta['solver']['free_equation_max_residual'])
                checkpoints.extend([batch_path, receipt])
                LOGGER.info('candidate_specificity query=%s controls=%s/%s', qname,
                    min(offset + self.c['batch_size'], len(evaluation)), len(evaluation))
                if time.monotonic() - started > self.c['per_stage_timeout_seconds']:
                    raise TimeoutError('Query budget reached; checkpoints allow exact resumption')
            null = np.column_stack(controls)
            comparison = empirical_candidate_comparison(observed_support, null,
                expected_controls=self.c['null_draws'], absolute_tolerance=self.c['absolute_tie_tolerance'],
                relative_tolerance=self.c['relative_tie_tolerance'])
            comparison.insert(0, 'gene_id', self.genes.node_id.astype(str).to_numpy())
            comparison.insert(0, 'query', qname)
            comparison['original_network_potential'] = observed[self.gix, 0]
            comparison['original_network_rank'] = pd.Series(observed_support).rank(method='min', ascending=False).to_numpy(int)
            result_path.parent.mkdir(parents=True, exist_ok=True)
            comparison.to_parquet(result_path, index=False)
            qc = {'query': qname, 'input_gene_count': len(self.genes), 'output_gene_count': len(comparison),
                'removed_genes': 0, 'unresolved_identifiers': 0, 'control_count': null.shape[1],
                'calibration_controls_used_for_testing': 0, 'baseline_max_error': error,
                'maximum_solver_residual': max(residuals), 'control_gene_support_column_sums': null.sum(axis=0).tolist(),
                'query_seconds': time.monotonic() - started,
                'approximate_degree_matching_not_exact_biological_exchangeability': True}
            qc_path = self.out / f'{qname}_qc.json'
            write_json(qc_path, qc)
            self.checkpoint(stage, [result_path, qc_path] + checkpoints)
            qcs.append(qc)
            outputs.append(result_path)
        combined = pd.concat([pd.read_parquet(path) for path in outputs], ignore_index=True)
        combined_path = self.save('all_gene_comparisons', combined)
        audit_path = self.out / 'comparison_qc.json'
        write_json(audit_path, {'queries': qcs, 'total_gene_query_rows': len(combined),
            'total_evaluation_propagations': sum(x['control_count'] for x in qcs),
            'removed_records': 0, 'unresolved_identifiers': 0,
            'maximum_baseline_error': max(x['baseline_max_error'] for x in qcs)})
        self.checkpoint('comparisons', [combined_path, audit_path] + outputs)

    def evidence(self) -> None:
        if self.done('evidence'):
            return
        links = pd.read_parquet(self.func / 'module_internal_split_support.parquet')
        modules = pd.read_parquet(self.func / 'module_evidence_summary.parquet')
        if len(modules) != 99:
            raise ValueError('Frozen module registry is not the expected 99 records')
        facts, dedup_audit = deduplicate_functional_facts(links)
        comparisons = pd.read_parquet(self.proc / 'all_gene_comparisons.parquet')
        candidates = qualify_candidates(comparisons, facts, modules, fdr=self.c['fdr'])
        if not np.allclose(candidates.candidate_exploratory_q,
                           false_discovery_control(candidates.empirical_p.to_numpy(float)), rtol=0, atol=1e-12):
            raise ValueError('Independent BH reference failed')
        focus = pd.DataFrame(self.c['focus']).merge(candidates, on=['query', 'gene_id'], how='left',
            validate='one_to_one', indicator=True)
        if not focus['_merge'].eq('both').all():
            raise ValueError('Fixed focus candidates are missing from the complete measured family')
        focus = focus.drop(columns='_merge')
        for row in focus.itertuples(index=False):
            if row.program_id not in row.internal_program_ids:
                raise ValueError('Fixed focus program lost its prior internal evidence')
        files = [self.save('unique_functional_facts', facts), self.save('measured_candidate_evidence', candidates),
                 self.save('fixed_focus_evidence', focus)]
        for name, frame in [('measured_candidate_evidence', candidates), ('fixed_focus_evidence', focus)]:
            csv = self.out / (name + '.csv')
            frame.to_csv(csv, index=False, encoding='utf-8-sig')
            files.append(csv)
        audit = self.out / 'candidate_evidence_qc.json'
        write_json(audit, {**dedup_audit, 'module_records': len(modules),
            'measured_candidate_family': len(candidates),
            'candidate_comparative_support': int(candidates.candidate_comparative_support.sum()),
            'internally_supported_query_gene_pairs': int(candidates.internally_supported_programs.gt(0).sum()),
            'joint_review_candidates': int(candidates.phenotype_and_internal_function_candidate.sum()),
            'validated_mechanisms': int(candidates.validated_mechanism.sum()),
            'global_module_gate_overridden': False, 'independent_validation': False,
            'existing_outcomes_used_for_new_ranking_fit': False,
            'BH_reference': 'independent_SciPy_false_discovery_control',
            'minimum_empirical_p': 1/(self.c['null_draws']+1)})
        self.checkpoint('evidence', files + [audit])

    def sources(self) -> None:
        if self.done('sources'):
            return
        nodes = pd.read_parquet(self.gdir / 'node_map.parquet').set_index('node_id')
        hpo = pd.read_parquet(ROOT / 'data/processed/hpo_nodes.parquet').set_index('hpo_id')
        contributions = pd.read_parquet(ROOT / self.c['source_contributions'])
        paths = pd.read_parquet(self.parent / 'supported_candidate_actual_paths.parquet')
        path_edges = pd.read_parquet(self.parent / 'supported_candidate_path_edges.parquet')
        records, source_rows, audits = [], [], []
        for row in paths.itertuples(index=False):
            if not any(c['query'] == row.query and c['gene_id'] == row.gene_id for c in self.c['focus']):
                raise ValueError('Unexpected focus path')
            for ordinal, (first, second) in enumerate(zip(row.node_ids, row.node_ids[1:])):
                a, z = str(first), str(second)
                source = path_edges.loc[path_edges['query'].eq(row.query)
                    & path_edges.target_gene_id.eq(row.gene_id)
                    & path_edges.from_node.eq(a) & path_edges.to_node.eq(z)]
                if len(source) != 1:
                    raise ValueError('Missing or duplicate verified path edge')
                def label(node: str) -> str:
                    return str(hpo.loc[node, 'hpo_name']) if node.startswith('HP:') else str(nodes.loc[node, 'node_name'])
                record = {'query': row.query, 'target_gene_id': row.gene_id, 'path_edge_ordinal': ordinal,
                    'from_node': a, 'from_label': label(a), 'to_node': z, 'to_label': label(z),
                    'source_relations': list(source.iloc[0].source_relations),
                    'conductance': float(source.iloc[0].conductance),
                    'independent_study_count': None, 'biological_causality_established': False}
                phenotype, gene = (a, z) if a.startswith('HP:') and not z.startswith('HP:') else (
                    (z, a) if z.startswith('HP:') and not a.startswith('HP:') else ('', ''))
                if phenotype:
                    selected = contributions.loc[contributions.hpo_id.eq(phenotype)
                                                   & contributions.gene_id.eq(gene)].copy()
                    if selected.empty or selected.contribution.sum() <= 0:
                        raise ValueError('Verified HPO-gene edge has no positive recorded source contribution')
                    selected['query'] = row.query
                    selected['path_target_gene_id'] = row.gene_id
                    selected['path_edge_ordinal'] = ordinal
                    source_rows.append(selected)
                    amounts = selected.groupby('disease_id').contribution.sum()
                    record.update(disease_source_count=len(amounts),
                        largest_disease_fraction=float(amounts.max()/amounts.sum()),
                        total_recorded_contribution=float(amounts.sum()),
                        source_scope='disease_projected_association_not_target_specific_experiment')
                else:
                    record.update(disease_source_count=None, largest_disease_fraction=None,
                        total_recorded_contribution=None, source_scope='ontology_or_PPI_from_original_graph')
                records.append(record)
                audits.append({'query': row.query, 'target_gene_id': row.gene_id,
                    'edge_ordinal': ordinal, 'real_edge_previously_verified': True,
                    'unresolved_identifiers': 0, 'source_record_count': len(selected) if phenotype else 0})
        files = [self.save('focus_path_source_cards', pd.DataFrame(records)),
                 self.save('focus_path_disease_contributions', pd.concat(source_rows, ignore_index=True)),
                 self.save('focus_path_audit', pd.DataFrame(audits))]
        csv = self.out / 'focus_path_source_cards.csv'
        pd.DataFrame(records).to_csv(csv, index=False, encoding='utf-8-sig')
        self.checkpoint('sources', files + [csv])

    def report(self) -> None:
        if self.done('report'):
            return
        focus = pd.read_parquet(self.proc / 'fixed_focus_evidence.parquet')
        audit = json.loads((self.out / 'candidate_evidence_qc.json').read_text(encoding='utf-8'))
        sources = pd.read_parquet(self.proc / 'focus_path_source_cards.parquet')
        lines = ['# 候选表型比较与功能筛选结果', '',
            '这轮把原先只有细胞功能支持的候选，进一步与匹配的其他表型作比较，并接上原图边的来源。原算法及历史结果保留；新增的是候选筛选环节。', '',
            f'比较了四个查询各199组对照，共796次传播；对原99条模块记录中{audit["measured_candidate_family"]}个实测的唯一表型与基因组合统一校正。不是只挑HMGCR和TARS2检验。', '',
            '## 两个重点候选', '',
            '| 候选 | 原图排名 | 199组对照中支持不低于它的数量 | 经验p | 全家族q | 内部功能支持 | 两项同时满足 |',
            '|---|---:|---:|---:|---:|---|---|']
        for row in focus.itertuples(index=False):
            lines.append(f'| {row.symbol} | {row.original_network_rank} | {row.controls_at_least_observed} | '
                f'{row.empirical_p:.4g} | {row.candidate_exploratory_q:.4g} | 有 | '
                f'{"是" if row.phenotype_and_internal_function_candidate else "否"} |')
        lines += ['',
            '经验p越小，表示很少有匹配的其他表型给同一基因同样强的相对支持；q还考虑了同时检查多个候选。这个比较反映模型的输入针对性，不能证明基因在人体内引起该表型。', '',
            f'完整家族中，有{audit["candidate_comparative_support"]}个组合通过候选比较，'
            f'{audit["internally_supported_query_gene_pairs"]}个组合有内部功能支持，'
            f'两项同时满足的有{audit["joint_review_candidates"]}个。', '',
            '候选此前已由同一知识图选出，细胞实验和队列也已被查看，所以本轮是开发性筛查。新q值不能当独立验证，也不能替代以前失败的模块总体检验；完整机制通过数仍为0。', '',
            '## 路径究竟由什么关系支持', '',
            '| 查询 | 路径边 | 原始含义 | 疾病来源数 | 最大疾病贡献占比 |',
            '|---|---|---|---:|---:|']
        for row in sources.itertuples(index=False):
            count = str(int(row.disease_source_count)) if pd.notna(row.disease_source_count) else '不适用'
            fraction = f'{row.largest_disease_fraction:.1%}' if pd.notna(row.largest_disease_fraction) else '不适用'
            lines.append(f'| {row.query} | {row.from_node} → {row.to_node} | '
                         f'{row.from_label} → {row.to_label} | {count} | {fraction} |')
        lines += ['',
            '疾病来源数表示知识图投影关联涉及多少疾病，不是独立研究数。PPI邻接和本体上下位关系也不是对目标基因的直接功能实验。逐疾病贡献、原记录键和源边类型均保存。', '',
            '## 相比旧输出改善了什么', '',
            '| 项目 | 原输出 | 本轮输出 |', '|---|---|---|',
            '| 候选针对性 | 主要保留模块总体检验 | 增加每个实测候选相对于匹配表型的比较 |',
            '| 功能证据计数 | 同一次实验可能在两个版本展示 | 合并为唯一基因与程序事实，同时保留所有模块键 |',
            '| 路径来源 | 有实际图路径和关系类型 | 进一步列出路径中的疾病来源及贡献占比 |',
            '| 验收 | 功能支持和机制验收分列 | 自动输出候选状态，缺失或未通过的证据不能升级 |', '',
            '## 下一步的优先级', '',
            '依据表型比较与功能事实共同缩小跟进范围，再寻找组织、干预和评价指标相符的独立研究。未通过的候选保留在记录里，不能靠更换阈值把它变成阳性。针对临床四档分类，本轮没有重训，35.87%及36.69%的历史开发分数保持原结论。', '',
            '单表型的绝对研究幅度通道已经在20261027实现；同一表型幅度放大只会同比放大线性势能，无法据此宣称排序改善。缺少私有临床及IVUS时，重点仍是公开证据质量和表型针对性。私有入口docs/cardio_cohort_gateway.md继续保留。', '',
            '## 文件与复算', '',
            '[完整方案](D:/projects/phenotype-network-v0/docs/cardio_candidate_specificity_plan_20261105.md)', '',
            f'[两个重点候选]({(self.out/"fixed_focus_evidence.csv").as_posix()}) · '
            f'[全部实测候选]({(self.out/"measured_candidate_evidence.csv").as_posix()}) · '
            f'[路径来源]({(self.out/"focus_path_source_cards.csv").as_posix()})', '',
            '命令：`.venv/python.exe -X utf8 scripts/run_cardio_candidate_specificity.py`。中断后同命令接续，封存后只读核验；`--verify-only`要求已有完整封存。', '']
        report = self.out / 'report_zh.md'
        report.write_text('\n'.join(lines), encoding='utf-8')
        self.checkpoint('report', [report])

    def finish(self) -> None:
        for stage in ['comparisons', 'evidence', 'sources', 'report']:
            if not self.done(stage):
                raise ValueError('Incomplete stage: ' + stage)
        verify_record(self.out / 'protocol.json')
        test_receipt = self.out / 'pytest_receipt.json'
        if test_receipt.exists():
            verify_record(test_receipt)
        else:
            log = self.out / 'pytest_full.log'
            with log.open('w', encoding='utf-8') as stream:
                result = subprocess.run([str(ROOT / '.venv/python.exe'), '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
            if result.returncode:
                raise RuntimeError('Full tests failed; see ' + str(log))
            match = re.search(r'(\d+) passed', log.read_text(encoding='utf-8'))
            if not match:
                raise ValueError('No full-test count in log')
            write_json(test_receipt, {'exit_code': 0, 'tests_passed': int(match.group(1)),
                'command': '.venv/python.exe -m pytest -q -p no:cacheprovider',
                'outputs': {str(log.resolve()): file_hash(log)}})
        entry = ROOT / 'CARDIO_CANDIDATE_SPECIFICITY_ENTRY.md'
        entry.write_text('# 心血管项目候选针对性筛选\n\n2026年11月5日，有限公开数据周期已完成。\n\n'
            f'[通俗报告]({(self.out/"report_zh.md").as_posix()}) · '
            f'[重点候选比较]({(self.out/"fixed_focus_evidence.csv").as_posix()})\n\n'
            '四组查询的796次对照、全实测候选校正、功能事实去重复和路径来源审计均完成。'
            '本轮属于开发筛查，不升级为独立机制或临床验证。\n\n'
            '运行`.venv/python.exe -X utf8 scripts/run_cardio_candidate_specificity.py`；完成后重复只读核验。\n', encoding='utf-8')
        current = ROOT / 'CARDIO_CURRENT_ENTRY.md'
        old = current.read_text(encoding='utf-8')
        update = ('2026-11-05 [候选针对性与功能证据筛选已完成]'
            '(D:/projects/phenotype-network-v0/CARDIO_CANDIDATE_SPECIFICITY_ENTRY.md)：'
            '796次匹配HPO比较、全部实测候选统一校正、去重复功能事实、重点路径来源已落表；'
            '详见本轮实际结果，原模块门槛和临床边界保持。\n\n')
        if update not in old:
            current.write_text(old.replace('\n\n', '\n\n' + update, 1), encoding='utf-8')
        outputs = {str(p.resolve()): file_hash(p) for folder in [self.out, self.proc]
                   for p in folder.rglob('*') if p.is_file() and p.name != 'completion_manifest.json'}
        outputs[str(entry.resolve())] = file_hash(entry)
        write_json(self.out / 'completion_manifest.json', {'status': 'complete',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'inputs': verify_record(self.out / 'protocol.json')['inputs'], 'outputs': outputs,
            'validated_mechanisms': 0, 'automatic_default_replacement': False,
            'private_data_used': False, 'new_clinical_predictions': False})
        verify_record(self.out / 'completion_manifest.json')
        verify_record(self.parent / 'completion_manifest.json')
        LOGGER.info('candidate_specificity complete sealed_outputs=%s', len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cardio_candidate_specificity.json')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--analysis-only', action='store_true', help='Run all analysis stages; finalization still requires full tests')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    manifest = ROOT / config['output'] / 'completion_manifest.json'
    if manifest.exists():
        record = verify_record(manifest)
        LOGGER.info('candidate_specificity verified_read_only outputs=%s', len(record['outputs']))
        return
    if args.verify_only:
        raise ValueError('No complete seal exists')
    cycle = Cycle(args.config)
    cycle.freeze()
    with threadpool_limits(limits=2):
        cycle.comparisons()
        cycle.evidence()
        cycle.sources()
        cycle.report()
    if not args.analysis_only:
        cycle.finish()


if __name__ == '__main__':
    main()
