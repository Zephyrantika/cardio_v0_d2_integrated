"""Independently recalculate saved bridge outputs from raw RNA and frozen ranks."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'scripts'))

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom
from cardio_mechanism_system.io import file_hash, write_json, configure_logger
from run_cardio_candidate_specificity import verify_record


def main() -> None:
    """Fail on any denominator, missingness, tie or source-program discrepancy."""
    c = json.loads((ROOT/'configs/cardio_bridge_cycle.json').read_text(encoding='utf-8'))
    out = ROOT/'outputs/cardio_bridge_cycle'/c['run_id']
    proc = ROOT/'data/processed/cardio_bridge_cycle'/c['run_id']
    raw = ROOT/'data/raw/cardio_bridge_cycle'/c['run_id']
    seal = out/'completion_manifest.json'
    if seal.exists():
        verify_record(seal); verify_record(out/'independent_numeric_review.json')
        configure_logger().info('bridge independent review verified read-only'); return
    verify_record(out/'protocol.json')
    for stage in ['coverage', 'calibration', 'comparison', 'report']:
        verify_record(out/(stage+'_complete.json'))
    ranks = {name: pd.read_parquet(ROOT/path).sort_values('rank') for name, path in c['rankings'].items()}
    common = set.intersection(*(set(x.loc[x.scored, 'gene_id'].astype(str)) for x in ranks.values()))
    facts = pd.read_parquet(ROOT/'data/processed/cardio_endpoint_concordance/endpoint_concordance_20261106_v1/endpoint_facts.parquet')
    metrics = pd.read_parquet(proc/'algorithm_binary_comparison.parquet')
    continuous = pd.read_parquet(proc/'algorithm_continuous_comparison.parquet')
    cached = {}; probability_errors = []

    def context(assay: str, method: str, scope: str) -> tuple:
        key = (assay, method, scope)
        if key not in cached:
            f = facts.loc[facts.assay_id.eq(assay)].copy(); f['gene_id'] = f.gene_id.astype(str)
            measured = set(f.gene_id); rank = ranks[method]
            scored = set(rank.loc[rank.scored, 'gene_id'].astype(str))
            universe = measured & common if scope == 'common_scored_measured' else measured & scored if scope == 'method_scored_measured' else measured
            ordered = rank if scope == 'catalog_top' else rank.loc[rank.gene_id.astype(str).isin(universe)]
            ids = ordered.gene_id.astype(str).tolist(); top = ids[:c['comparison']['k']]
            cached[key] = f, measured, universe, ordered, ids, top
        return cached[key]

    for row in metrics.itertuples(index=False):
        f, measured, universe, ordered, ids, top = context(row.assay_id, row.method, row.scope)
        inc = set(f.loc[f.detected_increase.fillna(False), 'gene_id'])
        dec = set(f.loc[f.detected_decrease.fillna(False), 'gene_id'])
        hits = inc | dec if row.direction == 'any' else inc if row.direction == 'increase' else dec
        N, K, n, x = len(universe), len(universe & hits), len(set(top) & measured), len(set(top) & hits)
        if (N, K, n, x) != (row.measured_universe, row.hits_in_scope, row.measured_selected, row.hits_selected):
            raise ValueError('Ranking denominator or numerator discrepancy')
        expected = x/K if K else np.nan
        if not np.isclose(expected, row.recall_in_scope, equal_nan=True, atol=1e-15):
            raise ValueError('Recall discrepancy')
        if top:
            cutoff = float(ordered.iloc[min(len(top), len(ordered))-1].score)
            above = ordered.loc[ordered.score.gt(cutoff), 'gene_id'].astype(str).tolist()
            tied = ordered.loc[ordered.score.eq(cutoff), 'gene_id'].astype(str).tolist()
            slots = len(top)-len(above)
            tie_hits = len(set(above) & hits)+slots/len(tied)*len(set(tied) & hits)
            tie_measured = len(set(above) & measured)+slots/len(tied)*len(set(tied) & measured)
            if not np.allclose([tie_hits, tie_measured], [row.tie_expected_hits, row.tie_expected_measured], atol=1e-12):
                raise ValueError('Tie accounting discrepancy')
        p = float(hypergeom.sf(x-1, N, K, n)) if N and n else np.nan
        if not np.isclose(p, row.p_nominal, equal_nan=True, atol=1e-14):
            raise ValueError('Hypergeometric discrepancy')
    finite = np.isfinite(metrics.p_nominal)
    q = false_discovery_control(metrics.loc[finite, 'p_nominal'].to_numpy(float), method='bh')
    if not np.allclose(q, metrics.loc[finite, 'q_all_reported_binary_tests'], atol=1e-14):
        raise ValueError('Independent BH discrepancy')
    for row in continuous.itertuples(index=False):
        f, measured, universe, ordered, ids, top = context(row.assay_id, row.method, row.scope)
        effects = f.set_index('gene_id').effect
        top_values = [float(effects[g]) for g in top if g in measured]
        expected = float(np.median(top_values)) if top_values else np.nan
        if not np.isclose(expected, row.top_median_effect, equal_nan=True, atol=1e-12):
            raise ValueError('Continuous endpoint discrepancy')
        if row.hit_count_created or row.binary_rule_available:
            raise ValueError('Fabricated continuous endpoint hit rule')
    # Reconstruct expression from source rows, not from the derived expression parquet.
    original = pd.read_csv(raw/'hepatic_rpm.csv.gz', dtype=str, keep_default_na=False)
    mapping = pd.read_parquet(proc/'expression_gene_mapping.parquet')
    if len(original) != len(mapping):
        raise ValueError('Expression row accounting mismatch')
    original['gene_id'] = mapping.gene_id.to_numpy()
    expression = original.loc[mapping.eligible_assay].set_index('gene_id')
    sample = pd.read_parquet(proc/'column_audit.parquet')
    membership = pd.read_parquet(proc/'pathway_membership.parquet')
    response = pd.read_parquet(proc/'program_responses.parquet')
    errors = []
    for row in response.itertuples(index=False):
        if not row.evaluable:
            continue
        member_ids = set(membership.loc[membership.pathway_id.eq(row.pathway_id), 'gene_id'].astype(str))
        if row.target_excluded:
            member_ids.discard(row.gene_id)
        present = sorted(member_ids & set(expression.index))
        controls = sample.loc[sample.included_program_column & sample.target.eq('CTRL') & sample.condition.eq(row.condition)].sort_values('replicate').column.tolist()
        treated = sample.loc[sample.included_program_column & sample.target.eq(row.target) & sample.condition.eq(row.condition)].sort_values('replicate').column.tolist()
        values = expression.loc[present, controls+treated].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
        if int(valid.sum()) != row.complete_numeric_members:
            raise ValueError('Program coverage differs from raw')
        values = np.log2(1+values[valid])
        mean_delta = float(values[:, 2:].mean()-values[:, :2].mean())
        errors.append(abs(mean_delta-row.mean_log2_expression_delta))
        if not np.isclose(mean_delta, row.mean_log2_expression_delta, atol=1e-12):
            raise ValueError('Program effect differs from raw')
    if response.p_value_computed.any() or response.mediation_established.any():
        raise ValueError('Unsupported program inference')
    inputs = [Path(__file__), ROOT/'configs/cardio_bridge_cycle.json', raw/'hepatic_rpm.csv.gz',
        proc/'algorithm_binary_comparison.parquet', proc/'algorithm_continuous_comparison.parquet',
        proc/'program_responses.parquet', proc/'expression_gene_mapping.parquet', proc/'column_audit.parquet',
        proc/'pathway_membership.parquet']+[ROOT/p for p in c['rankings'].values()]
    write_json(out/'independent_numeric_review.json', {'status': 'passed',
        'binary_rows_recalculated': len(metrics), 'continuous_rows_recalculated': len(continuous),
        'program_effect_rows_recalculated_from_raw': len(errors),
        'maximum_raw_program_absolute_error': max(errors, default=0.), 'BH_checked_against_SciPy': True,
        'unmeasured_outcomes_not_created': True,
        'inputs': {str(p.resolve()): file_hash(p) for p in inputs}})
    # A compact review includes full backgrounds to prevent reading restricted recall as global performance.
    full = metrics.loc[metrics.scope.eq('all_measured') & metrics.direction.eq('any') & metrics.study_role.eq('core_hepatic')]
    lines = ['# 本轮结果：先把证据接对，再判断算法效果', '',
        '已完成覆盖核验、LDLR肝细胞校准和完整实测范围比较。尚未产生新的完整机制或普遍算法优势。', '',
        '原141条候选卡对应104个基因；35个肝扰动与它们仅LDLR相交。这个配套表达表适合校准已知对象，不能用于宣称验证全部候选。', '',
        'LDLR自身转录在两种条件下降低，既有研究中也有摄取减少支持；去除LDLR自身后，四类程序变化较小，部分方向随培养条件改变。已保留每个原始读数与连接状态，没有据此认定程序介导摄取。', '',
        '## 完整实测背景下的前100命中数', '',
        '| 方法 | LDL丰富（75个命中） | LDL缺乏（46个命中） | Goedeke（1,338个命中） |',
        '|---|---:|---:|---:|']
    for method in c['rankings']:
        values = [int(full.loc[full.method.eq(method) & full.assay_id.eq(assay), 'hits_selected'].iloc[0])
            for assay in ['LDL_rich', 'LDL_depleted', 'goedeke2021']]
        lines.append('| '+method+' | '+' | '.join(map(str, values))+' |')
    lines += ['', '前两列来自同一项Emmer研究的两种条件，不能算两项独立重复。完整背景分别为19,314、19,314和18,954个实测基因；命中沿用各研究作者规则，实验间命中数量不能直接比较。', '',
        '脂质传播在第一种条件多恢复1–2个命中，在另一条件没有优势，Goedeke中也未超过HiPhive/PoPS。本轮没有依据升级默认算法。上述三种核心实验条件的四方法、任一方向命中比较，经全部报告检验校正后均未达到q<0.05；富集检验即使显著也不能单独证明算法间差异。', '',
        '四方法共同获评分范围仅2,530个基因。在这个较小范围内，LDL丰富条件的脂质传播为4/9，即44.44%；完整实测背景下则是3/75，即4.00%。两者选入前100的基因及分母均不同；44.44%不能当作全基因召回率或临床准确率。', '',
        'HMGCR仍有匹配遗传和内皮程序支持，但缺这份肝细胞扰动表达，核心摄取研究仍仅一项按原规则检出。内皮数据实际来自TeloHAEC，历史THP1标注另列勘误。', '',
        '细胞加权未触发：现有结果证明配套数据覆盖不足，尚未证明肝背景缺失是模型表现的原因。共定位未触发：没有获得配对肝程序的探索候选，现有L2G资料也不是完整区域GWAS/QTL。两项均按方案正常结束，未修改原模型。', '',
        '下一步应按具体探索候选核查匹配扰动表达或中间功能数据，并在引入前冻结覆盖、来源及评价规则；现有结果不支持再围绕HMGCR调权或更换整个模型。draft的持续表型约束、模块、关键节点与路径及私有数据入口保留，完整机制仍需通过原表型针对性门槛。', '',
        f'[详细结果]({(out/"summary_zh.md").as_posix()}) · [完整算法对照]({(out/"algorithm_binary_comparison.csv").as_posix()}) · [候选覆盖]({(out/"candidate_coverage.csv").as_posix()}) · [校准证据卡]({(out/"focus_chain_cards.csv").as_posix()}) · [逐段连接]({(out/"calibration_connections.csv").as_posix()})', '',
        '本报告中的比较为已暴露公开材料的回顾性复核。数值已从原始表达表和冻结排名独立重算；软件测试与机制是否成立分别报告。', '']
    (out/'review_zh.md').write_text('\n'.join(lines), encoding='utf-8')
    configure_logger().info('bridge independent review passed binary=%s continuous=%s programs=%s',
        len(metrics), len(continuous), len(errors))


if __name__ == '__main__':
    main()
