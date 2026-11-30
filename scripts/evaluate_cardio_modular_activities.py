"""Exploratory activity checks across distinct public cohorts, without merging patients."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.mechanism_cohorts import (
    benjamini_hochberg, paired_tissue_test, partial_spearman,
)
from cardio_mechanism_system.modular_pilot import digest_file, save_json, score_regulatory_ulm


def main() -> None:
    """Evaluate activity associations and same-person tissue contrasts as separate tasks."""
    c = json.loads((ROOT / 'configs/cardio_modular_pilot.json').read_text(encoding='utf-8'))
    proc, out, parent = [ROOT / c[k] for k in ['processed', 'output', 'parent_cohort']]
    path = out / 'activity_protocol.json'
    if not path.exists():
        save_json(path, {'scope': 'exploratory_already_exposed_cohorts_not_untouched_confirmation',
            'resources': ['CollecTRI', 'PROGENy_top100'], 'method': 'ULM_gene_centered_within_cohort',
            'gene_background': 'intersection_of_PESA_raw_mapped_MESA_mapped_and_tissue_mapped_measured_axes',
            'PESA': 'partial_Spearman_ordered_burden_adjust_age_and_sex',
            'MESA': 'partial_Spearman_each_registered_endpoint_adjust_available_covariates;age_exam1_proxy',
            'tissue': 'paired_Wilcoxon_32_patients_plaque_vs_adjacent_early_lesion',
            'multiple_testing': 'BH_all_tested_TFs_pathways_and_endpoints_within_each_cohort',
            'graph_labels_updated': False, 'paired_patients_across_cohorts': False})
    pesa = pd.read_parquet(proc / 'pesa_log_cpm.parquet').set_index('sample_id')
    mesa_path = ROOT / 'data/processed/cardio_public_cohorts/cohort_review_20261030_v1/mesa_expression_by_gene.parquet'
    mesa = pd.read_parquet(mesa_path).set_index('gene_id').T
    tissue = pd.read_parquet(parent / 'cohort/tissue_expression_by_gene.parquet').set_index('gene_id').T
    for frame in [pesa, mesa, tissue]:
        frame.columns = frame.columns.astype(str)
        frame.index = frame.index.astype(str)
        frame.index.name = 'sample_id'
    common = sorted(set(pesa.columns) & set(mesa.columns) & set(tissue.columns))
    pd.DataFrame({'gene_id': common}).to_parquet(proc / 'audit/activity_common_background.parquet', index=False)
    features, coverage, results = {}, [], []
    for cohort, expr in [('PESA', pesa), ('MESA', mesa), ('GSE43292', tissue)]:
        expr = expr[common]
        centered = expr - expr.mean(axis=0)
        pieces = []
        for netpath in sorted((proc / 'networks').glob('*_mapped.parquet')):
            resource = netpath.stem.removesuffix('_mapped')
            score, audit = score_regulatory_ulm(centered, pd.read_parquet(netpath))
            score.columns = resource + ':' + score.columns
            audit['resource'], audit['cohort_id'] = resource, cohort
            coverage.append(audit)
            pieces.append(score)
        if not pieces:
            continue
        scores = pd.concat(pieces, axis=1)
        scores.index.name = 'sample_id'
        scores.reset_index().to_parquet(proc / f'{cohort.lower()}_activity_features.parquet', index=False)
        features[cohort] = scores
        if cohort == 'GSE43292':
            samples = pd.read_parquet(parent / 'cohort/tissue_samples.parquet')
            for name in scores:
                estimate, _ = paired_tissue_test(scores[[name]].rename(columns={name: 'score'}).reset_index(), samples)
                results.append({'cohort_id': cohort, 'feature_id': name, 'endpoint_id': 'plaque_vs_adjacent_early_lesion',
                    'effect_definition': 'median_paired_ULM_t_difference', **estimate})
            continue
        stem = cohort.lower()
        covariates = pd.read_parquet(parent / f'cohort/{stem}_covariates.parquet')
        outcomes = pd.read_parquet(parent / f'cohort/{stem}_outcomes.parquet')
        if cohort == 'PESA':
            covariates['male'] = covariates.sex.eq('Male').astype(float)
            covnames = ['age', 'male']
        else:
            required = ['age_numeric', 'racegendersite', 'bcell_numeric', 'tcell_numeric', 'nkcell_numeric', 'neutro_numeric']
            if not set(required) <= set(covariates):
                raise ValueError('MESA covariate schema changed')
            # Retain the released joint race/gender/site stratum and cell-composition covariates.
            strata = pd.get_dummies(covariates.racegendersite.astype(str), prefix='stratum', drop_first=True, dtype=float)
            covariates = pd.concat([covariates, strata], axis=1)
            covnames = ['age_numeric', 'bcell_numeric', 'tcell_numeric', 'nkcell_numeric', 'neutro_numeric'] + strata.columns.tolist()
        for endpoint, endpoint_rows in outcomes.groupby('endpoint_id', sort=True):
            for name in scores:
                joined = scores[[name]].rename(columns={name: 'score'}).reset_index().merge(
                    covariates, on='sample_id', validate='one_to_one').merge(
                    endpoint_rows[['sample_id', 'value']], on='sample_id', validate='one_to_one')
                estimate = partial_spearman(joined.score.to_numpy(float), joined.value.to_numpy(float),
                                             joined[covnames].to_numpy(float))
                results.append({'cohort_id': cohort, 'feature_id': name, 'endpoint_id': endpoint,
                    'effect_definition': 'covariate_adjusted_residual_rank_correlation', **estimate})
    if not results:
        save_json(out / 'activity_summary.json', {'status': 'no_downloaded_network_resources'})
        return
    result = pd.DataFrame(results)
    result['q_value'] = np.nan
    for cohort, group in result.groupby('cohort_id', sort=True):
        result.loc[group.index, 'q_value'] = benjamini_hochberg(group.p_value)
    result['fdr_pass'] = result.q_value.lt(.05)
    result['evidence_role'] = 'exploratory_association_not_independent_mechanism_proof'
    result.to_parquet(proc / 'evaluation/activity_associations.parquet', index=False)
    pd.concat(coverage, ignore_index=True).to_parquet(proc / 'audit/activity_target_coverage.parquet', index=False)
    # Compare endpoint directions without treating different endpoints as identical prediction tasks.
    paired = result[result.cohort_id.eq('PESA')].merge(result[result.cohort_id.eq('MESA')], on='feature_id', suffixes=('_PESA', '_MESA'))
    paired['same_direction'] = paired.effect_PESA * paired.effect_MESA > 0
    paired['both_cohort_FDR_pass'] = paired.fdr_pass_PESA & paired.fdr_pass_MESA
    paired.to_parquet(proc / 'evaluation/activity_cross_cohort_comparison.parquet', index=False)
    counts = result.groupby('cohort_id').agg(tests=('feature_id', 'size'), FDR_pass=('fdr_pass', 'sum')).reset_index()
    summary = {'status': 'completed_exploratory_analysis', 'shared_measured_genes': len(common),
        'counts': counts.to_dict('records'), 'same_direction_and_both_FDR_features': int((paired.same_direction & paired.both_cohort_FDR_pass).sum()),
        'scope': 'different_cohorts_endpoints_and_tissues_not_paired_clinical_multiomics',
        'MESA_age': 'Exam1_proxy_for_Exam5_expression;time_alignment_unresolved',
        'graph_changed_using_endpoints': False}
    save_json(out / 'activity_summary.json', summary)
    lines = ['# 调控活动跨队列探索', '', counts.to_markdown(index=False), '',
        f'共同实测背景：{len(common)}个NCBI基因。PESA为血液RNA测序，MESA为CD14单核细胞芯片，GSE43292为同人配对颈动脉组织芯片。',
        '每队列分别计算，分别校正全部TF/通路/端点检验；未合并患者或同名但不同的结局。',
        'MESA年龄来自较早体检，不能解释成严格同时点校正。所有结果属于已接触数据上的探索关联。', '',
        '## PROGENy的全部14条通路', '',
        result[result.feature_id.str.startswith('progeny:')][['cohort_id', 'feature_id', 'endpoint_id', 'n', 'effect', 'q_value']].to_markdown(index=False, floatfmt='.4g'), '',
        '有信号只能支持这些表达活动值得进一步研究，不能替代持续表型约束和外部机制验证。', '']
    (out / 'activity_report_zh.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
