"""Retrospective technical references for archived perturbation programs.

These descriptive checks neither create biological replicates nor change the
original phenotype gates. Matching uses control expression only.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd
from scipy import sparse


def tied_rank_bins(values: np.ndarray, bins: int = 5) -> np.ndarray:
    """Use average-rank midpoints; keep exact ties in the same bin."""
    values = np.asarray(values, dtype=float)
    if bins < 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Need finite nonempty baseline and positive bin count')
    ranks = pd.Series(values).rank(method='average').to_numpy()
    return np.minimum(bins-1, np.floor((ranks-.5)/len(values)*bins)).astype(int)


def control_baseline(counts: sparse.csr_matrix, cells: pd.DataFrame,
                     genes: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Annotate each mapped gene with control-only, full-depth baseline strata."""
    if counts.shape != (len(cells), len(genes)) or genes.gene_id.duplicated().any():
        raise ValueError('Counts and unique axes must agree')
    if (counts.data < 0).any():
        raise ValueError('Negative counts')
    totals = cells.retained_feature_UMI_sum.to_numpy(dtype=float)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError('Invalid full-feature totals')
    if (np.asarray(counts.sum(axis=1)).ravel() > totals).any():
        raise ValueError('Mapped counts exceed full-feature totals')
    mask = cells.target.eq('non-targeting').to_numpy()
    if not mask.any():
        raise ValueError('No non-targeting controls')
    controls = counts[mask].tocsr()
    mean = np.asarray(controls.multiply((1e6/totals[mask])[:, None]).sum(axis=0)).ravel()/mask.sum()
    detection = np.asarray((controls > 0).sum(axis=0)).ravel()/mask.sum()
    result = genes.merge(catalog[['gene_id', 'chromosome']], on='gene_id', how='left', validate='1:1', sort=False)
    if result.gene_id.tolist() != genes.gene_id.tolist():
        raise ValueError('Gene order changed')
    result['control_cells'] = int(mask.sum())
    result['control_mean_CPM'] = mean
    result['control_detection_fraction'] = detection
    result['expression_bin'] = tied_rank_bins(np.log1p(mean))
    result['detection_bin'] = tied_rank_bins(detection)
    result['chromosome_resolved'] = result.chromosome.notna() & result.chromosome.ne('')
    result['mitochondrial_chromosome'] = result.chromosome.fillna('').str.upper().eq('MT')
    result['matching_stratum'] = (result.expression_bin.astype(str)+'|'+result.detection_bin.astype(str)
                                   +'|'+result.mitochondrial_chromosome.astype(int).astype(str))
    result['exclusion_reason'] = np.where(result.chromosome_resolved, '', 'unresolved_chromosome')
    return result


def matched_gene_sets(baseline: pd.DataFrame, effects: pd.DataFrame,
                      members: list[str], excluded_members: set[str], target_gene_id: str,
                      *, target: str, pathway_id: str, seed: int, draws: int = 199
                      ) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Draw full exact-stratum matches or record failure without relaxation."""
    if draws < 1 or len(members) != len(set(members)):
        raise ValueError('Need positive draws and unique focal members')
    table = baseline.merge(effects[['gene_id', 'pooled_log2_count_ratio', 'control_expected_ge10']],
                           on='gene_id', how='left', validate='1:1')
    if table.pooled_log2_count_ratio.isna().any() or not set(members) <= set(table.gene_id):
        raise ValueError('Missing gene effects or unknown focal members')
    table = table.set_index('gene_id', drop=False)
    focal = table.loc[members]
    exclusions = excluded_members | set(members) | {target_gene_id}
    pool = table.loc[table.control_expected_ge10 & table.chromosome_resolved & ~table.gene_id.isin(exclusions)]
    strata, pools = [], {}
    for stratum, group in focal.groupby('matching_stratum', sort=True):
        candidates = sorted(pool.loc[pool.matching_stratum.eq(stratum), 'gene_id'])
        pools[stratum] = candidates
        enough = len(candidates) >= len(group) and bool(group.chromosome_resolved.all())
        strata.append({'target': target, 'pathway_id': pathway_id, 'matching_stratum': stratum,
                       'required_genes': len(group), 'candidate_genes': len(candidates),
                       'stratum_matchable': enough})
    audit = pd.DataFrame(strata, columns=['target', 'pathway_id', 'matching_stratum',
                                        'required_genes', 'candidate_genes', 'stratum_matchable'])
    matchable = bool(len(focal) and audit.stratum_matchable.all())
    reason = '' if matchable else ('no_count_supported_members' if not len(focal) else 'insufficient_exact_stratum_pool_or_unresolved_chromosome')
    observed = float(focal.pooled_log2_count_ratio.mean()) if len(focal) else np.nan
    summary = {'target': target, 'pathway_id': pathway_id, 'matching_member_count': len(focal),
               'matching_evaluable': matchable, 'matching_exclusion_reason': reason,
               'matching_observed_mean': observed, 'matched_set_mean': np.nan,
               'matched_set_2p5': np.nan, 'matched_set_97p5': np.nan,
               'matched_excess_over_mean': np.nan, 'beyond_matched_gene_sets': False}
    selected = []
    if matchable:
        for draw in range(draws):
            digest = hashlib.sha256(f'{seed}|{target}|{pathway_id}|{draw}'.encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
            picked = []
            for row in audit.itertuples(index=False):
                picked.extend(rng.choice(pools[row.matching_stratum], row.required_genes, replace=False).tolist())
            selected.append({'target': target, 'pathway_id': pathway_id, 'draw': draw,
                             'matched_gene_ids': picked,
                             'matched_mean': float(table.loc[picked, 'pooled_log2_count_ratio'].mean())})
        values = np.array([row['matched_mean'] for row in selected])
        lo, hi = np.quantile(values, [.025, .975])
        summary.update(matched_set_mean=float(values.mean()), matched_set_2p5=float(lo), matched_set_97p5=float(hi),
                       matched_excess_over_mean=float(observed-values.mean()),
                       beyond_matched_gene_sets=bool(observed < lo or observed > hi))
    return summary, audit, pd.DataFrame(selected, columns=['target', 'pathway_id', 'draw', 'matched_gene_ids', 'matched_mean'])


def member_sensitivity(members: pd.DataFrame, *, target: str, pathway_id: str) -> tuple[dict, pd.DataFrame]:
    """Test nonzero direction after each deletion and removal of top drivers."""
    members = members[['gene_id', 'pooled_log2_count_ratio']].copy()
    if members.gene_id.duplicated().any() or not np.isfinite(members.pooled_log2_count_ratio).all():
        raise ValueError('Invalid member effects')
    members['absolute_effect'] = members.pooled_log2_count_ratio.abs()
    members = members.sort_values(['absolute_effect', 'gene_id'], ascending=[False, True]).reset_index(drop=True)
    n = len(members)
    mean = float(members.pooled_log2_count_ratio.mean()) if n else np.nan
    remove = min(5, math.ceil(.1*n))
    remaining = members.iloc[remove:]
    top_removed_mean = float(remaining.pooled_log2_count_ratio.mean()) if len(remaining) else np.nan
    loo = (members.pooled_log2_count_ratio.sum()-members.pooled_log2_count_ratio)/(n-1) if n > 1 else np.full(n, np.nan)
    members['leave_this_gene_out_mean'] = loo
    members['removed_as_top_driver'] = np.arange(n) < remove
    members['target'] = target
    members['pathway_id'] = pathway_id
    members['leave_one_out_same_nonzero_direction'] = np.isfinite(loo) & (np.sign(loo) == np.sign(mean)) & (mean != 0)
    total_abs = members.absolute_effect.sum()
    members['absolute_effect_fraction'] = members.absolute_effect/total_abs if total_abs else np.nan
    loo_stable = bool(n > 1 and members.leave_one_out_same_nonzero_direction.all())
    top_stable = bool(np.isfinite(top_removed_mean) and mean != 0 and np.sign(top_removed_mean) == np.sign(mean))
    summary = {'target': target, 'pathway_id': pathway_id, 'driver_member_count': n,
               'driver_observed_mean': mean, 'leave_one_gene_out_direction_stable': loo_stable,
               'top_driver_removal_count': remove, 'top_driver_removed_mean': top_removed_mean,
               'top_driver_removal_direction_stable': top_stable, 'driver_direction_stable': loo_stable and top_stable,
               'largest_member_absolute_fraction': float(members.absolute_effect_fraction.max()) if n else np.nan}
    return summary, members


def technical_family_reference(comparison: pd.DataFrame, draws: pd.DataFrame
                               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split 199 old draws into reference moments and simultaneous calibration."""
    if comparison.duplicated(['target', 'pathway_id']).any() or draws.duplicated(['target', 'pathway_id', 'draw']).any():
        raise ValueError('Duplicate comparisons or draws')
    methods = [('balanced', 'balanced_null_delta', 'balanced_median', 'evaluable_gene_coverage'),
               ('count', 'pooled_count_null_delta', 'pooled_count_delta', 'pooled_count_evaluable')]
    rows, calibrated = [], []
    for pair in comparison.itertuples(index=False):
        sample = draws.loc[draws.target.eq(pair.target) & draws.pathway_id.eq(pair.pathway_id)].sort_values('draw')
        if sample.draw.tolist() != list(range(199)):
            raise ValueError('Every pair must contain exactly draws 0..198')
        for method, null_column, observed_column, gate in methods:
            values = sample[null_column].to_numpy(float)
            usable = bool(getattr(pair, gate)) and np.isfinite(values).all() and np.isfinite(getattr(pair, observed_column))
            center = float(values[:99].mean()) if usable else np.nan
            scale = float(values[:99].std(ddof=1)) if usable else np.nan
            eligible = bool(usable and scale > 0)
            reason = '' if eligible else ('zero_null_SD' if usable else 'missing_or_ineligible_source_program')
            score = abs((getattr(pair, observed_column)-center)/scale) if eligible else np.nan
            rows.append({'target': pair.target, 'pathway_id': pair.pathway_id, 'method': method,
                         'technical_reference_evaluable': eligible, 'technical_exclusion_reason': reason,
                         'reference_null_mean': center, 'reference_null_SD': scale,
                         'observed_abs_standardized_deviation': score})
            if eligible:
                calibrated.append(np.abs((values[99:]-center)/scale))
    if not calibrated:
        raise ValueError('No eligible technical reference')
    maxima = np.max(np.array(calibrated), axis=0)
    cutoff = float(np.quantile(maxima, .95, method='higher'))
    calibration = pd.DataFrame({'draw': np.arange(99, 199), 'maximum_abs_standardized_deviation': maxima,
                                'eligible_method_comparisons': len(calibrated), 'technical_family_cutoff': cutoff})
    reference = pd.DataFrame(rows)
    reference['technical_family_cutoff'] = cutoff
    reference['beyond_technical_family'] = reference.technical_reference_evaluable & reference.observed_abs_standardized_deviation.gt(cutoff)
    pairs = comparison[['target', 'pathway_id']].copy()
    for method, *_ in methods:
        subset = reference.loc[reference.method.eq(method), ['target', 'pathway_id', 'beyond_technical_family', 'observed_abs_standardized_deviation']]
        pairs = pairs.merge(subset.rename(columns={'beyond_technical_family': method+'_beyond_technical_family',
                                                  'observed_abs_standardized_deviation': method+'_technical_score'}),
                            on=['target', 'pathway_id'], validate='1:1')
    pairs['both_methods_beyond_technical_family'] = pairs.balanced_beyond_technical_family & pairs.count_beyond_technical_family
    return pairs, reference, calibration


def program_overlaps(programs: list[str], member_sets: dict[tuple[str, str], set[str]]) -> pd.DataFrame:
    """Report overlap within each target; empty sets are missing, not identical evidence."""
    rows = []
    for target in sorted({key[0] for key in member_sets}):
        for i, a in enumerate(programs):
            left = member_sets[(target, a)]
            for b in programs[i+1:]:
                right = member_sets[(target, b)]
                shared = left & right
                valid = bool(left and right)
                rows.append({'target': target, 'pathway_a': a, 'pathway_b': b,
                             'members_a': len(left), 'members_b': len(right), 'shared_members': len(shared),
                             'shared_gene_ids': sorted(shared), 'overlap_evaluable': valid,
                             'Jaccard': len(shared)/len(left | right) if valid else np.nan,
                             'overlap_fraction_of_smaller': len(shared)/min(len(left), len(right)) if valid else np.nan,
                             'identical_nonempty_gene_sets': valid and left == right})
    return pd.DataFrame(rows)
