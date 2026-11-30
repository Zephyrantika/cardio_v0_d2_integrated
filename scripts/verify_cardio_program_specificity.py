"""Recompute numerical checks without importing the program-specificity module."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT/'.venv/Library/bin')+os.pathsep+os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy import sparse
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from run_cardio_candidate_specificity import verify_record


def same(a: object, b: object) -> None:
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11, equal_nan=True)


def main() -> None:
    c = json.loads((ROOT/'configs/cardio_program_specificity.json').read_text(encoding='utf-8'))
    out = ROOT/'outputs/cardio_program_specificity'/c['run_id']
    proc = ROOT/'data/processed/cardio_program_specificity'/c['run_id']
    parent, source = ROOT/c['processed_parent'], ROOT/c['RNA_processed']
    verify_record(out/'analysis_protocol.json')
    verify_record(out/'analysis_complete.json')
    sealed = (out/'completion_manifest.json').exists()
    if sealed:
        verify_record(out/'completion_manifest.json')
    counts = sparse.load_npz(source/'mapped_gene_counts.npz')
    axis = pd.read_parquet(source/'mapped_gene_axis.parquet')
    cells = pd.read_parquet(source/'selected_cell_metadata.parquet')
    baseline = pd.read_parquet(proc/'control_matching_baseline.parquet')
    catalog = pd.read_parquet(ROOT/c['catalog']).set_index('gene_id')
    assert baseline.gene_id.tolist() == axis.gene_id.tolist()
    controls = cells.index[cells.target.eq('non-targeting')].to_numpy()
    x = counts[controls].tocsr()
    x.eliminate_zeros()
    full_depth = cells.loc[controls, 'retained_feature_UMI_sum'].to_numpy(dtype=np.float64)
    means = np.asarray(x.astype(np.float64).T @ (1e6/full_depth)).ravel()/len(controls)
    detected = x.getnnz(axis=0)/len(controls)
    same(means, baseline.control_mean_CPM)
    same(detected, baseline.control_detection_fraction)
    assert baseline.control_cells.eq(len(controls)).all()
    for values, column in [(np.log1p(means), 'expression_bin'), (detected, 'detection_bin')]:
        unique, inverse, sizes = np.unique(values, return_inverse=True, return_counts=True)
        lower = np.r_[0, np.cumsum(sizes)[:-1]]
        bins = np.minimum(4, ((lower[ inverse ]+sizes[inverse]/2)/len(values)*5).astype(int))
        np.testing.assert_array_equal(bins, baseline[column])
    chromosomes = catalog.loc[axis.gene_id, 'chromosome'].reset_index(drop=True)
    pd.testing.assert_series_equal(chromosomes, baseline.chromosome, check_names=False)
    assert baseline.chromosome_resolved.eq(chromosomes.notna() & chromosomes.ne('')).all()
    assert baseline.mitochondrial_chromosome.eq(chromosomes.fillna('').str.upper().eq('MT')).all()
    expected_strata = baseline.expression_bin.astype(str)+'|'+baseline.detection_bin.astype(str)+'|'+baseline.mitochondrial_chromosome.astype(int).astype(str)
    assert baseline.matching_stratum.eq(expected_strata).all()
    stratum_map = dict(zip(baseline.gene_id, baseline.matching_stratum))
    resolved = set(baseline.loc[baseline.chromosome_resolved, 'gene_id'])
    result = pd.read_parquet(proc/'program_specificity.parquet')
    old = pd.read_parquet(parent/'program_comparison.parquet')
    pd.testing.assert_frame_equal(old, result[old.columns])
    gene_effects = pd.read_parquet(parent/'pooled_gene_effects.parquet')
    original_members = pd.read_parquet(parent/'program_count_member_audit.parquet')
    membership = pd.read_parquet(source/'program_membership.parquet')
    pd.testing.assert_frame_equal(original_members, pd.read_parquet(proc/'source_program_count_member_audit.parquet'))
    pd.testing.assert_frame_equal(pd.read_parquet(source/'signature_mapping_audit.parquet'),
                                  pd.read_parquet(proc/'source_signature_mapping_audit.parquet'))
    draws = pd.read_parquet(proc/'matched_gene_draws.parquet')
    strata_audit = pd.read_parquet(proc/'matching_stratum_audit.parquet')
    driver_audit = pd.read_parquet(proc/'member_driver_audit.parquet')
    overlaps = pd.read_parquet(proc/'program_overlap.parquet')
    all_member_sets = {}
    matched_records = 0
    for r in result.itertuples(index=False):
        focal = original_members.loc[original_members.target.eq(r.target) & original_members.pathway_id.eq(r.pathway_id)
            & original_members.used_for_count_program].set_index('gene_id')
        member_ids = sorted(focal.index)
        all_member_sets[(r.target, r.pathway_id)] = set(member_ids)
        effect_table = gene_effects.loc[gene_effects.target.eq(r.target)].set_index('gene_id')
        values = effect_table.pooled_log2_count_ratio.to_dict()
        excluded = set(membership.loc[membership.pathway_id.eq(r.pathway_id), 'gene_id']) | set(member_ids) | {r.gene_id}
        eligible = set(effect_table.index[effect_table.control_expected_ge10]) & resolved - excluded
        needed = Counter(stratum_map[gene] for gene in member_ids)
        candidates = {key: sorted(g for g in eligible if stratum_map[g] == key) for key in needed}
        audit = strata_audit.loc[strata_audit.target.eq(r.target) & strata_audit.pathway_id.eq(r.pathway_id)]
        assert set(audit.matching_stratum) == set(needed)
        for row in audit.itertuples(index=False):
            assert row.required_genes == needed[row.matching_stratum]
            assert row.candidate_genes == len(candidates[row.matching_stratum])
            enough = row.candidate_genes >= row.required_genes and all(g in resolved for g in member_ids if stratum_map[g] == row.matching_stratum)
            assert row.stratum_matchable == enough
        matchable = bool(member_ids and all(len(candidates[k]) >= n for k, n in needed.items()) and set(member_ids) <= resolved)
        assert r.matching_evaluable == matchable
        assert r.matching_member_count == len(member_ids)
        observed = np.mean([values[g] for g in member_ids]) if member_ids else np.nan
        same(r.matching_observed_mean, observed)
        sample = draws.loc[draws.target.eq(r.target) & draws.pathway_id.eq(r.pathway_id)].sort_values('draw')
        if not matchable:
            assert sample.empty and not r.beyond_matched_gene_sets and r.matching_exclusion_reason
            same([r.matched_set_mean, r.matched_set_2p5, r.matched_set_97p5], [np.nan]*3)
        else:
            assert sample.draw.tolist() == list(range(c['matched_gene_draws']))
            for row in sample.itertuples(index=False):
                selected = list(row.matched_gene_ids)
                assert len(selected) == len(set(selected)) == len(member_ids)
                assert set(selected) <= eligible and not set(selected) & excluded
                assert Counter(stratum_map[g] for g in selected) == needed
                same(row.matched_mean, np.mean([values[g] for g in selected]))
                if row.draw in {0, c['matched_gene_draws']-1}:
                    digest = hashlib.sha256(f'{c["seed"]}|{r.target}|{r.pathway_id}|{row.draw}'.encode()).digest()
                    rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
                    independent_selection = []
                    for key in sorted(needed):
                        independent_selection.extend(rng.choice(candidates[key], needed[key], replace=False).tolist())
                    assert selected == independent_selection
                matched_records += 1
            null = sample.matched_mean.to_numpy()
            lo, hi = np.quantile(null, [.025, .975])
            same([r.matched_set_mean, r.matched_set_2p5, r.matched_set_97p5, r.matched_excess_over_mean],
                 [null.mean(), lo, hi, observed-null.mean()])
            assert r.beyond_matched_gene_sets == bool(observed < lo or observed > hi)
        detail = driver_audit.loc[driver_audit.target.eq(r.target) & driver_audit.pathway_id.eq(r.pathway_id)]
        assert set(detail.gene_id) == set(member_ids) and not detail.gene_id.duplicated().any()
        ranked = sorted(member_ids, key=lambda gene: (-abs(values[gene]), gene))
        remove = min(5, math.ceil(.1*len(member_ids)))
        removed = set(ranked[:remove])
        reduced = np.mean([values[g] for g in ranked[remove:]]) if len(member_ids) > remove else np.nan
        same(r.driver_observed_mean, observed)
        same(r.top_driver_removed_mean, reduced)
        assert r.top_driver_removal_count == remove
        loo_ok = bool(len(member_ids) > 1 and observed != 0)
        abs_total = sum(abs(values[g]) for g in member_ids)
        for row in detail.itertuples(index=False):
            loo = np.mean([values[g] for g in member_ids if g != row.gene_id]) if len(member_ids) > 1 else np.nan
            same(row.leave_this_gene_out_mean, loo)
            same(row.pooled_log2_count_ratio, values[row.gene_id])
            same(row.absolute_effect_fraction, abs(values[row.gene_id])/abs_total if abs_total else np.nan)
            assert row.removed_as_top_driver == (row.gene_id in removed)
            ok = bool(np.isfinite(loo) and observed != 0 and np.sign(loo) == np.sign(observed))
            assert row.leave_one_out_same_nonzero_direction == ok
            loo_ok = loo_ok and ok
        top_ok = bool(np.isfinite(reduced) and observed != 0 and np.sign(reduced) == np.sign(observed))
        assert r.leave_one_gene_out_direction_stable == loo_ok
        assert r.top_driver_removal_direction_stable == top_ok
        assert r.driver_direction_stable == (loo_ok and top_ok)
    assert matched_records == len(draws)
    for row in overlaps.itertuples(index=False):
        a, b = all_member_sets[(row.target, row.pathway_a)], all_member_sets[(row.target, row.pathway_b)]
        inter = a & b
        valid = bool(a and b)
        assert row.members_a == len(a) and row.members_b == len(b)
        assert row.shared_members == len(inter) and set(row.shared_gene_ids) == inter
        assert row.overlap_evaluable == valid and row.identical_nonempty_gene_sets == (valid and a == b)
        same(row.Jaccard, len(inter)/len(a | b) if valid else np.nan)
        same(row.overlap_fraction_of_smaller, len(inter)/min(len(a), len(b)) if valid else np.nan)
    reference = pd.read_parquet(proc/'technical_method_reference.parquet')
    calibration = pd.read_parquet(proc/'technical_family_calibration.parquet')
    heldout = []
    for target, target_result in result.groupby('target', sort=True):
        source_draws = pd.read_parquet(parent/(target+'_draws.parquet'))
        for r in target_result.itertuples(index=False):
            sample = source_draws.loc[source_draws.pathway_id.eq(r.pathway_id)].sort_values('draw')
            assert sample.draw.tolist() == list(range(199))
            for method, field, observed_field, gate in [('balanced', 'balanced_null_delta', 'balanced_median', 'evaluable_gene_coverage'),
                ('count', 'pooled_count_null_delta', 'pooled_count_delta', 'pooled_count_evaluable')]:
                rr = reference.loc[reference.target.eq(target) & reference.pathway_id.eq(r.pathway_id) & reference.method.eq(method)]
                assert len(rr) == 1
                rr = rr.iloc[0]
                v = sample[field].to_numpy()
                usable = bool(getattr(r, gate) and np.isfinite(v).all() and np.isfinite(getattr(r, observed_field)))
                center, sd = (v[:99].mean(), v[:99].std(ddof=1)) if usable else (np.nan, np.nan)
                eligible = bool(usable and sd > 0)
                assert rr.technical_reference_evaluable == eligible
                same(rr.reference_null_mean, center)
                same(rr.reference_null_SD, sd)
                same(rr.observed_abs_standardized_deviation, abs((getattr(r, observed_field)-center)/sd) if eligible else np.nan)
                if eligible:
                    heldout.append(abs((v[99:]-center)/sd))
    maxima = np.array(heldout).max(axis=0)
    # 'higher' quantile at q=.95 on 100 heldout values is the 96th sorted value.
    cutoff = sorted(maxima)[math.ceil(.95*(len(maxima)-1))]
    same(calibration.maximum_abs_standardized_deviation, maxima)
    same(calibration.technical_family_cutoff, cutoff)
    assert calibration.draw.tolist() == list(range(99, 199))
    assert calibration.eligible_method_comparisons.eq(len(heldout)).all()
    same(reference.technical_family_cutoff, cutoff)
    expected_method_flag = reference.technical_reference_evaluable & reference.observed_abs_standardized_deviation.gt(cutoff)
    assert reference.beyond_technical_family.eq(expected_method_flag).all()
    for r in result.itertuples(index=False):
        rr = reference.loc[reference.target.eq(r.target) & reference.pathway_id.eq(r.pathway_id)].set_index('method')
        assert r.balanced_beyond_technical_family == rr.loc['balanced', 'beyond_technical_family']
        assert r.count_beyond_technical_family == rr.loc['count', 'beyond_technical_family']
        assert r.both_methods_beyond_technical_family == bool(rr.beyond_technical_family.all())
        expected = bool(r.technically_consistent_exploratory and rr.beyond_technical_family.all()
            and r.beyond_matched_gene_sets and r.driver_direction_stable)
        assert r.specificity_review_pass == expected
        assert r.member_set_signature == '|'.join(sorted(all_member_sets[(r.target, r.pathway_id)]))
        assert not r.specificity_new_independent_validation and not r.specificity_complete_mechanism
    old_cards = pd.read_parquet(parent/'candidate_cards.parquet')
    cards = pd.read_parquet(proc/'candidate_cards.parquet')
    pd.testing.assert_frame_equal(old_cards, cards[old_cards.columns])
    chain = pd.read_parquet(proc/'mechanism_evidence_summary.parquet')
    old_chain = pd.read_parquet(parent/'mechanism_evidence_summary.parquet')
    pd.testing.assert_frame_equal(old_chain, chain[old_chain.columns])
    for row in cards.itertuples(index=False):
        passed = result.loc[result.gene_id.eq(row.gene_id) & result.specificity_review_pass]
        assert row.specificity_audit_RNA_target_evaluated == (row.gene_id in set(result.gene_id))
        assert row.specificity_audit_program_count == len(passed)
        assert row.specificity_audit_distinct_member_set_count == passed.member_set_signature.nunique()
        assert not row.specificity_audit_independent_validation and not row.specificity_audit_complete_mechanism
    for row in chain.itertuples(index=False):
        passed = result.loc[result.gene_id.eq(row.gene_id) & result.specificity_review_pass]
        assert row.specificity_review_program_count == len(passed)
        assert row.specificity_distinct_member_set_count == passed.member_set_signature.nunique()
        assert row.specificity_review_programs == '|'.join(passed.pathway_id)
        assert not row.specificity_RNA_validates_original_query and not row.specificity_independent_validation and not row.specificity_complete_mechanism
    for name in ['genetic_crosscheck', 'uptake_crosscheck']:
        pd.testing.assert_frame_equal(pd.read_parquet(parent/(name+'.parquet')), pd.read_parquet(proc/(name+'.parquet')))
    assert len(result) == 126 and result.target.nunique() == 14 and len(cards) == 141 and cards.gene_id.nunique() == 104
    old11 = pd.read_parquet(proc/'previous11_review.parquet')
    pd.testing.assert_frame_equal(old11.reset_index(drop=True), result.loc[result.technically_consistent_exploratory].reset_index(drop=True))
    audit_counts = json.loads((out/'transformation_counts.json').read_text(encoding='utf-8'))
    assert audit_counts['specificity_review_pass_pairs'] == int(result.specificity_review_pass.sum())
    assert audit_counts['matched_gene_draw_records'] == len(draws)
    assert audit_counts['old_technical_consistent_pairs'] == len(old11) == 11
    review = {'status': 'passed', 'inputs': {str(p.resolve()): file_hash(p) for p in [out/'analysis_protocol.json', out/'analysis_complete.json']},
        'all_matched_gene_sets_checked': matched_records, 'member_driver_records_checked': len(driver_audit),
        'all_program_overlap_records_checked': len(overlaps), 'technical_method_rows_checked': len(reference),
        'checks': ['control_only_full_source_depth_baseline_and_tied_bins', 'all_selected_gene_identities_exact_strata_uniqueness_and_means',
                   'first_last_gene_set_draws_independent_seed_reconstruction', 'all_driver_deletions_and_program_overlaps',
                   'all199draws_reference_split_moments_maxima_higher_cutoff_and_flags',
                   'all141cards_previous_fields_identical', 'all14evidence_traits_previous_fields_identical',
                   'all_genetics_and_uptake_source_QC_and_undetected_preserved', 'no_new_validation_or_causal_claim']}
    if sealed:
        assert json.loads((out/'independent_review.json').read_text(encoding='utf-8')) == review
    else:
        write_json(out/'independent_review.json', review)
    configure_logger().info('program specificity independent review passed matches=%s members=%s', matched_records, len(driver_audit))


if __name__ == '__main__':
    main()
