"""Independent depth-audit checks from archived counts and selected source cells."""
from __future__ import annotations

import hashlib
import json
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
from cardio_mechanism_system.io import file_hash, write_json, configure_logger
from run_cardio_candidate_specificity import verify_record


def main() -> None:
    c = json.loads((ROOT/'configs/cardio_hepg2_depth_audit.json').read_text())
    out = ROOT/'outputs/cardio_hepg2_depth_audit'/c['run_id']
    proc = ROOT/'data/processed/cardio_hepg2_depth_audit'/c['run_id']
    parent = ROOT/c['processed_parent']
    verify_record(out/'analysis_protocol.json')
    verify_record(out/'analysis_complete.json')
    counts = sparse.load_npz(parent/'mapped_gene_counts.npz')
    genes = pd.read_parquet(parent/'mapped_gene_axis.parquet').gene_id.tolist()
    cells = pd.read_parquet(parent/'selected_cell_metadata.parquet').reset_index(drop=True)
    total = cells.retained_feature_UMI_sum.to_numpy(dtype=np.int64)
    source_to_row = cells.reset_index().set_index('source_cell_index')['index'].to_dict()
    cell_targets = cells.target.to_numpy()
    cell_batches = cells.gem_group.to_numpy()
    membership = pd.read_parquet(parent/'program_membership.parquet')
    paths = pd.read_parquet(parent/'fixed_programs.parquet')
    target_map = pd.read_parquet(parent/'target_mapping.parquet')
    result = pd.read_parquet(proc/'program_comparison.parquet')
    eligibility = pd.read_parquet(proc/'batch_eligibility.parquet')
    gene_effects = pd.read_parquet(proc/'pooled_gene_effects.parquet')
    audit_rows, checked_draws = 0, 0
    for target in target_map.itertuples(index=False):
        selected = pd.read_parquet(proc/(target.source_symbol+'_control_selection.parquet'))
        draw_results = pd.read_parquet(proc/(target.source_symbol+'_draws.parquet'))
        assert selected.draw.nunique() == c['draws']
        assert not selected.duplicated(['draw', 'gem_group']).any()
        assert not selected.control_pseudo_overlap.any()
        for pick in selected.itertuples(index=False):
            control_ids, pseudo_ids = list(pick.control_source_indices), list(pick.pseudo_target_source_indices)
            assert len(control_ids) == len(set(control_ids)) == len(pseudo_ids) == len(set(pseudo_ids)) == pick.target_cells
            assert not set(control_ids) & set(pseudo_ids)
            rows = [source_to_row[int(x)] for x in control_ids+pseudo_ids]
            assert (cell_targets[rows] == 'non-targeting').all()
            assert (cell_batches[rows] == pick.gem_group).all()
            assert pick.real_equalized_UMI == min(pick.target_total_UMI, pick.matched_control_total_UMI)
            assert pick.null_equalized_UMI == min(pick.pseudo_target_total_UMI, pick.matched_control_total_UMI)
        audit_rows += len(selected)
        eligible = eligibility.loc[eligibility.target.eq(target.source_symbol) & eligibility.eligible]
        groups = []
        for group in eligible.itertuples(index=False):
            t = cells.index[cells.target.eq(target.source_symbol) & cells.gem_group.eq(group.gem_group)].to_numpy()
            ctrl = cells.index[cells.target.eq('non-targeting') & cells.gem_group.eq(group.gem_group)].to_numpy()
            observed = np.asarray(counts[t].sum(axis=0)).ravel()
            expected = np.asarray(counts[ctrl].sum(axis=0)).ravel()/total[ctrl].sum()*total[t].sum()
            groups.append({'batch': group.gem_group, 'target_rows': t, 'controls': ctrl,
                'target_counts': observed, 'control_counts': np.asarray(counts[ctrl].sum(axis=0)).ravel(),
                'target_total': int(total[t].sum()), 'control_total': int(total[ctrl].sum()),
                'observed': observed, 'expected': expected})
        obs = np.sum([row['observed'] for row in groups], axis=0)
        exp = np.sum([row['expected'] for row in groups], axis=0)
        effect = np.log2((obs+.5)/(exp+.5))
        actual = gene_effects.loc[gene_effects.target.eq(target.source_symbol)].set_index('gene_id').loc[genes]
        np.testing.assert_allclose(actual.observed_target_UMI, obs, rtol=0, atol=1e-10)
        np.testing.assert_allclose(actual.expected_from_same_batch_controls_UMI, exp, rtol=0, atol=1e-9)
        np.testing.assert_allclose(actual.pooled_log2_count_ratio, effect, rtol=0, atol=1e-11)
        assert actual.control_expected_ge10.tolist() == (exp >= 10).tolist()
        program_indices = []
        location = {gene: i for i, gene in enumerate(genes)}
        target_results = result.loc[result.target.eq(target.source_symbol)].reset_index(drop=True)
        for index, path in enumerate(paths.itertuples(index=False)):
            requested = set(membership.loc[membership.pathway_id.eq(path.pathway_id), 'gene_id'])-{target.gene_id}
            present = sorted(requested & set(genes))
            indices = np.array([location[gene] for gene in present], dtype=int)
            program_indices.append(indices)
            used = indices[exp[indices] >= 10]
            entry = target_results.loc[target_results.pathway_id.eq(path.pathway_id)].iloc[0]
            assert entry.target_excluded and target.gene_id not in present
            if entry.pooled_count_evaluable:
                assert np.isclose(entry.pooled_count_delta, np.mean(effect[used]), atol=1e-11)
                for label, subset in [('pooled_no_singleton', [x for x in groups if len(x['target_rows']) >= 2]),
                                      ('pooled_odd', [x for x in groups if x['batch']%2 == 1]),
                                      ('pooled_even', [x for x in groups if x['batch']%2 == 0])]:
                    if subset:
                        numerator = np.sum([row['observed'] for row in subset], axis=0)
                        denominator = np.sum([row['expected'] for row in subset], axis=0)
                        expected_value = np.mean(np.log2((numerator[used]+.5)/(denominator[used]+.5)))
                        assert np.isclose(entry[label], expected_value, atol=1e-11)
            saved = draw_results.loc[draw_results.pathway_id.eq(path.pathway_id)]
            if entry.evaluable_gene_coverage:
                assert np.isclose(entry.balanced_median, saved.balanced_real_delta.median(), atol=1e-11)
                assert np.isclose(entry.unbalanced_null_mean, saved.unbalanced_null_delta.mean(), atol=1e-11)
                assert np.isclose(entry.balanced_null_mean, saved.balanced_null_delta.mean(), atol=1e-11)
            expected_consistent = bool(entry.pooled_count_evaluable and entry.evaluable_gene_coverage
                and entry.balanced_median != 0 and np.sign(entry.pooled_count_delta) == np.sign(entry.balanced_median)
                and entry.beyond_balanced_technical_null and entry.beyond_count_technical_null
                and entry.matched_draw_same_direction_fraction >= .95
                and all(np.isfinite(v) and np.sign(v) == np.sign(entry.pooled_count_delta)
                        for v in [entry.pooled_no_singleton, entry.pooled_odd, entry.pooled_even]))
            assert entry.technically_consistent_exploratory == expected_consistent
            assert not entry.strict_external_validation and not entry.complete_mechanism
        # Recreate first and last draw independently, including RNG and exact molecule thinning.
        union = np.unique(np.concatenate(program_indices))
        union_loc = {int(value): i for i, value in enumerate(union)}
        local_indices = [np.array([union_loc[int(i)] for i in members], dtype=int) for members in program_indices]
        for draw in [0, c['draws']-1]:
            seed = int.from_bytes(hashlib.sha256(f'{c["seed"]}|{target.source_symbol}|{draw}'.encode()).digest()[:8], 'little')
            rng = np.random.default_rng(seed)
            independent_real, independent_null = np.zeros(len(paths)), np.zeros(len(paths))
            for row in groups:
                n = len(row['target_rows'])
                picks = rng.choice(row['controls'], size=2*n, replace=False)
                a, b = picks[:n], picks[n:]
                archived = selected.loc[selected.draw.eq(draw) & selected.gem_group.eq(row['batch'])].iloc[0]
                assert archived.pseudo_target_source_indices.tolist() == cells.iloc[a].source_cell_index.tolist()
                assert archived.control_source_indices.tolist() == cells.iloc[b].source_cell_index.tolist()
                t = row['target_counts'][union].astype(np.int64)
                ac = np.asarray(counts[a][:, union].sum(axis=0)).ravel().astype(np.int64)
                bc = np.asarray(counts[b][:, union].sum(axis=0)).ravel().astype(np.int64)
                atotal, btotal = int(total[a].sum()), int(total[b].sum())
                depth, null_depth = min(row['target_total'], btotal), min(atotal, btotal)
                def thin(vector, library, amount):
                    if library == amount:
                        return vector.copy()
                    return rng.multivariate_hypergeometric(np.append(vector, int(library-vector.sum())), amount)[:-1]
                tthin, bthin = thin(t, row['target_total'], depth), thin(bc, btotal, depth)
                athin, cthin = thin(ac, atotal, null_depth), thin(bc, btotal, null_depth)
                real_vector = np.log2(1+tthin/depth*1e6)-np.log2(1+bthin/depth*1e6)
                null_vector = np.log2(1+athin/null_depth*1e6)-np.log2(1+cthin/null_depth*1e6)
                for i, members in enumerate(local_indices):
                    if len(members):
                        independent_real[i] += real_vector[members].mean()/len(groups)
                        independent_null[i] += null_vector[members].mean()/len(groups)
            saved = draw_results.loc[draw_results.draw.eq(draw)].sort_values('program_index')
            valid = np.array([len(a)>0 for a in local_indices])
            np.testing.assert_allclose(saved.balanced_real_delta.to_numpy()[valid], independent_real[valid], rtol=0, atol=1e-11)
            np.testing.assert_allclose(saved.balanced_null_delta.to_numpy()[valid], independent_null[valid], rtol=0, atol=1e-11)
            checked_draws += 1
    old_cards = pd.read_parquet(parent/'candidate_cards.parquet')
    cards = pd.read_parquet(proc/'candidate_cards.parquet')
    pd.testing.assert_frame_equal(old_cards, cards[old_cards.columns])
    assert len(cards) == 141 and cards.gene_id.nunique() == 104
    assert not cards.depth_audit_strict_external_validation.any() and not cards.depth_audit_complete_mechanism.any()
    assert len(result) == 126 and not eligibility.strict_old_gate_pass.any()
    chains = pd.read_parquet(proc/'mechanism_evidence_summary.parquet')
    hmgcr = chains.loc[chains.target.eq('HMGCR')].iloc[0]
    assert hmgcr.original_queries == 'lipid'
    assert hmgcr.core_uptake_increase_studies == 'Goedeke2021'
    assert hmgcr.core_uptake_binary_hit_study_count == 1 and hmgcr.core_hepatic_studies_defining_binary_hits == 2
    assert chains.loc[chains.target.eq('TARS2'), 'original_queries'].tolist() == ['urate']
    assert not chains.new_complete_mechanism.any() and not chains.RNA_genetics_uptake_same_experiment.any()
    inputs = {str(p.resolve()): file_hash(p) for p in [out/'analysis_protocol.json', out/'analysis_complete.json']}
    write_json(out/'independent_review.json', {'status': 'passed', 'inputs': inputs,
        'control_selection_records_checked': audit_rows, 'exact_draws_recomputed': checked_draws,
        'checks': ['all_draw_cell_identity_batch_and_disjointness', 'all_gene_observed_expected_counts',
            'all_program_count_ratios_and_batch_sensitivities', 'first_last_draw_all_targets_independent_thinning',
            'old141_cards_all_fields_identical', 'strict_cell_gate_and_causal_boundaries_preserved']})
    configure_logger().info('depth audit independent review passed selections=%s draws=%s', audit_rows, checked_draws)


if __name__ == '__main__':
    main()
