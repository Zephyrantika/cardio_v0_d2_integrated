"""Independently check official byte ranges, identities and all batch scores."""
from __future__ import annotations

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
import h5py
from scipy import sparse
from cardio_mechanism_system.io import file_hash, write_json, configure_logger
from cardio_mechanism_system.range_archive import RangeArchive
from run_cardio_candidate_specificity import verify_record


def main() -> None:
    c = json.loads((ROOT/'configs/cardio_hepg2_followup.json').read_text())
    raw = ROOT/'data/raw/cardio_hepg2_followup'/c['run_id']
    proc = ROOT/'data/processed/cardio_hepg2_followup'/c['run_id']
    out = ROOT/'outputs/cardio_hepg2_followup'/c['run_id']
    verify_record(out/'analysis_protocol.json')
    verify_record(out/'analysis_complete.json')
    metadata = pd.read_parquet(out/'all_candidate_cell_metadata.parquet')
    source = sparse.load_npz(raw/'all_candidate_counts.npz')
    positions = metadata.source_cell_index.to_numpy()
    assert not metadata.source_cell_index.duplicated().any() and source.shape == (5864, 9624)
    # Re-read target and batch identities from archived source HDF5 metadata offline.
    archive = RangeArchive(c['url'], raw/'source_ranges', c['source_bytes'], c['last_modified'], offline=True)
    with h5py.File(archive, 'r') as handle:
        categories = np.array([value.decode() for value in handle['obs/__categories/gene'][:]])
        original_targets = categories[handle['obs/gene'][:]]
        original_batches = handle['obs/gem_group'][:]
        assert metadata.target.tolist() == original_targets[positions].tolist()
        assert metadata.gem_group.tolist() == original_batches[positions].tolist()
    verified_cells = np.zeros(len(metadata), dtype=bool)
    # Count bytes are independently read from official HTTP range payloads, not derived tables.
    for path in sorted((raw/'count_ranges').glob('*.json')):
        record = json.loads(path.read_text())
        first = (record['begin']-2048)//(9624*4)
        last = (record['end']+1-2048)//(9624*4)-1
        where = np.flatnonzero((positions >= first) & (positions <= last))
        if len(where):
            block = np.fromfile(path.with_suffix('.bin'), dtype='<f4').reshape(last-first+1, 9624)
            assert np.array_equal(source[where].toarray(), block[positions[where]-first])
            verified_cells[where] = True
    assert verified_cells.all()
    mapping = pd.read_parquet(proc/'feature_mapping_audit.parquet')
    genes = pd.read_parquet(proc/'mapped_gene_axis.parquet').gene_id.tolist()
    assert len(mapping) == 9624 and all(str(x).isdigit() for x in genes)
    mapped = sparse.load_npz(proc/'mapped_gene_counts.npz')
    good = mapping.gene_id.notna()
    location = {gene: index for index, gene in enumerate(genes)}
    gene_index = np.array([location[g] for g in mapping.loc[good, 'gene_id']])
    source_columns = mapping.loc[good, 'source_gene_index'].to_numpy()
    # Independent bincount mapping for representative physical cells, including every target.
    checks = set(np.linspace(0, len(metadata)-1, 21, dtype=int))
    checks.update(metadata.groupby('target').head(1).index)
    for row in sorted(checks):
        feature_counts = source[row].toarray().ravel()
        aggregated = np.bincount(gene_index, weights=feature_counts[source_columns], minlength=len(genes))
        np.testing.assert_array_equal(mapped[row].toarray().ravel(), aggregated)
    profiles = pd.read_parquet(proc/'batch_pseudobulk_log2_CPMplus1.parquet').set_index('group_id')
    alternative = pd.read_parquet(proc/'batch_cell_average_log2_CPMplus1.parquet').set_index('group_id')
    total = np.asarray(source.sum(axis=1)).ravel()
    independent = {}
    independent_alternative = {}
    for (target, batch), group in metadata.groupby(['target', 'gem_group']):
        indices = group.index.to_numpy()
        full = np.asarray(source[indices].sum(axis=0)).ravel()
        aggregated = np.bincount(gene_index, weights=full[source_columns], minlength=len(genes))
        expected = np.log2(1+aggregated/total[indices].sum()*1e6)
        key = f'{target}|{int(batch)}'
        np.testing.assert_allclose(profiles.loc[key, genes], expected, rtol=0, atol=1e-11)
        independent[key] = expected
        cell_values = mapped[indices].toarray()/total[indices, None]*1e6
        expected_alternative = np.log2(1+cell_values).mean(axis=0)
        np.testing.assert_allclose(alternative.loc[key, genes], expected_alternative, rtol=0, atol=1e-11)
        independent_alternative[key] = expected_alternative
    eligibility = pd.read_parquet(proc/'batch_eligibility.parquet')
    assert not eligibility.strict_eligible.any()
    assert eligibility.sparse_exploratory_eligible.eq(eligibility.control_cells.ge(20) & eligibility.target_cells.ge(1)).all()
    response = pd.read_parquet(proc/'program_responses.parquet')
    membership = pd.read_parquet(proc/'program_membership.parquet')
    for row in response.itertuples(index=False):
        requested = set(membership.loc[membership.pathway_id.eq(row.pathway_id), 'gene_id'])-{row.gene_id}
        present = sorted(requested & set(genes))
        declared_members = 50 if row.pathway_id == 'AUTHOR-K60_43-TOP50-PROXY' else len(requested)
        assert row.measured_members == len(present) and row.requested_members == declared_members
        assert row.canonical_requested_members == len(requested)
        indices = [location[value] for value in present]
        paired = eligibility.loc[eligibility.target.eq(row.target) & eligibility.sparse_exploratory_eligible]
        if row.evaluable_gene_coverage:
            values, alternatives = [], []
            for pair in paired.itertuples(index=False):
                values.append(np.mean(independent[pair.group_id][indices]-independent[pair.control_group_id][indices]))
                alternatives.append(np.mean(independent_alternative[pair.group_id][indices]-independent_alternative[pair.control_group_id][indices]))
            assert np.isclose(np.mean(values), row.equal_batch_pseudobulk_delta, atol=1e-11)
            assert np.isclose(np.mean(alternatives), row.equal_batch_cell_average_delta, atol=1e-11)
            assert np.isclose(np.average(values, weights=paired.target_cells), row.target_cell_weighted_pseudobulk_delta, atol=1e-11)
        assert not row.independent_biological_replication and not row.new_validated_mechanism
    coverage = pd.read_parquet(proc/'target_coverage_summary.parquet')
    assert len(coverage) == 14
    assert coverage.set_index('target').loc['HMGCR', 'source_target_cells'] == 29
    assert coverage.set_index('target').loc['TARS2', 'source_target_cells'] == 62
    original = pd.read_csv(ROOT/c['parent']/'candidate_cards.csv', dtype={'gene_id': str})
    cards = pd.read_parquet(proc/'candidate_cards.parquet')
    pd.testing.assert_frame_equal(original, cards[original.columns])
    assert len(cards) == 141 and cards.gene_id.nunique() == 104
    assert cards.loc[cards.hepg2_followup_direct_CRISPRi_RNA_target, 'symbol'].nunique() == 14
    assert not cards.hepg2_followup_complete_mechanism.any() and not cards.hepg2_followup_strict_external_replication.any()
    assert not cards.loc[cards.symbol.isin(['PLTP', 'LIPG', 'SORT1', 'PSRC1']), 'hepg2_followup_direct_CRISPRi_RNA_target'].any()
    raw_scope = pd.read_parquet(proc/'raw_vs_filtered_coverage.parquet')
    assert raw_scope.raw_source_direct_target.sum() == 14
    assert raw_scope.PIE_joint_HepG2_target_index.sum() == 4
    assert not raw_scope.loc[raw_scope.symbol.eq('HMGCR'), 'PIE_joint_HepG2_target_index'].any()
    signature = pd.read_parquet(proc/'signature_mapping_audit.parquet')
    assert len(signature) == 50 and signature.role.eq('fixed_top50_proxy_not_original_cNMF_activity').all()
    write_json(out/'independent_review.json', {'status': 'passed',
        'inputs': {str(p.resolve()): file_hash(p) for p in [out/'analysis_complete.json', out/'analysis_protocol.json']},
        'checked_cells_from_official_range_bytes': int(verified_cells.sum()),
        'checks': ['all_selected_raw_counts_match_official_byte_payloads', 'representative_independent_bincount_identity_mapping',
            'offline_HDF5_target_and_batch_identities', 'all_batch_pseudobulk_from_full_source_axis_denominators', 'all_cell_average_sensitivity_profiles',
            'all_program_means_target_excluded', 'strict_gate_not_relaxed', '14_raw_vs4_filtered_target_coverage',
            'all141_old_candidate_fields_preserved', 'fixed_signature_not_cNMF_replication', 'no_LDL_or_urate_causal_upgrade']})
    configure_logger().info('HepG2 independent numeric review passed cells=%s programs=%s', len(metadata), len(response))


if __name__ == '__main__':
    main()
