"""Small synthetic fixtures for feature identity, batch units and sparse evidence."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cardio_mechanism_system.hepg2_followup import (
    aggregate_genes, batch_profiles, map_features, program_responses,
)
from cardio_mechanism_system.range_archive import RangeArchive


def test_feature_identity_checks_stable_id_and_symbol_conflicts():
    catalog = pd.DataFrame({'gene_id': ['1', '2'], 'gene_symbol': ['AAA', 'BBB'],
        'Synonyms': ['OLD', '-'], 'dbXrefs': ['Ensembl:ENSG00001', 'Ensembl:ENSG00002']})
    features = pd.DataFrame({'source_gene_index': range(5),
        'source_ensembl': ['ENSG00001.2', 'ENSG00001', 'UNKNOWN', 'ENSG00002', 'MISSING'],
        'source_symbol': ['OLD', 'BBB', 'AAA', 'UNKNOWN', 'MISSING']})
    result = map_features(features, catalog)
    assert result.gene_id.fillna('').tolist() == ['1', '', '1', '2', '']
    assert result.mapping_status.tolist() == ['ensembl_and_symbol_agree', 'ensembl_symbol_conflict',
        'unique_symbol_ensembl_unresolved', 'unique_ensembl_symbol_unresolved', 'unresolved']


def test_duplicate_features_sum_counts_and_unmapped_stays_out():
    matrix = sparse.csr_matrix([[1, 2, 10, 4], [2, 3, 11, 5]])
    mapping = pd.DataFrame({'source_gene_index': range(4), 'gene_id': ['1', '1', None, '2']})
    result, genes = aggregate_genes(matrix, mapping)
    assert genes == ['1', '2']
    np.testing.assert_array_equal(result.toarray(), [[3, 4], [5, 5]])


def test_cpm_denominator_uses_all_source_features_before_mapping():
    metadata = pd.DataFrame({'source_cell_index': [0, 1], 'target': ['AAA', 'non-targeting'],
        'gem_group': [1, 1], 'guide_construct': ['g', 'c']})
    profiles, alternative, groups = batch_profiles(sparse.csr_matrix([[10.], [20.]]), metadata,
        ['1'], np.array([100., 200.]))
    assert np.isclose(profiles.loc['AAA|1', '1'], np.log2(100001))
    assert np.isclose(profiles.loc['AAA|1', '1'], profiles.loc['non-targeting|1', '1'])
    assert groups.full_feature_UMI.sum() == 300
    assert not groups.independent_biological_replicate.any()


def test_sparse_batch_does_not_pass_strict_gate_and_target_is_excluded():
    groups = pd.DataFrame({'group_id': ['AAA|1', 'non-targeting|1', 'AAA|2'],
        'target': ['AAA', 'non-targeting', 'AAA'], 'gem_group': [1, 1, 2], 'cell_count': [1, 30, 5]})
    profile = pd.DataFrame([[100, 4], [0, 3], [100, 5]], index=groups.group_id, columns=['1', '2'])
    alternative = profile.copy()
    alternative.loc['AAA|1', '2'] = 2
    membership = pd.DataFrame({'pathway_id': ['P', 'P'], 'gene_id': ['1', '2']})
    paths = pd.DataFrame({'pathway_id': ['P'], 'pathway_name': ['program']})
    results, details, eligible = program_responses(profile, alternative, groups, membership, paths,
        pd.DataFrame({'source_symbol': ['AAA'], 'gene_id': ['1']}), minimum_members=1)
    row = results.iloc[0]
    assert row.equal_batch_pseudobulk_delta == 1 and row.equal_batch_cell_average_delta == -1
    assert row.strict_eligible_batches == 0 and row.sparse_exploratory_batches == 1
    assert not row.summary_methods_same_direction
    assert not row.new_validated_mechanism
    assert len(details) == 1 and len(eligible) == 2
    assert row.requested_members == row.measured_members == 1


def test_repeated_physical_cells_rejected():
    metadata = pd.DataFrame({'source_cell_index': [0, 0], 'target': ['A', 'A'],
        'gem_group': [1, 1], 'guide_construct': ['g', 'g']})
    with pytest.raises(ValueError, match='Repeated'):
        batch_profiles(sparse.csr_matrix([[1], [2]]), metadata, ['1'], np.array([1, 2]))


def test_signature_coverage_keeps_unresolved_source_members_in_denominator():
    groups = pd.DataFrame({'group_id': ['AAA|1', 'non-targeting|1'],
        'target': ['AAA', 'non-targeting'], 'gem_group': [1, 1], 'cell_count': [1, 30]})
    profile = pd.DataFrame([[100, 4], [0, 3]], index=groups.group_id, columns=['1', '2'])
    paths = pd.DataFrame({'pathway_id': ['P'], 'pathway_name': ['signature'], 'source_requested_members': [5]})
    result, _, _ = program_responses(profile, profile, groups,
        pd.DataFrame({'pathway_id': ['P', 'P'], 'gene_id': ['1', '2']}), paths,
        pd.DataFrame({'source_symbol': ['AAA'], 'gene_id': ['1']}), minimum_members=1)
    row = result.iloc[0]
    assert row.requested_members == 4 and row.canonical_requested_members == 1
    assert row.coverage == .25 and not row.evaluable_gene_coverage
    assert np.isnan(row.equal_batch_pseudobulk_delta)


def test_range_archive_offline_read_and_tamper_detection(tmp_path):
    import hashlib
    import json
    identity = {'url': 'https://example.test/data', 'size': 8, 'last_modified': 'date', 'block_size': 4}
    (tmp_path/'source_identity.json').write_text(json.dumps(identity))
    for number, data in enumerate([b'abcd', b'efgh']):
        path = tmp_path/f'block_{number:08d}.bin'
        path.write_bytes(data)
        path.with_suffix('.json').write_text(json.dumps({'begin': number*4, 'end': number*4+3,
            'sha256': hashlib.sha256(data).hexdigest()}))
    archive = RangeArchive(identity['url'], tmp_path, 8, 'date', block_size=4, offline=True)
    archive.seek(2)
    assert archive.read(4) == b'cdef'
    archive.seek(-2, 2)
    assert archive.read(8) == b'gh'
    with pytest.raises(ValueError, match='Unbounded'):
        archive.read()
    (tmp_path/'block_00000000.bin').write_bytes(b'evil')
    bad = RangeArchive(identity['url'], tmp_path, 8, 'date', block_size=4, offline=True)
    with pytest.raises(ValueError, match='receipt'):
        bad.read(1)


def test_multipart_parser_preserves_binary_and_rejects_missing_ranges():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[2]/'scripts/acquire_cardio_hepg2_followup.py'
    spec = importlib.util.spec_from_file_location('acquire_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    total = module.C['source_bytes']
    body = (f'\r\n--b\r\nContent-Range: bytes 0-3/{total}\r\n\r\n'.encode()+b'\x00\xff\n\x88'+
        f'\r\n--b\r\nContent-Range: bytes 8-11/{total}\r\n\r\n'.encode()+b'abcd'+b'\r\n--b--\r\n')
    parts = module.parse_multipart(body, 'multipart/byteranges; boundary=b', [(0, 3), (8, 11)])
    assert parts[0][2] == b'\x00\xff\n\x88' and parts[1][2] == b'abcd'
    with pytest.raises(ValueError, match='ranges'):
        module.parse_multipart(body, 'multipart/byteranges; boundary=b', [(0, 3)])
