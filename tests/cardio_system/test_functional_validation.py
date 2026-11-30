"""Small synthetic checks of functional assay scope, missingness, and ties."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.functional_validation import (
    assay_recovery, benjamini_hochberg, boundary_expected_hits, normalize_ranking,
    map_assay_genes,
)


def test_bh_preserves_missing_and_original_order():
    got = benjamini_hochberg(np.array([0.04, np.nan, 0.001, 0.03, 1.0]))
    np.testing.assert_allclose(got, [0.05333333333, np.nan, 0.004, 0.05333333333, 1],
                               equal_nan=True)


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.inf])
def test_bh_rejects_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        benjamini_hochberg(np.array([bad]))


def test_boundary_ties_use_fractional_hit_expectation():
    frame = pd.DataFrame({"score": [3, 2, 2, 2, 1],
                          "assay_hit": [True, True, False, True, False]})
    expected, size, selected = boundary_expected_hits(frame, 2)
    assert expected == pytest.approx(1 + 2 / 3)
    assert (size, selected) == (3, 1)


def test_unmeasured_genes_are_not_negatives():
    ranking = pd.DataFrame({"gene_id": ["1", "2", "3", "4"],
                            "rank": [1, 2, 3, 4], "score": [4, 3, 2, 1]})
    assay = pd.DataFrame({"gene_id": ["2", "4"], "assay_hit": [True, False]})
    metrics, measured = assay_recovery(ranking, assay, "fixed", [2], [2])
    row = metrics.iloc[0]
    assert (row.measured_selected, row.unmeasured_selected, row.assay_hits_selected) == (1, 1, 1)
    assert row.assay_hit_fraction == 1
    assert row.random_expected_hits == 0.5
    assert measured.gene_id.tolist() == ["2", "4"]
    assert measured.assay_scope_rank.tolist() == [1, 2]


def test_mapping_duplication_and_out_of_scope_fail():
    ranking = pd.DataFrame({"gene_id": ["1", "2"], "rank": [1, 2], "score": [2, 1]})
    for genes in [["1", "1"], ["3"]]:
        assay = pd.DataFrame({"gene_id": genes, "assay_hit": [True] * len(genes)})
        with pytest.raises(ValueError):
            assay_recovery(ranking, assay, "fixed", [1], [1])


def test_frozen_order_validation():
    for ranks, scores in [([1, 1], [2, 1]), ([1, 3], [2, 1]), ([1, 2], [1, 2])]:
        with pytest.raises(ValueError):
            normalize_ranking(pd.DataFrame({"gene_id": ["1", "2"],
                                            "rank": ranks, "score": scores}))


def test_mapping_excludes_collisions_and_preserves_unresolved():
    catalogue = pd.DataFrame({"gene_id": ["1", "2"], "tax_id": ["9606", "9606"],
        "gene_symbol": ["ONE", "TWO"],
        "dbXrefs": ["Ensembl:ENSG000001", "Ensembl:ENSG000002"]})
    assay = pd.DataFrame({"symbol": ["ONE", "OLDONE", "UNKNOWN", "TWO"],
        "ens": ["ENSG000001", "ENSG000001", "", "ENSG000002"],
        "assay_hit": [True, False, True, True]})
    full, selected, counts = map_assay_genes(assay, catalogue, "symbol", "ens")
    assert len(full) == 4
    assert selected.gene_id.tolist() == ["2"]
    assert counts["unresolved_identifier_rows"] == 1
    assert counts["duplicate_canonical_rows_excluded"] == 2
    assert counts["row_accounting_passed"]
