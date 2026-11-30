"""Small evidence-chain, semantic-reproduction and reachability fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.evidence_resolution_audit import (
    MAIN_REASONS, classify_positive_evidence, summarize_diseases,
    undirected_components, weighted_ancestor_profiles,
)


def _supported() -> dict:
    return dict(in_candidate_universe=True, other_source_donor_diseases=2,
        other_qualified_donor_diseases=2, other_donors_with_mapped_phenotypes=2,
        other_donors_after_original_scope=2, other_donors_after_mondo_qualification=2,
        other_allowed_donor_diseases=1, positive_weight_projection=True, positive_gene_semantic_score=.3)


def test_unique_answer_is_distinct_from_legally_embargoed_other_donor() -> None:
    unique = _supported() | {"other_source_donor_diseases": 0}
    blocked = _supported() | {"other_allowed_donor_diseases": 0, "positive_weight_projection": False}
    assert classify_positive_evidence(unique) == "no_other_source_disease_gene_assertion"
    assert classify_positive_evidence(blocked) == "other_donors_all_current_query_family_ancestor_embargoed"
    assert classify_positive_evidence(_supported() | {"in_candidate_universe": False}) == MAIN_REASONS[0]


@pytest.mark.parametrize("projection,semantic,expected", [
    (False, .4, "allowed_donor_projection_zero_weight"),
    (True, 0., "positive_projection_without_query_semantic_overlap"),
    (True, .4, "positive_projection_and_query_semantic_support"),
])
def test_projection_and_query_similarity_are_different_evidence_stages(
    projection: bool, semantic: float, expected: str,
) -> None:
    assert classify_positive_evidence(_supported() | {
        "positive_weight_projection": projection, "positive_gene_semantic_score": semantic}) == expected


def test_sparse_unit_profiles_use_only_explicit_allowed_donors_and_zero_ic() -> None:
    terms = {"safe": {"HP:2"}, "query": {"HP:3"}, "embargoed": {"HP:3"}}
    ancestors = {"HP:2": {"HP:1", "HP:2"}, "HP:3": {"HP:1", "HP:3"}}
    matrix = weighted_ancestor_profiles(["safe"], terms, ("HP:1", "HP:2", "HP:3"), ancestors, np.array([0., 2., 5.]))
    assert matrix.shape == (1, 3)
    np.testing.assert_array_equal(matrix.toarray(), [[0., 1., 0.]])
    # Private query/embargoed terms cannot leak into the selected donor row.
    assert matrix[:, 2].nnz == 0
    with pytest.raises(ValueError, match="IC"):
        weighted_ancestor_profiles(["safe"], terms, ("HP:1",), ancestors, np.array([-1.]))


def test_heterogeneous_reachability_must_not_be_confused_with_molecular_subgraph() -> None:
    # Input HPO0 and free HPO1 connect gene2 to gene3, while neither gene has
    # a molecular edge. Full C0 can traverse the HPO layer despite isolation.
    molecular = csr_matrix((4, 4))
    rows, cols = [0, 1, 1], [1, 2, 3]
    full = csr_matrix((np.ones(3), (rows, cols)), shape=(4, 4))
    molecule_labels, degree = undirected_components(molecular)
    full_labels, _ = undirected_components(full)
    assert molecule_labels[2] != molecule_labels[3] and degree[2] == degree[3] == 0
    assert full_labels[0] == full_labels[2] == full_labels[3]


def test_disease_accounting_preserves_mixed_causes_and_actual_coverage() -> None:
    trace = pd.DataFrame([
        dict(disease_id="d1", gene_id="1", outer_fold=0, positive_weight_projection=False,
             positive_gene_semantic_score=0., full_graph_reachable=True, main_reason=MAIN_REASONS[1],
             query_maximum_allowed_donor_similarity=.8),
        dict(disease_id="d1", gene_id="2", outer_fold=0, positive_weight_projection=False,
             positive_gene_semantic_score=0., full_graph_reachable=False, main_reason=MAIN_REASONS[6],
             query_maximum_allowed_donor_similarity=.8),
    ])
    coverage = pd.DataFrame([dict(disease_id="d1", outer_fold=0, before_any_positive=False,
        after_any_positive=False, after_covered_positive_genes=0)])
    result = summarize_diseases(trace, coverage)
    assert result.iloc[0].missing_main_reason == "mixed_missing_causes"
    assert result.iloc[0].coverage_stratum == "still_unsupported"
    assert result.iloc[0].query_maximum_allowed_donor_similarity == .8
    assert result.iloc[0].positive_pairs == 2
    with pytest.raises(ValueError, match="coverage"):
        summarize_diseases(trace, coverage.assign(after_covered_positive_genes=1))
