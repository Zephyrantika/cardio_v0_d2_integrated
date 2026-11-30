import numpy as np
import pandas as pd
import pytest

from phenotype_network_v0.models.disease_profiles import DiseaseProfileIndex
from phenotype_network_v0.models.semantic_baseline import SemanticSimilarity


def inputs():
    edges = pd.DataFrame({
        "child_hpo_id": ["A", "B", "C"], "parent_hpo_id": ["R", "A", "R"],
    })
    ic = pd.DataFrame({"hpo_id": ["R", "A", "B", "C"], "ic": [0., 1., 2., 2.]})
    phenotypes = pd.DataFrame({
        "disease_id": ["D1", "D1", "D2", "D3", "D3"],
        "hpo_id": ["B", "R", "C", "B", "A"],
        "frequency_weight": [1., 1., .5, 1., 0.],
    })
    genes = pd.DataFrame({
        "disease_id": ["D1", "D2", "D3", "D1"], "gene_id": ["2", "2", "10", "99"],
    })
    return edges, ic, phenotypes, genes


def make_index(phenotypes=None, genes=None):
    edges, ic, default_p, default_g = inputs()
    return DiseaseProfileIndex(
        edges, ic, default_p if phenotypes is None else phenotypes,
        default_g if genes is None else genes, ("2", "10", "30"),
        allowed={"D1", "D2", "D3"}, blocked={"HELDOUT"},
    )


def test_disease_bma_exact_max_not_merged_profile_and_deterministic_provenance():
    edges, ic, _, _ = inputs()
    index = make_index()
    query = pd.DataFrame({"hpo_id": ["B"], "frequency_weight": [1.]})
    values, best, disease_values = index.score(query)
    reference = SemanticSimilarity(edges, ic)
    np.testing.assert_allclose(disease_values, [
        reference.bma({"B"}, {"B"}), reference.bma({"B"}, {"C"}),
        reference.bma({"B"}, {"B"}),
    ])
    np.testing.assert_allclose(values, [2., 2., 0.])
    assert best == ["D1", "D3", None]
    assert reference.bma({"B"}, {"B", "C"}) < values[0]
    repeated = index.score(query)
    np.testing.assert_array_equal(values, repeated[0])
    assert best == repeated[1]
    p, g = inputs()[2:]
    shuffled = make_index(p.sample(frac=1., random_state=42), g.sample(frac=1., random_state=42))
    np.testing.assert_array_equal(shuffled.score(query)[0], values)
    assert shuffled.score(query)[1] == best
    assert index.qc["removed_nonpositive_frequency_or_ic"] == 2
    assert "outside_fixed_candidates" in set(index.gene_decisions.decision)


def test_tied_models_choose_lexicographic_and_duplicate_rows_audited():
    p, g = inputs()[2:]
    p = pd.concat([p, p.iloc[[0]]], ignore_index=True)
    g = pd.concat([g, pd.DataFrame({"disease_id": ["D3", "D3"], "gene_id": ["2", "2"]})],
                  ignore_index=True)
    index = make_index(p, g)
    _, best, _ = index.score(pd.DataFrame({"hpo_id": ["B"], "frequency_weight": [1.]}))
    assert best[0] == "D1"
    assert index.qc["phenotype_decision_counts"]["duplicate_profile_pair"] == 1
    assert index.qc["gene_decision_counts"]["duplicate_gene_disease_pair"] == 1
    assert sum(index.qc["phenotype_decision_counts"].values()) == len(p)
    assert sum(index.qc["gene_decision_counts"].values()) == len(g)


def test_forbidden_sources_unknown_terms_and_invalid_values_fail_closed():
    edges, ic, p, g = inputs()
    with pytest.raises(ValueError, match="overlaps embargo"):
        DiseaseProfileIndex(edges, ic, p, g, ("2",), allowed={"D1"}, blocked={"D1"})
    with pytest.raises(ValueError, match="Forbidden"):
        DiseaseProfileIndex(edges, ic, p, g, ("2",), allowed={"D1"}, blocked=set())
    p.loc[0, "frequency_weight"] = np.nan
    with pytest.raises(ValueError, match="frequency"):
        make_index(p)
    p.loc[0, "frequency_weight"] = 1.
    p.loc[0, "hpo_id"] = "UNKNOWN"
    with pytest.raises(ValueError, match="Unknown"):
        make_index(p)


def test_empty_allowed_model_background_gives_audited_zero_scores():
    p, g = inputs()[2:]
    index = make_index(p.iloc[:0], g.iloc[:0])
    values, best, models = index.score(pd.DataFrame({"hpo_id": ["B"], "frequency_weight": [1.]}))
    np.testing.assert_array_equal(values, np.zeros(3))
    assert best == [None] * 3 and len(models) == 0
