"""Small synthetic counterfactual, numerical and retention checks."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
import yaml

from cardio_mechanism_system.mechanism import delete_node
from cardio_mechanism_system.node_contribution import (
    best_survivor_match, connectivity, fixed_kernel_zero_clamp, retention_summary, signal_effect,
)
from cardio_mechanism_system.simplified import clamped_diffusion

ROOT = Path(__file__).resolve().parents[2]
BUDGET = yaml.safe_load((ROOT / "configs/cardio_simplified.yaml").read_text(encoding="utf-8"))["relation_budget"]


def measure(before, after, deleted=1, residual=0.):
    return signal_effect(np.array(before, dtype=float), np.array(after, dtype=float), [1, 2], deleted,
        before_residual=residual, after_residual=residual, continuation=.7)


def test_deleted_gene_cannot_create_its_own_contribution():
    result = measure([1, 100, .2], [1, 0, .2])
    assert result["signed_signal_drop"] == 0
    assert result["other_gene_count"] == 1
    assert result["effect_sign"] == "numerically_indeterminate"


def test_signed_gain_is_not_clipped_to_zero():
    result = measure([1, .1, .2], [1, 0, .4])
    assert result["effect_sign"] == "negative"
    assert result["relative_signed_signal_drop"] == pytest.approx(-1)
    assert result["positive_drop_sum"] == 0
    assert result["redistributed_gain_sum"] == pytest.approx(.2)


def test_numerical_bound_does_not_promote_negligible_effect():
    result = measure([1, .1, .2], [1, 0, .2 - 1e-12], residual=1e-10)
    assert result["numerical_sum_error_bound"] == pytest.approx(2e-10 / .3)
    assert result["effect_sign"] == "numerically_indeterminate"
    with pytest.raises(ValueError):
        measure([1, .1, .2], [1, 0, .2], residual=np.nan)


def test_empty_other_gene_reference_is_rejected():
    with pytest.raises(ValueError, match="other target"):
        signal_effect(np.ones(3), np.zeros(3), [1], 1,
            before_residual=0, after_residual=0, continuation=.7)


def test_zero_denominator_remains_unavailable():
    result = measure([1, .1, 0], [1, 0, 0])
    assert result["relative_signed_signal_drop"] is None


def test_deletion_removes_incident_edges_in_all_relation_directions():
    forward = csr_matrix(([1., 2.], ([0, 0], [1, 2])), shape=(3, 3))
    relations = {"hpo_gene": forward, "gene_hpo": forward.T.tocsr()}
    changed = delete_node(relations, 1)
    for matrix in changed.values():
        assert matrix[1].nnz == matrix[:, 1].nnz == 0
    assert changed["hpo_gene"][0, 2] == 2
    assert relations["hpo_gene"][0, 1] == 1  # input is immutable


def test_fixed_kernel_clamp_matches_independent_linear_system_and_monotonicity():
    relations = {key: csr_matrix((4, 4)) for key in ("hpo_hpo", "hpo_gene", "gene_hpo",
        "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")}
    relations["hpo_gene"] = csr_matrix(([1., 1.], ([0, 0], [1, 3])), shape=(4, 4))
    relations["gene_hpo"] = relations["hpo_gene"].T.tocsr()
    relations["gene_gene"] = csr_matrix(([1., 1., 1., 1.], ([1, 2, 2, 3], [2, 1, 3, 2])), shape=(4, 4))
    seeds = np.array([1., 0, 0, 0])
    base = clamped_diffusion(relations, seeds, BUDGET, tolerance=1e-13)
    found, diagnostics = fixed_kernel_zero_clamp(base.kernel, seeds, 1,
        continuation=.7, tolerance=1e-13, max_iterations=500)
    free = [2, 3]
    system = csr_matrix(np.eye(2)) - .7 * base.kernel[free][:, free]
    expected = spsolve(system, .7 * base.kernel[free, 0].toarray().ravel())
    assert np.allclose(found[free], expected, atol=1e-12)
    assert found[0] == 1 and found[1] == 0
    assert np.all(found <= base.scores + 1e-12)
    assert diagnostics["free_equation_max_residual"] < 1e-12
    with pytest.raises(ValueError):
        fixed_kernel_zero_clamp(base.kernel, seeds, 0, continuation=.7, tolerance=1e-10, max_iterations=500)
    with pytest.raises(ValueError, match="converge"):
        fixed_kernel_zero_clamp(base.kernel, seeds, 1, continuation=.7, tolerance=1e-13, max_iterations=1)


def test_bridge_deletion_splits_gene_connectivity_with_pathways_retained():
    adjacency = csr_matrix(([1.] * 6, ([0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2])), shape=(4, 4))
    before = connectivity(adjacency, [0, 1, 2, 3], {0, 1, 3})
    after = connectivity(adjacency, [0, 1, 2, 3], {0, 1, 3}, deleted=1)
    assert before["gene_component_count"] == 1
    assert after["gene_component_count"] == 2
    assert after["largest_gene_component_fraction"] == .5


def test_jaccard_excludes_deleted_gene_from_both_sets():
    before = pd.DataFrame({"module_id": ["M1"], "gene_ids": [["1", "2", "3"]]})
    after = pd.DataFrame({"module_id": ["M2"], "gene_ids": [["2", "3"]]})
    assert best_survivor_match({"1", "2", "3"}, before, "1")["matched_jaccard"] == 1
    assert best_survivor_match({"1", "2", "3"}, after, "1")["matched_jaccard"] == 1
    assert best_survivor_match({"1", "2"}, after.iloc[:0], "1")["matched_jaccard"] == 0
    with pytest.raises(ValueError, match="Empty"):
        best_survivor_match({"1"}, before, "1")


def test_retention_requires_every_mode_and_every_mode_core_frequency():
    settings = {"remaining_core_frequency_each_mode": .8,
        "remaining_module_minimum_mode_jaccard": .6, "remaining_core_minimum_genes": 2}
    rows = pd.DataFrame({"mode": ["edge_noise", "network_subsample", "leiden_seed"],
        "matched_jaccard": [.9, .8, .9], "retained_reference_genes": [["1", "2", "3"]] * 3})
    found = retention_summary(rows, {"1", "2", "3"}, "1", settings)
    assert found["passes_remaining_module_gate"]
    assert found["stable_remaining_core"] == ["2", "3"]
    assert not retention_summary(rows.iloc[:2], {"1", "2", "3"}, "1", settings)["passes_remaining_module_gate"]
    rows.loc[1, "matched_jaccard"] = .5
    assert not retention_summary(rows, {"1", "2", "3"}, "1", settings)["passes_remaining_module_gate"]
