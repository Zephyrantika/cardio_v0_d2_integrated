"""Small fixtures check role isolation and complete-universe regulatory prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.regulatory_response_trial import (
    heldout_metrics, make_design, network_variant, reconstruct_response, response_roles,
)


def fixture() -> tuple[pd.DataFrame, list[str], list[str]]:
    genes = [str(i) for i in range(1, 21)]
    net = pd.DataFrame(dict(source=["A"] * 9 + ["B"] * 9 + ["A_copy"] * 9,
        target=genes[:9] + genes[5:14] + genes[:9], weight=[1, -1, 1] * 9))
    return net, genes[:16], genes[16:] + ["100"]


def test_QR_removes_redundancy_and_preserves_all_response_axes() -> None:
    net, train, heldout = fixture()
    d = make_design(net, train, heldout, minimum_targets=3)
    assert d["candidate_TFs"] == 3 and d["selected_TFs"] == 2
    assert d["Y"].shape == (len(heldout), 2)
    assert len(d["edge_audit"]) == len(net)
    assert d["source_audit"].reason.eq("QR_redundant_or_near_dependent").sum() == 1
    assert not d["covered"].any()
    with pytest.raises(ValueError, match="overlap"):
        make_design(net, train, [train[0]], minimum_targets=3)


def test_official_coefficient_intercept_reconstruction_keeps_uncovered_genes() -> None:
    X = np.array([[1., 0], [0, 1], [1, 1], [-1, 1]])
    beta = np.array([.7, -.2])
    y = 1.3 + X @ beta
    Y = np.array([[0., 0], [2., -1]])
    prediction, intercept = reconstruct_response(y, X, Y, beta)
    assert intercept == pytest.approx(1.3)
    assert prediction.tolist() == pytest.approx([1.3, 2.9])


def test_network_control_is_deterministic_and_does_not_access_effect_values() -> None:
    net, train, heldout = fixture()
    genes = train + heldout
    first = network_variant(net, genes, "permuted_MLM", seed=4)
    second = network_variant(net, genes, "permuted_MLM", seed=4)
    pd.testing.assert_frame_equal(first, second)
    assert np.array_equal(first.weight, net.weight)
    assert first.groupby("source").size().equals(net.groupby("source").size())
    assert network_variant(net, genes, "unsigned_MLM", seed=4).weight.ge(0).all()


def test_heldout_and_target_response_changes_cannot_alter_fitted_prediction() -> None:
    rng = np.random.default_rng(8)
    genes = [str(i) for i in range(1, 101)]
    expr = pd.DataFrame(rng.normal(size=(100, 6)), columns=list("abcdef"))
    expr.insert(0, "gene_id", genes)
    sample = pd.DataFrame(dict(sample_id=list("abcdef"), target=["Native"] * 3 + ["X"] * 3,
        role=["control"] * 3 + ["gene_KO"] * 3, primary_analysis=True, cell_line="HepG2", condition="fixed"))
    roles, _ = response_roles(expr, sample, target="X", target_gene_id="10", seed=4)
    train = roles.loc[roles.role.eq("activity_input"), "gene_id"].tolist()
    test = roles.loc[roles.role.eq("heldout_response_not_used_for_activity"), "gene_id"].tolist()
    net = pd.DataFrame(dict(source=["A"] * len(genes), target=genes, weight=np.resize([1., -1.], len(genes))))
    design = make_design(net, train, test)
    def fitted(value: pd.DataFrame) -> np.ndarray:
        r, _ = response_roles(value, sample, target="X", target_gene_id="10", seed=4)
        y = r.set_index("gene_id").loc[train, "observed_delta"].to_numpy()
        beta = np.linalg.lstsq(np.column_stack([np.ones(len(y)), design["X"]]), y, rcond=None)[0]
        return reconstruct_response(y, design["X"], design["Y"], beta[1:])[0]
    altered = expr.copy()
    mask = ~altered.gene_id.isin(train)
    altered.loc[mask, list("def")] += 10000
    assert np.array_equal(fitted(expr), fitted(altered))


def test_constant_correlation_missing_and_near_zero_effects_explicit() -> None:
    result = heldout_metrics(np.array([0., .01, -.2]), np.zeros(3))
    assert result["Spearman"] is None
    assert result["exact_zero_genes"] == 1 and result["near_zero_genes"] == 2
    assert result["direction_agreement_abs_delta_ge_point1"] == 0
    with pytest.raises(ValueError):
        heldout_metrics(np.array([1., np.nan]), np.array([0., 1.]))
