from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from phenotype_network_v0.models.qdgp import ProxyGeneSeeds

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_qdgp_experiment.py"


@pytest.fixture(scope="module")
def api():
    import sys

    sys.path.insert(0, str(SCRIPT.parent))
    try:
        yield runpy.run_path(str(SCRIPT))
    finally:
        sys.path.remove(str(SCRIPT.parent))


def test_parameter_selection_uses_macro_mrr_then_smaller_tuple(api) -> None:
    ppi = pd.DataFrame({
        "method": ["ppi_rwr"] * 4,
        "disease_id": ["a", "b", "a", "b"],
        "alpha": [0.1, 0.1, 0.3, 0.3],
        "mrr": [0.2, 0.4, 0.3, 0.3],
    })
    assert api["select_parameters"](ppi, "ppi_rwr") == {"alpha": 0.1}
    qdgp = pd.DataFrame({
        "method": ["qdgp_hpo"] * 4,
        "disease_id": ["a", "a", "a", "a"],
        "seed_diagonal": [0.0, 0.0, 5.0, 5.0],
        "time": [0.1, 0.2, 0.1, 0.2],
        "mrr": [0.4, 0.5, 0.5, 0.5],
    })
    assert api["select_parameters"](qdgp, "qdgp_hpo") == {
        "seed_diagonal": 0.0, "time": 0.2,
    }


def test_qdgp_validation_scores_every_query_and_parameter(api) -> None:
    adjacency = csr_matrix([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    proxy = ProxyGeneSeeds(
        evidence_scores=np.zeros((3, 2)),
        seed_matrix=np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        seed_indices=(np.array([0]), np.array([1])),
        available_gene_counts=(1, 1),
    )
    settings = {"qdgp_times": [0.1, 0.2], "qdgp_seed_diagonals": [0.0, 5.0]}
    rows, qc = api["qdgp_validation_rows"](
        adjacency,
        proxy,
        ("a", "b"),
        ("1", "2", "3"),
        {"a": {"2"}, "b": {"3"}},
        settings,
        42,
    )
    assert len(rows) == 8
    assert not rows.duplicated(["disease_id", "seed_diagonal", "time"]).any()
    assert set(rows.method) == {"qdgp_hpo"}
    assert len(qc) == 2 and all(item["maximum_mass_error"] < 1e-12 for item in qc)


def test_settings_reject_nonuniform_time_grid(api) -> None:
    settings = {
        "selection_metric": "mrr",
        "selection_tie_break": "smaller_parameters",
        "qdgp_times": [0.1, 0.25],
        "qdgp_seed_diagonals": [5.0],
        "ppi_rwr_alphas": [0.3],
        "seed_gene_count": 20,
        "bootstrap_iterations": 10,
    }
    with pytest.raises(ValueError, match="consecutive"):
        api["validate_settings"](settings)


@pytest.fixture(scope="module")
def verifier_api():
    import sys

    sys.path.insert(0, str(SCRIPT.parent))
    try:
        yield runpy.run_path(str(SCRIPT.with_name("verify_qdgp_experiment.py")))
    finally:
        sys.path.remove(str(SCRIPT.parent))


def test_independent_taylor_reference_matches_two_node_solution(verifier_api) -> None:
    adjacency = csr_matrix([[0., 2.], [2., 0.]])
    times = [0.1, 0.4, 1.2]
    scores = verifier_api["taylor_reference"](adjacency, [0], times, 0.)
    expected = [[np.cos(2 * t) ** 2, np.sin(2 * t) ** 2] for t in times]
    np.testing.assert_allclose(scores, expected, atol=1e-13, rtol=1e-13)


def test_independent_taylor_reference_sums_seed_probabilities(verifier_api) -> None:
    adjacency = csr_matrix([[0., 1., 0.], [1., 0., 0.2], [0., 0.2, 0.]])
    from phenotype_network_v0.models.qdgp import run_qdgp_time_grid

    expected = run_qdgp_time_grid(
        adjacency, [0, 2], times=[0.1, 0.2], seed_diagonal=5.,
    )
    actual = verifier_api["taylor_reference"](adjacency, [0, 2], [0.1, 0.2], 5.)
    np.testing.assert_allclose(actual, expected.scores, atol=1e-13, rtol=1e-13)


def test_independent_proxy_retains_evidence_and_numeric_ties(verifier_api) -> None:
    adjacency = csr_matrix(([1., 1.], ([0, 0], [1, 2])), shape=(3, 3))
    evidence, selected, initial = verifier_api["independent_proxy"](
        adjacency, np.array([1., 0., 0.]), np.array([1, 2]), ("20", "10"), 1,
    )
    np.testing.assert_array_equal(evidence, [1., 1.])
    np.testing.assert_array_equal(selected, [1])
    np.testing.assert_array_equal(initial, [0., 1.])


def test_independent_ppi_rwr_matches_analytic_stationary_state(verifier_api) -> None:
    adjacency = csr_matrix([[0., 2., 0.], [2., 0., 0.], [0., 0., 0.]])
    actual = verifier_api["reference_ppi_rwr"](adjacency, np.array([1., 0., 0.]), 0.5)
    np.testing.assert_allclose(actual, [2 / 3, 1 / 3, 0.], atol=1e-12, rtol=0)
    isolated = verifier_api["reference_ppi_rwr"](adjacency, np.array([0., 0., 1.]), 0.3)
    np.testing.assert_array_equal(isolated, [0., 0., 1.])


def test_independent_bootstrap_matches_cluster_sums_and_is_deterministic(verifier_api) -> None:
    from run_ranking_diagnostics import METRICS, paired_bootstrap

    rows = pd.DataFrame({
        "method": ["expanded_rwr"] * 3 + ["qdgp_hpo"] * 3,
        "disease_id": ["a", "b", "c"] * 2,
        "disease_family_id": ["one", "one", "two"] * 2,
        **{metric: [0.2, 0.1, 0.3, 0.1, 0.5, 0.2] for metric in METRICS},
    })
    before = rows.copy(deep=True)
    actual = verifier_api["paired_family_intervals"](
        rows, "qdgp_hpo", "expanded_rwr", seed=7, iterations=100,
    )
    expected = paired_bootstrap(rows, "qdgp_hpo", seed=7, iterations=100)
    for metric in METRICS:
        for field in ("delta", "low", "high"):
            assert actual[metric][field] == pytest.approx(expected[metric][field], abs=1e-14)
    shuffled = verifier_api["paired_family_intervals"](
        rows.sample(frac=1, random_state=3), "qdgp_hpo", "expanded_rwr", seed=7, iterations=100,
    )
    assert actual == shuffled
    pd.testing.assert_frame_equal(rows, before)


def test_independent_bootstrap_weights_diseases_not_families(verifier_api) -> None:
    from run_ranking_diagnostics import METRICS

    rows = pd.DataFrame({
        "method": ["baseline"] * 3 + ["other"] * 3,
        "disease_id": ["a", "b", "c"] * 2,
        "disease_family_id": ["one", "one", "two"] * 2,
        **{metric: [0., 0., 0., 0., 0., 1.] for metric in METRICS},
    })
    actual = verifier_api["paired_family_intervals"](
        rows, "other", "baseline", seed=42, iterations=100,
    )
    assert actual["mrr"]["delta"] == pytest.approx(1 / 3)
    assert actual["mrr"]["low"] == 0.
    assert actual["mrr"]["high"] == 1.


def test_independent_bootstrap_rejects_missing_pairs(verifier_api) -> None:
    rows = pd.DataFrame({
        "method": ["baseline", "other"], "disease_id": ["a", "b"],
    })
    with pytest.raises(ValueError, match="matching"):
        verifier_api["paired_family_intervals"](
            rows, "other", "baseline", seed=42, iterations=10,
        )
