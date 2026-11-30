"""Actual graph controls must detect local signal and reject generic topology."""
from __future__ import annotations

import numpy as np
import pytest

from cardio_mechanism_system.evidence_resolution_controls import run_control_cases, synthetic_graph


def test_synthetic_hpo_degrees_match_and_graphs_remain_sparse_symmetric() -> None:
    for case in ("planted_local_signal", "shared_hub", "oversized_common_module"):
        nodes, graph, molecular = synthetic_graph(case, seed=20261124)
        assert graph.shape == molecular.shape == (len(nodes), len(nodes))
        assert (graph - graph.T).nnz == 0 and (molecular - molecular.T).nnz == 0
        assert np.ptp(np.asarray(graph[:64].sum(axis=1)).ravel()) == 0
        assert molecular[:64].nnz == 0


def test_full_control_pipeline_detects_signal_without_topology_false_positives() -> None:
    summary, readouts = run_control_cases(seed=20261124, null_draws=39)
    assert summary.passed.all()
    assert len(readouts) == 120 and readouts.full_reselection.all()
    assert summary.boundary_error.eq(0).all()
    assert summary.loc[summary.case.eq("planted_local_signal"), "p_value"].iloc[0] <= .05
    assert summary.loc[summary.case.ne("planted_local_signal"), "p_value"].gt(.05).all()


def test_control_settings_reject_unknown_graph_and_insufficient_draws() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        synthetic_graph("unknown", seed=0)
    with pytest.raises(ValueError, match="19"):
        run_control_cases(seed=0, null_draws=2)
