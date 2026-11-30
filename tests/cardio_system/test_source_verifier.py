"""Independent formulas and ties use only tiny synthetic candidate sets."""

from pathlib import Path
import runpy

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/verify_hiphive_source_ablation.py"


def test_source_verifier_uses_reference_denominator_and_missing_ranks() -> None:
    api = runpy.run_path(str(SCRIPT))
    result = api["direct_metrics"](["1", "2", "3"], {"2", "999"})
    assert result["mrr"] == .5
    assert result["recall_at_500"] == .5
    assert result["candidate_coverage"] == .5
    assert result["average_precision"] == .25
    assert result["auprc"] == .125
    missing = api["direct_metrics"](["1"], {"999"})
    assert missing["mrr"] == 0 and missing["best_positive_rank"] is None
    assert api["direct_metrics"](["1"], {"1"})["auprc"] == 1
    with pytest.raises(ValueError, match="unique"):
        api["direct_metrics"](["1", "1"], {"1"})


def test_source_verifier_detects_numeric_ties_and_invalid_rank_order() -> None:
    api = runpy.run_path(str(SCRIPT))
    genes = ["11", "2", "3", "99"]
    values = np.array([1., 1., .5, 0.])
    available = np.array([True, True, True, False])
    detail = api["score_diagnostics"](genes, values, available, np.array([2, 1, 3, 4]))
    assert detail["top_score_tie_count"] == 2 and detail["score_exactly_one_count"] == 2
    assert detail["unscored_count"] == 1
    with pytest.raises(ValueError, match="tie policy"):
        api["score_diagnostics"](genes, values, available, np.array([1, 2, 3, 4]))
    zero = api["score_diagnostics"](["1"], np.array([0.]), np.array([False]), np.array([1]))
    assert zero["top_score_tie_count"] == 0
