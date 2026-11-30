"""Execution compatibility cannot admit changed or inconsistent rankings."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.evidence_resolution_transfer_compatibility_v2 import V2CompatibleEvidenceResolutionRanking, assert_metric_identity
from cardio_mechanism_system.shared_supervision import query_metrics


def test_paired_none_nan_rank_only_when_all_positives_outside() -> None:
    actual = query_metrics(np.asarray(["1", "2"]), np.asarray([1., 0.]), {"3"})
    expected = dict(actual, first_positive_rank=np.nan)
    assert assert_metric_identity(actual, expected)
    for changed in (dict(expected, first_positive_rank=1), dict(expected, candidate_positive_genes=1),
            dict(expected, outside_candidate_positives=0), dict(expected, mrr=.1), dict(expected, recall_at_500=.1)):
        with pytest.raises(ValueError):
            assert_metric_identity(actual, changed)
    with pytest.raises(ValueError):
        assert_metric_identity(dict(actual, first_positive_rank=1), expected)


def test_numeric_metrics_remain_exact_without_tolerance() -> None:
    actual = query_metrics(np.asarray(["1", "2"]), np.asarray([1., 0.]), {"1"})
    assert not assert_metric_identity(actual, actual)
    with pytest.raises(ValueError, match="changed"):
        assert_metric_identity(actual, dict(actual, mrr=np.nextafter(actual["mrr"], 0.)))


def test_compatible_small_full_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path(__file__).with_name("test_evidence_resolution_ranking.py")
    spec = importlib.util.spec_from_file_location("compatibility_small_ranking_fixture", path)
    assert spec is not None and spec.loader is not None
    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    class TinyCompatibleCycle(V2CompatibleEvidenceResolutionRanking):
        def __init__(self, root: Path, config: Path) -> None:
            super().__init__(root, config)
            (self.out/"execution_compatibility_freeze_v2.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(fixture, "EvidenceResolutionRanking", TinyCompatibleCycle)
    fixture.test_complete_small_nested_cycle_preserves_baselines_and_locks_before_transfer(tmp_path, monkeypatch)


def test_real_pandas_series_keeps_named_exact_contract() -> None:
    missing = query_metrics(np.asarray(["1", "2"]), np.asarray([1., 0.]), {"3"})
    assert assert_metric_identity(missing, pd.Series(dict(missing, first_positive_rank=np.nan)))
    for changed in (dict(missing, candidate_positive_genes=1), dict(missing, mrr=.1), dict(missing, first_positive_rank=1)):
        with pytest.raises(ValueError):
            assert_metric_identity(missing, pd.Series(changed))
    present = query_metrics(np.asarray(["1", "2"]), np.asarray([1., 0.]), {"1"})
    assert not assert_metric_identity(present, pd.Series(present))
    with pytest.raises(ValueError, match="changed"):
        assert_metric_identity(present, pd.Series(dict(present, mrr=np.nextafter(1., 0.))))

