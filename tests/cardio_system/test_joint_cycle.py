"""Portable integrity and full-background evaluation contracts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cardio_mechanism_system.joint_cycle import ranking_metrics, relative_hashes, verify_hashes


def test_ties_keep_zero_score_hits_in_complete_background() -> None:
    result = ranking_metrics(np.array(["40", "10", "20", "30"]),
                             np.array([True, False, True, False]),
                             np.array([0., 1., 0., 0.]), [1, 2, 4, 500])
    assert result["measured_genes"] == 4
    assert result["assay_hits"] == 2
    assert result["positive_scored_hits"] == 0
    assert result["first_hit_rank"] == 2
    assert result["top2_hits"] == 1
    assert result["top500_actual_k"] == 4
    assert result["recall_at_500"] == 1.


def test_functional_metrics_do_not_invent_positive_labels() -> None:
    result = ranking_metrics(np.array(["1", "2"]), np.array([False, False]), np.zeros(2), [10])
    assert result["AP"] is None
    assert result["first_hit_rank"] is None
    assert result["recall_at_10"] is None


def test_hash_ledger_uses_relative_paths_and_detects_tampering(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("original", encoding="utf-8")
    hashes = relative_hashes(tmp_path, [source])
    assert set(hashes) == {"source.txt"}
    verify_hashes(tmp_path, hashes)
    source.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        verify_hashes(tmp_path, hashes)


def test_hash_ledger_rejects_paths_outside_migrated_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        verify_hashes(tmp_path, {"../outside.txt": "irrelevant"})
