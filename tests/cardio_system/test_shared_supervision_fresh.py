"""Fresh compatible training must retain unsupported historical candidates."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cardio_mechanism_system.shared_supervision_transfer import TransferCompatibleSharedCycle
from test_shared_supervision_cycle import _synthetic_cycle


def test_fresh_compatible_cycle_completes_without_a_preexisting_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original, _ = _synthetic_cycle(tmp_path, monkeypatch)
    candidate_path = tmp_path / "benchmark/candidates.parquet"
    candidates = pd.read_parquet(candidate_path)
    pd.concat([candidates, pd.DataFrame({"gene_id": ["404"]})], ignore_index=True).to_parquet(
        candidate_path, index=False,
    )
    cycle = TransferCompatibleSharedCycle(tmp_path, original.config_path)
    monkeypatch.setattr(cycle, "input_paths", original.input_paths)
    assert not (cycle.out / "locked_model.json").exists()
    cycle.run()
    cycle.verify()
    metrics = pd.read_parquet(cycle.proc / "retrospective_metrics.parquet")
    assert metrics.loc[metrics.candidate_scope.eq("original_16606"), "candidate_genes"].eq(7).all()
    audit = pd.read_parquet(cycle.proc / "historical_candidate_compatibility_audit.parquet")
    unsupported = audit.loc[audit.gene_id.eq("404")].iloc[0]
    assert not unsupported.in_current_graph and unsupported.score == 0
    decision = json.loads((cycle.out / "decision.json").read_text(encoding="utf-8"))
    assert decision["model_trained"] and not decision["default_changed"]
