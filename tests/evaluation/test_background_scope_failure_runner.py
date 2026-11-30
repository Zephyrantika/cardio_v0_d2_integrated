"""Synthetic integration and immutability checks of the new diagnostic adapter."""

import json
import logging
from pathlib import Path
import runpy

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = runpy.run_path(str(ROOT / "scripts/diagnose_background_scope_failures.py"))
PARENT_TEST = runpy.run_path(str(ROOT / "tests/evaluation/test_background_scope_comparison.py"))


def test_diagnostic_reuses_verified_predictions_and_rejects_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = PARENT_TEST["fixture"](tmp_path, monkeypatch)
    scope = PARENT_TEST["HELPERS"]
    monkeypatch.setitem(scope, "inputs", scope["prepare"].__globals__["inputs"])
    monkeypatch.setitem(RUNNER["analyze"].__globals__, "SCOPE", scope)
    logger = logging.getLogger(__name__)
    for stage in ("prepare", "predict", "report"):
        scope[stage](settings, "source", logger)
    output = RUNNER["analyze"](settings, "source", "diagnosis", logger)
    result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert result["absolute"]["all_disease"]["diseases"] == 1
    assert result["reference_counts"]["output_records"] == 1
    assert len(pd.read_parquet(output / "positive_diagnostics.parquet")) == 2
    assert len(pd.read_parquet(output / "paired_diseases.parquet")) == 1
    assert RUNNER["verify"](settings, "source", "diagnosis")["status"] == "passed"
    with pytest.raises(FileExistsError):
        RUNNER["analyze"](settings, "source", "diagnosis", logger)
    graph = tmp_path / "data/graphs/background_scope/source/fold_0/all_disease/A_hpo_gene.npz"
    original = graph.read_bytes()
    graph.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="Artifact mismatch"):
        RUNNER["verify"](settings, "source", "diagnosis")
    graph.write_bytes(original)
    (output / "regressions.parquet").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="Artifact mismatch"):
        RUNNER["verify"](settings, "source", "diagnosis")


def test_labels_are_not_parsed_when_parent_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed(*args):
        raise ValueError("source not verified")

    def forbidden(*args, **kwargs):
        raise AssertionError("parsed data before source verification")

    monkeypatch.setitem(RUNNER["analyze"].__globals__, "verify_source", failed)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    with pytest.raises(ValueError, match="not verified"):
        RUNNER["analyze"]({"data_root": tmp_path}, "source", "new", logging.getLogger(__name__))
    assert not (tmp_path / "outputs/background_scope_diagnostics/new").exists()


def test_destination_rejects_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        RUNNER["destination"](tmp_path, "../raw")
