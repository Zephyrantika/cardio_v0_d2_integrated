"""Scientific role and tamper boundaries of the three-branch execution."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cardio_mechanism_system.alternative_methods_release import read_verified_manifest, scientific_boundary, verify_branch
from cardio_mechanism_system.io import file_hash


def test_response_prediction_does_not_become_functional_or_independent_validation() -> None:
    value = scientific_boundary("regulatory", dict(status="completed", model_fitted=True))
    assert value["interpretation"] == "heldout_expression_response_development"
    assert value["independent_validation"] is False
    missing = scientific_boundary("coessential", dict(status="stopped_resource_gate"))
    assert missing["status"] == "stopped_resource_gate"
    assert "AP" not in missing


@pytest.mark.parametrize("claim", ["new_independent_validation", "mechanism_independently_validated",
                                 "independent_mechanism_validation", "new_blind_validation", "default_changed"])
def test_development_cannot_silently_promote_claims(claim: str) -> None:
    with pytest.raises(ValueError, match="stronger claims"):
        scientific_boundary("reliability", dict(status="completed", **{claim: True}))


def test_portable_seal_verification_rejects_changed_raw_response(tmp_path: Path) -> None:
    raw = tmp_path / "source.tsv"
    raw.write_text("original\n", encoding="utf-8")
    path = tmp_path / "seal.json"
    path.write_text(json.dumps(dict(status="complete", inputs={"source.tsv": file_hash(raw)}, outputs={})), encoding="utf-8")
    assert read_verified_manifest(tmp_path, path)["status"] == "complete"
    raw.write_text("altered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        read_verified_manifest(tmp_path, path)


def test_branch_summary_must_be_covered_by_original_seal(tmp_path: Path) -> None:
    folder = tmp_path / "regulatory"
    folder.mkdir()
    (folder / "summary.json").write_text('{"status":"complete"}', encoding="utf-8")
    path = folder / "completion_manifest.json"
    path.write_text(json.dumps(dict(status="complete", inputs={}, outputs={})), encoding="utf-8")
    with pytest.raises(ValueError, match="absent"):
        verify_branch(tmp_path, tmp_path, "regulatory")
    path.write_text(json.dumps(dict(status="complete", inputs={},
        outputs={"regulatory/summary.json": file_hash(folder / "summary.json")})), encoding="utf-8")
    assert verify_branch(tmp_path, tmp_path, "regulatory")["status"] == "complete"
    (folder / "summary.json").write_text('{"status":"changed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_branch(tmp_path, tmp_path, "regulatory")
