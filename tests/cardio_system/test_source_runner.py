"""Asset verification uses only tiny synthetic archives; no network or Java."""

from __future__ import annotations

from pathlib import Path
import runpy
import json
import zipfile

import pytest

from cardio_mechanism_system.io import file_hash

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_hiphive_source_ablation.py"


def test_resource_verification_checks_archive_and_extracted_content(tmp_path: Path) -> None:
    api = runpy.run_path(str(SCRIPT))
    jar = tmp_path / "exomiser-rest-prioritiser-15.1.0.jar"
    jar.write_bytes(b"synthetic jar")
    archive_path = tmp_path / "2512_phenotype.zip"
    extracted = tmp_path / "exomiser-data/2512_phenotype/tiny.db"
    extracted.parent.mkdir(parents=True)
    extracted.write_bytes(b"tiny synthetic database")
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("2512_phenotype/tiny.db", extracted.read_bytes())
    provenance = {
        name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        for name, path in (("jar", jar), ("knowledge_base", archive_path))
    }
    result = api["verify_resources"](tmp_path, provenance)
    assert len(result["extracted_resources"]) == 1
    assert not result["endpoint_remotely_attested"]
    extracted.write_bytes(b"evil synthetic database")
    with pytest.raises(ValueError, match="CRC"):
        api["verify_resources"](tmp_path, provenance)
    jar.write_bytes(b"modified")
    with pytest.raises(ValueError, match="resource identity"):
        api["verify_resources"](tmp_path, provenance)


def test_wait_for_independent_stores_is_bounded_and_fails_on_source_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = runpy.run_path(str(SCRIPT))
    clock = [0.]
    monkeypatch.setattr(api["time"], "monotonic", lambda: clock[0])
    monkeypatch.setattr(api["time"], "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    source = tmp_path / "source"
    source.mkdir()
    sources = {"human_only": {"store": str(source)}}
    with pytest.raises(TimeoutError, match="human_only"):
        api["wait_for_stores"](sources, timeout=1, interval=.5)
    (source / "preparation_status.json").write_text(
        json.dumps({"status": "failed", "error": "synthetic failure"}), encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="synthetic failure"):
        api["wait_for_stores"](sources, timeout=1, interval=.5)
    (source / "preparation_status.json").unlink()
    (source / "manifest.json").write_text("{}", encoding="utf-8")
    (source / "scores.parquet").write_bytes(b"synthetic readiness marker")
    api["wait_for_stores"](sources, timeout=1, interval=.5)
    (source / "preparation_status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    with pytest.raises(TimeoutError, match="human_only"):
        api["wait_for_stores"](sources, timeout=1, interval=.5)
    (source / "preparation_status.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    api["wait_for_stores"](sources, timeout=1, interval=.5)
    with pytest.raises(ValueError, match="poll interval"):
        api["wait_for_stores"](sources, timeout=1, interval=61)
