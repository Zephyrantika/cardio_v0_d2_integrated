"""Contract verification must detect modified, escaping and excluded inputs."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from cardio_mechanism_system.next_delivery import package_archive, relative_files, source_files, verify_files, verify_stage_receipt


def test_manifest_detects_tampering_and_path_escape(tmp_path: Path) -> None:
    item = tmp_path / "source.py"
    item.write_text("x = 1\n", encoding="utf-8")
    hashes = relative_files(tmp_path, [item])
    verify_files(tmp_path, hashes)
    item.write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_files(tmp_path, hashes)
    with pytest.raises(ValueError):
        verify_files(tmp_path, {"../outside": "not_a_hash"})


def test_archive_records_scope_and_separate_external_requirements(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text("x = 1\n", encoding="utf-8")
    output = tmp_path / "server.zip"
    receipt = package_archive(tmp_path, output, relative_files(tmp_path, [source]), scope="research_results",
        external_requirements={"data/raw/source.tsv": "separate_source_hash"})
    assert receipt["zip_crc_and_all_member_hashes_verified"]
    with zipfile.ZipFile(output) as archive:
        manifest = json.loads(archive.read("bundle_manifest.json"))
        assert not manifest["all_registered_inputs_included"]
        assert not manifest["linux_execution_verified"]
        assert "data/raw/source.tsv" not in archive.namelist()
    with pytest.raises(FileExistsError):
        package_archive(tmp_path, output, {}, scope="research_results")


def test_raw_files_never_accidentally_bundled(tmp_path: Path) -> None:
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    file = raw / "private_database.tsv"
    file.write_text("source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Raw sources"):
        package_archive(tmp_path, tmp_path / "server.zip", relative_files(tmp_path, [file]), scope="inference")


def test_stage_receipts_bind_prior_validation_to_exact_inputs(tmp_path: Path) -> None:
    source = tmp_path / "implementation.py"
    result = tmp_path / "result.json"
    source.write_text("x = 1\n", encoding="utf-8")
    result.write_text("{}", encoding="utf-8")
    receipt = dict(inputs=relative_files(tmp_path, [source]), outputs=relative_files(tmp_path, [result]))
    verify_stage_receipt(tmp_path, receipt)
    source.write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        verify_stage_receipt(tmp_path, receipt)
    with pytest.raises(ValueError, match="inputs"):
        verify_stage_receipt(tmp_path, dict(outputs=receipt["outputs"]))


def test_source_delivery_includes_small_ontology_fixtures(tmp_path: Path) -> None:
    fixture = tmp_path / "tests/fixtures/hpo_small.obo"
    fixture.parent.mkdir(parents=True)
    fixture.write_text("format-version: 1.2\n", encoding="utf-8")
    raw = tmp_path / "data/raw/large.obo"
    raw.parent.mkdir(parents=True)
    raw.write_text("not a fixture", encoding="utf-8")
    assert source_files(tmp_path) == [fixture]
