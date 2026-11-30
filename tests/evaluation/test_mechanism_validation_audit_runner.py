"""Offline replay, safe paths and tamper rejection for the review package."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from cardio_mechanism_system.io import write_json
from test_mechanism_validation_audit import inputs, stability_fixture


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "mechanism_validation_runner", ROOT / "scripts/audit_mechanism_validation.py",
)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


@pytest.fixture
def miniature(inputs: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    archive, _, legacy, catalogue, ranking, proposals, sources = inputs
    settings = {"core_frequency": .8, "p_threshold": 5e-8}
    paths = {"raw_gwas": archive}
    modules, runs = stability_fixture()
    all_tables = {
        "modules": modules, "stability_runs": runs, "primary_ranking": ranking,
        "quarantined_gwas_records": legacy, "candidates": catalogue,
        "gwas_mapping_proposals": proposals, "source_registry": sources,
        "legacy_symbols": pd.DataFrame({
            "gene_id": ["1"], "gene_symbol": ["A"], "ambiguous_symbol": [False],
        }),
        "node_labels": pd.DataFrame({
            "node_id": ["1", "2"], "node_type": ["gene"] * 2, "node_name": ["A", "B"],
        }),
    }
    for key, table in all_tables.items():
        paths[key] = tmp_path / f"{key}.parquet"
        table.to_parquet(paths[key], index=False)
    config = tmp_path / "settings.yaml"
    config.write_text("schema_version: 1\n", encoding="utf-8")
    monkeypatch.setattr(RUNNER, "source_paths", lambda *args: paths.copy())
    original_read = pd.read_parquet

    def guarded_read(path: Path, *args: object, **kwargs: object) -> pd.DataFrame:
        assert "cardiovascular_disease_genes" not in str(path)
        assert "independent_table" not in str(path)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded_read)
    return tmp_path, settings, config


def test_fully_offline_build_replay_and_no_overwrite(miniature: tuple) -> None:
    root, settings, config = miniature
    summary = RUNNER.build(root, settings, config, "tiny")
    verified = RUNNER.verify(root, "tiny")
    assert verified["all_tables_recomputed"]
    assert not verified["independent_validation_approved"]
    assert summary["traits"]["exact"]["legacy_retraced_raw_rows"] == 1
    assert summary["approved_independent_evidence_count"] == 0
    data, output = RUNNER.folders(root, "tiny")
    assert pd.read_parquet(data / "ignored_stability_runs.parquet").shape[0] == 1
    assert "不是新的盲态验证" in (output / "REPORT.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        RUNNER.build(root, settings, config, "tiny")


@pytest.mark.parametrize("target", ["input", "output", "contract"])
def test_tampering_rejected(miniature: tuple, target: str) -> None:
    root, settings, config = miniature
    RUNNER.build(root, settings, config, "tiny")
    data, output = RUNNER.folders(root, "tiny")
    path = {
        "input": root / "gwas.zip", "output": data / "raw_target_gwas.parquet",
        "contract": output / "contract.json",
    }[target]
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        RUNNER.verify(root, "tiny")


@pytest.mark.parametrize("value", ["..", "../outside", "a/b", "a\\b", "last."])
def test_unsafe_run_ids_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValueError):
        RUNNER.folders(tmp_path, value)


@pytest.mark.parametrize("value", ["../raw", "C:/raw", "D:\\raw"])
def test_portability_paths_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValueError):
        RUNNER.safe_path(tmp_path, value)


def test_only_verified_unapproved_parent_is_accepted(tmp_path: Path) -> None:
    settings = {
        "mechanism_run": "model", "candidate_run": "catalog", "case_run": "case",
        "arm": "complete", "query_id": "query", "raw_gwas": "gwas.zip",
    }
    for relative, value in {
        "outputs/mechanism_background/model/manifest.json": {"status": "complete"},
        "outputs/candidate_scope/catalog/manifest.json": {"status": "complete"},
        "outputs/cases/coronary_case_packets/case/manifest.json": {"independent_validation_approved_count": 0},
        "outputs/mechanism_background/model/verification.json": {"status": "not_verified"},
    }.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)
    with pytest.raises(ValueError, match="verified predictions"):
        RUNNER.source_paths(tmp_path, settings)
