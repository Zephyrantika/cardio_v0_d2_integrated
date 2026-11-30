from __future__ import annotations

import json
import logging
from pathlib import Path
import runpy
import shutil

import pandas as pd
import pytest

from phenotype_network_v0.data.background_expansion import source_fingerprint

ROOT = Path(__file__).resolve().parents[2]
RUNNER = runpy.run_path(str(ROOT / "scripts/prepare_candidate_scope.py"))


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def save_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def project(root: Path) -> dict:
    data = root / "data/processed/cross_species_evidence/source"
    output = root / "outputs/cross_species_evidence/source"
    catalogue = pd.DataFrame([
        ["1", "A", "protein-coding", "9606"], ["2", "B", "ncRNA", "9606"],
        ["3", "C", "biological-region", "9606"], ["4", "D", "pseudo", "9606"],
    ], columns=["gene_id", "gene_symbol", "type_of_gene", "tax_id"])
    mapping = pd.DataFrame([
        ["1", "1", "current_identifier", True, True],
        ["10", "1", "unique_history_replacement", True, True],
        ["2", "2", "current_identifier", True, True],
        ["90", None, "absent_from_human_catalogue_and_history", False, True],
    ], columns=["original_gene_id", "gene_id", "decision", "retained", "legacy_candidate"])
    save_table(data / "candidates.parquet", catalogue)
    save_table(data / "gene_id_decisions.parquet", mapping)
    save_table(data / "mouse_mp_gene_edges.parquet", pd.DataFrame({"mp_id": ["MP:1"], "gene_id": ["1"]}))
    legacy = root / "data/folds/candidate_gene_universe.parquet"
    save_table(legacy, pd.DataFrame({"gene_id": ["1", "10", "2", "90"]}))
    save_json(output / "contract.json", {
        "code": {name: source_fingerprint(ROOT / name) for name in RUNNER["PARENT_CODE"]},
        "inputs": {legacy.relative_to(root).as_posix(): source_fingerprint(legacy)},
    })
    save_json(output / "manifest.json", {"status": "complete", "artifacts": {
        path.relative_to(root).as_posix(): source_fingerprint(path)
        for folder in (data, output) for path in folder.rglob("*") if path.is_file()
    }})
    raw = root / "data/raw/reactome/source.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("90\tR-HSA-1\turl\tInfection\tTAS\tHomo sapiens\n", encoding="utf-8")
    processed = root / "data/processed/reactome.parquet"
    save_table(processed, pd.DataFrame([["90", "R-HSA-1", "TAS"]],
                                      columns=["gene_id", "pathway_id", "evidence_code"]))
    qc = root / "outputs/qc/reactome.json"
    save_json(qc, {"sources": {"gene_pathway": source_fingerprint(raw)}})
    settings = {
        "source_run": "source", "raw_dir": root / "data/raw/candidate_scope",
        "reactome_file": raw, "reactome_processed_file": processed, "reactome_qc_file": qc,
        "metadata_batch_size": 50, "included_gene_types": ["protein-coding", "ncRNA", "pseudo"],
        "excluded_gene_types": ["biological-region"],
    }
    paths = RUNNER["parent_inputs"](root, settings)
    specs, _ = RUNNER["metadata_specs"](paths, batch_size=50)
    for spec in specs.values():
        path = settings["raw_dir"] / spec["filename"]
        save_json(path, {"result": {"uids": ["90"], "90": {
            "uid": "90", "name": "V", "organism": {"taxid": 123, "scientificname": "Virus"},
        }}})
        save_json(Path(str(path) + ".receipt.json"), {
            "specification": spec, "fingerprint": source_fingerprint(path),
        })
    return settings


def test_end_to_end_without_disease_labels_and_no_overwrite(tmp_path: Path) -> None:
    settings = project(tmp_path)
    RUNNER["prepare"](tmp_path, settings, "small", logging.getLogger(__name__))
    checked = RUNNER["verify"](tmp_path, settings, "small")
    assert checked == {
        "status": "passed", "gate_passed": True, "candidates": 3,
        "protein_coding_candidates": 1, "unresolved_legacy": 0, "ranking_computed": False,
    }
    assert not (tmp_path / "data/processed/cardiovascular_disease_genes.parquet").exists()
    with pytest.raises(FileExistsError):
        RUNNER["prepare"](tmp_path, settings, "small", logging.getLogger(__name__))


def test_portable_data_root_does_not_require_editing_contracts(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "server"
    settings = project(old)
    RUNNER["prepare"](old, settings, "small", logging.getLogger(__name__))
    shutil.copytree(old, new)
    for key in ("raw_dir", "reactome_file", "reactome_processed_file", "reactome_qc_file"):
        settings[key] = new / settings[key].relative_to(old)
    assert RUNNER["verify"](new, settings, "small")["status"] == "passed"


@pytest.mark.parametrize("requested", [True, False])
def test_malformed_reactome_is_audited_and_only_target_rows_block_identity_gate(
    tmp_path: Path, requested: bool,
) -> None:
    settings = project(tmp_path)
    raw = settings["reactome_file"]
    original = raw.read_text(encoding="utf-8")
    raw.write_text(original + ("90" if requested else "1") + "\ttruncated\n", encoding="utf-8")
    save_json(settings["reactome_qc_file"], {"sources": {"gene_pathway": source_fingerprint(raw)}})
    output = RUNNER["prepare"](tmp_path, settings, "small", logging.getLogger(__name__))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["gate_passed"] is (not requested)
    assert summary["reactome_trace"]["malformed_records"] == 1
    assert summary["reactome_trace"]["malformed_requested_records"] == int(requested)
    assert summary["reactome_full_source_certified"] is False
    assert summary["reactome_malformed_source_requires_review"] is True
    audit = pd.read_parquet(tmp_path / "data/processed/candidate_scope/small/reactome_trace_audit.parquet")
    assert audit.iloc[0].original_fields == ("90" if requested else "1") + "\ttruncated"


@pytest.mark.parametrize("kind", ["human_conflict", "missing_response"])
def test_unresolved_identity_blocks_gate_without_reading_disease_labels(tmp_path: Path, kind: str) -> None:
    settings = project(tmp_path)
    path = settings["raw_dir"] / "ncbi_gene_metadata_batch_000.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if kind == "human_conflict":
        payload["result"]["90"]["organism"] = {"taxid": 9606, "scientificname": "Homo sapiens"}
    else:
        payload["result"] = {"uids": []}
    save_json(path, payload)
    receipt = Path(str(path) + ".receipt.json")
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    saved["fingerprint"] = source_fingerprint(path)
    save_json(receipt, saved)
    output = RUNNER["prepare"](tmp_path, settings, "small", logging.getLogger(__name__))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["gate_passed"] is False
    assert summary["legacy"]["unresolved_identifiers"] == 1
    assert summary["evaluation_labels_read"] is False
    assert RUNNER["verify"](tmp_path, settings, "small")["gate_passed"] is False


@pytest.mark.parametrize("kind", ["input", "output", "unexpected_output"])
def test_tampering_is_rejected(tmp_path: Path, kind: str) -> None:
    settings = project(tmp_path)
    RUNNER["prepare"](tmp_path, settings, "small", logging.getLogger(__name__))
    if kind == "input":
        settings["reactome_file"].write_text("changed", encoding="utf-8")
    elif kind == "output":
        save_table(tmp_path / "data/processed/candidate_scope/small/candidates.parquet",
                   pd.DataFrame({"gene_id": ["wrong"]}))
    else:
        (tmp_path / "outputs/candidate_scope/small/extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError):
        RUNNER["verify"](tmp_path, settings, "small")


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/b"])
def test_unsafe_names_fail(name: str) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        RUNNER["checked_run"](name)
