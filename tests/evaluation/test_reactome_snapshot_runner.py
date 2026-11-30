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
RUNNER = runpy.run_path(str(ROOT / "scripts/prepare_reactome_snapshot.py"))
LOGGER = logging.getLogger(__name__)


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def save_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def freeze(root: Path, data: Path, output: Path, code, inputs: list[Path], policy: dict) -> None:
    save_json(output / "contract.json", {
        "code": {name: source_fingerprint(ROOT / name) for name in code},
        "inputs": {path.relative_to(root).as_posix(): source_fingerprint(path) for path in inputs},
        "policy": policy,
    })
    save_json(output / "manifest.json", {
        "status": "complete", "artifacts": {
            path.relative_to(root).as_posix(): source_fingerprint(path)
            for folder in (data, output) for path in folder.rglob("*") if path.is_file()
        },
    })


def project(root: Path) -> dict:
    catalogue = pd.DataFrame([
        ["1", "A", "protein-coding", "9606", 1], ["2", "B", "ncRNA", "9606", 2],
        ["3", "C", "biological-region", "9606", 3], ["4", "D", "pseudo", "9606", 4],
        ["5", "E", "protein-coding", "9606", 5],
    ], columns=["gene_id", "gene_symbol", "type_of_gene", "tax_id", "source_row"])
    catalogue["in_legacy_candidates"] = catalogue.gene_id.eq("1")
    catalogue["candidate_source"] = "NCBI_gene_info_taxon_9606_all_valid_gene_types"
    cat_data = root / "data/processed/cross_species_evidence/catalogue"
    cat_out = root / "outputs/cross_species_evidence/catalogue"
    save_table(cat_data / "candidates.parquet", catalogue)
    history = root / "data/raw/history.txt"
    history.parent.mkdir(parents=True)
    history.write_text("#tax_id\tGeneID\tDiscontinued_GeneID\n9606\t1\t10\n10090\t8\t80\n", encoding="utf-8")
    freeze(root, cat_data, cat_out, RUNNER["CATALOGUE_CODE"], [history], {})
    raw_dir = root / "data/raw/new_reactome"
    raw_dir.mkdir(parents=True)
    text = (
        "1\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n"
        "90\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n"
        "10\tR-HSA-1\turl\tImmune\tIEA\tHomo sapiens\n"
        "2\tR-HSA-2\turl\tLipid\tTAS\tHomo sapiens\n"
        "3\tR-HSA-2\turl\tLipid\tTAS\tHomo sapiens\n"
        "4\tR-HSA-3\turl\tOther\tTAS\tHomo sapiens\n"
    )
    texts = {
        "gene_pathway": text,
        "metadata": "R-HSA-1\tImmune system\tHomo sapiens\nR-HSA-2\tLipid metabolism\tHomo sapiens\n"
                    "R-HSA-3\tOther\tHomo sapiens\n",
        "hierarchy": "R-HSA-1\tR-HSA-2\n",
    }
    sources = {}
    for kind, content in texts.items():
        path = raw_dir / f"{kind}.txt"
        path.write_text(content, encoding="utf-8", newline="\n")
        sources[kind] = {
            "filename": path.name, "url": f"https://example.org/97/{kind}.txt",
            "expected_bytes": path.stat().st_size, "maximum_bytes": 10000,
        }
        save_json(Path(str(path) + ".receipt.json"), {
            "specification": sources[kind], "fingerprint": source_fingerprint(path),
        })
    legacy_dir = root / "data/raw/legacy_reactome"
    legacy_dir.mkdir(parents=True)
    legacy_raw = legacy_dir / "gene.txt"
    # Make the old bytes an exact incomplete prefix of the full transfer.
    legacy_raw.write_text(text[:text.index("2\tR-HSA-2") + 15], encoding="utf-8", newline="\n")
    old_meta, old_hierarchy = legacy_dir / "metadata.txt", legacy_dir / "hierarchy.txt"
    shutil.copyfile(raw_dir / "metadata.txt", old_meta)
    shutil.copyfile(raw_dir / "hierarchy.txt", old_hierarchy)
    old_processed = root / "data/processed/reactome_gene_pathway.parquet"
    save_table(old_processed, pd.DataFrame([["1", "R-HSA-1"], ["90", "R-HSA-1"]],
                                          columns=["gene_id", "pathway_id"]))
    scope_data = root / "data/processed/candidate_scope/candidate"
    scope_out = root / "outputs/candidate_scope/candidate"
    candidates = catalogue.loc[catalogue.gene_id.ne("3")].copy().reset_index(drop=True)
    candidates["in_matched_legacy_scope"] = candidates.gene_id.eq("1")
    save_table(scope_data / "candidates.parquet", candidates)
    save_table(scope_data / "gene_metadata.parquet",
               pd.DataFrame({"original_gene_id": ["90"], "tax_id": ["123"]}))
    save_json(scope_out / "summary.json", {"gate_passed": True})
    freeze(root, scope_data, scope_out, RUNNER["CANDIDATE_CODE"],
           [cat_data / "candidates.parquet", legacy_raw, old_processed], {"source_run": "catalogue"})
    return {
        "candidate_run": "candidate", "catalogue_run": "catalogue", "version": "97",
        "raw_dir": raw_dir, "gene_history_file": history, "legacy_gene_pathway_file": legacy_raw,
        "legacy_metadata_file": old_meta, "legacy_hierarchy_file": old_hierarchy,
        "legacy_processed_file": old_processed, "minimum_genes": 1, "maximum_genes": 500,
        "sources": sources,
    }


def test_end_to_end_without_labels_and_no_overwrite(tmp_path: Path) -> None:
    settings = project(tmp_path)
    output = RUNNER["prepare"](tmp_path, settings, "small", LOGGER)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["gate_passed"] is True
    assert summary["legacy_is_exact_prefix"] is True
    assert summary["complete"]["gene_pathway"]["malformed_records"] == 0
    assert summary["legacy_recleaned"]["gene_pathway"]["malformed_records"] == 1
    assert summary["comparison"]["main_scope"]["newly_supported"] == 2
    assert summary["evaluation_labels_read"] is False
    assert RUNNER["verify"](tmp_path, settings, "small", LOGGER) == {
        "status": "passed", "gate_passed": True, "gene_pathway_edges": 3,
        "pathways_included": 3, "ranking_computed": False,
    }
    assert not (tmp_path / "data/processed/cardiovascular_disease_genes.parquet").exists()
    with pytest.raises(FileExistsError):
        RUNNER["prepare"](tmp_path, settings, "small", LOGGER)


def test_data_root_migration_preserves_contract(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "server"
    settings = project(old)
    RUNNER["prepare"](old, settings, "small", LOGGER)
    shutil.copytree(old, new)
    for key in RUNNER["PATH_SETTINGS"]:
        settings[key] = new / settings[key].relative_to(old)
    assert RUNNER["verify"](new, settings, "small", LOGGER)["gate_passed"] is True


@pytest.mark.parametrize("kind", ["raw", "parent", "output", "unexpected", "nested_manifest", "policy"])
def test_tampering_is_rejected(tmp_path: Path, kind: str) -> None:
    settings = project(tmp_path)
    output = RUNNER["prepare"](tmp_path, settings, "small", LOGGER)
    if kind == "raw":
        (settings["raw_dir"] / "gene_pathway.txt").write_text("changed", encoding="utf-8")
    elif kind == "parent":
        settings["legacy_gene_pathway_file"].write_text("changed", encoding="utf-8")
    elif kind == "output":
        save_json(output / "summary.json", {"gate_passed": True})
    elif kind == "policy":
        settings["minimum_genes"] = 2
    elif kind == "nested_manifest":
        save_json(output / "extra/manifest.json", {})
    else:
        (output / "unexpected.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError):
        RUNNER["verify"](tmp_path, settings, "small", LOGGER)


def test_transfer_length_checked_even_with_self_consistent_receipt(tmp_path: Path) -> None:
    settings = project(tmp_path)
    path = settings["raw_dir"] / "gene_pathway.txt"
    path.write_text("short", encoding="utf-8")
    save_json(Path(str(path) + ".receipt.json"), {
        "specification": settings["sources"]["gene_pathway"], "fingerprint": source_fingerprint(path),
    })
    with pytest.raises(ValueError, match="byte count"):
        RUNNER["prepare"](tmp_path, settings, "small", LOGGER)


def test_format_error_blocks_gate_but_is_preserved(tmp_path: Path) -> None:
    settings = project(tmp_path)
    path = settings["raw_dir"] / "gene_pathway.txt"
    path.write_text(path.read_text(encoding="utf-8") + "malformed\n", encoding="utf-8", newline="\n")
    settings["sources"]["gene_pathway"]["expected_bytes"] = path.stat().st_size
    save_json(Path(str(path) + ".receipt.json"), {
        "specification": settings["sources"]["gene_pathway"], "fingerprint": source_fingerprint(path),
    })
    output = RUNNER["prepare"](tmp_path, settings, "small", LOGGER)
    assert not json.loads((output / "summary.json").read_text(encoding="utf-8"))["gate_passed"]
    assert RUNNER["verify"](tmp_path, settings, "small", LOGGER)["gate_passed"] is False
    audit = pd.read_parquet(tmp_path / "data/processed/reactome_snapshot/small/gene_pathway_format_audit.parquet")
    assert audit.iloc[0].original_fields == "malformed"


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/b"])
def test_run_names_cannot_escape(name: str) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        RUNNER["run_name"](name)
