"""Repair the archived Reactome snapshot without replacing historical graph inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any

import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.evidence_acquisition import acquire_sources
from phenotype_network_v0.data.gene_catalog import read_human_gene_table
from phenotype_network_v0.data.reactome_snapshot import clean_reactome_snapshot, compare_pathway_edges
from phenotype_network_v0.evaluation.cross_species_coverage import CODE_FILES as CATALOGUE_CODE
from phenotype_network_v0.logging_utils import configure_logging

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_CODE = (
    "scripts/prepare_candidate_scope.py", "src/phenotype_network_v0/data/candidate_scope.py",
    "src/phenotype_network_v0/data/evidence_acquisition.py",
)
CODE_FILES = (
    "scripts/prepare_reactome_snapshot.py", "src/phenotype_network_v0/data/reactome_snapshot.py",
    "src/phenotype_network_v0/data/evidence_acquisition.py", "src/phenotype_network_v0/data/gene_catalog.py",
    "src/phenotype_network_v0/data/reactome_parser.py", "src/phenotype_network_v0/data/background_expansion.py",
)
PATH_SETTINGS = (
    "raw_dir", "gene_history_file", "legacy_gene_pathway_file", "legacy_metadata_file",
    "legacy_hierarchy_file", "legacy_processed_file",
)


def read_json(path: Path) -> dict[str, Any]:
    """Read metadata without changing its bytes."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Create metadata exclusively, including failed-run evidence."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def safe(root: Path, value: str | Path) -> Path:
    """Keep contracts portable and reject escaping paths."""
    path = (root / str(value).replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes data root")
    return path


def run_name(value: str) -> str:
    """Reject traversal and absolute experiment identifiers."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Unsafe run ID")
    return value


def check_frozen_run(
    root: Path, data: Path, output: Path, code_files: tuple[str, ...],
) -> dict[str, Any]:
    """Check a complete frozen parent, not just the files selected downstream."""
    contract, manifest = read_json(output / "contract.json"), read_json(output / "manifest.json")
    if manifest["status"] != "complete" or set(contract["code"]) != set(code_files):
        raise ValueError("Incomplete or incompatible parent")
    for name, expected in contract["code"].items():
        if source_fingerprint(safe(ROOT, name)) != expected:
            raise ValueError("Parent code changed")
    for name, expected in contract["inputs"].items():
        if source_fingerprint(safe(root, name)) != expected:
            raise ValueError(f"Parent input changed: {name}")
    for name, expected in manifest["artifacts"].items():
        path = safe(root, name)
        if not (path.is_relative_to(data) or path.is_relative_to(output)):
            raise ValueError("Parent artifact outside its run")
        if source_fingerprint(path) != expected:
            raise ValueError(f"Parent artifact changed: {name}")
    actual = {path.relative_to(root).as_posix() for folder in (data, output)
              for path in folder.rglob("*") if path.is_file() and path != output / "manifest.json"}
    if actual != set(manifest["artifacts"]):
        raise ValueError("Unexpected or missing parent artifacts")
    return contract


def source_paths(root: Path, settings: dict[str, Any]) -> dict[str, Path]:
    """Only identity, Reactome and frozen candidate sources are opened."""
    candidate_run, catalogue_run = run_name(settings["candidate_run"]), run_name(settings["catalogue_run"])
    candidate_data = root / "data/processed/candidate_scope" / candidate_run
    candidate_output = root / "outputs/candidate_scope" / candidate_run
    catalogue_data = root / "data/processed/cross_species_evidence" / catalogue_run
    catalogue_output = root / "outputs/cross_species_evidence" / catalogue_run
    parent = check_frozen_run(root, candidate_data, candidate_output, CANDIDATE_CODE)
    catalogue_parent = check_frozen_run(root, catalogue_data, catalogue_output, CATALOGUE_CODE)
    if parent["policy"]["source_run"] != catalogue_run or not read_json(candidate_output / "summary.json")["gate_passed"]:
        raise ValueError("Candidate identity gate or lineage mismatch")
    paths = {
        "candidate_contract": candidate_output / "contract.json",
        "candidate_manifest": candidate_output / "manifest.json",
        "candidate_summary": candidate_output / "summary.json",
        "catalogue_contract": catalogue_output / "contract.json",
        "catalogue_manifest": catalogue_output / "manifest.json",
        "catalogue": catalogue_data / "candidates.parquet",
        "candidates": candidate_data / "candidates.parquet",
        "known_metadata": candidate_data / "gene_metadata.parquet",
        **{key: safe(root, settings[key]) for key in PATH_SETTINGS if key != "raw_dir"},
    }
    # Reject switching the catalogue, historical comparison or human history silently.
    expected_parent_inputs = ("catalogue", "legacy_gene_pathway_file", "legacy_processed_file")
    for key in expected_parent_inputs:
        relative = paths[key].relative_to(root).as_posix()
        if relative not in parent["inputs"] or source_fingerprint(paths[key]) != parent["inputs"][relative]:
            raise ValueError(f"Unfrozen candidate-parent input: {key}")
    relative = paths["gene_history_file"].relative_to(root).as_posix()
    if relative not in catalogue_parent["inputs"]:
        raise ValueError("Gene history not frozen by catalogue parent")
    if str(settings["version"]) != "97":
        raise ValueError("This is a same-release v97 repair, not a version upgrade")
    for kind, specification in settings["sources"].items():
        filename = specification["filename"]
        if kind not in {"gene_pathway", "metadata", "hierarchy"} or Path(filename).name != filename:
            raise ValueError("Unexpected source kind or filename")
        path = safe(root, Path(settings["raw_dir"]) / filename)
        receipt = Path(str(path) + ".receipt.json")
        saved, observed = read_json(receipt), source_fingerprint(path)
        if saved["specification"] != specification or saved["fingerprint"] != observed:
            raise ValueError("Frozen Reactome acquisition changed")
        if observed["bytes"] != specification["expected_bytes"]:
            raise ValueError("Incomplete Reactome transfer: byte count mismatch")
        if specification.get("sha256") and observed["sha256"] != specification["sha256"]:
            raise ValueError("Pinned Reactome checksum mismatch")
        paths[f"new_{kind}"], paths[f"new_{kind}_receipt"] = path, receipt
    if set(settings["sources"]) != {"gene_pathway", "metadata", "hierarchy"}:
        raise ValueError("Three Reactome source tables are required")
    return paths


def policy(root: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Freeze the full cleaning policy before any evaluation labels or model output."""
    return {
        **{key: value for key, value in settings.items() if key not in PATH_SETTINGS},
        **{key: safe(root, settings[key]).relative_to(root).as_posix() for key in PATH_SETTINGS},
        "policy_version": 1, "human_entity_identity": "frozen_current_catalogue_or_unique_human_history",
        "unresolved_identity": "quarantine_and_audit; never infer human from pathway species",
        "canonical_edge_key": ["gene_id", "pathway_id"], "evidence_codes": "preserved_as_sorted_list",
        "pathway_size": "unique_canonical_genes_in_fixed_candidate_scope",
        "edge_weight": "1/sqrt(pathway_gene_count)",
        "evaluation_labels_read": False, "external_validation_read": False,
        "ranking_computed": False, "default_modified": False,
    }


def prefix_matches(complete: Path, legacy: Path) -> bool:
    """Determine whether the old bytes are exactly an incomplete prefix, not a new release."""
    length = legacy.stat().st_size
    if complete.stat().st_size < length:
        return False
    digest = hashlib.sha256()
    with complete.open("rb") as stream:
        remaining = length
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest() == source_fingerprint(legacy)["sha256"]


def collect(
    root: Path, settings: dict[str, Any], paths: dict[str, Path], logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Reclean both snapshots under one identity policy, without constructing a graph."""
    logger.info("reactome_phase=human_history")
    history, history_audit, history_qc = read_human_gene_table(
        paths["gene_history_file"], required={"tax_id", "GeneID", "Discontinued_GeneID"},
    )
    catalogue, candidates = pd.read_parquet(paths["catalogue"]), pd.read_parquet(paths["candidates"])
    known = pd.read_parquet(paths["known_metadata"])
    nonhuman = set(known.loc[known.tax_id.ne("9606"), "original_gene_id"])
    arguments = {
        "catalogue": catalogue, "candidates": candidates, "history": history,
        "known_nonhuman_ids": nonhuman, "minimum_genes": int(settings["minimum_genes"]),
        "maximum_genes": int(settings["maximum_genes"]), "version": str(settings["version"]),
    }
    logger.info("reactome_phase=complete_snapshot")
    complete = clean_reactome_snapshot(
        paths["new_gene_pathway"], paths["new_metadata"], paths["new_hierarchy"], **arguments,
    )
    logger.info("reactome_phase=legacy_same_policy")
    legacy = clean_reactome_snapshot(
        paths["legacy_gene_pathway_file"], paths["legacy_metadata_file"], paths["legacy_hierarchy_file"],
        **arguments,
    )
    changes, coverage, comparison = compare_pathway_edges(
        pd.read_parquet(paths["legacy_processed_file"]), legacy.tables["gene_pathway"],
        complete.tables["gene_pathway"], candidates,
    )
    same_auxiliary = all(
        source_fingerprint(paths[f"new_{kind}"])["sha256"]
        == source_fingerprint(paths[f"legacy_{kind}_file"])["sha256"]
        for kind in ("metadata", "hierarchy")
    )
    prefix = prefix_matches(paths["new_gene_pathway"], paths["legacy_gene_pathway_file"])
    passed = bool(
        complete.qc["schema_gate_passed"] and complete.qc["all_retained_genes_in_candidate_scope"]
        and complete.qc["canonical_edges_unique"] and same_auxiliary and prefix
        and history_qc["malformed_records"] == 0
    )
    tables = {
        **complete.tables,
        **{f"legacy_recleaned_{name}": table for name, table in legacy.tables.items()},
        "gene_history_source_audit": history_audit, "edge_changes": changes, "candidate_coverage": coverage,
    }
    summary = {
        "status": "snapshot_ready_not_ranked" if passed else "snapshot_needs_review", "gate_passed": passed,
        "version": str(settings["version"]), "complete": complete.qc, "legacy_recleaned": legacy.qc,
        "comparison": comparison, "gene_history_source": history_qc,
        "same_release_auxiliary_files_identical": same_auxiliary, "legacy_is_exact_prefix": prefix,
        "additional_source_bytes": paths["new_gene_pathway"].stat().st_size - paths["legacy_gene_pathway_file"].stat().st_size,
        "source_completeness_basis": "pinned_HTTP_byte_count_and_full_TSV_schema; no_publisher_SHA_for_mapping",
        "evaluation_labels_read": False, "external_validation_read": False,
        "ranking_computed": False, "default_modified": False,
    }
    return tables, summary


def prepare(root: Path, settings: dict[str, Any], run_id: str, logger: logging.Logger) -> Path:
    """Write a new frozen experiment only; never use the historical output locations."""
    run_id = run_name(run_id)
    data, output = root / "data/processed/reactome_snapshot" / run_id, root / "outputs/reactome_snapshot" / run_id
    if data.exists() or output.exists():
        raise FileExistsError("Reactome snapshot run exists; choose a new run ID")
    paths = source_paths(root, settings)
    contract = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": policy(root, settings),
        "inputs": {path.relative_to(root).as_posix(): source_fingerprint(path) for path in paths.values()},
        "code": {name: source_fingerprint(ROOT / name) for name in CODE_FILES},
    }
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", contract)
    tables, summary = collect(root, settings, paths, logger)
    for name, table in tables.items():
        table.to_parquet(data / f"{name}.parquet", index=False)
    write_json(output / "summary.json", summary)
    write_json(output / "manifest.json", {
        "status": "complete", "artifacts": {
            path.relative_to(root).as_posix(): source_fingerprint(path)
            for folder in (data, output) for path in sorted(folder.rglob("*")) if path.is_file()
        },
    })
    logger.info("reactome_snapshot_prepared gate_passed=%s output=%s", summary["gate_passed"], output)
    return output


def verify(root: Path, settings: dict[str, Any], run_id: str, logger: logging.Logger) -> dict[str, Any]:
    """Recompute all clean tables, source decisions, coverage and historical differences."""
    run_id = run_name(run_id)
    data, output = root / "data/processed/reactome_snapshot" / run_id, root / "outputs/reactome_snapshot" / run_id
    contract = check_frozen_run(root, data, output, CODE_FILES)
    if contract["policy"] != policy(root, settings):
        raise ValueError("Reactome cleaning policy changed")
    paths = source_paths(root, settings)
    if contract["inputs"] != {path.relative_to(root).as_posix(): source_fingerprint(path) for path in paths.values()}:
        raise ValueError("Reactome input allowlist changed")
    tables, summary = collect(root, settings, paths, logger)
    expected_files = {
        (data / f"{name}.parquet").relative_to(root).as_posix() for name in tables
    } | {(output / name).relative_to(root).as_posix() for name in ("contract.json", "summary.json")}
    manifest = read_json(output / "manifest.json")
    if set(manifest["artifacts"]) != expected_files:
        raise ValueError("Reactome artifact allowlist changed")
    for name, table in tables.items():
        pd.testing.assert_frame_equal(pd.read_parquet(data / f"{name}.parquet"), table)
    if read_json(output / "summary.json") != summary:
        raise ValueError("Reactome summary differs from recomputation")
    return {
        "status": "passed", "gate_passed": summary["gate_passed"],
        "gene_pathway_edges": len(tables["gene_pathway"]),
        "pathways_included": summary["complete"]["pathways_included"], "ranking_computed": False,
    }


def main() -> None:
    """Download, prepare or independently verify the same-release repair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reactome_snapshot.yaml")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("download", "prepare", "verify", "all"), default="all")
    parser.add_argument("--run-id", default="reactome_v97_complete_20261023_final")
    args = parser.parse_args()
    config = load_config(args.config)
    settings, root = config["reactome_snapshot"], args.data_root.resolve()
    for key in PATH_SETTINGS:
        settings[key] = safe(root, Path(settings[key]).relative_to(config["project_root"]))
    logger = configure_logging(logger_name=__name__)
    if args.stage in {"download", "all"}:
        acquire_sources(Path(settings["raw_dir"]), settings["sources"], logger=logger)
    if args.stage in {"prepare", "all"}:
        prepare(root, settings, args.run_id, logger)
    elif args.stage == "verify":
        logger.info("reactome_snapshot_verification=%s", verify(root, settings, args.run_id, logger))


if __name__ == "__main__":
    main()
