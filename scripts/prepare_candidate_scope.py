"""Freeze gene-entity scope and trace legacy IDs; never open disease-gene labels."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlencode

import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.candidate_scope import (
    define_candidate_scope, parse_gene_summaries, trace_reactome_entities,
)
from phenotype_network_v0.data.evidence_acquisition import acquire_sources
from phenotype_network_v0.evaluation.cross_species_coverage import CODE_FILES as PARENT_CODE
from phenotype_network_v0.logging_utils import configure_logging

ROOT = Path(__file__).resolve().parents[1]
CODE_FILES = (
    "scripts/prepare_candidate_scope.py",
    "src/phenotype_network_v0/data/candidate_scope.py",
    "src/phenotype_network_v0/data/evidence_acquisition.py",
)


def read_json(path: Path) -> dict[str, Any]:
    """Read immutable experiment metadata."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Never truncate or replace an existing output."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def safe(root: Path, value: str | Path) -> Path:
    """Keep all data and artifact paths root-relative and portable."""
    path = (root / str(value).replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes data root")
    return path


def checked_run(value: str) -> str:
    """Reject path traversal in experiment names."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Unsafe run ID")
    return value


def parent_inputs(root: Path, settings: dict[str, Any]) -> dict[str, Path]:
    """Check the complete frozen parent and its inputs before selecting lookup IDs."""
    run = checked_run(settings["source_run"])
    data = root / "data/processed/cross_species_evidence" / run
    output = root / "outputs/cross_species_evidence" / run
    manifest, contract = read_json(output / "manifest.json"), read_json(output / "contract.json")
    if manifest["status"] != "complete" or set(contract["code"]) != set(PARENT_CODE):
        raise ValueError("Incomplete or incompatible parent experiment")
    for name, expected in contract["code"].items():
        if source_fingerprint(safe(ROOT, name)) != expected:
            raise ValueError("Parent code changed")
    for group in (manifest["artifacts"], contract["inputs"]):
        for name, expected in group.items():
            if source_fingerprint(safe(root, name)) != expected:
                raise ValueError(f"Parent source/artifact changed: {name}")
    expected_files = {
        safe(root, name) for name in manifest["artifacts"]
        if safe(root, name).is_relative_to(data) or safe(root, name).is_relative_to(output)
    }
    actual_files = {
        path.resolve() for folder in (data, output)
        for path in folder.rglob("*") if path.is_file() and path.name != "manifest.json"
    }
    if actual_files != expected_files:
        raise ValueError("Unexpected or missing parent artifacts")
    paths = {
        "parent_contract": output / "contract.json", "parent_manifest": output / "manifest.json",
        "catalogue": data / "candidates.parquet", "mapping": data / "gene_id_decisions.parquet",
        "mouse": data / "mouse_mp_gene_edges.parquet",
        "legacy": root / "data/folds/candidate_gene_universe.parquet",
        "reactome_raw": Path(settings["reactome_file"]),
        "reactome_processed": Path(settings["reactome_processed_file"]),
        "reactome_qc": Path(settings["reactome_qc_file"]),
    }
    for path in paths.values():
        safe(root, path)
    # Reactome's pathway label is not used as proof that a gene is human.
    expected = read_json(paths["reactome_qc"])["sources"]["gene_pathway"]
    observed = source_fingerprint(paths["reactome_raw"])
    if any(observed[key] != expected[key] for key in ("bytes", "sha256")):
        raise ValueError("Original Reactome source changed")
    old = pd.read_parquet(paths["legacy"]).gene_id.astype(str)
    if paths["legacy"].relative_to(root).as_posix() not in contract["inputs"]:
        raise ValueError("Original candidates not frozen by parent")
    mapping = pd.read_parquet(paths["mapping"])
    if set(old) != set(mapping.loc[mapping.legacy_candidate, "original_gene_id"]) or old.duplicated().any():
        raise ValueError("Parent and original legacy candidate scope differ")
    return paths


def metadata_specs(
    paths: dict[str, Path], *, batch_size: int,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Query only unresolved legacy IDs, never genes selected from evaluation answers."""
    if not 1 <= batch_size <= 100:
        raise ValueError("Metadata batch size must be within 1..100")
    mapping = pd.read_parquet(paths["mapping"])
    ids = sorted(mapping.loc[mapping.legacy_candidate & ~mapping.retained, "original_gene_id"], key=int)
    specs, requests = {}, {}
    for offset in range(0, len(ids), batch_size):
        batch = ids[offset:offset + batch_size]
        name = f"batch_{offset // batch_size:03d}"
        specs[name] = {
            "filename": f"ncbi_gene_metadata_{name}.json",
            "url": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urlencode({
                "db": "gene", "id": ",".join(batch), "retmode": "json", "version": "2.0",
                "tool": "phenotype-network-v0",
            }),
            "version": "rolling NCBI Gene identity lookup; frozen at acquisition",
            "maximum_bytes": 5000000,
        }
        requests[name] = batch
    return specs, requests


def policy(root: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Freeze identity rules before examining any model results."""
    return {
        "version": 1, "source_run": settings["source_run"],
        **{key: Path(settings[key]).relative_to(root).as_posix() for key in (
            "raw_dir", "reactome_file", "reactome_processed_file", "reactome_qc_file",
        )},
        "included_gene_types": sorted(settings["included_gene_types"]),
        "excluded_gene_types": sorted(settings["excluded_gene_types"]),
        "metadata_batch_size": int(settings["metadata_batch_size"]),
        "lookup_scope": "unresolved_legacy_IDs_only",
        "metadata_fields": ["uid", "name", "organism", "status", "currentid"],
        "absent_human_lookup": "quarantine; never append to frozen catalogue",
        "zero_evidence_policy": "retain all eligible candidates",
        "evaluation_labels_read": False, "external_validation_read": False,
        "ranking_computed": False, "default_modified": False,
    }


def collect(
    root: Path, settings: dict[str, Any], paths: dict[str, Path],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Path]]:
    """Recompute identity decisions and source tracing using explicit inputs only."""
    specs, requests = metadata_specs(paths, batch_size=int(settings["metadata_batch_size"]))
    batches = []
    inputs = dict(paths)
    for name, spec in specs.items():
        path = Path(settings["raw_dir"]) / spec["filename"]
        receipt = Path(str(path) + ".receipt.json")
        saved = read_json(receipt)
        if saved["specification"] != spec or saved["fingerprint"] != source_fingerprint(path):
            raise ValueError("Frozen taxonomy response changed")
        inputs[f"metadata_{name}"], inputs[f"receipt_{name}"] = path, receipt
        batches.append((path.relative_to(root).as_posix(), requests[name], read_json(path)))
    metadata, metadata_audit, metadata_qc = parse_gene_summaries(batches)
    mapping = pd.read_parquet(paths["mapping"])
    result = define_candidate_scope(
        pd.read_parquet(paths["catalogue"]), mapping, metadata,
        included_types=set(settings["included_gene_types"]), excluded_types=set(settings["excluded_gene_types"]),
    )
    requested = set(mapping.loc[mapping.legacy_candidate & ~mapping.retained, "original_gene_id"])
    trace, trace_audit, trace_qc = trace_reactome_entities(
        paths["reactome_raw"], pd.read_parquet(paths["reactome_processed"]), requested,
    )
    mouse = pd.read_parquet(paths["mouse"])
    mouse_genes = set(mouse.gene_id)
    eligible_genes = set(result.candidates.gene_id)
    tables = {
        "candidates": result.candidates, "protein_coding_candidates": result.protein_coding,
        "catalogue_decisions": result.catalogue_decisions, "legacy_decisions": result.legacy_decisions,
        "gene_metadata": metadata, "metadata_audit": metadata_audit,
        "reactome_source_trace": trace, "reactome_trace_audit": trace_audit,
        "mouse_endpoint_decisions": pd.DataFrame([{
            "gene_id": gene, "included": gene in eligible_genes,
            "reason": "included_current_human_gene" if gene in eligible_genes else "outside_candidate_scope",
        } for gene in sorted(mouse_genes, key=int)]),
    }
    passed = (
        result.qc["identity_gate_passed"] and metadata_qc["unresolved_identifiers"] == 0
        and trace_qc["unresolved_identifiers"] == 0 and trace_qc["malformed_requested_records"] == 0
        and mouse_genes <= eligible_genes
    )
    summary = {
        **result.qc, "metadata": metadata_qc, "reactome_trace": trace_qc,
        "status": "entity_scope_passed_not_ranked" if passed else "entity_scope_needs_review",
        "gate_passed": passed,
        "reactome_full_source_certified": False,
        "reactome_malformed_source_requires_review": trace_qc["malformed_records"] > 0,
        "mouse": {
            "input_records": len(mouse), "output_records": int(mouse.gene_id.isin(eligible_genes).sum()),
            "removed_records": int((~mouse.gene_id.isin(eligible_genes)).sum()),
            "unresolved_identifiers": len(mouse_genes - eligible_genes),
            "input_genes": len(mouse_genes), "retained_genes": len(mouse_genes & eligible_genes),
        },
        "ranking_computed": False, "evaluation_labels_read": False, "external_validation_read": False,
        "historical_candidate_scope_changed": True, "historical_results_reusable_as_matched_control": False,
    }
    return tables, summary, inputs


def prepare(root: Path, settings: dict[str, Any], run_id: str, logger: logging.Logger) -> Path:
    """Write a separate immutable candidate audit; leave all historical graphs intact."""
    run_id = checked_run(run_id)
    data = root / "data/processed/candidate_scope" / run_id
    output = root / "outputs/candidate_scope" / run_id
    if data.exists() or output.exists():
        raise FileExistsError("Candidate-scope run exists; verify or choose a new run ID")
    paths = parent_inputs(root, settings)
    # Freeze inputs and code before parsing or generating the decisions.
    specs, _ = metadata_specs(paths, batch_size=int(settings["metadata_batch_size"]))
    inputs = dict(paths)
    for name, spec in specs.items():
        path = Path(settings["raw_dir"]) / spec["filename"]
        inputs[f"metadata_{name}"], inputs[f"receipt_{name}"] = path, Path(str(path) + ".receipt.json")
    contract = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy(root, settings),
        "inputs": {path.relative_to(root).as_posix(): source_fingerprint(path) for path in inputs.values()},
        "code": {name: source_fingerprint(ROOT / name) for name in CODE_FILES},
    }
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", contract)
    tables, summary, _ = collect(root, settings, paths)
    for name, frame in tables.items():
        frame.to_parquet(data / f"{name}.parquet", index=False)
    write_json(output / "summary.json", summary)
    write_json(output / "manifest.json", {
        "status": "complete", "artifacts": {
            path.relative_to(root).as_posix(): source_fingerprint(path)
            for folder in (data, output) for path in sorted(folder.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
    })
    logger.info("candidate_scope_verification=%s", verify(root, settings, run_id))
    return output


def verify(root: Path, settings: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Recompute every decision/trace and reject data, policy or code drift."""
    run_id = checked_run(run_id)
    data = root / "data/processed/candidate_scope" / run_id
    output = root / "outputs/candidate_scope" / run_id
    contract, manifest = read_json(output / "contract.json"), read_json(output / "manifest.json")
    if contract["policy"] != policy(root, settings) or manifest["status"] != "complete":
        raise ValueError("Candidate-scope policy changed or run incomplete")
    if contract["code"] != {name: source_fingerprint(ROOT / name) for name in CODE_FILES}:
        raise ValueError("Candidate-scope code changed")
    for name, expected in contract["inputs"].items():
        if source_fingerprint(safe(root, name)) != expected:
            raise ValueError(f"Candidate-scope input changed: {name}")
    for name, expected in manifest["artifacts"].items():
        path = safe(root, name)
        if not (path.is_relative_to(data) or path.is_relative_to(output)) or source_fingerprint(path) != expected:
            raise ValueError(f"Candidate-scope artifact changed: {name}")
    actual = {
        path.relative_to(root).as_posix() for folder in (data, output)
        for path in folder.rglob("*") if path.is_file() and path.name != "manifest.json"
    }
    if actual != set(manifest["artifacts"]):
        raise ValueError("Unexpected or missing candidate-scope artifacts")
    paths = parent_inputs(root, settings)
    tables, summary, inputs = collect(root, settings, paths)
    if contract["inputs"] != {path.relative_to(root).as_posix(): source_fingerprint(path) for path in inputs.values()}:
        raise ValueError("Candidate-scope input allowlist changed")
    for name, expected in tables.items():
        pd.testing.assert_frame_equal(pd.read_parquet(data / f"{name}.parquet"), expected)
    if read_json(output / "summary.json") != summary:
        raise ValueError("Candidate-scope summary differs from recomputation")
    return {
        "status": "passed", "gate_passed": summary["gate_passed"],
        "candidates": len(tables["candidates"]), "protein_coding_candidates": len(tables["protein_coding_candidates"]),
        "unresolved_legacy": summary["legacy"]["unresolved_identifiers"], "ranking_computed": False,
    }


def main() -> None:
    """Acquire only identity metadata, prepare new candidate scope, or verify offline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/candidate_scope.yaml")
    parser.add_argument("--stage", choices=("download", "prepare", "verify", "all"), default="all")
    parser.add_argument("--run-id", default="candidate_scope_20261023")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.data_root.resolve()
    settings = config["candidate_scope"]
    for key in ("raw_dir", "reactome_file", "reactome_processed_file", "reactome_qc_file"):
        settings[key] = safe(root, Path(settings[key]).relative_to(config["project_root"]))
    logger = configure_logging(logger_name=__name__)
    if args.stage in {"download", "all"}:
        paths = parent_inputs(root, settings)
        specs, _ = metadata_specs(paths, batch_size=int(settings["metadata_batch_size"]))
        acquire_sources(Path(settings["raw_dir"]), specs, logger=logger)
    if args.stage in {"prepare", "all"}:
        logger.info("candidate_scope_output=%s", prepare(root, settings, args.run_id, logger))
    elif args.stage == "verify":
        logger.info("candidate_scope_verification=%s", verify(root, settings, args.run_id))


if __name__ == "__main__":
    main()
