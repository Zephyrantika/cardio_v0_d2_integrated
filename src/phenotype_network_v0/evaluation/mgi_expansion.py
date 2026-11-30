"""Immutable, label-free MGI coverage expansion and independent reconstruction."""

from __future__ import annotations

from datetime import datetime, timezone
from html import unescape
import json
import logging
from pathlib import Path
import re
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.mgi_phenotypes import build_mgi_evidence, read_mgi_report
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology
from phenotype_network_v0.evaluation.cross_species_coverage import CODE_FILES as CATALOGUE_CODE

ROOT = Path(__file__).resolve().parents[3]
CANDIDATE_CODE = (
    "scripts/prepare_candidate_scope.py", "src/phenotype_network_v0/data/candidate_scope.py",
    "src/phenotype_network_v0/data/evidence_acquisition.py",
)
CODE_FILES = (
    "scripts/prepare_mgi_evidence.py",
    "src/phenotype_network_v0/data/mgi_acquisition.py",
    "src/phenotype_network_v0/data/mgi_phenotypes.py",
    "src/phenotype_network_v0/evaluation/mgi_expansion.py",
    "src/phenotype_network_v0/data/background_expansion.py",
    "src/phenotype_network_v0/data/evidence_acquisition.py",
    "src/phenotype_network_v0/data/phenotype_ontology.py",
)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _safe(root: Path, value: str | Path) -> Path:
    path = (root / str(value).replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes data root")
    return path


def _name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Unsafe run ID")
    return value


def _files(root: Path, data: Path, output: Path) -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(root).as_posix(): source_fingerprint(path)
        for folder in (data, output) for path in sorted(folder.rglob("*"))
        if path.is_file() and path != output / "manifest.json"
    }


def _check_run(
    root: Path, data: Path, output: Path, code_files: tuple[str, ...],
) -> dict[str, Any]:
    contract, manifest = _read(output / "contract.json"), _read(output / "manifest.json")
    if manifest["status"] != "complete" or set(contract["code"]) != set(code_files):
        raise ValueError("Incomplete or incompatible frozen run")
    for name, expected in contract["code"].items():
        if source_fingerprint(_safe(ROOT, name)) != expected:
            raise ValueError(f"Frozen code changed: {name}")
    for name, expected in contract["inputs"].items():
        if source_fingerprint(_safe(root, name)) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    if manifest["artifacts"] != _files(root, data, output):
        raise ValueError("Frozen artifact changed, missing or unexpected")
    return contract


def _policy(root: Path, settings: dict[str, Any]) -> dict[str, Any]:
    if set(settings) != {"catalogue_run", "candidate_run", "raw_dir", "sources"}:
        raise ValueError("Unexpected MGI settings")
    return {
        **settings, "raw_dir": _safe(root, settings["raw_dir"]).relative_to(root).as_posix(),
        "policy_version": 1,
        "source_schema": "official_eight_column_gene_phenotype_no_disease_fields",
        "orthology": "frozen_one_to_one_only", "multigene_genotypes": "reject_not_split",
        "experimental_provenance": "allele_genotype_background_composition_symbols_numeric_PubMed",
        "evidence_class": "curated_assertion_not_new_statistical_significance",
        "mp_policy": "frozen_active_or_unique_replacement;exclude_root_and_normal_subtrees",
        "edge_key": ["mp_id", "gene_id"], "weight": "binary_not_paper_or_allele_count",
        "candidate_selection": "all_fixed_candidates_including_zero_evidence",
        "impc_policy_changed": False, "evaluation_labels_read": False,
        "external_validation_read": False, "ranking_computed": False, "default_modified": False,
    }


def source_paths(root: Path, settings: dict[str, Any]) -> dict[str, Path]:
    """Validate both frozen parents and exact official, byte-frozen source receipts."""
    _policy(root, settings)
    catalogue, candidate = _name(settings["catalogue_run"]), _name(settings["candidate_run"])
    cd = _safe(root, f"data/processed/cross_species_evidence/{catalogue}")
    co = _safe(root, f"outputs/cross_species_evidence/{catalogue}")
    dd = _safe(root, f"data/processed/candidate_scope/{candidate}")
    do = _safe(root, f"outputs/candidate_scope/{candidate}")
    _check_run(root, cd, co, CATALOGUE_CODE)
    parent = _check_run(root, dd, do, CANDIDATE_CODE)
    if parent["policy"]["source_run"] != catalogue or not _read(do / "summary.json")["gate_passed"]:
        raise ValueError("Candidate identity gate or lineage mismatch")
    paths = {
        "catalogue_contract": co / "contract.json", "catalogue_manifest": co / "manifest.json",
        "candidate_contract": do / "contract.json", "candidate_manifest": do / "manifest.json",
        "candidate_summary": do / "summary.json", "candidates": dd / "candidates.parquet",
        **{name: cd / f"{name}.parquet" for name in (
            "mouse_orthologs", "mouse_mp_gene_edges", "mp_nodes", "mp_edges", "mp_replacements",
        )},
    }
    if set(settings["sources"]) != {"annotations", "documentation"}:
        raise ValueError("MGI report and contemporaneous schema documentation required")
    for kind, filename in (("annotations", "MGI_GenePheno.rpt"), ("documentation", "reports_index.html")):
        spec = settings["sources"][kind]
        expected_url = "https://www.informatics.jax.org/downloads/reports/" + (
            filename if kind == "annotations" else "index.html"
        )
        if spec["filename"] != filename or spec["url"] != expected_url:
            raise ValueError("Unexpected MGI source; disease reports are forbidden")
        path = _safe(root, Path(settings["raw_dir"]) / filename)
        receipt = Path(str(path) + ".receipt.json")
        saved, observed = _read(receipt), source_fingerprint(path)
        if (saved["specification"] != spec or saved["fingerprint"] != observed
                or not 0 < observed["bytes"] <= int(spec["maximum_bytes"])):
            raise ValueError("MGI source receipt or bytes changed")
        if kind == "annotations" and (
            saved.get("actual_url") != expected_url
            or saved.get("expected_bytes") != observed["bytes"]
            or not re.fullmatch(r'"[^"]+"', saved.get("etag", ""))
            or saved.get("completeness") != "all_exact_206_ranges_same_strong_ETag_and_final_HEAD"
        ):
            raise ValueError("MGI report transfer completeness not verified")
        paths[kind], paths[f"{kind}_receipt"] = path, receipt
    text = unescape(re.sub(r"<[^>]+>", " ", paths["documentation"].read_text(encoding="utf-8")))
    text = " ".join(text.split())
    start = text.find("Genotypes and Mammalian Phenotype Annotations for Marker Type Genes")
    excerpt = text[start:start + 800] if start >= 0 else ""
    if not all(value in excerpt for value in (
        "excluding conditional mutations", "Allele ID(s)", "PubMed ID",
        "MGI Marker Accession ID", "MGI Genotype Accession ID", "MGI_GenePheno.rpt",
    )):
        raise ValueError("Official MGI eight-column source schema not confirmed")
    return paths


def compare_edges(
    candidates: pd.DataFrame, baseline: pd.DataFrame, mgi: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Union binary pairs while separating IMPC and MGI assertion provenance."""
    keys = ["mp_id", "gene_id"]
    if (candidates.gene_id.duplicated().any() or baseline.duplicated(keys).any()
            or mgi.duplicated(keys).any()
            or not (set(baseline.gene_id) | set(mgi.gene_id)) <= set(candidates.gene_id)):
        raise ValueError("Invalid or out-of-scope comparison edges")
    union = baseline[keys + ["source_rows"]].rename(
        columns={"source_rows": "impc_source_rows"}
    ).merge(mgi[keys + ["source_rows"]].rename(columns={"source_rows": "mgi_source_rows"}),
            on=keys, how="outer", validate="1:1")
    for kind in ("impc", "mgi"):
        column = f"{kind}_source_rows"
        union[column] = union[column].map(
            lambda values: sorted(int(v) for v in values) if hasattr(values, "__iter__") else []
        )
        union[f"has_{kind}"] = union[column].map(bool)
    union["sources"] = [
        [name for name, present in (("IMPC_release_24.0", a), ("MGI_GenePheno", b)) if present]
        for a, b in zip(union.has_impc, union.has_mgi, strict=True)
    ]
    union["weight"] = 1.
    union = union.sort_values(keys).reset_index(drop=True)
    coverage = candidates[["gene_id"]].sort_values("gene_id").reset_index(drop=True)
    for name, frame in (("impc", baseline), ("mgi", mgi), ("union", union)):
        coverage[f"{name}_mp_terms"] = coverage.gene_id.map(
            frame.groupby("gene_id").mp_id.nunique()
        ).fillna(0).astype("int64")
    coverage["added_mp_terms"] = coverage.union_mp_terms - coverage.impc_mp_terms
    coverage["newly_covered"] = coverage.impc_mp_terms.eq(0) & coverage.union_mp_terms.gt(0)
    summary = {
        "candidate_genes": len(coverage), "baseline_edges": len(baseline), "mgi_edges": len(mgi),
        "union_edges": len(union), "overlapping_edges": int((union.has_impc & union.has_mgi).sum()),
        "added_edges": int((~union.has_impc).sum()),
        "baseline_connected_genes": int(coverage.impc_mp_terms.gt(0).sum()),
        "mgi_connected_genes": int(coverage.mgi_mp_terms.gt(0).sum()),
        "union_connected_genes": int(coverage.union_mp_terms.gt(0).sum()),
        "newly_covered_genes": int(coverage.newly_covered.sum()),
        "genes_with_added_terms": int(coverage.added_mp_terms.gt(0).sum()),
        "remaining_zero_evidence_genes": int(coverage.union_mp_terms.eq(0).sum()),
        "baseline_mp_terms": int(baseline.mp_id.nunique()), "mgi_mp_terms": int(mgi.mp_id.nunique()),
        "union_mp_terms": int(union.mp_id.nunique()),
        "baseline_edges_removed": 0, "unresolved_identifiers": 0,
    }
    return union, coverage, summary


def collect(
    paths: dict[str, Path], *, logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Rebuild from phenotype annotations, ontology, candidates and orthology only."""
    logger.info("mgi_phase=source_parse")
    assertions, malformed, total = read_mgi_report(paths["annotations"])
    replacements = pd.read_parquet(paths["mp_replacements"])
    mp = PhenotypeOntology(
        pd.read_parquet(paths["mp_nodes"]), pd.read_parquet(paths["mp_edges"]),
        dict(zip(replacements.original_id, replacements.replacement_id, strict=True)),
        pd.DataFrame(), {},
    )
    baseline = pd.read_parquet(paths["mouse_mp_gene_edges"])
    if (not baseline.weight.eq(1.).all() or not baseline.mp_id.isin(mp.nodes.term_id).all()):
        raise ValueError("Unexpected frozen baseline MP edges")
    candidates = pd.read_parquet(paths["candidates"])
    logger.info("mgi_phase=clean records=%d", total)
    result = build_mgi_evidence(
        assertions, pd.read_parquet(paths["mouse_orthologs"]), mp, set(candidates.gene_id),
    )
    union, coverage, comparison = compare_edges(candidates, baseline, result.edges)
    gate = bool(len(malformed) == 0 and len(result.evidence) > 0)
    summary = {
        "status": "coverage_ready_not_ranked" if gate else "coverage_requires_review",
        "gate_passed": gate,
        "source": {
            "input_records": total, "output_records": len(assertions), "removed_records": len(malformed),
            "unresolved_identifiers": len(malformed),
        },
        "cleaning": result.qc, "comparison": comparison,
        "distinct_retained_genotypes": int(result.evidence.genotype_id.nunique()),
        "evaluation_labels_read": False, "external_validation_read": False,
        "ranking_computed": False, "default_modified": False, "impc_policy_changed": False,
        "independent_validation": False,
    }
    tables = {
        "source_format_audit": malformed, "assertion_audit": result.audit,
        "mgi_assertions": result.evidence, "mgi_mp_gene_edges": result.edges,
        "baseline_mp_gene_edges": baseline, "union_mp_gene_edges": union,
        "candidate_coverage": coverage,
    }
    return tables, summary


def prepare(
    root: Path, run_id: str, settings: dict[str, Any], *, logger: logging.Logger,
) -> Path:
    """Freeze inputs and policy first, then create a new run without touching parents."""
    root, run_id = root.resolve(), _name(run_id)
    data, output = _safe(root, f"data/processed/mgi_evidence/{run_id}"), _safe(root, f"outputs/mgi_evidence/{run_id}")
    if data.exists() or output.exists():
        raise FileExistsError("MGI run exists; choose a new run ID")
    paths = source_paths(root, settings)
    contract = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": _policy(root, settings),
        "inputs": {p.relative_to(root).as_posix(): source_fingerprint(p) for p in paths.values()},
        "code": {name: source_fingerprint(ROOT / name) for name in CODE_FILES},
    }
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    _write(output / "contract.json", contract)
    tables, summary = collect(paths, logger=logger)
    for name, table in tables.items():
        table.to_parquet(data / f"{name}.parquet", index=False)
    _write(output / "summary.json", summary)
    _write(output / "manifest.json", {"status": "complete", "artifacts": _files(root, data, output)})
    logger.info("mgi_prepared gate_passed=%s comparison=%s", summary["gate_passed"], summary["comparison"])
    return output


def verify(
    root: Path, run_id: str, settings: dict[str, Any], *, logger: logging.Logger,
) -> dict[str, Any]:
    """Independently rebuild all tables, including when output hashes were rewritten."""
    root, run_id = root.resolve(), _name(run_id)
    data, output = _safe(root, f"data/processed/mgi_evidence/{run_id}"), _safe(root, f"outputs/mgi_evidence/{run_id}")
    contract = _check_run(root, data, output, CODE_FILES)
    if contract["policy"] != _policy(root, settings):
        raise ValueError("MGI frozen policy changed")
    paths = source_paths(root, settings)
    if contract["inputs"] != {p.relative_to(root).as_posix(): source_fingerprint(p) for p in paths.values()}:
        raise ValueError("MGI input allowlist changed")
    tables, summary = collect(paths, logger=logger)
    expected = {(data / f"{name}.parquet").relative_to(root).as_posix() for name in tables} | {
        (output / name).relative_to(root).as_posix() for name in ("contract.json", "summary.json")
    }
    if set(_read(output / "manifest.json")["artifacts"]) != expected:
        raise ValueError("MGI artifact allowlist changed")
    for name, table in tables.items():
        rebuilt = pa.Table.from_pandas(table, preserve_index=False)
        if not pq.read_table(data / f"{name}.parquet").equals(rebuilt, check_metadata=False):
            raise ValueError(f"MGI independent reconstruction differs: {name}")
    if _read(output / "summary.json") != summary:
        raise ValueError("MGI independent summary reconstruction differs")
    logger.info("mgi_verified gate_passed=%s", summary["gate_passed"])
    return {"status": "passed", "gate_passed": summary["gate_passed"],
            **summary["comparison"], "ranking_computed": False}
