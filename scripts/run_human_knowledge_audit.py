"""Audit matched-release human evidence and evaluate frozen disease profiles."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pronto
import pyarrow as pa
import pyarrow.parquet as pq

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import _mondo_mapping, _read_source, source_fingerprint
from phenotype_network_v0.data.human_knowledge import (
    audit_source_overlap, parse_gene_phenotypes, qualify_parent_phenotypes,
)
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.disease_profiles import DiseaseProfileIndex
from phenotype_network_v0.models.retrieval_diagnostics import GeneSemanticIndex, rank_scores
from phenotype_network_v0.models.rwr import rwr_config_hash

METHODS = ("expanded_rwr", "merged_gene_bma", "disease_bma_max")


def write_json(path: Path, value: Any) -> None:
    """Write structured metadata, never a raw resource."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def download_verified(
    url: str, destination: Path, expected_bytes: int, expected_sha256: str, *,
    temporary_root: Path, partial: Path | None = None,
) -> None:
    """Resume only in interim storage; publish a new raw file after full SHA256."""
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="human_hpo_", dir=temporary_root) as temporary:
        staged = Path(temporary) / destination.name
        with staged.open("xb") as target:
            if partial is not None:
                if partial.stat().st_size >= expected_bytes:
                    raise ValueError("Recovery seed must be an incomplete resource")
                with partial.open("rb") as source:
                    shutil.copyfileobj(source, target)
        for attempt in range(4):
            offset = staged.stat().st_size
            if offset == expected_bytes:
                break
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    status = response.status
                    if offset and status != 206:
                        raise ValueError("Server did not honor partial download range")
                    if status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected partial resource range")
                    with staged.open("ab") as target:
                        while chunk := response.read(64 * 1024):
                            target.write(chunk)
                            if target.tell() > expected_bytes:
                                raise ValueError("Downloaded resource exceeds official size")
            except (TimeoutError, ConnectionError, OSError):
                if attempt == 3:
                    raise
        identity = source_fingerprint(staged)
        if identity["sha256"] != expected_sha256 or identity["bytes"] != expected_bytes:
            raise ValueError("Downloaded resource failed SHA256/size validation")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as target, staged.open("rb") as source:
            shutil.copyfileobj(source, target)


def fetch(config: dict[str, Any], logger: logging.Logger, *, partial: Path | None = None) -> None:
    """Fetch one matched-release public asset without overwriting any raw file."""
    settings = config["human_knowledge_audit"]
    tag = str(settings["release_tag"])
    if not re.fullmatch(r"v\d{4}-\d{2}-\d{2}", tag):
        raise ValueError("Expected a fixed HPO release tag, never 'latest'")
    folder = Path(settings["raw_dir"])
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Raw snapshot exists, refusing overwrite: {folder}")
    request = urllib.request.Request(
        f"https://api.github.com/repos/obophenotype/human-phenotype-ontology/releases/tags/{tag}",
        headers={"User-Agent": "phenotype-network-v0-evidence-audit"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    assets = {asset["name"]: asset for asset in release["assets"]}
    for name, path in {
        "genes_to_disease.txt": config["hpo"]["gene_disease_file"],
        "phenotype.hpoa": config["hpo"]["annotation_file"],
    }.items():
        digest = assets[name].get("digest", "")
        if not digest.startswith("sha256:") or source_fingerprint(Path(path))["sha256"] != digest[7:]:
            raise ValueError(f"Existing source does not match specified release: {name}")
    asset = assets["genes_to_phenotype.txt"]
    digest = asset.get("digest", "")
    if not digest.startswith("sha256:") or int(asset["size"]) > 50_000_000:
        raise ValueError("Missing SHA256 or unexpected asset size")
    url = str(asset["browser_download_url"])
    if not url.startswith(
        f"https://github.com/obophenotype/human-phenotype-ontology/releases/download/{tag}/"
    ):
        raise ValueError("Unexpected download origin")
    path = folder / asset["name"]
    logger.info("Downloading matched HPO release=%s asset=%s bytes=%d", tag, path.name, asset["size"])
    download_verified(
        url, path, int(asset["size"]), digest[7:],
        temporary_root=Path(config["paths"]["interim"]) / "human_knowledge_downloads", partial=partial,
    )
    identity = source_fingerprint(path)
    if identity["sha256"] != digest[7:] or identity["bytes"] != int(asset["size"]):
        raise ValueError("Downloaded resource failed SHA256/size validation; snapshot is not usable")
    write_json(folder / "manifest.json", {
        "release_tag": tag, "release_published_at": release["published_at"],
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "source_url": url, "expected_sha256": digest[7:], "resource": identity,
        "matched_existing_resources": {
            name: source_fingerprint(Path(path)) for name, path in {
                "genes_to_disease.txt": config["hpo"]["gene_disease_file"],
                "phenotype.hpoa": config["hpo"]["annotation_file"],
            }.items()
        },
        "intended_use": "source-overlap audit; derived file is not independent evidence",
    })
    logger.info("Verified resource=%s sha256=%s", path, identity["sha256"])


def select_profile_sources(
    base_phenotypes: pd.DataFrame, base_genes: pd.DataFrame,
    source_phenotypes: pd.DataFrame, source_genes: pd.DataFrame,
    benchmark_ids: set[str], allowed: set[str], blocked: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce original expansion source selection, not a new label join."""
    if allowed & blocked:
        raise ValueError("Allowed profile diseases overlap embargo")
    result = []
    for base, source in ((base_phenotypes, source_phenotypes), (base_genes, source_genes)):
        train = base.loc[base.disease_id.isin(allowed & benchmark_ids)].copy()
        extra = source.loc[source.disease_id.isin(allowed - benchmark_ids)].copy()
        train["profile_source"] = "frozen_cardiovascular_training_processed"
        train["source_processed_row"] = train.index
        extra["profile_source"] = "frozen_all_disease_source"
        extra["source_processed_row"] = extra.index
        result.append(pd.concat([train, extra], ignore_index=True, sort=False))
    return result[0], result[1]


def audit_fold_increment(
    derived: pd.DataFrame, allowed: set[str], blocked: set[str],
    candidates: tuple[str, ...], ic: pd.DataFrame, old_edges: pd.DataFrame,
    queries: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Quantify permitted additions against frozen edges for every gene, not test positives."""
    if allowed & blocked:
        raise ValueError("Allowed diseases overlap embargo")
    ic_lookup = ic.set_index("hpo_id").ic
    decisions = derived.copy()
    decisions["decision"] = np.select(
        [decisions.evidence_decision.ne("eligible_positive_parent"),
         decisions.disease_id.isin(blocked), ~decisions.disease_id.isin(allowed),
         ~decisions.gene_id.isin(candidates), ~decisions.hpo_id.map(ic_lookup).gt(0)],
        ["rejected_parent_assertion", "embargoed_disease", "not_in_frozen_allowed_sources",
         "outside_fixed_candidates", "nonpositive_training_ic"], default="permitted",
    )
    positive = old_edges.loc[old_edges.weight.gt(0), ["gene_id", "hpo_id"]].drop_duplicates()
    decisions = decisions.merge(positive.assign(existing_positive_edge=True),
                                on=["gene_id", "hpo_id"], how="left", validate="m:1")
    decisions["existing_positive_edge"] = decisions.existing_positive_edge.eq(True)
    permitted = decisions.loc[decisions.decision.eq("permitted")]
    new_pairs = permitted.loc[~permitted.existing_positive_edge, ["gene_id", "hpo_id"]].drop_duplicates()
    query_pairs = queries.loc[queries.frequency_weight.gt(0), ["disease_id", "hpo_id"]].drop_duplicates()
    touched = new_pairs.merge(query_pairs, on="hpo_id")
    return decisions, {
        "input_records": len(derived), "output_permitted_records": len(permitted),
        "removed_records": len(derived) - len(permitted), "unresolved_identifiers": 0,
        "decision_counts": {str(key): int(count) for key, count in decisions.decision.value_counts().items()},
        "new_permitted_source_triples": int(len(permitted.loc[
            ~permitted.already_in_canonical_cross_product
        ].drop_duplicates(["disease_id", "gene_id", "hpo_id"]))),
        "new_positive_hpo_gene_pairs": len(new_pairs),
        "newly_annotated_candidates": len(set(new_pairs.gene_id) - set(positive.gene_id)),
        "query_hpo_pairs_touched_by_new_edges": len(touched[["disease_id", "hpo_id"]].drop_duplicates()),
        "candidate_query_pairs_touched": len(touched[["disease_id", "gene_id"]].drop_duplicates()),
        "forbidden_permitted_rows": int(permitted.disease_id.isin(blocked).sum()),
    }


def evaluate(
    config: dict[str, Any], destination: Path, inputs: dict[str, Path], helpers: dict[str, Any],
) -> dict[str, Any]:
    """Read reference labels only after all predictions have completion digests."""
    for fold in range(int(config["number_of_folds"])):
        folder = destination / f"fold_{fold}"
        qc = json.loads((folder / "qc.json").read_text())
        for method in METHODS[1:]:
            path = folder / method / "rankings.parquet"
            if qc["rankings"][method] != source_fingerprint(path):
                raise ValueError("Prediction digest mismatch")
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(disease): set(group.gene_id.astype(str)) for disease, group in labels.groupby("disease_id")}
    assignments = pd.read_parquet(inputs["assignments"])
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    tables = []
    for fold in range(int(config["number_of_folds"])):
        expected = helpers["read_ids"](inputs[f"fold_{fold}_test_diseases.txt"])
        old_edges = pd.read_parquet(inputs[f"fold_{fold}_phenotype_gene_edges.parquet"])
        annotated = set(old_edges.loc[old_edges.weight.gt(0)].gene_id)
        for method in METHODS:
            path = (inputs[f"fold_{fold}_expanded_rwr_rankings"] if method == "expanded_rwr"
                    else destination / f"fold_{fold}" / method / "rankings.parquet")
            ranking = pd.read_parquet(path)
            if "raw_rwr_score" in ranking:
                ranking = ranking.rename(columns={"raw_rwr_score": "score"})
            rows, _ = helpers["evaluate_rankings"](ranking, expected, candidates, known, annotated)
            rows = rows.merge(assignments[["disease_id", "disease_family_id"]],
                              on="disease_id", validate="1:1")
            rows["method"], rows["fold"] = method, fold
            tables.append(rows)
    metrics = pd.concat(tables, ignore_index=True)
    if metrics.duplicated(["method", "disease_id"]).any():
        raise ValueError("Repeated test query")
    metrics.to_parquet(destination / "per_disease_metrics.parquet", index=False)
    per_fold = pd.DataFrame([
        {"method": method, "fold": int(fold), **helpers["aggregate"](group)}
        for (method, fold), group in metrics.groupby(["method", "fold"])
    ])
    per_fold.to_parquet(destination / "per_fold_metrics.parquet", index=False)
    intervals = {
        method: helpers["paired_bootstrap"](
            metrics, method, seed=int(config["random_seed"]),
            iterations=int(config["human_knowledge_audit"]["bootstrap_iterations"]),
        ) for method in METHODS[1:]
    }
    return {
        "absolute_metrics": {
            method: helpers["aggregate"](metrics.loc[metrics.method.eq(method)]) for method in METHODS
        },
        "paired_vs_expanded_rwr": intervals, "per_fold": per_fold.to_dict("records"),
        "policy": {
            "cohort": "frozen strict expansion, not official HiPhive cohort",
            "candidates": len(candidates), "seed": config["random_seed"],
            "test_selection": "no tuning; disease maximum BMA fixed before run",
            "knowledge_assisted_track": "unchanged, see separate official HiPhive report",
            "confirmatory": False, "new_independent_holdout_required": True,
            "default_changed": False, "unlabelled_genes_are_confirmed_negative": False,
        },
    }


def run(config: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Freeze sources, audit every derived row, and score identical strict folds."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) or run_id in {".", ".."}:
        raise ValueError("run-id must be a safe single directory name")
    settings = config["human_knowledge_audit"]
    if settings["profile_method"] != "disease_bma_max" or settings["external_validation_policy"] != "never_read":
        raise ValueError("Unsupported change to fixed protocol")
    helpers = runpy.run_path(str(Path(__file__).with_name("run_ranking_diagnostics.py")))
    destination = Path(settings["outputs_dir"]) / run_id
    helpers["validate_destination"](destination, config)
    if destination.exists():
        raise FileExistsError(f"Independent run must not overwrite existing files: {destination}")
    inputs = helpers["source_inputs"](config)
    data = Path(config["background_expansion"]["data_dir"])
    for name in ("source_phenotypes.parquet", "source_genes.parquet", "disease_mapping.parquet"):
        inputs[name] = data / name
    raw_dir = Path(settings["raw_dir"])
    inputs["derived_source"] = raw_dir / "genes_to_phenotype.txt"
    inputs["download_manifest"] = raw_dir / "manifest.json"
    frozen_download = json.loads(inputs["download_manifest"].read_text())
    if (frozen_download["resource"] != source_fingerprint(inputs["derived_source"])
            or frozen_download["release_tag"] != settings["release_tag"]):
        raise ValueError("Unverified derived source download")
    for name, path in (("genes_to_disease.txt", config["hpo"]["gene_disease_file"]),
                       ("phenotype.hpoa", config["hpo"]["annotation_file"])):
        if source_fingerprint(Path(path)) != frozen_download["matched_existing_resources"][name]:
            raise ValueError("Existing source no longer matches downloaded release")
    root = Path(config["project_root"])
    code_paths = [Path(__file__), Path(__file__).with_name("run_ranking_diagnostics.py"),
                  *sorted((root / "src/phenotype_network_v0").rglob("*.py"))]
    contract = {
        "inputs": {key: source_fingerprint(path) for key, path in inputs.items()},
        "code": {str(path.resolve().relative_to(root)): source_fingerprint(path) for path in code_paths},
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()},
        "methods": list(METHODS), "python": platform.python_version(), "seed": config["random_seed"],
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow", "pronto")},
        "config_hash": rwr_config_hash(json.loads(json.dumps(config, default=str))),
    }
    contract_hash = rwr_config_hash(contract)
    manifest = {
        "status": "running", "contract_hash": contract_hash, "contract": contract,
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                     text=True, check=True).stdout.strip(),
        "git_status": subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                     text=True, check=True).stdout.splitlines(),
        "strict_discovery_new_evidence_claim": False, "default_changed": False,
    }
    destination.mkdir(parents=True)
    write_json(destination / "manifest.json", manifest)
    logger.info("Parsing matched human gene-phenotype source and auditing source overlap")
    original_rows, _ = _read_source(inputs["derived_source"], {"ncbi_gene_id", "hpo_id", "disease_id"})
    ontology = pronto.Ontology(Path(config["mondo"]["ontology_file"]), encoding="utf-8")
    mapping = _mondo_mapping(set(original_rows.disease_id), ontology)
    del ontology, original_rows
    mapping.to_parquet(destination / "derived_disease_mapping.parquet", index=False)
    derived, removed, parse_qc = parse_gene_phenotypes(
        inputs["derived_source"], mapping, pd.read_parquet(inputs["source_hpo_nodes"]),
        pd.read_parquet(inputs["source_obsolete_hpo_mapping"]),
    )
    removed.to_parquet(destination / "source_removed_audit.parquet", index=False)
    source_p = pd.read_parquet(inputs["source_phenotypes.parquet"])
    source_g = pd.read_parquet(inputs["source_genes.parquet"])
    overlap, overlap_qc = audit_source_overlap(derived, source_p, source_g)
    overlap, parent_assertions, malformed_parent, parent_qc = qualify_parent_phenotypes(
        overlap, Path(config["hpo"]["annotation_file"]),
        pd.read_parquet(inputs["source_hpo_nodes"]),
        pd.read_parquet(inputs["source_obsolete_hpo_mapping"]),
    )
    parent_assertions.to_parquet(destination / "parent_assertions.parquet", index=False)
    malformed_parent.to_parquet(destination / "parent_malformed_audit.parquet", index=False)
    novel = overlap.loc[~overlap.already_in_canonical_cross_product]
    parent_qc["apparent_novel_triple_decisions"] = {
        str(key): int(count) for key, count in novel.drop_duplicates([
            "disease_id", "gene_id", "hpo_id",
        ]).evidence_decision.value_counts().items()
    }
    parent_qc["eligible_novel_canonical_triples"] = int(len(novel.loc[
        novel.evidence_decision.eq("eligible_positive_parent")
    ].drop_duplicates(["disease_id", "gene_id", "hpo_id"])))
    overlap.to_parquet(destination / "source_overlap.parquet", index=False)
    logger.info("Source rows=%d mapped=%d apparent_new_triples=%d eligible_new_triples=%d",
                parse_qc["input_records"], len(derived), overlap_qc["new_canonical_triples"],
                parent_qc["eligible_novel_canonical_triples"])
    phenotypes = pd.read_parquet(inputs["queries"])
    benchmark_ids = set(pd.read_parquet(inputs["assignments"]).disease_id)
    # Read only original training rows of the label table at the scoring boundary.
    hpo_edges = pd.read_parquet(inputs["hpo_edges"])
    candidates = tuple(sorted(pd.read_parquet(inputs["candidates"]).gene_id.astype(str), key=int))
    fold_audits = []
    for fold in range(int(config["number_of_folds"])):
        folder = destination / f"fold_{fold}"
        folder.mkdir()
        key = f"fold_{fold}"
        allowed = set(pd.read_parquet(inputs[f"{key}_allowed_diseases.parquet"]).disease_id)
        blocked = set(pd.read_parquet(inputs[f"{key}_embargo.parquet"]).disease_id)
        train, validation, test = (
            helpers["read_ids"](inputs[f"{key}_{name}_diseases.txt"]) for name in ("train", "val", "test")
        )
        if allowed & (validation | test | blocked) or (allowed & benchmark_ids) - train:
            raise ValueError("Invalid strict profile source selection")
        base_genes = pd.read_parquet(inputs["labels_for_report_only"],
                                     filters=[("disease_id", "in", sorted(train - blocked))])
        if not set(base_genes.disease_id) <= train - blocked:
            raise ValueError("Heldout label row reached scoring input")
        profile_p, profile_g = select_profile_sources(
            phenotypes, base_genes, source_p, source_g, benchmark_ids, allowed, blocked,
        )
        profile_p.to_parquet(folder / "profile_phenotype_sources.parquet", index=False)
        profile_g.to_parquet(folder / "profile_gene_sources.parquet", index=False)
        old_edges = pd.read_parquet(inputs[f"{key}_phenotype_gene_edges.parquet"])
        ic = pd.read_parquet(inputs[f"{key}_train_hpo_ic.parquet"])
        disease_index = DiseaseProfileIndex(
            hpo_edges, ic, profile_p, profile_g, candidates, allowed=allowed, blocked=blocked,
        )
        profile_pairs = (
            disease_index.phenotype_decisions.loc[
                disease_index.phenotype_decisions.decision.eq("retained_profile_annotation"),
                ["disease_id", "hpo_id"],
            ].merge(
                disease_index.gene_decisions.loc[
                    disease_index.gene_decisions.decision.eq("retained_profile_gene"), ["disease_id", "gene_id"]
                ], on="disease_id",
            )[["hpo_id", "gene_id"]].drop_duplicates()
        )
        expected_pairs = old_edges.loc[old_edges.weight.gt(0), ["hpo_id", "gene_id"]].drop_duplicates()
        if set(map(tuple, profile_pairs.to_numpy())) != set(map(tuple, expected_pairs.to_numpy())):
            raise ValueError("Disease representation changed the permitted evidence pairs")
        disease_index.phenotype_decisions.to_parquet(folder / "profile_phenotype_decisions.parquet", index=False)
        disease_index.gene_decisions.to_parquet(folder / "profile_gene_decisions.parquet", index=False)
        decisions, increment_qc = audit_fold_increment(
            overlap, allowed, blocked, candidates, ic, old_edges,
            phenotypes.loc[phenotypes.disease_id.isin(test)],
        )
        decisions.to_parquet(folder / "derived_source_decisions.parquet", index=False)
        fold_audits.append({"fold": fold, **increment_qc})
        merged_index = GeneSemanticIndex(hpo_edges, ic, old_edges, candidates)
        query_p, query_audit = helpers["prepare_semantic_queries"](phenotypes, test)
        query_audit.to_parquet(folder / "query_audit.parquet", index=False)
        logger.info("Scoring fold=%d disease_models=%d annotated_genes=%d new_edges=%d",
                    fold, len(disease_index.diseases), disease_index.qc["annotated_candidates"],
                    increment_qc["new_positive_hpo_gene_pairs"])
        paths = {method: folder / method / "rankings.parquet" for method in METHODS[1:]}
        writers: dict[str, pq.ParquetWriter] = {}
        model_rows = []
        try:
            for position, disease in enumerate(sorted(test)):
                query = query_p.loc[query_p.disease_id.eq(disease)]
                model_values, best, model_scores = disease_index.score(query)
                merged_values = merged_index.score(query)["semantic_bma"]
                for method, scores in (("disease_bma_max", model_values), ("merged_gene_bma", merged_values)):
                    ranking = rank_scores(disease, scores, candidates)
                    if method == "disease_bma_max":
                        best_lookup = dict(zip(candidates, best))
                        ranking["best_matching_disease"] = ranking.gene_id.map(best_lookup).astype("string")
                        used = sorted(set(value for value in best if value is not None))
                        for model in used:
                            model_rows.append({
                                "query_disease_id": disease, "matching_disease_id": model,
                                "score": float(model_scores[disease_index.diseases.index(model)]),
                                "allowed": model in allowed, "embargoed": model in blocked,
                            })
                    table = pa.Table.from_pandas(ranking, preserve_index=False)
                    if method not in writers:
                        paths[method].parent.mkdir()
                        writers[method] = pq.ParquetWriter(paths[method], table.schema, compression="zstd")
                    writers[method].write_table(table)
                if position % 20 == 0:
                    logger.info("Scored fold=%d query=%d/%d", fold, position + 1, len(test))
        finally:
            for writer in writers.values():
                writer.close()
        pd.DataFrame(model_rows, columns=[
            "query_disease_id", "matching_disease_id", "score", "allowed", "embargoed",
        ]).to_parquet(folder / "best_model_provenance.parquet", index=False)
        write_json(folder / "qc.json", {
            "contract_hash": contract_hash, "fold": fold, "index": disease_index.qc,
            "increment": increment_qc, "same_positive_hpo_gene_pairs": True,
            "train_labels_only": True, "query_input_records": int(phenotypes.disease_id.isin(test).sum()),
            "query_output_records": len(query_p), "removed_query_records": len(query_audit),
            "rankings": {method: source_fingerprint(path) for method, path in paths.items()},
        })
        logger.info("Frozen predictions fold=%d", fold)
    write_json(destination / "source_audit_summary.json", {
        "parser": parse_qc, "overlap": overlap_qc, "parent_assertion_gate": parent_qc,
        "fold_increments": fold_audits,
        "additional_sources_not_yet_imported": ["GenCC", "ClinGen", "newer Orphadata"],
        "direct_file_does_not_prove_independence": True,
    })
    logger.info("All five-fold predictions frozen; now reading evaluation labels")
    if {key: source_fingerprint(path) for key, path in inputs.items()} != contract["inputs"]:
        raise ValueError("Inputs changed during prediction")
    comparison = evaluate(config, destination, inputs, helpers)
    write_json(destination / "comparison.json", comparison)
    if {str(path.resolve().relative_to(root)): source_fingerprint(path) for path in code_paths} != contract["code"]:
        raise ValueError("Implementation changed during experiment")
    if {key: source_fingerprint(path) for key, path in inputs.items()} != contract["inputs"]:
        raise ValueError("Inputs changed during evaluation")
    artifacts = [path for path in destination.rglob("*") if path.is_file() and path.name != "manifest.json"]
    write_json(destination / "manifest.json", {
        **manifest, "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs": {str(path.relative_to(destination)): source_fingerprint(path) for path in sorted(artifacts)},
    })
    logger.info("Completed audit and experiment: %s", destination)
    for method, metrics in comparison["absolute_metrics"].items():
        logger.info("method=%s MRR=%.8f Hit20=%.8f Recall500=%.8f", method,
                    metrics["mrr"], metrics["hit_at_20"], metrics["recall_at_500"])


def main() -> None:
    """Run portable, non-overwriting audit commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "run"))
    parser.add_argument("--config", type=Path, default=Path("configs/human_knowledge_audit.yaml"))
    parser.add_argument("--run-id", default="human_v2_parent_gate")
    parser.add_argument("--partial-file", type=Path, help="Read-only incomplete download used only to seed interim recovery")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    config = load_config(args.config)
    logger = configure_logging(args.log_level, logger_name="human_knowledge_audit")
    if args.command == "fetch":
        fetch(config, logger, partial=args.partial_file)
    else:
        run(config, args.run_id, logger)


if __name__ == "__main__":
    main()
