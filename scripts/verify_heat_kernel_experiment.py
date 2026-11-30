"""Read-only verification using independent Poisson diffusion and ranking metrics."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.rwr import build_seed_matrix, rwr_config_hash
from run_heat_kernel_experiment import METHODS, NEW_METHODS, METRICS, read_ids, source_inputs


def poisson_reference(transition: Any, initial: np.ndarray, time: float) -> np.ndarray:
    """Independent direct Poisson expansion; no matrix-exponential implementation."""
    term = np.asarray(initial, dtype=float).copy()
    result = np.exp(-time) * term
    for k in range(1, 300):
        term = (time / k) * (transition.transpose() @ term)
        result += np.exp(-time) * term
        if k > time and float(np.abs(np.exp(-time) * term).sum()) < 1e-16:
            return result
    raise RuntimeError("Independent Poisson series exceeded its predeclared bound")


def independent_metrics(positions: list[int], references: int) -> dict[str, float]:
    """Recompute recovery without calling production evaluators."""
    return {
        "mrr": 1. / min(positions) if positions else 0.,
        **{f"hit_at_{k}": float(bool(positions and min(positions) <= k))
           for k in (10, 20, 100, 500, 1000)},
        **{f"recall_at_{k}": sum(rank <= k for rank in positions) / references
           for k in (10, 20, 100, 500, 1000)},
    }


def verify(config: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Recheck provenance, selections, metrics, and real heat scores independently."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Only complete experiments can be verified")
    contract = manifest["contract"]
    if rwr_config_hash(contract) != manifest["contract_hash"]:
        raise ValueError("Contract digest mismatch")
    inputs = source_inputs(config)
    for name, fingerprint in contract["inputs"].items():
        path = (Path(config["project_root"]) / "configs/heat_kernel_experiment.yaml"
                if name == "experiment_config" else inputs[name])
        # Alternate configuration paths are passed through the CLI.
        if name == "experiment_config":
            path = Path(config.get("_experiment_config", path))
        if source_fingerprint(path) != fingerprint:
            raise ValueError(f"Changed input: {name}")
    for name, fingerprint in contract["code"].items():
        if source_fingerprint(Path(config["project_root"]) / name) != fingerprint:
            raise ValueError(f"Changed code: {name}")
    for name, fingerprint in manifest["outputs"].items():
        if source_fingerprint(directory / name) != fingerprint:
            raise ValueError(f"Changed output: {name}")
    saved = pd.read_parquet(directory / "per_disease_metrics.parquet").set_index(["method", "disease_id"])
    positive_saved = pd.read_parquet(directory / "positive_gene_diagnostics.parquet").set_index(
        ["method", "disease_id", "gene_id"],
    )
    summary = json.loads((directory / "comparison.json").read_text())
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(d): set(g.gene_id.astype(str)) for d, g in labels.groupby("disease_id")}
    queries = pd.read_parquet(inputs["queries"])
    candidates = tuple(sorted(pd.read_parquet(inputs["candidates"]).gene_id.astype(str), key=int))
    counts = {"metric_values": 0, "positive_ranks": 0, "real_heat_scores": 0,
              "validation_heat_metric_values": 0, "selected_parameters": 0,
              "query_audit_rows": 0, "independent_embargo_checks": 0}
    for fold in range(config["number_of_folds"]):
        key = f"fold_{fold}"
        logger = configure_logging(logger_name=__name__)
        logger.info("Independent verification fold=%d", fold)
        fold_dir = directory / key
        selection = json.loads((fold_dir / "selection.json").read_text())
        validation_ids = read_ids(inputs[f"{key}_val_diseases.txt"])
        test_ids = read_ids(inputs[f"{key}_test_diseases.txt"])
        if (set(selection["validation_diseases"]) != validation_ids or selection["test_labels_used"]
                or selection["contract_hash"] != manifest["contract_hash"]):
            raise ValueError("Invalid selection provenance")
        validation = pd.read_parquet(fold_dir / "validation_metrics.parquet")
        for method in NEW_METHODS:
            grid_key = "diffusion_times" if method == "heat_kernel" else "rwr_alphas"
            subset = validation.loc[validation.method.eq(method)]
            if set(subset.parameter) != set(contract["settings"][grid_key]):
                raise ValueError("Validation parameter grid mismatch")
            if subset.duplicated(["parameter", "disease_id"]).any():
                raise ValueError("Repeated validation query")
            if any(set(group.disease_id) != validation_ids for _, group in subset.groupby("parameter")):
                raise ValueError("Validation labels crossed split")
            ordered = sorted(((-float(group.mrr.mean()), float(value))
                              for value, group in subset.groupby("parameter")))
            if selection["selected"][method] != ordered[0][1]:
                raise ValueError("Selection is not the validation MRR optimum")
            counts["selected_parameters"] += 1
        selected_queries = queries.loc[queries.disease_id.isin(validation_ids | test_ids)]
        expected_removed = selected_queries.duplicated(["disease_id", "hpo_id"]).sum()
        audit = pd.read_parquet(fold_dir / "query_audit.parquet")
        if len(audit) != expected_removed or audit.source_processed_row.duplicated().any():
            raise ValueError("Query audit does not account for duplicates")
        counts["query_audit_rows"] += len(audit)
        data = Path(config["background_expansion"]["data_dir"]) / key
        graph = Path(config["background_expansion"]["graphs_dir"]) / key / "expanded"
        # Recheck actual annotation provenance, not just recorded QC flags.
        blocked = set(pd.read_parquet(data / "embargo.parquet").disease_id)
        allowed = set(pd.read_parquet(data / "expanded/allowed_diseases.parquet").disease_id)
        edges = pd.read_parquet(data / "expanded/phenotype_gene_edges.parquet")
        contributors = {str(d) for values in edges.contributing_disease_ids for d in values}
        train_ids = read_ids(inputs[f"{key}_train_diseases.txt"])
        if (train_ids & (validation_ids | test_ids) or validation_ids & test_ids
                or not (validation_ids | test_ids) <= blocked
                or allowed & blocked or not contributors <= allowed or contributors & blocked):
            raise ValueError("Independent disease/provenance embargo check failed")
        counts["independent_embargo_checks"] += 1
        transition = load_npz(graph / "transition_matrix.npz").tocsr()
        nodes = pd.read_parquet(graph / "node_map.parquet")
        indices = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy()
        ic = pd.read_parquet(data / "train_hpo_ic.parquet")
        sample_test = tuple(sorted(test_ids)[:2])
        seed_test, _ = build_seed_matrix(sample_test, queries, ic, nodes)
        sample_expected = np.column_stack([
            poisson_reference(transition, seed_test[:, i], selection["selected"]["heat_kernel"])[indices]
            for i in range(len(sample_test))
        ])
        # Independently reproduce validation metrics for two queries at every t.
        sample_val = tuple(sorted(validation_ids)[:2])
        seed_val, _ = build_seed_matrix(sample_val, queries, ic, nodes)
        numbers = np.asarray(candidates, dtype=np.int64)
        for time in contract["settings"]["diffusion_times"]:
            for i, disease in enumerate(sample_val):
                scores = poisson_reference(transition, seed_val[:, i], time)[indices]
                order = np.lexsort((numbers, -scores))
                positions = [rank for rank, j in enumerate(order, 1) if candidates[j] in known[disease]]
                expected = independent_metrics(positions, len(known[disease]))
                actual = validation.loc[
                    validation.method.eq("heat_kernel") & validation.parameter.eq(time)
                    & validation.disease_id.eq(disease)
                ].iloc[0]
                for metric, value in expected.items():
                    if not np.isclose(actual[metric], value, atol=1e-12, rtol=0):
                        raise ValueError("Independent validation heat metric mismatch")
                    counts["validation_heat_metric_values"] += 1
        for method in METHODS:
            path = (inputs[f"{key}_expanded_rwr_rankings"] if method == "expanded_rwr"
                    else fold_dir / method / "rankings.parquet")
            ranking = pd.read_parquet(path)
            if set(ranking.disease_id) != test_ids:
                raise ValueError("Test query set mismatch")
            if method in NEW_METHODS:
                qc = json.loads((path.parent / "qc.json").read_text())
                if (not qc["numerical_checks_passed"] or not qc["no_embargoed_contributors"]
                        or qc["test_labels_used"] or qc["parameter"] != selection["selected"][method]
                        or qc["selection"] != source_fingerprint(fold_dir / "selection.json")):
                    raise ValueError("Invalid prediction QC")
            for disease, group in ranking.groupby("disease_id"):
                group = group.sort_values("rank")
                if (len(group) != len(candidates) or set(group.gene_id) != set(candidates)
                        or group.gene_id.duplicated().any()
                        or not np.array_equal(group["rank"], np.arange(1, len(candidates) + 1))):
                    raise ValueError("Incomplete candidate ranking")
                positions = group.loc[group.gene_id.isin(known[disease]), "rank"].tolist()
                metrics = independent_metrics(positions, len(known[disease]))
                actual = saved.loc[(method, disease)]
                for metric, value in metrics.items():
                    if not np.isclose(actual[metric], value, atol=1e-12, rtol=0):
                        raise ValueError("Independent metric mismatch")
                    counts["metric_values"] += 1
                lookup = group.set_index("gene_id")
                for gene in known[disease]:
                    position = lookup.loc[gene, "rank"] if gene in lookup.index else np.nan
                    recorded = positive_saved.loc[(method, disease, gene), "rank"]
                    if not ((pd.isna(position) and pd.isna(recorded)) or position == recorded):
                        raise ValueError("Positive rank mismatch")
                    counts["positive_ranks"] += 1
                if method == "heat_kernel" and disease in sample_test:
                    expected_scores = sample_expected[:, sample_test.index(disease)]
                    np.testing.assert_allclose(lookup.loc[list(candidates), "score"], expected_scores,
                                               atol=1e-13, rtol=1e-10)
                    counts["real_heat_scores"] += len(candidates)
    if saved.index.duplicated().any():
        raise ValueError("Repeated saved disease metric")
    for method in METHODS:
        group = saved.loc[method]
        for metric in METRICS:
            if not np.isclose(group[metric].mean(), summary["absolute_metrics"][method][metric],
                              atol=1e-12, rtol=0):
                raise ValueError("Aggregate metric mismatch")
            counts["metric_values"] += 1
        if group.best_positive_rank.median() != summary["absolute_metrics"][method]["median_first_positive_rank"]:
            raise ValueError("Median rank mismatch")
    per_fold = pd.read_parquet(directory / "per_fold_metrics.parquet").set_index(["method", "fold"])
    for (method, fold), actual in per_fold.iterrows():
        group = saved.loc[method]
        group = group.loc[group.fold.eq(fold)]
        for metric in METRICS:
            if not np.isclose(group[metric].mean(), actual[metric], atol=1e-12, rtol=0):
                raise ValueError("Per-fold metric mismatch")
            counts["metric_values"] += 1
    return {
        "status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract_hash": manifest["contract_hash"], "checks": counts,
        "input_hashes": len(contract["inputs"]), "code_hashes": len(contract["code"]),
        "output_hashes": len(manifest["outputs"]), "verifier": source_fingerprint(Path(__file__)),
    }


def main() -> None:
    """Write a separate verification record without changing completed outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/heat_kernel_experiment.yaml")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("Invalid run-id")
    config = load_config(args.config)
    config["_experiment_config"] = args.config.resolve()
    root = Path(config["heat_kernel_experiment"]["outputs_dir"])
    result = verify(config, root / args.run_id)
    output = root / f"{args.run_id}_verification.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    configure_logging(logger_name=__name__).info("Verification passed: %s", output)


if __name__ == "__main__":
    main()
