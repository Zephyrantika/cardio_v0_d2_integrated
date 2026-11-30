"""Compare validation-selected heat diffusion and RWR on frozen expanded graphs."""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import _sparse_hash
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.heat_kernel import run_heat_kernel
from phenotype_network_v0.models.rwr import build_seed_matrix, run_rwr, rwr_config_hash
from run_ranking_diagnostics import (
    CUTOFFS, METRICS, aggregate, evaluate_rankings, paired_bootstrap, read_ids,
    source_inputs, validate_destination, verified_result, write_json, write_rankings,
)

METHODS = ("expanded_rwr", "validation_rwr", "heat_kernel")
NEW_METHODS = METHODS[1:]


def validate_settings(settings: dict[str, Any]) -> None:
    """Reject ambiguous grids or unsupported selection rules before prediction."""
    if settings["selection_metric"] != "mrr" or settings["selection_tie_break"] != "smaller_parameter":
        raise ValueError("Selection must use validation MRR, then the smaller parameter")
    for key in ("diffusion_times", "rwr_alphas"):
        values = settings[key]
        if (not values or len(set(values)) != len(values)
                or any(not np.isfinite(value) or value <= 0 for value in values)):
            raise ValueError(f"Invalid positive parameter grid: {key}")
    if any(value > 1 for value in settings["rwr_alphas"]):
        raise ValueError("RWR alpha cannot exceed one")
    for key in ("batch_size", "bootstrap_iterations"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")


def validate_output(path: Path, config: dict[str, Any]) -> None:
    """Protect previous experiments as well as data and repository source."""
    validate_destination(path, config)
    root = Path(config["paths"]["outputs"])
    for name in ("ranking_diagnostics", "metrics", "cases", "modules", "paths", "qc"):
        protected = (root / name).resolve()
        target = path.resolve()
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise ValueError(f"Unsafe experiment destination: {target}")


def prepare_queries(
    phenotypes: pd.DataFrame, diseases: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit max-frequency deduplication without changing original seed semantics."""
    selected = phenotypes.loc[phenotypes.disease_id.isin(diseases)].copy()
    frequency = selected.frequency_weight.to_numpy(dtype=float)
    if not np.isfinite(frequency).all() or (frequency < 0).any() or (frequency > 1).any():
        raise ValueError("Malformed query frequency; input retained unchanged, experiment stopped")
    selected["source_processed_row"] = selected.index
    selected = selected.sort_values(
        ["disease_id", "hpo_id", "frequency_weight", "source_processed_row"],
        ascending=[True, True, False, True], kind="stable",
    )
    duplicate = selected.duplicated(["disease_id", "hpo_id"])
    removed = selected.loc[duplicate].copy()
    removed["reason"] = "duplicate_query_hpo_keep_max_frequency"
    return selected.loc[~duplicate].copy(), removed


def check_isolation(
    train: set[str], validation: set[str], test: set[str], blocked: set[str],
    allowed: set[str], edges: pd.DataFrame,
) -> int:
    """Fail closed on split, annotation provenance or embargo violations."""
    if not train or not validation or not test:
        raise ValueError("Empty disease split")
    if train & (validation | test) or validation & test:
        raise ValueError("Disease split overlap")
    if not (validation | test) <= blocked or allowed & (blocked | validation | test):
        raise ValueError("Disease embargo violation")
    contributors = {str(disease) for values in edges.contributing_disease_ids for disease in values}
    if contributors & blocked or not contributors <= allowed:
        raise ValueError("Forbidden disease in annotation provenance")
    return len(contributors)


def validation_reference(path: Path, validation: set[str], test: set[str]) -> dict[str, set[str]]:
    """Read only validation rows; no test labels are passed to parameter selection."""
    if validation & test:
        raise ValueError("Validation/test overlap")
    table = pd.read_parquet(
        path, columns=["disease_id", "gene_id"],
        filters=[("disease_id", "in", sorted(validation))],
    )
    if set(table.disease_id) != validation:
        raise ValueError("Validation reference missing diseases or contains forbidden diseases")
    return {str(disease): set(group.gene_id.astype(str)) for disease, group in table.groupby("disease_id")}


def validation_rows(
    scores: np.ndarray, diseases: tuple[str, ...], candidates: tuple[str, ...],
    known: dict[str, set[str]],
) -> pd.DataFrame:
    """Include zero-coverage validation diseases and all positives in denominators."""
    if set(known) != set(diseases):
        raise ValueError("Selection may receive validation labels only")
    numbers = np.asarray(candidates, dtype=np.int64)
    rows = []
    for column, disease in enumerate(diseases):
        order = np.lexsort((numbers, -scores[:, column]))
        ranks = np.empty(len(candidates), dtype=int)
        ranks[order] = np.arange(1, len(candidates) + 1)
        positive = [ranks[i] for i, gene in enumerate(candidates) if gene in known[disease]]
        if not known[disease]:
            raise ValueError("Validation disease lacks reference positives")
        rows.append({
            "disease_id": disease,
            **evaluate_positive_ranks(
                positive, candidate_gene_count=len(candidates),
                reference_positive_count=len(known[disease]), recall_ks=CUTOFFS,
            ),
        })
    return pd.DataFrame(rows)


def select_parameter(rows: pd.DataFrame, method: str) -> float:
    """Select by validation macro MRR, deterministic ascending-parameter ties."""
    selected = rows.loc[rows.method.eq(method)]
    if selected.empty or selected.duplicated(["parameter", "disease_id"]).any():
        raise ValueError("Missing or duplicated validation scores")
    groups = selected.groupby("parameter")
    expected = set(selected.disease_id)
    if any(set(group.disease_id) != expected for _, group in groups):
        raise ValueError("Parameter grids must use the same validation queries")
    means = groups.mrr.mean()
    if not np.isfinite(means).all():
        raise ValueError("Non-finite validation metric")
    return float(sorted(means.index, key=lambda value: (-float(means.loc[value]), float(value)))[0])


def propagate(
    config: dict[str, Any], method: str, parameter: float, transition: Any, seeds: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dispatch propagation and expose numerical checks without hiding failures."""
    if method == "heat_kernel":
        result = run_heat_kernel(
            transition, seeds, diffusion_time=parameter,
            batch_size=config["heat_kernel_experiment"]["batch_size"], seed=config["random_seed"],
        )
        return result.scores, {
            "maximum_mass_error": result.maximum_mass_error,
            "minimum_unclipped_score": result.minimum_unclipped_score,
            "clipped_roundoff_values": result.clipped_roundoff_values,
            "solver": "scipy.sparse.linalg.expm_multiply",
            "semigroup_steps": int(np.ceil(parameter)),
            "effective_batch_size": min(config["heat_kernel_experiment"]["batch_size"], 16),
            "numerical_checks_passed": True,
        }
    if method != "validation_rwr":
        raise ValueError(f"Unknown propagation method: {method}")
    result = run_rwr(
        transition, seeds, alpha=parameter, tolerance=config["rwr"]["tolerance"],
        max_iterations=config["rwr"]["max_iterations"],
    )
    if not result.converged:
        raise RuntimeError("Validation-selected RWR did not converge")
    return result.scores, {
        "converged": True, "iterations": result.iterations,
        "maximum_final_difference": float(result.final_differences.max()),
        "maximum_mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
        "numerical_checks_passed": True,
    }


def predict(
    config: dict[str, Any], destination: Path, inputs: dict[str, Path],
    contract_hash: str, logger: Any,
) -> None:
    """Select on validation only, then freeze each fold's two test predictions."""
    expansion = config["background_expansion"]
    settings = config["heat_kernel_experiment"]
    phenotypes = pd.read_parquet(inputs["queries"])
    candidates = tuple(sorted(pd.read_parquet(inputs["candidates"]).gene_id.astype(str), key=int))
    for fold in range(config["number_of_folds"]):
        key = f"fold_{fold}"
        folder = Path(expansion["data_dir"]) / key
        graph = Path(expansion["graphs_dir"]) / key / "expanded"
        train, val, test = (read_ids(inputs[f"{key}_{split}_diseases.txt"])
                            for split in ("train", "val", "test"))
        blocked = set(pd.read_parquet(folder / "embargo.parquet").disease_id)
        allowed = set(pd.read_parquet(folder / "expanded/allowed_diseases.parquet").disease_id)
        edges = pd.read_parquet(folder / "expanded/phenotype_gene_edges.parquet")
        contributors = check_isolation(train, val, test, blocked, allowed, edges)
        nodes = pd.read_parquet(graph / "node_map.parquet")
        pd.testing.assert_frame_equal(nodes, pd.read_parquet(inputs[f"{key}_historical_nodes"]))
        gene_nodes = nodes.loc[nodes.node_type.eq("gene")]
        if (tuple(gene_nodes.node_id.astype(str)) != candidates
                or not np.array_equal(nodes.node_index, np.arange(len(nodes)))):
            raise ValueError("Candidate or node index order mismatch")
        indices = gene_nodes.node_index.to_numpy()
        transition = load_npz(graph / "transition_matrix.npz").tocsr()
        graph_qc = json.loads((graph / "graph_qc.json").read_text())
        baseline_qc = json.loads(inputs[f"{key}_expanded_rwr_qc"].read_text())
        transition_hash = _sparse_hash(transition)
        if transition_hash != graph_qc["transition_sha256"] or transition_hash != baseline_qc["transition_sha256"]:
            raise ValueError("Transition differs from frozen expanded RWR")
        if config["relation_budget"] != baseline_qc["relation_budget"]:
            raise ValueError("Relation budgets differ from frozen expanded RWR")
        prepared, audit = prepare_queries(phenotypes, val | test)
        ic = pd.read_parquet(folder / "train_hpo_ic.parquet")
        if not np.isfinite(ic.ic).all() or ic.ic.lt(0).any() or ic.hpo_id.duplicated().any():
            raise ValueError("Invalid training IC")
        fold_dir = destination / key
        fold_dir.mkdir(parents=True, exist_ok=True)
        selection_path = fold_dir / "selection.json"
        if selection_path.exists():
            selection = json.loads(selection_path.read_text())
            if selection["contract_hash"] != contract_hash:
                raise ValueError("Stale validation selection")
            for name, fingerprint in selection["artifacts"].items():
                if source_fingerprint(fold_dir / name) != fingerprint:
                    raise ValueError("Changed validation artifacts")
            logger.info("Verified validation selection fold=%d", fold)
        else:
            if any(fold_dir.iterdir()):
                raise ValueError("Incomplete validation artifacts; choose a new run-id")
            known = validation_reference(inputs["labels_for_report_only"], val, test)
            val_ids = tuple(sorted(val))
            seed, seed_qc = build_seed_matrix(val_ids, prepared, ic, nodes)
            all_rows, numerical = [], []
            for method, grid in (
                ("heat_kernel", settings["diffusion_times"]),
                ("validation_rwr", settings["rwr_alphas"]),
            ):
                for parameter in sorted(grid):
                    logger.info("Validation fold=%d method=%s parameter=%g", fold, method, parameter)
                    scores, qc = propagate(config, method, float(parameter), transition, seed)
                    rows = validation_rows(scores[indices], val_ids, candidates, known)
                    rows["method"], rows["parameter"] = method, float(parameter)
                    all_rows.append(rows)
                    numerical.append({"method": method, "parameter": parameter, **qc})
                    logger.info("Validation MRR=%.6f Recall500=%.6f", rows.mrr.mean(), rows.recall_at_500.mean())
            rows = pd.concat(all_rows, ignore_index=True)
            rows.to_parquet(fold_dir / "validation_metrics.parquet", index=False)
            audit.to_parquet(fold_dir / "query_audit.parquet", index=False)
            selection = {
                "contract_hash": contract_hash, "fold": fold,
                "selected": {method: select_parameter(rows, method) for method in NEW_METHODS},
                "selection_metric": "mrr", "tie_break": "smaller_parameter",
                "validation_diseases": sorted(val), "test_labels_used": False,
                "validation_seed_qc": seed_qc, "numerical_diagnostics": numerical,
                "artifacts": {name: source_fingerprint(fold_dir / name) for name in
                              ("validation_metrics.parquet", "query_audit.parquet")},
            }
            write_json(selection_path, selection)
        test_ids = tuple(sorted(test))
        test_seed, seed_qc = build_seed_matrix(test_ids, prepared, ic, nodes)
        if seed_qc != baseline_qc["seed_qc"]:
            raise ValueError("Test seeds differ from expanded RWR policy")
        for method in NEW_METHODS:
            path = fold_dir / method / "rankings.parquet"
            if verified_result(path, contract_hash):
                logger.info("Verified fold=%d method=%s; skipping", fold, method)
                continue
            parameter = selection["selected"][method]
            logger.info("Test prediction fold=%d method=%s parameter=%g", fold, method, parameter)
            scores, qc = propagate(config, method, parameter, transition, test_seed)
            write_rankings(path, test_ids, scores[indices], candidates)
            write_json(path.parent / "qc.json", {
                "contract_hash": contract_hash, "ranking": source_fingerprint(path),
                "selection": source_fingerprint(selection_path), "fold": fold, "method": method,
                "parameter": parameter, **qc, "seed_qc": seed_qc,
                "transition_sha256": transition_hash, "annotation_contributors": contributors,
                "no_embargoed_contributors": True, "test_labels_used": False,
                "input_query_records": int(phenotypes.disease_id.isin(val | test).sum()),
                "output_query_pairs": len(prepared), "removed_duplicate_queries": len(audit),
                "zero_frequency_pairs_retained": int(prepared.frequency_weight.eq(0).sum()),
                "unresolved_identifiers": 0, "candidates": len(candidates), "nodes": len(nodes),
            })
        logger.info("Completed fold=%d selected=%s", fold, selection["selected"])


def report(
    config: dict[str, Any], destination: Path, inputs: dict[str, Path], contract_hash: str,
) -> None:
    """Evaluate only after every new test prediction is frozen and verified."""
    for fold in range(config["number_of_folds"]):
        for method in NEW_METHODS:
            if not verified_result(destination / f"fold_{fold}" / method / "rankings.parquet", contract_hash):
                raise ValueError("All predictions must complete before test-label evaluation")
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(d): set(group.gene_id.astype(str)) for d, group in labels.groupby("disease_id")}
    assignments = pd.read_parquet(inputs["assignments"])
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    all_rows, all_positive, selections = [], [], []
    for fold in range(config["number_of_folds"]):
        key = f"fold_{fold}"
        selections.append(json.loads((destination / key / "selection.json").read_text())["selected"])
        edges = pd.read_parquet(
            Path(config["background_expansion"]["data_dir"]) / key / "expanded/phenotype_gene_edges.parquet",
            columns=["gene_id", "weight"],
        )
        annotated = set(edges.loc[edges.weight.gt(0)].gene_id)
        for method in METHODS:
            path = (inputs[f"{key}_expanded_rwr_rankings"] if method == "expanded_rwr"
                    else destination / key / method / "rankings.parquet")
            ranking = pd.read_parquet(path).rename(columns={"raw_rwr_score": "score"})
            rows, positives = evaluate_rankings(
                ranking, read_ids(inputs[f"{key}_test_diseases.txt"]), candidates, known, annotated,
            )
            rows = rows.merge(assignments[["disease_id", "disease_family_id"]], validate="1:1")
            for table in (rows, positives):
                table["method"], table["fold"] = method, fold
            all_rows.append(rows)
            all_positive.append(positives)
    rows = pd.concat(all_rows, ignore_index=True)
    positives = pd.concat(all_positive, ignore_index=True)
    if rows.duplicated(["method", "disease_id"]).any():
        raise ValueError("Duplicate test queries")
    for method, group in rows.groupby("method"):
        if set(group.disease_id) != set(assignments.disease_id):
            raise ValueError(f"Incomplete test queries: {method}")
    summaries = {method: aggregate(rows.loc[rows.method.eq(method)]) for method in METHODS}
    folds = [{"fold": int(fold), "method": method, **aggregate(group)}
             for (fold, method), group in rows.groupby(["fold", "method"])]
    settings = config["heat_kernel_experiment"]
    intervals = {
        method: paired_bootstrap(rows, method, seed=config["random_seed"],
                                 iterations=settings["bootstrap_iterations"])
        for method in NEW_METHODS
    }
    # Also compare the two equally retuned methods, not just the historical alpha.
    retuned = rows.loc[rows.method.ne("expanded_rwr")].copy()
    retuned.loc[retuned.method.eq("validation_rwr"), "method"] = "expanded_rwr"
    heat_vs_retuned = paired_bootstrap(
        retuned, "heat_kernel", seed=config["random_seed"], iterations=settings["bootstrap_iterations"],
    )
    rows.to_parquet(destination / "per_disease_metrics.parquet", index=False)
    positives.to_parquet(destination / "positive_gene_diagnostics.parquet", index=False)
    pd.DataFrame(folds).to_parquet(destination / "per_fold_metrics.parquet", index=False)
    write_json(destination / "comparison.json", {
        "absolute_metrics": summaries, "per_fold": folds, "selected_parameters": selections,
        "paired_vs_expanded_rwr": intervals, "heat_vs_validation_rwr": heat_vs_retuned,
        "policy": {
            "macro_disease_average": True, "all_reference_positives_in_recall_denominator": True,
            "selection": "validation MRR only; smaller parameter for exact ties",
            "candidate_genes": len(candidates), "test_driven_selection": False,
            "bootstrap": "exploratory paired original-family clusters; no multiplicity correction",
            "seed": config["random_seed"], "bootstrap_iterations": settings["bootstrap_iterations"],
            "limitations": "repeatedly observed cohort; not independent clinical validation",
            "default_algorithm_replaced": False,
        },
    })
    lines = [
        "# Heat-kernel propagation comparison", "",
        "Same expanded graphs, HPO seeds, candidates and five folds; validation-only selection.",
        "Expanded RWR uses frozen historical alpha; validation RWR is an equally retuned control.", "",
        "| Method | MRR | Hit@20 | Recall@20 | Recall@100 | Recall@500 | Recall@1000 | Median rank |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, values in summaries.items():
        lines.append(f"| {method} | " + " | ".join(f"{values[key]:.6f}" for key in (
            "mrr", "hit_at_20", "recall_at_20", "recall_at_100", "recall_at_500",
            "recall_at_1000", "median_first_positive_rank",
        )) + " |")
    lines += [
        "", "All Hit/Recall@10/20/100/500/1000 metrics, per-fold results and paired intervals",
        "are saved in comparison.json and Parquet tables.",
        "Missing candidate positives remain in recall denominators; no-positive queries count as zero.",
        "Median excludes queries without candidate positives; numeric gene ID breaks score ties.",
        "This repeatedly observed cohort supports exploratory results, not causal or clinical claims.",
        "No default algorithm, raw input or existing result was replaced.", "",
    ]
    (destination / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run an independent, hash-contracted, safely resumable propagation experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/heat_kernel_experiment.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("Invalid single-directory run-id")
    config = load_config(args.config)
    settings = config["heat_kernel_experiment"]
    validate_settings(settings)
    destination = Path(settings["outputs_dir"]) / args.run_id
    validate_output(destination, config)
    if destination.exists() and not args.resume:
        raise FileExistsError("Run exists; use --resume only with unchanged code and inputs")
    logger = configure_logging(logger_name=__name__)
    logger.info("Verifying frozen input fingerprints")
    inputs = source_inputs(config)
    inputs["experiment_config"] = args.config.resolve()
    root = Path(config["project_root"])
    code = [Path(__file__).resolve(), Path(__file__).with_name("run_ranking_diagnostics.py"),
            *sorted((root / "src/phenotype_network_v0").rglob("*.py"))]
    contract = {
        "inputs": {name: source_fingerprint(path) for name, path in inputs.items()},
        "code": {str(path.relative_to(root)): source_fingerprint(path) for path in code},
        "settings": {name: str(value) if isinstance(value, Path) else value for name, value in settings.items()},
        "budgets": config["relation_budget"], "rwr": config["rwr"],
        "seed": config["random_seed"], "folds": config["number_of_folds"],
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow")},
    }
    contract_hash = rwr_config_hash(contract)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["contract_hash"] != contract_hash:
            raise ValueError("Cannot resume with changed input, code or configuration")
        if manifest["status"] == "complete":
            for name, fingerprint in manifest["outputs"].items():
                if source_fingerprint(destination / name) != fingerprint:
                    raise ValueError(f"Changed completed output: {name}")
            logger.info("Complete run already verified: %s", destination)
            return
    else:
        manifest = {
            "status": "running", "contract_hash": contract_hash, "contract": contract,
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                         capture_output=True, text=True).stdout.strip(),
            "git_status": subprocess.run(["git", "status", "--short"], cwd=root, check=True,
                                         capture_output=True, text=True).stdout.splitlines(),
        }
    write_json(manifest_path, manifest)
    predict(config, destination, inputs, contract_hash, logger)
    if {name: source_fingerprint(path) for name, path in inputs.items()} != contract["inputs"]:
        raise ValueError("Inputs changed during experiment")
    if {name: source_fingerprint(root / name) for name in contract["code"]} != contract["code"]:
        raise ValueError("Code changed during experiment")
    logger.info("All test predictions frozen; evaluating test references")
    report(config, destination, inputs, contract_hash)
    write_json(manifest_path, {
        **manifest, "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs": {str(path.relative_to(destination)): source_fingerprint(path)
                    for path in sorted(destination.rglob("*")) if path.is_file() and path != manifest_path},
    })
    logger.info("Experiment complete: %s", destination)


if __name__ == "__main__":
    main()
