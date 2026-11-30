"""Compare a leakage-aware HPO adaptation of QDGP with matched RWR controls."""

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
from phenotype_network_v0.graph.graph_builder import _sparse_hash
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.qdgp import (
    ProxyGeneSeeds,
    build_ppi_transition,
    build_proxy_gene_seeds,
    run_qdgp_time_grid,
)
from phenotype_network_v0.models.rwr import build_seed_matrix, run_rwr, rwr_config_hash
from run_heat_kernel_experiment import (
    check_isolation,
    prepare_queries,
    validation_reference,
    validation_rows,
    validate_output,
)
from run_ranking_diagnostics import (
    CUTOFFS,
    aggregate,
    evaluate_rankings,
    paired_bootstrap,
    read_ids,
    source_inputs,
    verified_result,
    write_json,
    write_rankings,
)

METHODS = ("expanded_rwr", "direct_hpo_gene", "ppi_rwr", "qdgp_hpo")
NEW_METHODS = METHODS[1:]


def validate_settings(settings: dict[str, Any]) -> None:
    """Reject settings that would make selection ambiguous or irreproducible."""
    if settings["selection_metric"] != "mrr" or settings["selection_tie_break"] != "smaller_parameters":
        raise ValueError("Selection must use validation MRR and smaller parameters for exact ties")
    times = np.asarray(settings["qdgp_times"], dtype=float)
    if (not len(times) or not np.isfinite(times).all() or (times <= 0).any()
            or not np.allclose(times, times[0] * np.arange(1, len(times) + 1))):
        raise ValueError("QDGP times must be consecutive positive multiples of the first time")
    for key in ("qdgp_seed_diagonals", "ppi_rwr_alphas"):
        values = settings[key]
        if not values or len(set(values)) != len(values) or any(not np.isfinite(value) for value in values):
            raise ValueError(f"Invalid parameter grid: {key}")
    if any(value < 0 for value in settings["qdgp_seed_diagonals"]):
        raise ValueError("QDGP seed diagonals cannot be negative")
    if any(value <= 0 or value > 1 for value in settings["ppi_rwr_alphas"]):
        raise ValueError("PPI-RWR alphas must be in (0, 1]")
    for key in ("seed_gene_count", "bootstrap_iterations"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")


def select_parameters(rows: pd.DataFrame, method: str) -> dict[str, float]:
    """Select one method configuration by validation macro MRR only."""
    selected = rows.loc[rows.method.eq(method)]
    if selected.empty:
        raise ValueError(f"No validation rows for {method}")
    keys = ["alpha"] if method == "ppi_rwr" else ["seed_diagonal", "time"]
    if selected.duplicated([*keys, "disease_id"]).any():
        raise ValueError("Duplicated validation parameter/query row")
    expected = set(selected.disease_id)
    grouped = selected.groupby(keys, dropna=False)
    if any(set(group.disease_id) != expected for _, group in grouped):
        raise ValueError("Every parameter setting must score every validation query")
    means = grouped.mrr.mean()
    choices: list[tuple[float, tuple[float, ...]]] = []
    for raw_key, value in means.items():
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)
        choices.append((float(value), tuple(map(float, key))))
    _, best = sorted(choices, key=lambda item: (-item[0], *item[1]))[0]
    return dict(zip(keys, best, strict=True))


def run_ppi_rwr(
    transition: Any, seeds: np.ndarray, *, alpha: float, config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run PPI-only RWR while retaining zero-evidence queries as zero scores."""
    scores = np.zeros_like(seeds)
    active = np.flatnonzero(seeds.sum(axis=0) > 0)
    if not len(active):
        return scores, {"active_queries": 0, "iterations": 0, "maximum_final_difference": 0.0}
    result = run_rwr(
        transition,
        seeds[:, active],
        alpha=alpha,
        tolerance=float(config["rwr"]["tolerance"]),
        max_iterations=int(config["rwr"]["max_iterations"]),
    )
    if not result.converged:
        raise RuntimeError("PPI-only RWR did not converge")
    scores[:, active] = result.scores
    return scores, {
        "active_queries": len(active),
        "iterations": result.iterations,
        "maximum_final_difference": float(result.final_differences.max()),
        "maximum_mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
    }


def proxy_audit(diseases: tuple[str, ...], proxy: ProxyGeneSeeds) -> pd.DataFrame:
    """Record coverage and selected seed counts for every query."""
    return pd.DataFrame({
        "disease_id": diseases,
        "available_positive_evidence_genes": proxy.available_gene_counts,
        "selected_proxy_seed_genes": [len(values) for values in proxy.seed_indices],
        "zero_evidence_query": [not len(values) for values in proxy.seed_indices],
    })


def qdgp_validation_rows(
    adjacency: Any,
    proxy: ProxyGeneSeeds,
    diseases: tuple[str, ...],
    candidates: tuple[str, ...],
    known: dict[str, set[str]],
    settings: dict[str, Any],
    random_seed: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Score validation queries without retaining an all-parameter score cube."""
    rows: list[pd.DataFrame] = []
    diagnostics: list[dict[str, Any]] = []
    times = tuple(map(float, settings["qdgp_times"]))
    for diagonal in sorted(map(float, settings["qdgp_seed_diagonals"])):
        maximum_mass_error = 0.0
        zero_queries = 0
        for column, disease in enumerate(diseases):
            seeds = proxy.seed_indices[column]
            if len(seeds):
                result = run_qdgp_time_grid(
                    adjacency,
                    seeds,
                    times=times,
                    seed_diagonal=diagonal,
                    seed=random_seed,
                )
                score_grid = result.scores
                maximum_mass_error = max(maximum_mass_error, result.maximum_mass_error)
            else:
                score_grid = np.zeros((len(times), len(candidates)))
                zero_queries += 1
            for index, time in enumerate(times):
                metric = validation_rows(
                    score_grid[index, :, None], (disease,), candidates, {disease: known[disease]},
                )
                metric["method"] = "qdgp_hpo"
                metric["seed_diagonal"] = diagonal
                metric["time"] = time
                metric["alpha"] = np.nan
                rows.append(metric)
        diagnostics.append({
            "seed_diagonal": diagonal,
            "queries": len(diseases),
            "zero_evidence_queries": zero_queries,
            "maximum_mass_error": maximum_mass_error,
        })
    return pd.concat(rows, ignore_index=True), diagnostics


def _fold_inputs(
    config: dict[str, Any], inputs: dict[str, Path], fold: int,
) -> tuple[Path, Path, set[str], set[str], set[str], pd.DataFrame, int]:
    key = f"fold_{fold}"
    folder = Path(config["background_expansion"]["data_dir"]) / key
    graph = Path(config["background_expansion"]["graphs_dir"]) / key / "expanded"
    train, validation, test = (
        read_ids(inputs[f"{key}_{split}_diseases.txt"]) for split in ("train", "val", "test")
    )
    blocked = set(pd.read_parquet(folder / "embargo.parquet").disease_id)
    allowed = set(pd.read_parquet(folder / "expanded/allowed_diseases.parquet").disease_id)
    edges = pd.read_parquet(folder / "expanded/phenotype_gene_edges.parquet")
    contributors = check_isolation(train, validation, test, blocked, allowed, edges)
    return folder, graph, train, validation, test, edges, contributors


def predict(
    config: dict[str, Any], destination: Path, inputs: dict[str, Path],
    contract_hash: str, logger: Any,
) -> None:
    """Select parameters on validation labels, then freeze every test ranking."""
    settings = config["qdgp_experiment"]
    phenotypes = pd.read_parquet(inputs["queries"])
    candidates = tuple(sorted(pd.read_parquet(inputs["candidates"]).gene_id.astype(str), key=int))
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        folder, graph, _, validation, test, _, contributors = _fold_inputs(config, inputs, fold)
        nodes = pd.read_parquet(graph / "node_map.parquet")
        pd.testing.assert_frame_equal(nodes, pd.read_parquet(inputs[f"{key}_historical_nodes"]))
        gene_rows = nodes.loc[nodes.node_type.eq("gene")]
        gene_indices = gene_rows.node_index.to_numpy()
        if (tuple(gene_rows.node_id.astype(str)) != candidates
                or not np.array_equal(nodes.node_index, np.arange(len(nodes)))):
            raise ValueError("Candidate or node index order mismatch")
        graph_qc = json.loads((graph / "graph_qc.json").read_text())
        full_ppi = load_npz(graph / "A_gene_gene.npz").tocsr()
        hpo_gene = load_npz(graph / "A_hpo_gene.npz").tocsr()
        if (_sparse_hash(full_ppi) != graph_qc["relation_sha256"]["gene_gene"]
                or _sparse_hash(hpo_gene) != graph_qc["relation_sha256"]["hpo_gene"]):
            raise ValueError("Relation matrix fingerprint mismatch")
        ppi = full_ppi[gene_indices][:, gene_indices].tocsr()
        ppi_transition = build_ppi_transition(ppi)
        baseline_qc = json.loads(inputs[f"{key}_expanded_rwr_qc"].read_text())
        if config["relation_budget"] != baseline_qc["relation_budget"]:
            raise ValueError("Expanded-RWR relation budgets changed")
        prepared, query_audit = prepare_queries(phenotypes, validation | test)
        ic = pd.read_parquet(folder / "train_hpo_ic.parquet")
        if not np.isfinite(ic.ic).all() or ic.ic.lt(0).any() or ic.hpo_id.duplicated().any():
            raise ValueError("Invalid training-only IC table")
        fold_dir = destination / key
        fold_dir.mkdir(parents=True, exist_ok=True)
        selection_path = fold_dir / "selection.json"
        if selection_path.exists():
            selection = json.loads(selection_path.read_text())
            if selection["contract_hash"] != contract_hash:
                raise ValueError("Stale validation selection")
            for name, fingerprint in selection["artifacts"].items():
                if source_fingerprint(fold_dir / name) != fingerprint:
                    raise ValueError("Changed validation artifact")
            logger.info("Verified QDGP validation selection fold=%d", fold)
        else:
            if any(fold_dir.iterdir()):
                raise ValueError("Incomplete QDGP validation artifacts; choose a new run-id")
            known = validation_reference(inputs["labels_for_report_only"], validation, test)
            val_ids = tuple(sorted(validation))
            hpo_seeds, hpo_seed_qc = build_seed_matrix(val_ids, prepared, ic, nodes)
            proxy = build_proxy_gene_seeds(
                hpo_gene, hpo_seeds, gene_indices, candidates,
                seed_gene_count=int(settings["seed_gene_count"]),
            )
            tables: list[pd.DataFrame] = []
            direct = validation_rows(proxy.evidence_scores, val_ids, candidates, known)
            direct["method"], direct["alpha"] = "direct_hpo_gene", np.nan
            direct["seed_diagonal"], direct["time"] = np.nan, np.nan
            tables.append(direct)
            numerical: list[dict[str, Any]] = []
            for alpha in sorted(map(float, settings["ppi_rwr_alphas"])):
                logger.info("Validation fold=%d PPI-RWR alpha=%g", fold, alpha)
                scores, qc = run_ppi_rwr(ppi_transition, proxy.seed_matrix, alpha=alpha, config=config)
                metric = validation_rows(scores, val_ids, candidates, known)
                metric["method"], metric["alpha"] = "ppi_rwr", alpha
                metric["seed_diagonal"], metric["time"] = np.nan, np.nan
                tables.append(metric)
                numerical.append({"method": "ppi_rwr", "alpha": alpha, **qc})
            logger.info("Validation fold=%d QDGP queries=%d", fold, len(val_ids))
            qdgp_rows, qdgp_qc = qdgp_validation_rows(
                ppi, proxy, val_ids, candidates, known, settings, int(config["random_seed"]),
            )
            tables.append(qdgp_rows)
            numerical.extend({"method": "qdgp_hpo", **item} for item in qdgp_qc)
            validation_metrics = pd.concat(tables, ignore_index=True)
            validation_metrics.to_parquet(fold_dir / "validation_metrics.parquet", index=False)
            query_audit.to_parquet(fold_dir / "query_audit.parquet", index=False)
            proxy_audit(val_ids, proxy).to_parquet(fold_dir / "validation_proxy_seed_audit.parquet", index=False)
            selection = {
                "contract_hash": contract_hash,
                "fold": fold,
                "selected": {
                    "ppi_rwr": select_parameters(validation_metrics, "ppi_rwr"),
                    "qdgp_hpo": select_parameters(validation_metrics, "qdgp_hpo"),
                },
                "selection_metric": "mrr",
                "tie_break": "smaller parameter tuple",
                "validation_diseases": sorted(validation),
                "test_labels_used": False,
                "hpo_seed_qc": hpo_seed_qc,
                "numerical_diagnostics": numerical,
                "artifacts": {
                    name: source_fingerprint(fold_dir / name) for name in (
                        "validation_metrics.parquet",
                        "query_audit.parquet",
                        "validation_proxy_seed_audit.parquet",
                    )
                },
            }
            write_json(selection_path, selection)

        test_ids = tuple(sorted(test))
        hpo_seeds, hpo_seed_qc = build_seed_matrix(test_ids, prepared, ic, nodes)
        if hpo_seed_qc != baseline_qc["seed_qc"]:
            raise ValueError("Test HPO seeds differ from the frozen expanded-RWR policy")
        proxy = build_proxy_gene_seeds(
            hpo_gene, hpo_seeds, gene_indices, candidates,
            seed_gene_count=int(settings["seed_gene_count"]),
        )
        test_proxy_path = fold_dir / "test_proxy_seed_audit.parquet"
        if not test_proxy_path.exists():
            proxy_audit(test_ids, proxy).to_parquet(test_proxy_path, index=False)
        method_scores: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
            "direct_hpo_gene": (proxy.evidence_scores, {"propagation": "none"}),
        }
        ppi_alpha = float(selection["selected"]["ppi_rwr"]["alpha"])
        ppi_scores, ppi_qc = run_ppi_rwr(
            ppi_transition, proxy.seed_matrix, alpha=ppi_alpha, config=config,
        )
        method_scores["ppi_rwr"] = (ppi_scores, {"alpha": ppi_alpha, **ppi_qc})
        qdgp_parameters = selection["selected"]["qdgp_hpo"]
        qdgp_scores = np.zeros_like(proxy.evidence_scores)
        qdgp_errors: list[float] = []
        for column, disease in enumerate(test_ids):
            seeds = proxy.seed_indices[column]
            if not len(seeds):
                continue
            logger.info("QDGP test fold=%d query=%d/%d disease=%s", fold, column + 1, len(test_ids), disease)
            result = run_qdgp_time_grid(
                ppi,
                seeds,
                times=[float(qdgp_parameters["time"])],
                seed_diagonal=float(qdgp_parameters["seed_diagonal"]),
                seed=int(config["random_seed"]),
            )
            qdgp_scores[:, column] = result.scores[0]
            qdgp_errors.append(result.maximum_mass_error)
        method_scores["qdgp_hpo"] = (qdgp_scores, {
            **qdgp_parameters,
            "maximum_mass_error": max(qdgp_errors, default=0.0),
            "active_queries": len(qdgp_errors),
            "solver": "scipy.sparse.linalg.expm_multiply; one seed state per call",
        })
        for method, (scores, diagnostics) in method_scores.items():
            path = fold_dir / method / "rankings.parquet"
            if verified_result(path, contract_hash):
                logger.info("Verified fold=%d method=%s; skipping", fold, method)
                continue
            write_rankings(path, test_ids, scores, candidates)
            write_json(path.parent / "qc.json", {
                "contract_hash": contract_hash,
                "ranking": source_fingerprint(path),
                "selection": source_fingerprint(selection_path),
                "fold": fold,
                "method": method,
                "seed_gene_count": int(settings["seed_gene_count"]),
                "candidate_genes": len(candidates),
                "queries": len(test_ids),
                "zero_evidence_queries": sum(not len(values) for values in proxy.seed_indices),
                "proxy_seed_audit": source_fingerprint(test_proxy_path),
                "hpo_seed_qc": hpo_seed_qc,
                "ppi_adjacency_sha256": _sparse_hash(ppi),
                "ppi_transition_sha256": _sparse_hash(ppi_transition),
                "annotation_contributors": contributors,
                "no_embargoed_contributors": True,
                "test_labels_used": False,
                **diagnostics,
            })
        logger.info("Completed QDGP fold=%d selected=%s", fold, selection["selected"])


def report(
    config: dict[str, Any], destination: Path, inputs: dict[str, Path], contract_hash: str,
) -> None:
    """Evaluate only after every new test prediction is frozen and verified."""
    for fold in range(int(config["number_of_folds"])):
        for method in NEW_METHODS:
            if not verified_result(destination / f"fold_{fold}" / method / "rankings.parquet", contract_hash):
                raise ValueError("All predictions must be complete before test-label evaluation")
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(disease): set(group.gene_id.astype(str)) for disease, group in labels.groupby("disease_id")}
    assignments = pd.read_parquet(inputs["assignments"])
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    all_rows: list[pd.DataFrame] = []
    all_positive: list[pd.DataFrame] = []
    selections: list[dict[str, Any]] = []
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        selections.append(json.loads((destination / key / "selection.json").read_text())["selected"])
        annotated_edges = pd.read_parquet(
            Path(config["background_expansion"]["data_dir"]) / key / "expanded/phenotype_gene_edges.parquet",
            columns=["gene_id", "weight"],
        )
        annotated = set(annotated_edges.loc[annotated_edges.weight.gt(0)].gene_id.astype(str))
        expected = read_ids(inputs[f"{key}_test_diseases.txt"])
        for method in METHODS:
            path = (
                inputs[f"{key}_expanded_rwr_rankings"] if method == "expanded_rwr"
                else destination / key / method / "rankings.parquet"
            )
            ranking = pd.read_parquet(path).rename(columns={"raw_rwr_score": "score"})
            rows, positives = evaluate_rankings(ranking, expected, candidates, known, annotated)
            rows = rows.merge(assignments[["disease_id", "disease_family_id"]], validate="1:1")
            for table in (rows, positives):
                table["method"], table["fold"] = method, fold
            all_rows.append(rows)
            all_positive.append(positives)
    rows = pd.concat(all_rows, ignore_index=True)
    positives = pd.concat(all_positive, ignore_index=True)
    if rows.duplicated(["method", "disease_id"]).any():
        raise ValueError("Duplicate test query")
    summaries = {method: aggregate(rows.loc[rows.method.eq(method)]) for method in METHODS}
    per_fold = [
        {"fold": int(fold), "method": method, **aggregate(group)}
        for (fold, method), group in rows.groupby(["fold", "method"])
    ]
    intervals = {
        method: paired_bootstrap(
            rows,
            method,
            seed=int(config["random_seed"]),
            iterations=int(config["qdgp_experiment"]["bootstrap_iterations"]),
        )
        for method in NEW_METHODS
    }
    rows.to_parquet(destination / "per_disease_metrics.parquet", index=False)
    positives.to_parquet(destination / "positive_gene_diagnostics.parquet", index=False)
    pd.DataFrame(per_fold).to_parquet(destination / "per_fold_metrics.parquet", index=False)
    write_json(destination / "comparison.json", {
        "absolute_metrics": summaries,
        "per_fold": per_fold,
        "selected_parameters": selections,
        "paired_vs_expanded_rwr": intervals,
        "policy": {
            "adaptation": "HPO queries -> top direct-evidence genes -> PPI QDGP",
            "original_qdgp_reproduction": False,
            "same_proxy_seeds_for_ppi_rwr_and_qdgp": True,
            "test_gene_labels_used_as_seeds": False,
            "test_driven_selection": False,
            "macro_disease_average": True,
            "all_reference_positives_in_recall_denominator": True,
            "candidate_genes": len(candidates),
            "seed_gene_count": int(config["qdgp_experiment"]["seed_gene_count"]),
            "bootstrap": "exploratory paired original-family clusters; no multiplicity correction",
            "default_algorithm_replaced": False,
        },
    })
    lines = [
        "# QDGP-HPO adaptation comparison", "",
        "QDGP is evaluated as an HPO adaptation, not as an original-paper reproduction.",
        "Test disease-gene labels are never used as quantum-walk seeds.", "",
        "| Method | MRR | Hit@20 | Recall@20 | Recall@100 | Recall@500 | Recall@1000 | Median rank |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, values in summaries.items():
        lines.append(f"| {method} | " + " | ".join(f"{values[key]:.6f}" for key in (
            "mrr", "hit_at_20", "recall_at_20", "recall_at_100", "recall_at_500",
            "recall_at_1000", "median_first_positive_rank",
        )) + " |")
    lines += [
        "", "Full Hit/Recall@10/20/100/500/1000, per-fold results, selected parameters,",
        "and paired intervals are stored in comparison.json and Parquet tables.",
        "The repeatedly observed cohort supports exploratory comparison only.",
        "No raw input, previous result, or default algorithm was overwritten.", "",
    ]
    (destination / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run the hash-contracted, resumable QDGP-HPO experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/qdgp_experiment.yaml",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("Invalid single-directory run-id")
    config = load_config(args.config)
    settings = config["qdgp_experiment"]
    validate_settings(settings)
    destination = Path(settings["outputs_dir"]) / args.run_id
    validate_output(destination, config)
    if destination.exists() and not args.resume:
        raise FileExistsError("Run exists; use --resume only with unchanged code and inputs")
    logger = configure_logging(logger_name=__name__)
    logger.info("Verifying frozen QDGP experiment inputs")
    inputs = source_inputs(config)
    inputs["experiment_config"] = args.config.resolve()
    root = Path(config["project_root"])
    code = [
        Path(__file__).resolve(),
        Path(__file__).with_name("run_heat_kernel_experiment.py"),
        Path(__file__).with_name("run_ranking_diagnostics.py"),
        *sorted((root / "src/phenotype_network_v0").rglob("*.py")),
    ]
    contract = {
        "inputs": {name: source_fingerprint(path) for name, path in inputs.items()},
        "code": {str(path.relative_to(root)): source_fingerprint(path) for path in code},
        "settings": {
            name: str(value) if isinstance(value, Path) else value
            for name, value in settings.items()
        },
        "rwr": config["rwr"],
        "relation_budget": config["relation_budget"],
        "seed": int(config["random_seed"]),
        "folds": int(config["number_of_folds"]),
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow")},
        "paper": {
            "doi": "10.1093/bioinformatics/btae513",
            "author_code": "https://github.com/markgolds/qdgp",
            "author_code_commit_reviewed": "5566e17d40a2e7dd76020391bb325464f6cb5bc7",
            "license": "MIT",
        },
    }
    contract_hash = rwr_config_hash(contract)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["contract_hash"] != contract_hash:
            raise ValueError("Cannot resume with changed input, code, or settings")
        if manifest["status"] == "complete":
            for name, fingerprint in manifest["outputs"].items():
                if source_fingerprint(destination / name) != fingerprint:
                    raise ValueError(f"Changed completed output: {name}")
            logger.info("Complete QDGP run already verified: %s", destination)
            return
    else:
        manifest = {
            "status": "running",
            "contract_hash": contract_hash,
            "contract": contract,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv,
            "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True,
            ).stdout.strip(),
            "git_status": subprocess.run(
                ["git", "status", "--short"], cwd=root, check=True, capture_output=True, text=True,
            ).stdout.splitlines(),
        }
    write_json(manifest_path, manifest)
    predict(config, destination, inputs, contract_hash, logger)
    if {name: source_fingerprint(path) for name, path in inputs.items()} != contract["inputs"]:
        raise ValueError("Input changed during QDGP experiment")
    if {name: source_fingerprint(root / name) for name in contract["code"]} != contract["code"]:
        raise ValueError("Code changed during QDGP experiment")
    logger.info("All QDGP predictions frozen; evaluating test references")
    report(config, destination, inputs, contract_hash)
    write_json(manifest_path, {
        **manifest,
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs": {
            str(path.relative_to(destination)): source_fingerprint(path)
            for path in sorted(destination.rglob("*")) if path.is_file() and path != manifest_path
        },
    })
    logger.info("QDGP experiment complete: %s", destination)


if __name__ == "__main__":
    main()
