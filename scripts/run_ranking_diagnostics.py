"""Run fixed-fold retrieval diagnosis, gene Resnik baselines and relation ablations."""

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
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import RELATION_BUDGET_KEYS, _sparse_hash
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.retrieval_diagnostics import (
    ABLATIONS, CUTOFFS, SEMANTIC_METHODS, GeneSemanticIndex, ablated_transition, rank_scores,
)
from phenotype_network_v0.models.rwr import build_seed_matrix, run_rwr, rwr_config_hash

BASELINES = {
    "historical_rwr": "historical_v0", "strict_control_rwr": "strict_control",
    "expanded_rwr": "expanded",
}
METHODS = (*BASELINES, *SEMANTIC_METHODS, *ABLATIONS)
METRICS = ("mrr", *(f"hit_at_{k}" for k in CUTOFFS), *(f"recall_at_{k}" for k in CUTOFFS))


def write_json(path: Path, value: Any) -> None:
    """Write JSON only in the independent experiment directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_ids(path: Path) -> set[str]:
    """Read one fold's frozen disease identifiers."""
    return set(path.read_text(encoding="utf-8").split())


def validate_destination(path: Path, config: dict[str, Any]) -> None:
    """Reject destinations overlapping read-only data, old outputs or source code."""
    destination = path.resolve()
    protected = [Path(config["paths"][key]) for key in ("raw", "interim", "processed", "folds", "graphs")]
    protected += [Path(value) for value in config["background_expansion"].values() if isinstance(value, Path)]
    root = Path(config["project_root"])
    protected += [root / name for name in ("src", "tests", "scripts", "configs", "docs", ".git")]
    protected += [Path(config["paths"]["outputs"]) / name for name in ("rankings", "cardio_system")]
    for source in protected:
        source = source.resolve()
        if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError(f"Unsafe diagnostics destination: {destination}")
    if destination == root or root.is_relative_to(destination):
        raise ValueError("Destination must not contain repository root")


def source_inputs(config: dict[str, Any]) -> dict[str, Path]:
    """List and verify the frozen expansion inputs before running new algorithms."""
    processed, folds, graphs, outputs = (Path(config["paths"][key]) for key in
                                          ("processed", "folds", "graphs", "outputs"))
    expansion = config["background_expansion"]
    data = Path(expansion["data_dir"])
    inputs = {
        "hpo_edges": processed / "hpo_edges.parquet",
        "queries": processed / "cardiovascular_disease_phenotypes.parquet",
        "labels_for_report_only": processed / "cardiovascular_disease_genes.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        "expansion_manifest": data / "manifest.json",
    }
    old_manifest = json.loads(inputs["expansion_manifest"].read_text())
    source_paths = {
        "hpoa": Path(config["hpo"]["annotation_file"]),
        "genes_to_disease": Path(config["hpo"]["gene_disease_file"]),
        "mondo": Path(config["mondo"]["ontology_file"]),
        "hpo_nodes": processed / "hpo_nodes.parquet",
        "obsolete_hpo_mapping": Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet",
        "benchmark_phenotypes": inputs["queries"], "benchmark_genes": inputs["labels_for_report_only"],
        "assignments": inputs["assignments"], "candidates": inputs["candidates"],
        "hpo_edges": inputs["hpo_edges"],
    }
    for name, source in source_paths.items():
        if source_fingerprint(source) != old_manifest["sources"][name]:
            raise ValueError(f"Expansion source changed: {source}")
        inputs[f"source_{name}"] = source
    for fold in range(int(config["number_of_folds"])):
        folder = data / f"fold_{fold}"
        graph = Path(expansion["graphs_dir"]) / f"fold_{fold}" / "expanded"
        result = Path(expansion["outputs_dir"]) / f"fold_{fold}" / "expanded"
        key = f"fold_{fold}"
        for name in ("embargo.parquet", "train_hpo_ic.parquet"):
            inputs[f"{key}_{name}"] = folder / name
        for name in ("phenotype_gene_edges.parquet", "allowed_diseases.parquet"):
            inputs[f"{key}_{name}"] = folder / "expanded" / name
        for name in ("train_diseases.txt", "val_diseases.txt", "test_diseases.txt"):
            inputs[f"{key}_{name}"] = folds / key / name
        for name in ("node_map.parquet", "graph_qc.json", "transition_matrix.npz",
                     *(f"A_{relation}.npz" for relation in RELATION_BUDGET_KEYS)):
            inputs[f"{key}_graph_{name}"] = graph / name
        for method, arm in BASELINES.items():
            baseline_dir = (
                outputs / "rankings" / key / "rwr" if arm == "historical_v0"
                else Path(expansion["outputs_dir"]) / key / arm
            )
            inputs[f"{key}_{method}_rankings"] = baseline_dir / "rankings.parquet"
            if arm != "historical_v0":
                qc = json.loads((baseline_dir / "rwr_qc.json").read_text())
                if not qc["converged"] or qc["ranking_sha256"] != source_fingerprint(
                    baseline_dir / "rankings.parquet",
                )["sha256"]:
                    raise ValueError(f"Unverified baseline: {baseline_dir}")
                inputs[f"{key}_{method}_qc"] = baseline_dir / "rwr_qc.json"
        qc = json.loads((result / "rwr_qc.json").read_text())
        if qc["edges"] != source_fingerprint(folder / "expanded" / "phenotype_gene_edges.parquet"):
            raise ValueError("Expansion edge fingerprint mismatch")
        if qc["ic"] != source_fingerprint(folder / "train_hpo_ic.parquet"):
            raise ValueError("Expansion IC fingerprint mismatch")
        if qc["common_inputs"]["queries"] != source_fingerprint(inputs["queries"]):
            raise ValueError("Expansion query fingerprint mismatch")
        if qc["common_inputs"]["candidates"] != source_fingerprint(inputs["candidates"]):
            raise ValueError("Expansion candidate fingerprint mismatch")
        inputs[f"{key}_historical_nodes"] = graphs / key / "node_map.parquet"
    return inputs


def write_rankings(
    path: Path, diseases: tuple[str, ...], scores: np.ndarray, candidates: tuple[str, ...],
) -> None:
    """Atomically save complete prediction tables before evaluation labels are read."""
    temp = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(temp, pa.Table.from_pandas(
        rank_scores(diseases[0], scores[:, 0], candidates), preserve_index=False,
    ).schema, compression="zstd") as writer:
        for column, disease in enumerate(diseases):
            writer.write_table(pa.Table.from_pandas(
                rank_scores(disease, scores[:, column], candidates), preserve_index=False,
            ))
    temp.replace(path)


def verified_result(path: Path, contract_hash: str) -> bool:
    """Reuse only complete predictions with matching contract and file digest."""
    qc_path = path.parent / "qc.json"
    if not qc_path.exists():
        if path.exists():
            raise ValueError(f"Ranking without completion QC: {path}; choose a new run-id")
        return False
    qc = json.loads(qc_path.read_text())
    if qc["contract_hash"] != contract_hash or qc["ranking"] != source_fingerprint(path):
        raise ValueError(f"Stale or changed predictions: {path}")
    return True


def prepare_semantic_queries(
    phenotypes: pd.DataFrame, diseases: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain maximum positive frequency per HPO, auditing each removed source row."""
    selected = phenotypes.loc[phenotypes.disease_id.isin(diseases)].copy()
    selected["source_processed_row"] = selected.index
    zero = selected.loc[selected.frequency_weight.le(0)].copy()
    zero["reason"] = "nonpositive_frequency_not_semantic_annotation"
    positive = selected.loc[selected.frequency_weight.gt(0)].sort_values(
        ["disease_id", "hpo_id", "frequency_weight", "source_processed_row"],
        ascending=[True, True, False, True], kind="stable",
    )
    duplicate = positive.duplicated(["disease_id", "hpo_id"])
    removed = positive.loc[duplicate].copy()
    removed["reason"] = "duplicate_query_hpo_keep_max_frequency"
    audit = pd.concat([zero, removed], ignore_index=True)
    retained = positive.loc[~duplicate].copy()
    if len(retained) + len(audit) != len(selected):
        raise ValueError("Query audit count mismatch")
    return retained, audit


def predict(
    config: dict[str, Any], destination: Path, inputs: dict[str, Path],
    contract_hash: str, logger: Any,
) -> None:
    """Produce all fixed predictions without reading reference gene labels."""
    expansion = config["background_expansion"]
    data, graphs = (Path(expansion[name]) for name in ("data_dir", "graphs_dir"))
    phenotypes = pd.read_parquet(inputs["queries"])
    hpo_edges = pd.read_parquet(inputs["hpo_edges"])
    candidates = tuple(sorted(pd.read_parquet(inputs["candidates"]).gene_id.astype(str), key=int))
    for fold in range(int(config["number_of_folds"])):
        logger.info("Starting diagnostic fold=%d", fold)
        key = f"fold_{fold}"
        folder, graph_dir = data / key, graphs / key / "expanded"
        blocked = set(pd.read_parquet(folder / "embargo.parquet").disease_id)
        allowed = set(pd.read_parquet(folder / "expanded" / "allowed_diseases.parquet").disease_id)
        train, validation, test = (read_ids(inputs[f"{key}_{name}_diseases.txt"])
                                    for name in ("train", "val", "test"))
        if train & (validation | test) or validation & test or allowed & (blocked | validation | test):
            raise ValueError("Disease embargo or fold separation violation")
        edges = pd.read_parquet(folder / "expanded" / "phenotype_gene_edges.parquet")
        contributors = {str(disease) for values in edges.contributing_disease_ids for disease in values}
        if contributors & blocked or not contributors <= allowed:
            raise ValueError("Forbidden disease in annotation provenance")
        ic = pd.read_parquet(folder / "train_hpo_ic.parquet")
        nodes = pd.read_parquet(graph_dir / "node_map.parquet")
        pd.testing.assert_frame_equal(nodes, pd.read_parquet(inputs[f"{key}_historical_nodes"]))
        gene_indices = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy()
        if tuple(nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str)) != candidates:
            raise ValueError("Candidate order mismatch")
        diseases = tuple(sorted(test))
        seed, seed_qc = build_seed_matrix(diseases, phenotypes, ic, nodes)
        relations = {name: load_npz(graph_dir / f"A_{name}.npz").tocsr()
                     for name in RELATION_BUDGET_KEYS}
        graph_qc = json.loads((graph_dir / "graph_qc.json").read_text())
        for name, matrix in relations.items():
            if _sparse_hash(matrix) != graph_qc["relation_sha256"][name]:
                raise ValueError(f"Relation digest mismatch: {name}")
        baseline_qc = json.loads(inputs[f"{key}_expanded_rwr_qc"].read_text())
        alpha = float(baseline_qc["alpha"])
        if config["relation_budget"] != baseline_qc["relation_budget"]:
            raise ValueError("Relation budgets differ from full expanded control")
        for setting in ("tolerance", "max_iterations"):
            if config["rwr"][setting] != baseline_qc[setting]:
                raise ValueError(f"Propagation setting differs from expanded control: {setting}")
        for method in ABLATIONS:
            path = destination / key / method / "rankings.parquet"
            if verified_result(path, contract_hash):
                logger.info("Verified fold=%d method=%s; skipping", fold, method)
                continue
            transition = ablated_transition(relations, config["relation_budget"], method)
            logger.info("RWR fold=%d method=%s alpha=%.2f", fold, method, alpha)
            result = run_rwr(
                transition, seed, alpha=alpha, tolerance=float(config["rwr"]["tolerance"]),
                max_iterations=int(config["rwr"]["max_iterations"]),
            )
            if not result.converged:
                raise RuntimeError(f"Non-converged RWR: fold={fold} method={method}")
            write_rankings(path, diseases, result.scores[gene_indices], candidates)
            write_json(path.parent / "qc.json", {
                "contract_hash": contract_hash, "ranking": source_fingerprint(path),
                "method": method, "fold": fold, "alpha": alpha,
                "converged": True, "iterations": result.iterations, "seed_qc": seed_qc,
                "maximum_final_difference": float(result.final_differences.max()),
                "maximum_mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
                "maximum_row_sum_error": float(np.abs(np.asarray(transition.sum(axis=1)).ravel() - 1).max()),
                "transition_sha256": _sparse_hash(transition),
                "retained_relations": list(ABLATIONS[method]), "annotation_contributors": len(contributors),
                "no_embargoed_contributors": True, "nodes": len(nodes), "candidates": len(candidates),
                "input_relation_nnz": {name: int(matrix.nnz) for name, matrix in relations.items()},
                "removed_relation_nnz": {
                    name: int(matrix.nnz) for name, matrix in relations.items()
                    if name not in ABLATIONS[method]
                },
                "output_transition_nnz": int(transition.nnz), "unresolved_identifiers": 0,
            })
            logger.info("Completed fold=%d method=%s iterations=%d", fold, method, result.iterations)
        semantic_paths = {name: destination / key / name / "rankings.parquet" for name in SEMANTIC_METHODS}
        completed = {name: verified_result(path, contract_hash) for name, path in semantic_paths.items()}
        if all(completed.values()):
            continue
        logger.info("Indexing Resnik gene profiles fold=%d", fold)
        index = GeneSemanticIndex(hpo_edges, ic, edges, candidates)
        scores = {name: np.zeros((len(candidates), len(diseases))) for name in SEMANTIC_METHODS}
        prepared_queries, query_audit = prepare_semantic_queries(phenotypes, test)
        queries = {str(disease): group for disease, group in prepared_queries.groupby("disease_id")}
        for column, disease in enumerate(diseases):
            for name, values in index.score(queries[disease]).items():
                scores[name][:, column] = values
            if column % 10 == 0:
                logger.info("Semantic fold=%d query=%d/%d", fold, column + 1, len(diseases))
        audit_path = destination / key / "semantic_query_audit.parquet"
        query_audit.to_parquet(audit_path, index=False)
        for name, path in semantic_paths.items():
            if completed[name]:
                continue
            write_rankings(path, diseases, scores[name], candidates)
            write_json(path.parent / "qc.json", {
                "contract_hash": contract_hash, "ranking": source_fingerprint(path),
                "method": name, "fold": fold, "index": index.qc,
                "query_input_records": int(phenotypes.disease_id.isin(test).sum()),
                "removed_query_records": len(query_audit),
                "removed_by_reason": {str(reason): int(count)
                                      for reason, count in query_audit.reason.value_counts().items()},
                "query_output_unique_pairs": len(prepared_queries),
                "unresolved_identifiers": 0, "no_embargoed_contributors": True,
                "query_audit": source_fingerprint(audit_path),
            })
        logger.info("Completed semantic fold=%d annotated_genes=%d", fold, index.qc["annotated_candidates"])


def evaluate_rankings(
    ranking: pd.DataFrame, expected: set[str], candidates: set[str],
    known: dict[str, set[str]], annotated: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute retrieval, deterministic-tie diagnostics and per-reference-gene audit."""
    if set(ranking.disease_id) != expected:
        raise ValueError("Query set mismatch")
    rows, positives = [], []
    for disease, group in ranking.groupby("disease_id", sort=True):
        if (len(group) != len(candidates) or set(group.gene_id) != candidates
                or group.gene_id.duplicated().any()
                or set(group["rank"]) != set(range(1, len(candidates) + 1))):
            raise ValueError("Incomplete or duplicate candidate ranking")
        group = group.sort_values("rank")
        if not np.isfinite(group.score).all() or (np.diff(group.score) > 0).any():
            raise ValueError("Non-finite or unsorted scores")
        reference = known.get(str(disease), set())
        if not reference:
            raise ValueError("Benchmark disease lacks reference positives")
        hits = group.loc[group.gene_id.isin(reference)]
        metrics = evaluate_positive_ranks(
            hits["rank"], candidate_gene_count=len(candidates),
            reference_positive_count=len(reference), recall_ks=CUTOFFS,
        )
        ties = group.groupby("score")["rank"].agg(["min", "max"])
        reference_scores = hits.score
        best_min = int(ties.loc[reference_scores, "min"].min()) if len(hits) else None
        best_max = int(ties.loc[reference_scores, "max"].min()) if len(hits) else None
        rows.append({
            "disease_id": str(disease), **metrics, "reference_positives": len(reference),
            "candidate_positives": len(hits), "direct_annotated_positives": len(reference & annotated),
            "positive_score_candidates": int(group.score.gt(0).sum()),
            "positive_score_reference_genes": int(reference_scores.gt(0).sum()),
            "optimistic_tie_hit_at_500": float(best_min is not None and best_min <= 500),
            "conservative_tie_hit_at_500": float(best_max is not None and best_max <= 500),
            "mrr_first_positive_in_500": metrics["mrr"] if metrics["hit_at_500"] else 0.0,
        })
        lookup = group.set_index("gene_id")
        for gene in sorted(reference, key=int):
            inside = gene in candidates
            rank = int(lookup.loc[gene, "rank"]) if inside else None
            positives.append({
                "disease_id": str(disease), "gene_id": gene, "rank": rank,
                "score": float(lookup.loc[gene, "score"]) if inside else None,
                "in_candidates": inside, "has_direct_background_annotation": gene in annotated,
                "reason": "" if inside else "outside_fixed_candidate_universe",
                "rank_bucket": (
                    "outside_candidates" if rank is None else
                    "1-20" if rank <= 20 else "21-100" if rank <= 100 else
                    "101-500" if rank <= 500 else "501-1000" if rank <= 1000 else ">1000"
                ),
            })
    return pd.DataFrame(rows), pd.DataFrame(positives)


def aggregate(frame: pd.DataFrame) -> dict[str, Any]:
    """Disease macro estimates; unrankable diseases remain zero in recovery metrics."""
    result = {metric: float(frame[metric].mean()) for metric in METRICS}
    result.update({
        "diseases": len(frame), "candidate_positive_diseases": int(frame.best_positive_rank.notna().sum()),
        "median_first_positive_rank": float(frame.best_positive_rank.median()),
        "reference_positive_relations": int(frame.reference_positives.sum()),
        "candidate_positive_relations": int(frame.candidate_positives.sum()),
        "diseases_hit_at_20": int(frame.hit_at_20.sum()),
        "diseases_hit_at_500": int(frame.hit_at_500.sum()),
        "diseases_first_positive_21_to_500": int(((frame.best_positive_rank > 20) &
                                                         (frame.best_positive_rank <= 500)).sum()),
        "optimistic_tie_hit_at_500": float(frame.optimistic_tie_hit_at_500.mean()),
        "conservative_tie_hit_at_500": float(frame.conservative_tie_hit_at_500.mean()),
        "conditional_mrr_given_hit500": float(
            frame.mrr_first_positive_in_500.sum() / max(1, frame.hit_at_500.sum())
        ),
    })
    return result


def paired_bootstrap(
    rows: pd.DataFrame, method: str, *, seed: int, iterations: int,
) -> dict[str, Any]:
    """Exploratory paired family-cluster intervals against full expanded RWR."""
    base = rows.loc[rows.method.eq("expanded_rwr")].set_index("disease_id").sort_index()
    other = rows.loc[rows.method.eq(method)].set_index("disease_id").loc[base.index]
    groups = list(base.groupby("disease_family_id").indices.values())
    delta = other[list(METRICS)].to_numpy() - base[list(METRICS)].to_numpy()
    sums = np.array([delta[group].sum(axis=0) for group in groups])
    sizes = np.array([len(group) for group in groups])
    rng = np.random.default_rng(seed)
    samples = np.empty((iterations, len(METRICS)))
    for i in range(iterations):
        selection = rng.integers(0, len(groups), len(groups))
        samples[i] = sums[selection].sum(axis=0) / sizes[selection].sum()
    return {
        metric: {"delta": float(delta[:, i].mean()), "low": float(np.quantile(samples[:, i], .025)),
                 "high": float(np.quantile(samples[:, i], .975))}
        for i, metric in enumerate(METRICS)
    }


def report(
    config: dict[str, Any], destination: Path, inputs: dict[str, Path], contract_hash: str, logger: Any,
) -> None:
    """Read evaluation labels only after all five-fold predictions are frozen."""
    for fold in range(int(config["number_of_folds"])):
        for method in (*SEMANTIC_METHODS, *ABLATIONS):
            path = destination / f"fold_{fold}" / method / "rankings.parquet"
            if not verified_result(path, contract_hash):
                raise ValueError("All five-fold predictions must complete before evaluation")
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(disease): set(group.gene_id.astype(str)) for disease, group in labels.groupby("disease_id")}
    assignments = pd.read_parquet(inputs["assignments"])
    phenotypes = pd.read_parquet(inputs["queries"])
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    expansion = Path(config["background_expansion"]["data_dir"])
    phenotype_counts = phenotypes.loc[phenotypes.frequency_weight.gt(0)].groupby("disease_id").hpo_id.nunique()
    all_rows, all_positives = [], []
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        expected = read_ids(inputs[f"{key}_test_diseases.txt"])
        for method in METHODS:
            if method in BASELINES:
                path = inputs[f"{key}_{method}_rankings"]
                arm = BASELINES[method]
                edge_path = (
                    Path(config["paths"]["folds"]) / key / "phenotype_gene_edges.parquet"
                    if arm == "historical_v0" else expansion / key / arm / "phenotype_gene_edges.parquet"
                )
            else:
                path = destination / key / method / "rankings.parquet"
                edge_path = expansion / key / "expanded" / "phenotype_gene_edges.parquet"
            edges = pd.read_parquet(edge_path, columns=["gene_id", "weight"])
            annotated = set(edges.loc[edges.weight.gt(0)].gene_id)
            ranking = pd.read_parquet(path)
            if "raw_rwr_score" in ranking:
                ranking = ranking.rename(columns={"raw_rwr_score": "score"})
            rows, positives = evaluate_rankings(ranking, expected, candidates, known, annotated)
            rows = rows.merge(assignments[["disease_id", "disease_family_id"]], on="disease_id", validate="1:1")
            rows["positive_hpo_count"] = rows.disease_id.map(phenotype_counts).fillna(0).astype(int)
            rows["phenotype_count_group"] = pd.cut(
                rows.positive_hpo_count, bins=[-1, 5, 15, 30, np.inf],
                labels=["0-5", "6-15", "16-30", ">30"],
            ).astype(str)
            rows["direct_coverage_group"] = np.select(
                [rows.direct_annotated_positives.eq(0),
                 rows.direct_annotated_positives.eq(rows.candidate_positives) & rows.candidate_positives.gt(0)],
                ["none", "all_candidate_positives"], default="partial",
            )
            for table in (rows, positives):
                table["fold"], table["method"] = fold, method
            all_rows.append(rows)
            all_positives.append(positives)
            logger.info("Evaluated fold=%d method=%s MRR=%.6f Recall500=%.4f",
                        fold, method, rows.mrr.mean(), rows.recall_at_500.mean())
    rows, positives = pd.concat(all_rows, ignore_index=True), pd.concat(all_positives, ignore_index=True)
    if rows.duplicated(["method", "disease_id"]).any() or set(rows.disease_id) != set(assignments.disease_id):
        raise ValueError("Missing or repeated test queries")
    summary = {method: aggregate(rows.loc[rows.method.eq(method)]) for method in METHODS}
    per_fold = [{"fold": int(fold), "method": method, **aggregate(group)}
                for (fold, method), group in rows.groupby(["fold", "method"])]
    strata = []
    for column in ("phenotype_count_group", "direct_coverage_group"):
        for (method, group_name), group in rows.groupby(["method", column]):
            strata.append({"method": method, "stratum": column, "group": group_name, **aggregate(group)})
    buckets = positives.groupby(["method", "rank_bucket"]).size().rename("relations").reset_index()
    intervals = {
        method: paired_bootstrap(
            rows, method, seed=int(config["random_seed"]),
            iterations=int(config["ranking_diagnostics"]["bootstrap_iterations"]),
        ) for method in (*SEMANTIC_METHODS, *ABLATIONS)
    }
    rows.to_parquet(destination / "per_disease_metrics.parquet", index=False)
    positives.to_parquet(destination / "positive_gene_diagnostics.parquet", index=False)
    pd.DataFrame(per_fold).to_parquet(destination / "per_fold_metrics.parquet", index=False)
    pd.DataFrame(strata).to_parquet(destination / "stratified_metrics.parquet", index=False)
    buckets.to_parquet(destination / "rank_buckets.parquet", index=False)
    write_json(destination / "comparison.json", {
        "absolute_metrics": summary, "paired_vs_expanded_rwr": intervals,
        "per_fold": per_fold, "strata": strata, "positive_rank_buckets": buckets.to_dict("records"),
        "policy": {
            "candidate_genes": len(candidates), "macro_disease_average": True,
            "all_reference_positives_in_recall_denominator": True,
            "tie_break": "numeric NCBI Gene ID ascending", "seed": config["random_seed"],
            "bootstrap_iterations": config["ranking_diagnostics"]["bootstrap_iterations"],
            "bootstrap": "exploratory original-anchor family clusters; biological overlap remains",
            "selection": "all variants predeclared; no test-driven parameter or winner selection",
            "historical_v0": "descriptive only; not identically embargoed",
        },
    })
    lines = [
        "# Retrieval, semantics and relation ablation results", "",
        "All methods use 451 frozen queries and 16,606 candidates. Historical V0 is descriptive only.",
        "New methods use the same expanded, embargo-controlled annotations and strict-training IC.",
        "No test-driven tuning; shared historical-validation alpha. Relation removal redistributes remaining budgets.", "",
        "| Method | MRR | Hit@20 | Recall@20 | Recall@100 | Recall@500 | Recall@1000 | Hit@500 | Median rank |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in summary.items():
        values = [metrics[key] for key in ("mrr", "hit_at_20", "recall_at_20", "recall_at_100",
                                         "recall_at_500", "recall_at_1000", "hit_at_500", "median_first_positive_rank")]
        lines.append(f"| {method} | " + " | ".join(f"{value:.6f}" for value in values) + " |")
    lines.extend([
        "", "## Interpretation limits", "",
        "- Recall@500 is recovery of known relations, not the fraction of diseases with a hit (Hit@500).",
        "- Top-500 reranking can only reorder retrieved candidates; reference genes outside the shortlist remain missed.",
        "- Median rank excludes queries without a candidate-positive; other metrics retain those queries as zeros.",
        "- Numeric-ID tie breaking can produce artificial recovery among zero-scored genes; tie diagnostics are saved.",
        "- Semantic baselines ignore edge magnitudes beyond positive evidence; BMA is unweighted, query-directed scores use frequency×IC.",
        "- IC remains based on strict cardiovascular training diseases; its suitability for all-disease semantics is not optimized here.",
        "- Original family anchors can overlap biologically; bootstrap intervals are exploratory, not confirmatory.",
        "- This is disease-level label recovery, not independent clinical or causal validation.",
        "- No default system algorithm, old output or raw file was replaced.", "",
    ])
    (destination / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run a resumable independent experiment with frozen input/code contracts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/ranking_diagnostics.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("run-id must be a single safe directory name")
    config = load_config(args.config)
    settings = config["ranking_diagnostics"]
    if (settings["alpha_policy"] != "fixed_expansion_alpha"
            or tuple(settings["semantic_methods"]) != SEMANTIC_METHODS
            or tuple(settings["ablation_methods"]) != tuple(ABLATIONS)):
        raise ValueError("This experiment requires the fixed predeclared method set")
    destination = Path(settings["outputs_dir"]) / args.run_id
    validate_destination(destination, config)
    if destination.exists() and not args.resume:
        raise FileExistsError("Run already exists; use --resume for identical inputs and code")
    logger = configure_logging(logger_name=__name__)
    logger.info("Checking frozen expansion inputs")
    inputs = source_inputs(config)
    root = Path(config["project_root"])
    code = [Path(__file__).resolve(), *sorted((root / "src/phenotype_network_v0").rglob("*.py"))]
    effective = {
        "inputs": {name: source_fingerprint(path) for name, path in inputs.items()},
        "code": {str(path.relative_to(root)): source_fingerprint(path) for path in code},
        "methods": list(METHODS), "budgets": config["relation_budget"], "rwr": config["rwr"],
        "seed": config["random_seed"], "settings": {
            name: str(value) if isinstance(value, Path) else value for name, value in settings.items()
        },
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow")},
    }
    contract_hash = rwr_config_hash(effective)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["contract_hash"] != contract_hash:
            raise ValueError("Cannot resume with changed inputs, configuration or code")
    else:
        manifest = {
            "status": "running", "contract_hash": contract_hash, "contract": effective,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv, "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
            ).stdout.strip(),
            "git_status": subprocess.run(
                ["git", "status", "--short"], cwd=root, capture_output=True, text=True, check=True,
            ).stdout.splitlines(),
        }
    write_json(manifest_path, {**manifest, "status": "running"})
    predict(config, destination, inputs, contract_hash, logger)
    logger.info("All predictions frozen; starting reference-label evaluation")
    # No input may change while the run is active.
    if {name: source_fingerprint(path) for name, path in inputs.items()} != effective["inputs"]:
        raise ValueError("Inputs changed during experiment")
    report(config, destination, inputs, contract_hash, logger)
    artifacts = [path for path in destination.rglob("*") if path.is_file() and path != manifest_path]
    write_json(manifest_path, {
        **manifest, "status": "complete", "outputs": {
            str(path.relative_to(destination)): source_fingerprint(path) for path in sorted(artifacts)
        },
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    logger.info("Complete: %s", destination)


if __name__ == "__main__":
    main()
