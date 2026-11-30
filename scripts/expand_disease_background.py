"""Prepare and evaluate leakage-embargoed all-disease RWR background expansion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pronto
import pyarrow as pa
import pyarrow.parquet as pq

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import (
    build_background_edges,
    build_disease_embargo,
    load_all_disease_background,
    source_fingerprint,
)
from phenotype_network_v0.data.fold_builder import _compute_train_ic, _parent_lookup, _phenotype_sets
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import build_heterogeneous_graph, write_graph_outputs
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.rwr import build_seed_matrix, rank_rwr_query, run_rwr, rwr_config_hash

ARMS = ("strict_control", "expanded")
METRICS = ("mrr", "hit_at_10", "hit_at_20", "recall_at_10", "recall_at_20", "best_positive_rank")


def _write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_ids(path: Path) -> set[str]:
    return set(path.read_text(encoding="utf-8").split())


def _roots(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    settings = config["background_expansion"]
    return tuple(Path(settings[key]) for key in ("data_dir", "graphs_dir", "outputs_dir"))


def _check_destinations(config: dict[str, Any]) -> None:
    destinations = _roots(config)
    protected = [Path(config["paths"][key]) for key in ("raw", "folds", "processed", "graphs", "outputs")]
    for destination in destinations:
        if any(destination == path or destination in path.parents or
               destination.is_relative_to(Path(config["paths"]["raw"])) for path in protected):
            raise ValueError(f"Unsafe expansion destination: {destination}")
    for i, destination in enumerate(destinations):
        if any(destination == other or destination.is_relative_to(other) or other.is_relative_to(destination)
               for other in destinations[i + 1:]):
            raise ValueError("Expansion destinations must be separate directories")
    if config["background_expansion"]["alpha_policy"] != "fixed_historical_validation":
        raise ValueError("Only fixed_historical_validation alpha policy is implemented")


def prepare(config: dict[str, Any], *, overwrite: bool, logger: Any) -> None:
    """Build shared source audit and fold-specific matched-control/expanded edges."""
    root, _, outputs = _roots(config)
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise FileExistsError(f"Prepared data already exists: {root}; use --overwrite")
    root.mkdir(parents=True, exist_ok=True)
    processed, folds = (Path(config["paths"][key]) for key in ("processed", "folds"))
    source_paths = {
        "hpoa": Path(config["hpo"]["annotation_file"]),
        "genes_to_disease": Path(config["hpo"]["gene_disease_file"]),
        "mondo": Path(config["mondo"]["ontology_file"]),
        "hpo_nodes": processed / "hpo_nodes.parquet",
        "obsolete_hpo_mapping": Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet",
        "benchmark_phenotypes": processed / "cardiovascular_disease_phenotypes.parquet",
        "benchmark_genes": processed / "cardiovascular_disease_genes.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        "hpo_edges": processed / "hpo_edges.parquet",
    }
    logger.info("Loading MONDO and all-disease sources")
    ontology = pronto.Ontology(source_paths["mondo"], encoding="utf-8")
    nodes = pd.read_parquet(source_paths["hpo_nodes"])
    background = load_all_disease_background(
        source_paths["hpoa"], source_paths["genes_to_disease"], ontology, nodes,
        pd.read_parquet(source_paths["obsolete_hpo_mapping"]),
    )
    background.phenotypes.to_parquet(root / "source_phenotypes.parquet", index=False)
    background.genes.to_parquet(root / "source_genes.parquet", index=False)
    background.mapping.to_parquet(root / "disease_mapping.parquet", index=False)
    background.audit.to_parquet(root / "source_audit.parquet", index=False)
    assignments = pd.read_parquet(source_paths["assignments"])
    benchmark_ids = set(assignments.disease_id)
    base_phenotypes = pd.read_parquet(source_paths["benchmark_phenotypes"])
    base_genes = pd.read_parquet(source_paths["benchmark_genes"])
    candidates = set(pd.read_parquet(source_paths["candidates"]).gene_id.astype(str))
    public_usable = set(background.phenotypes.disease_id) & set(background.genes.disease_id)
    parents = _parent_lookup(pd.read_parquet(source_paths["hpo_edges"]))
    phenotype_sets = _phenotype_sets(base_phenotypes)
    all_hpo_ids = tuple(sorted(nodes.hpo_id))
    summary = []
    for fold in range(int(config["number_of_folds"])):
        baseline_folder, folder = folds / f"fold_{fold}", root / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        train = _read_ids(baseline_folder / "train_diseases.txt")
        validation = _read_ids(baseline_folder / "val_diseases.txt")
        test = _read_ids(baseline_folder / "test_diseases.txt")
        if train & (validation | test) or validation & test or train | validation | test != benchmark_ids:
            raise ValueError(f"Invalid disease split in fold {fold}")
        embargo = build_disease_embargo(validation | test, assignments, ontology)
        blocked = set(embargo.disease_id)
        allowed_train = train - blocked
        extras = public_usable - benchmark_ids - blocked
        if not allowed_train or not extras:
            raise ValueError(f"No usable training/background diseases for fold {fold}")
        embargo.to_parquet(folder / "embargo.parquet", index=False)
        # Recompute once from embargo-compliant cardiovascular training data.
        # Both arms use exactly this IC, including query seed weights.
        ic = _compute_train_ic(allowed_train, phenotype_sets, all_hpo_ids, parents)
        ic.to_parquet(folder / "train_hpo_ic.parquet", index=False)
        statuses = background.mapping.copy()
        statuses["status"] = np.select(
            [statuses.disease_id.isna(), statuses.disease_id.isin(blocked),
             statuses.disease_id.isin(benchmark_ids), statuses.disease_id.isin(extras)],
            ["unresolved", "embargoed", "benchmark_not_added_as_external", "included_background"],
            default="missing_phenotypes_or_genes",
        )
        statuses.to_parquet(folder / "source_disease_decisions.parquet", index=False)
        combined_p = pd.concat([
            base_phenotypes.loc[base_phenotypes.disease_id.isin(allowed_train)],
            background.phenotypes.loc[background.phenotypes.disease_id.isin(extras)],
        ], ignore_index=True, sort=False)
        combined_g = pd.concat([
            base_genes.loc[base_genes.disease_id.isin(allowed_train)],
            background.genes.loc[background.genes.disease_id.isin(extras)],
        ], ignore_index=True, sort=False)
        fold_qc: dict[str, Any] = {
            "fold": fold, "historical_train_diseases": len(train),
            "strict_train_diseases": len(allowed_train),
            "historical_train_diseases_embargoed": sorted(train & blocked),
            "extra_diseases": len(extras), "embargo_diseases": len(blocked),
            "validation_diseases": len(validation), "test_diseases": len(test),
            "source_disease_decision_counts": {
                str(key): int(value) for key, value in statuses.status.value_counts().items()
            },
            "checks": {}, "arms": {},
        }
        for arm in ARMS:
            allowed = allowed_train | (extras if arm == "expanded" else set())
            edges, outside, qc = build_background_edges(
                combined_p, combined_g, allowed, ic, candidates,
                float(config["folds"]["weight_clip_quantile"]),
            )
            contributors = {str(value) for values in edges.contributing_disease_ids for value in values}
            check = not contributors & blocked
            if not check:
                raise ValueError(f"Embargo violation in fold {fold} {arm}")
            fold_qc["checks"][f"{arm}_no_embargoed_contributors"] = check
            fold_qc["arms"][arm] = qc
            arm_dir = folder / arm
            arm_dir.mkdir(exist_ok=True)
            edges.to_parquet(arm_dir / "phenotype_gene_edges.parquet", index=False)
            outside.to_parquet(arm_dir / "outside_candidate_audit.parquet", index=False)
            pd.DataFrame({"disease_id": sorted(allowed)}).to_parquet(
                arm_dir / "allowed_diseases.parquet", index=False,
            )
        _write_json(folder / "preparation_qc.json", fold_qc)
        summary.append(fold_qc)
        logger.info("Prepared fold=%d strict_train=%d excluded_old_train=%d extra=%d genes=%d->%d",
                    fold, len(allowed_train), len(train & blocked), len(extras),
                    fold_qc["arms"]["strict_control"]["output_connected_genes"],
                    fold_qc["arms"]["expanded"]["output_connected_genes"])
    _write_json(root / "manifest.json", {
        "sources": {key: source_fingerprint(value) for key, value in source_paths.items()},
        "source_qc": background.qc, "folds": summary,
        "ic_policy": "strict_cardiovascular_train_only_shared_between_arms",
        "edge_weight_policy": "unchanged_v0_frequency_times_ic_over_disease_gene_and_phenotype_counts",
        "candidate_policy": "historical_v0_fixed_universe",
        "external_validation": "not_read_or_used",
    })
    _write_json(outputs / "preparation_summary.json", summary)


def run_experiment(config: dict[str, Any], *, fold_indices: list[int], overwrite: bool, logger: Any) -> None:
    """Run both embargo-compliant arms with alpha frozen before this experiment."""
    root, graph_root, outputs = _roots(config)
    processed, folds = (Path(config["paths"][key]) for key in ("processed", "folds"))
    common = {
        "hpo_nodes": pd.read_parquet(processed / "hpo_nodes.parquet"),
        "hpo_edges": pd.read_parquet(processed / "hpo_edges.parquet"),
        "candidates": pd.read_parquet(folds / "candidate_gene_universe.parquet"),
        "string_edges": pd.read_parquet(processed / "string_gene_edges_700.parquet"),
        "reactome_gene_pathway": pd.read_parquet(processed / "reactome_gene_pathway.parquet"),
        "pathways": pd.read_parquet(processed / "reactome_pathways.parquet"),
        "pathway_hierarchy": pd.read_parquet(processed / "reactome_pathway_hierarchy.parquet"),
        "relation_budget": config["relation_budget"],
    }
    phenotypes = pd.read_parquet(processed / "cardiovascular_disease_phenotypes.parquet")
    candidates = tuple(common["candidates"].gene_id.astype(str))
    for fold in fold_indices:
        old_dir = Path(config["paths"]["outputs"]) / "rankings" / f"fold_{fold}" / "rwr"
        old_metrics = json.loads((old_dir / "validation_metrics.json").read_text())
        alpha = float(old_metrics["selected_alpha"])
        if alpha not in config["rwr"]["alpha_grid"]:
            raise ValueError("Historical alpha absent from configured grid")
        test = tuple(sorted(_read_ids(folds / f"fold_{fold}" / "test_diseases.txt")))
        ic = pd.read_parquet(root / f"fold_{fold}" / "train_hpo_ic.parquet")
        for arm in ARMS:
            destination = outputs / f"fold_{fold}" / arm
            graph_dir = graph_root / f"fold_{fold}" / arm
            rankings_path = destination / "rankings.parquet"
            qc_path = destination / "rwr_qc.json"
            edges_path = root / f"fold_{fold}" / arm / "phenotype_gene_edges.parquet"
            effective = {
                "fold": fold, "arm": arm, "alpha": alpha,
                "tolerance": float(config["rwr"]["tolerance"]),
                "max_iterations": int(config["rwr"]["max_iterations"]),
                "source_manifest": source_fingerprint(root / "manifest.json"),
                "edges": source_fingerprint(edges_path),
                "ic": source_fingerprint(root / f"fold_{fold}" / "train_hpo_ic.parquet"),
                "common_inputs": {name: source_fingerprint(path) for name, path in {
                    "hpo_nodes": processed / "hpo_nodes.parquet",
                    "hpo_edges": processed / "hpo_edges.parquet",
                    "string": processed / "string_gene_edges_700.parquet",
                    "reactome": processed / "reactome_gene_pathway.parquet",
                    "pathways": processed / "reactome_pathways.parquet",
                    "hierarchy": processed / "reactome_pathway_hierarchy.parquet",
                    "candidates": folds / "candidate_gene_universe.parquet",
                    "queries": processed / "cardiovascular_disease_phenotypes.parquet",
                    "test_ids": folds / f"fold_{fold}" / "test_diseases.txt",
                }.items()},
                "relation_budget": config["relation_budget"],
            }
            config_hash = rwr_config_hash(effective)
            if rankings_path.exists() and qc_path.exists() and not overwrite:
                saved = json.loads(qc_path.read_text())
                if saved.get("config_hash") != config_hash or not saved.get("converged"):
                    raise ValueError(f"Existing result is stale or incomplete: {destination}")
                logger.info("Verified completed fold=%d arm=%s; skipping", fold, arm)
                continue
            logger.info("Building fold=%d arm=%s graph", fold, arm)
            graph = build_heterogeneous_graph(hpo_gene_edges=pd.read_parquet(edges_path), **common)
            write_graph_outputs(graph, graph_dir, overwrite=overwrite)
            gene_rows = graph.node_map.loc[graph.node_map.node_type.eq("gene")]
            if tuple(gene_rows.node_id.astype(str)) != candidates:
                raise ValueError("Candidate order mismatch")
            seeds, seed_qc = build_seed_matrix(test, phenotypes, ic, graph.node_map)
            logger.info("Running fold=%d arm=%s alpha=%.2f queries=%d", fold, arm, alpha, len(test))
            result = run_rwr(graph.transition, seeds, alpha=alpha,
                             tolerance=effective["tolerance"], max_iterations=effective["max_iterations"])
            if not result.converged:
                raise RuntimeError(f"RWR did not converge: fold={fold} arm={arm}")
            destination.mkdir(parents=True, exist_ok=True)
            temp = rankings_path.with_suffix(".parquet.tmp")
            with pq.ParquetWriter(temp, pa.Table.from_pandas(rank_rwr_query(
                test[0], result.scores[gene_rows.node_index.to_numpy(), 0], candidates,
                alpha=alpha, iterations=result.iterations,
                final_difference=float(result.final_differences[0]), config_hash=config_hash,
            ), preserve_index=False).schema, compression="zstd") as writer:
                for column, disease in enumerate(test):
                    ranking = rank_rwr_query(
                        disease, result.scores[gene_rows.node_index.to_numpy(), column], candidates,
                        alpha=alpha, iterations=result.iterations,
                        final_difference=float(result.final_differences[column]), config_hash=config_hash,
                    )
                    writer.write_table(pa.Table.from_pandas(ranking, preserve_index=False))
            temp.replace(rankings_path)
            _write_json(qc_path, {
                **effective, "config_hash": config_hash, "converged": result.converged,
                "transition_sha256": graph.qc["transition_sha256"],
                "iterations": result.iterations, "seed_qc": seed_qc,
                "candidate_genes": len(candidates), "test_queries": len(test),
                "maximum_final_difference": float(result.final_differences.max()),
                "maximum_mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
                "ranking_sha256": source_fingerprint(rankings_path)["sha256"],
            })
            logger.info("Completed fold=%d arm=%s iterations=%d", fold, arm, result.iterations)


def _ranking_metrics(
    path: Path, expected_queries: set[str], candidate_ids: set[str], known: dict[str, set[str]],
) -> pd.DataFrame:
    ranking = pd.read_parquet(path, columns=["disease_id", "gene_id", "rank"])
    if set(ranking.disease_id) != expected_queries:
        raise ValueError(f"Query set mismatch: {path}")
    rows = []
    for disease, group in ranking.groupby("disease_id", sort=True):
        if len(group) != len(candidate_ids) or set(group.gene_id) != candidate_ids or group["rank"].duplicated().any():
            raise ValueError(f"Incomplete or duplicate candidate ranking: {path} {disease}")
        if group["rank"].min() != 1 or group["rank"].max() != len(candidate_ids):
            raise ValueError(f"Invalid ranking positions: {path} {disease}")
        positives = known.get(str(disease), set())
        positions = group.loc[group.gene_id.isin(positives), "rank"]
        metric = evaluate_positive_ranks(positions, candidate_gene_count=len(candidate_ids),
                                         reference_positive_count=len(positives), recall_ks=(10, 20))
        rows.append({"disease_id": str(disease), **metric,
                     "reference_positives": len(positives), "candidate_positives": len(positions)})
    return pd.DataFrame(rows)


def _aggregate(frame: pd.DataFrame) -> dict[str, Any]:
    result = {metric: float(frame[metric].mean()) for metric in METRICS if metric != "best_positive_rank"}
    result["median_first_positive_rank"] = float(frame.best_positive_rank.median())
    result["queries"] = len(frame)
    result["queries_with_candidate_positive"] = int(frame.best_positive_rank.notna().sum())
    result["reference_positive_relations"] = int(frame.reference_positives.sum())
    result["candidate_positive_relations"] = int(frame.candidate_positives.sum())
    return result


def _paired_intervals(
    rows: pd.DataFrame, *, seed: int, iterations: int,
) -> dict[str, Any]:
    """Resample whole original MONDO anchor families, preserving paired queries."""
    control = rows.loc[rows.arm.eq("strict_control")].set_index("disease_id")
    expanded = rows.loc[rows.arm.eq("expanded")].set_index("disease_id").loc[control.index]
    groups = list(control.groupby("disease_family_id").indices.values())
    rng = np.random.default_rng(seed)
    metrics = [metric for metric in METRICS if metric != "best_positive_rank"]
    delta = expanded[metrics].to_numpy() - control[metrics].to_numpy()
    grouped_sums = np.array([delta[indices].sum(axis=0) for indices in groups])
    group_sizes = np.array([len(indices) for indices in groups])
    draws = np.empty((iterations, len(metrics)))
    for iteration in range(iterations):
        selected = rng.integers(0, len(groups), len(groups))
        draws[iteration] = grouped_sums[selected].sum(axis=0) / group_sizes[selected].sum()
    return {"method": "paired_original_anchor_family_cluster_bootstrap",
            "seed": seed, "iterations": iterations, "families": len(groups),
            "limitations": "Original anchors can overlap through MONDO multiple inheritance; CIs are exploratory.",
            "delta_95_percentile_ci": {
                metric: {"delta": float(delta[:, i].mean()),
                         "low": float(np.quantile(draws[:, i], .025)),
                         "high": float(np.quantile(draws[:, i], .975))}
                for i, metric in enumerate(metrics)}}


def report(config: dict[str, Any], *, logger: Any) -> None:
    """Compare complete absolute metrics and graph coverage on identical queries."""
    root, graph_root, outputs = _roots(config)
    processed, folds = (Path(config["paths"][key]) for key in ("processed", "folds"))
    assignments = pd.read_parquet(folds / "disease_fold_assignments.parquet")
    candidate_ids = set(pd.read_parquet(folds / "candidate_gene_universe.parquet").gene_id.astype(str))
    genes = pd.read_parquet(processed / "cardiovascular_disease_genes.parquet")
    phenotypes = pd.read_parquet(processed / "cardiovascular_disease_phenotypes.parquet")
    known = {str(disease): set(group.gene_id.astype(str)) for disease, group in genes.groupby("disease_id")}
    metric_tables, coverage, per_fold = [], [], []
    consistency_checks = []
    for fold in range(int(config["number_of_folds"])):
        expected = _read_ids(folds / f"fold_{fold}" / "test_diseases.txt")
        historical_graph_dir = Path(config["paths"]["graphs"]) / f"fold_{fold}"
        historical_qc = json.loads((historical_graph_dir / "graph_qc.json").read_text())
        historical_nodes = pd.read_parquet(historical_graph_dir / "node_map.parquet")
        historical_alpha = float(json.loads((Path(config["paths"]["outputs"]) / "rankings" /
                                             f"fold_{fold}" / "rwr" /
                                             "validation_metrics.json").read_text())["selected_alpha"])
        for arm in ("historical_v0", *ARMS):
            if arm == "historical_v0":
                ranking_dir = Path(config["paths"]["outputs"]) / "rankings" / f"fold_{fold}" / "rwr"
                edges_path = folds / f"fold_{fold}" / "phenotype_gene_edges.parquet"
                graph_dir = Path(config["paths"]["graphs"]) / f"fold_{fold}"
            else:
                ranking_dir = outputs / f"fold_{fold}" / arm
                edges_path = root / f"fold_{fold}" / arm / "phenotype_gene_edges.parquet"
                graph_dir = graph_root / f"fold_{fold}" / arm
                qc = json.loads((ranking_dir / "rwr_qc.json").read_text())
                if not qc["converged"] or qc["ranking_sha256"] != source_fingerprint(
                    ranking_dir / "rankings.parquet"
                )["sha256"]:
                    raise ValueError(f"Unverified ranking: {ranking_dir}")
                graph_qc = json.loads((graph_dir / "graph_qc.json").read_text())
                pd.testing.assert_frame_equal(historical_nodes, pd.read_parquet(graph_dir / "node_map.parquet"))
                for relation in ("hpo_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway"):
                    if graph_qc["relation_sha256"][relation] != historical_qc["relation_sha256"][relation]:
                        raise ValueError(f"Non-background relation changed: fold={fold} arm={arm} {relation}")
                if qc["alpha"] != historical_alpha:
                    raise ValueError("Alpha was not shared with the historical validation selection")
                if qc["ic"] != source_fingerprint(root / f"fold_{fold}" / "train_hpo_ic.parquet"):
                    raise ValueError("IC input fingerprint mismatch")
                edge_contributors = {
                    str(disease)
                    for values in pd.read_parquet(edges_path, columns=["contributing_disease_ids"]).contributing_disease_ids
                    for disease in values
                }
                blocked = set(pd.read_parquet(root / f"fold_{fold}" / "embargo.parquet").disease_id)
                if edge_contributors & blocked:
                    raise ValueError("Forbidden disease label found in background edge provenance")
                consistency_checks.append({"fold": fold, "arm": arm, "node_universe_unchanged": True,
                                           "non_background_relations_unchanged": True,
                                           "alpha_shared_with_historical_validation": True,
                                           "no_embargoed_contributors": True})
            metrics = _ranking_metrics(ranking_dir / "rankings.parquet", expected, candidate_ids, known)
            metrics["arm"], metrics["fold"] = arm, fold
            metrics = metrics.merge(assignments[["disease_id", "disease_family_id"]], on="disease_id", validate="1:1")
            metric_tables.append(metrics)
            per_fold.append({"fold": fold, "arm": arm, **_aggregate(metrics)})
            edges = pd.read_parquet(edges_path)
            positive_weight = edges.loc[edges.weight.gt(0) & edges.gene_id.isin(candidate_ids)]
            connected = set(positive_weight.gene_id)
            terms = set(positive_weight.hpo_id)
            query_pheno = phenotypes.loc[phenotypes.disease_id.isin(expected),
                                          ["disease_id", "hpo_id"]].drop_duplicates()
            candidate_relations = [(disease, gene) for disease in sorted(expected)
                                   for gene in sorted(known[disease] & candidate_ids, key=int)]
            coverage.append({
                "fold": fold, "arm": arm, "candidate_genes": len(candidate_ids),
                "hpo_gene_edges": len(positive_weight), "connected_candidate_genes": len(connected),
                "positive_relations": len(candidate_relations),
                "positive_relations_directly_covered": sum(gene in connected for _, gene in candidate_relations),
                "unique_query_hpo_pairs": len(query_pheno),
                "query_hpo_pairs_directly_covered": int(query_pheno.hpo_id.isin(terms).sum()),
                "graph_maximum_row_sum_error": json.loads(
                    (graph_dir / "graph_qc.json").read_text()
                )["maximum_row_sum_error"],
            })
    rows = pd.concat(metric_tables, ignore_index=True)
    if rows.duplicated(["arm", "disease_id"]).any():
        raise ValueError("Test disease evaluated more than once per arm")
    absolute = {arm: _aggregate(group) for arm, group in rows.groupby("arm")}
    intervals = _paired_intervals(rows, seed=int(config["random_seed"]),
                                  iterations=int(config["background_expansion"]["bootstrap_iterations"]))
    output = {
        "absolute_metrics": absolute, "paired_uncertainty": intervals, "per_fold": per_fold,
        "coverage": coverage, "candidate_genes": len(candidate_ids),
        "metrics_policy": "disease_macro; all reference positives in recall denominator; missing positives yield MRR=0",
        "rank_median_policy": "median among queries with at least one candidate positive; counts explicitly reported",
        "alpha_policy": "historical validation-selected alpha fixed and shared between both new arms",
        "main_comparison": "expanded versus strict_control; historical_v0 is descriptive only",
        "consistency_checks": consistency_checks,
    }
    rows.to_parquet(outputs / "per_disease_metrics.parquet", index=False)
    pd.DataFrame(coverage).to_parquet(outputs / "coverage.parquet", index=False)
    pd.DataFrame(per_fold).to_parquet(outputs / "per_fold_metrics.parquet", index=False)
    _write_json(outputs / "comparison.json", output)
    labels = {
        "mrr": "MRR", "hit_at_10": "Hit@10", "hit_at_20": "Hit@20",
        "recall_at_10": "Recall@10", "recall_at_20": "Recall@20",
        "median_first_positive_rank": "Median first-positive rank",
        "queries": "Test diseases", "queries_with_candidate_positive": "Diseases with a candidate positive",
        "reference_positive_relations": "Reference disease-gene relations",
        "candidate_positive_relations": "Candidate-covered disease-gene relations",
    }
    lines = ["# All-disease background expansion: measured results", "",
             "Primary comparison: matched strict control versus expanded background.",
             "Historical V0 is shown for reference, not as an identically embargoed comparator.", "",
             "| Metric | Historical V0 | Strict control | Expanded |", "|---|---:|---:|---:|"]
    for key, label in labels.items():
        values = [absolute[arm][key] for arm in ("historical_v0", *ARMS)]
        lines.append(f"| {label} | " + " | ".join(f"{value:.8f}" if isinstance(value, float) else str(value)
                                                for value in values) + " |")
    ci = intervals["delta_95_percentile_ci"]["mrr"]
    lines.extend(["", f"Paired MRR delta (expanded - control): {ci['delta']:.8f}; exploratory family-bootstrap "
                  f"95% CI [{ci['low']:.8f}, {ci['high']:.8f}].", "",
                  "## Per-fold coverage", "",
                  "| Fold | Arm | Connected genes | HPO-gene edges | Covered test positive relations |",
                  "|---|---|---:|---:|---:|"])
    for item in coverage:
        lines.append(f"| {item['fold']} | {item['arm']} | {item['connected_candidate_genes']} | "
                     f"{item['hpo_gene_edges']} | {item['positive_relations_directly_covered']}/"
                     f"{item['positive_relations']} |")
    lines.extend(["", "## Interpretation boundaries", "",
                  "- No test/validation disease or embargoed MONDO family contributes disease-gene labels.",
                  "- Source aliases resolve to a unique MONDO term; ambiguous/unmapped records are audited, not used.",
                  "- All recorded anchor candidates are embargoed, plus descendants and held-out ancestors.",
                  "- IC is recomputed only from strict cardiovascular training diseases and shared across arms.",
                  "- Candidate universe, PPI/pathways, relation budgets and propagation settings are unchanged.",
                  "- Additional knowledge comes from the same public snapshot, not independent patient validation.",
                  "- Shared genes across genuinely different, non-embargoed diseases are allowed.",
                  "- This is disease-level transfer evaluation, not proof of unseen-gene discovery or causality.",
                  "- Family-bootstrap intervals are exploratory: original anchor clusters can overlap biologically.",
                  "- No test results were used to tune alpha or select an expansion variant.", ""])
    (outputs / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Comparison complete: strict MRR=%.8f expanded MRR=%.8f delta=%.8f CI=[%.8f,%.8f]",
                absolute["strict_control"]["mrr"], absolute["expanded"]["mrr"],
                ci["delta"], ci["low"], ci["high"])


def main() -> None:
    """Execute a resumable, non-overwriting experiment in separate directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] /
                        "configs/background_expansion.yaml")
    parser.add_argument("--stage", choices=("prepare", "run", "report", "all"), default="all")
    parser.add_argument("--fold", type=int, help="Run one fold; report always requires all folds")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    logger = configure_logging(logger_name=__name__)
    _check_destinations(config)
    indices = [args.fold] if args.fold is not None else list(range(int(config["number_of_folds"])))
    if any(index < 0 or index >= int(config["number_of_folds"]) for index in indices):
        raise ValueError("--fold is outside configured range")
    if args.stage in ("prepare", "all"):
        prepare(config, overwrite=args.overwrite, logger=logger)
    if args.stage in ("run", "all"):
        run_experiment(config, fold_indices=indices, overwrite=args.overwrite, logger=logger)
    if args.stage in ("report", "all"):
        report(config, logger=logger)


if __name__ == "__main__":
    main()
