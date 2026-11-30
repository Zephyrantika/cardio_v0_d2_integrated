"""Unified, immutable-run orchestration; labels/evidence are evaluator-only."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import re
import uuid

import numpy as np
import pandas as pd
from scipy.sparse import save_npz

from phenotype_network_v0.evaluation.ranking_metrics import evaluate_ordered_ranking
from phenotype_network_v0.graph.graph_builder import GraphResult, compose_transition_matrix, write_graph_outputs
from phenotype_network_v0.models.rwr import run_rwr
from cardio_mechanism_system import __version__
from cardio_mechanism_system.display import display_labels
from cardio_mechanism_system.evidence import external_evidence, module_annotations
from cardio_mechanism_system.graph import FoldGraph, load_fold_graph
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.mechanism import learn_mechanism, membership_consensus, module_stability, node_contributions
from cardio_mechanism_system.paths import edge_contributions, evidence_paths
from cardio_mechanism_system.query import PhenotypeQuery, normalize_query, seed_vector
from cardio_mechanism_system.ranking import live_hiphive, load_frozen_hiphive, rank_scores
from cardio_mechanism_system.report import write_report
from cardio_mechanism_system.statistics import degree_controls, module_enrichment


def disease_payload(
    disease_id: str, paths: dict[str, Path], *, fold: int | None = None,
) -> dict[str, Any]:
    """Read only phenotypes and split assignment, never disease-gene labels."""
    if not re.fullmatch(r"MONDO:[0-9]{7}", disease_id):
        raise ValueError("Expected MONDO disease identifier")
    assignments = pd.read_parquet(paths["folds"] / "disease_fold_assignments.parquet")
    matches = assignments.loc[assignments.disease_id.eq(disease_id)]
    if len(matches) != 1:
        raise ValueError("Disease is not uniquely assigned; provide a deidentified query file with fold")
    selected_fold = int(matches.iloc[0].fold) if fold is None else fold
    table = pd.read_parquet(
        paths["processed"] / "cardiovascular_disease_phenotypes.parquet",
        filters=[("disease_id", "==", disease_id)],
    )
    if table.empty:
        raise ValueError("Disease has no HPO query; supply curated phenotypes, not guessed clinical values")
    return {
        "query_id": disease_id.replace(":", "_"), "disease_id": disease_id, "fold": selected_fold,
        "phenotypes": [
            {"id": str(row.hpo_id), "weight": float(row.frequency_weight),
             "source": str(row.source_database)}
            for row in table.itertuples(index=False)
        ], "clinical_measurements": [],
    }


def _safe_destination(path: Path, paths: dict[str, Path]) -> None:
    resolved = path.resolve()
    if any(part.lower() == "raw" for part in resolved.parts):
        raise ValueError("System artifacts must never be written under a raw directory")
    if resolved == paths["data_root"]:
        raise ValueError("Artifact destination cannot be the source repository root")
    if resolved.is_relative_to(paths["processed"]) or resolved.is_relative_to(paths["folds"]):
        raise ValueError("Artifact destination cannot be inside read-only processed/fold inputs")


def _evaluate(
    query: PhenotypeQuery, rankings: dict[str, pd.DataFrame], processed: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Read known labels only after complete rankings have been frozen to disk."""
    if query.disease_id is None:
        raise ValueError("Evaluation requires a disease_id with known benchmark labels")
    labels = pd.read_parquet(
        processed / "cardiovascular_disease_genes.parquet",
        filters=[("disease_id", "==", query.disease_id)],
    )
    positives = set(labels.gene_id.astype(str))
    metrics = {
        name: evaluate_ordered_ranking(table.gene_id.astype(str), positives)
        for name, table in rankings.items()
    }
    audit = pd.DataFrame([
        {"gene_id": gene, "reason": "outside_candidate_universe"}
        for gene in sorted(positives - set(next(iter(rankings.values())).gene_id), key=int)
    ], columns=["gene_id", "reason"])
    return metrics, audit


def run_system(
    config: dict[str, Any], payload: dict[str, Any], *, evaluate: bool = False,
    live_service: bool = False, run_id: str | None = None,
    prepared_graph: FoldGraph | None = None,
) -> Path:
    """Produce one complete report with no overwrite of previous runs."""
    logger = configure_logger()
    paths = config["resolved_paths"]
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", run_id) or run_id in {".", ".."}:
        raise ValueError("Unsafe run identifier")
    query_id = str(payload.get("query_id") or str(payload.get("disease_id")).replace(":", "_"))
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", query_id) or query_id in {".", ".."}:
        raise ValueError("Unsafe query identifier")
    folder = paths["output_root"] / run_id / query_id
    graph_folder = paths["system_graphs"] / run_id / query_id
    if folder.is_relative_to(graph_folder) or graph_folder.is_relative_to(folder):
        raise ValueError("Graph and report artifacts require disjoint destinations")
    for destination in (folder, graph_folder):
        _safe_destination(destination, paths)
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing run: {destination}")
    folder.mkdir(parents=True)
    status = {"schema_version": 1, "status": "running", "run_id": run_id, "query_id": query_id}
    write_json(folder / "manifest.json", status)
    stage = "graph_and_query"
    try:
        logger.info("stage=graph_and_query query=%s", query_id)
        graph = prepared_graph or load_fold_graph(
            paths, int(payload["fold"]), config["relation_budget"], payload.get("disease_id"),
        )
        if graph.manifest["fold"] != payload["fold"] or payload.get("disease_id") in graph.train:
            raise ValueError("Prepared graph fold does not isolate this disease")
        nodes = graph.node_map
        hpo_path = paths["processed"] / "hpo_nodes.parquet"
        query, query_audit, query_qc = normalize_query(payload, pd.read_parquet(hpo_path), nodes)
        query.phenotypes.to_parquet(folder / "query_phenotypes.parquet", index=False)
        query.measurements.to_parquet(folder / "clinical_measurements.parquet", index=False)
        query_audit.to_parquet(folder / "query_audit.parquet", index=False)
        graph.audit.to_parquet(folder / "graph_audit.parquet", index=False)
        seeds = seed_vector(query, nodes, graph.hpo_ic)
        write_graph_outputs(
            GraphResult(nodes, graph.relations, compose_transition_matrix(graph.relations, config["relation_budget"]), graph.qc),
            graph_folder,
        )
        stage = "ranking"
        gene_rows = nodes.loc[nodes.node_type.eq("gene")]
        candidates = tuple(gene_rows.node_id.astype(str))
        indices = gene_rows.node_index.to_numpy(dtype=int)
        baseline = run_rwr(
            compose_transition_matrix(graph.relations, config["relation_budget"]), seeds,
            alpha=float(config["propagation"]["alpha"]), tolerance=float(config["propagation"]["tolerance"]),
            max_iterations=int(config["propagation"]["max_iterations"]),
        )
        if not baseline.converged:
            raise ValueError("Baseline propagation did not converge")
        rwr_ranking = rank_scores(candidates, baseline.scores[indices, 0])
        if config["ranking"]["engine"] == "hiphive":
            if live_service:
                ranking, ranking_audit, ranking_metadata = live_hiphive(query, candidates, config["ranking"])
            else:
                ranking, ranking_audit, ranking_metadata = load_frozen_hiphive(
                    paths["hiphive_store"], query, candidates,
                    expected_params=str(config["ranking"].get("prioritiser_params", "")),
                )
        else:
            if live_service:
                raise ValueError("--live-hiphive requires ranking.engine=hiphive")
            ranking, ranking_audit = rwr_ranking.copy(), pd.DataFrame(columns=["field", "original_id", "resolved_id", "reason"])
            ranking_metadata = {
                "engine": "rwr", "protocol": "train_only_network", "labels_used": False, "query_weights_used": True,
            }
        # Freeze prediction artifacts before external evidence or labels are read.
        ranking.to_parquet(folder / "primary_ranking.parquet", index=False)
        rwr_ranking.to_parquet(folder / "rwr_ranking.parquet", index=False)
        ranking_audit.to_parquet(folder / "ranking_audit.parquet", index=False)
        stage = "joint_mechanism"
        logger.info("stage=joint_mechanism query=%s", query_id)
        mechanism = learn_mechanism(graph.relations, nodes, seeds, config, seed=config["seed"])
        save_npz(graph_folder / "mechanism_transition_matrix.npz", mechanism.transition)
        write_json(graph_folder / "mechanism_diagnostics.json", mechanism.diagnostics)
        modules, stability = module_stability(
            mechanism, graph.relations, nodes, seeds, config, seed=config["seed"],
        )
        modules.to_parquet(folder / "modules.parquet", index=False)
        stability.to_parquet(folder / "stability_runs.parquet", index=False)
        membership_consensus(modules, stability).to_parquet(folder / "membership_consensus.parquet", index=False)
        stage = "contributions_and_paths"
        logger.info("stage=contributions_and_paths query=%s", query_id)
        contributions = node_contributions(
            mechanism, graph.relations, nodes, seeds, config, seed=config["seed"],
        )
        mechanism_ranking = rank_scores(candidates, mechanism.scores[indices])
        mechanism_ranking.to_parquet(folder / "mechanism_ranking.parquet", index=False)
        targets = list(dict.fromkeys(
            ranking.head(config["explanations"]["top_ranked_genes"]).gene_id.tolist()
            + mechanism_ranking.head(config["explanations"]["top_ranked_genes"]).gene_id.tolist()
        ))
        path_table = evidence_paths(
            mechanism, nodes, seeds, targets,
            maximum_paths=config["explanations"]["paths_per_gene"],
            beam_width=config["explanations"]["beam_width"],
        )
        edge_table = edge_contributions(
            mechanism, path_table, graph.relations, nodes, seeds, config, seed=config["seed"],
        )
        contributions.to_parquet(folder / "node_contributions.parquet", index=False)
        path_table.to_parquet(folder / "paths.parquet", index=False)
        edge_table.to_parquet(folder / "edge_contributions.parquet", index=False)
        mechanism_columns = mechanism_ranking[["gene_id", "score", "rank"]].rename(
            columns={"score": "mechanism_score", "rank": "mechanism_rank"},
        )
        ranking = ranking.merge(mechanism_columns, on="gene_id", validate="one_to_one", sort=False)
        ranking["has_mechanism_path"] = ranking.gene_id.isin(set(path_table.gene_id))
        ranking["path_searched"] = ranking.gene_id.isin(targets)
        ranking["in_discovered_module"] = ranking.gene_id.isin(
            {gene for members in modules.gene_ids for gene in members}
        )
        ranking.to_parquet(folder / "ranking.parquet", index=False)
        stage = "post_freeze_evidence_and_evaluation"
        labels, disease_name, display_audit, display_metadata = display_labels(
            nodes, paths["processed"], query.disease_id,
        )
        labels.to_parquet(folder / "node_labels.parquet", index=False)
        display_audit.to_parquet(folder / "display_audit.parquet", index=False)
        gene_names = labels.loc[labels.node_type.eq("gene")].set_index("node_id").node_name
        ranking["gene_symbol"] = ranking.gene_id.map(gene_names).fillna("")
        ranking.to_parquet(folder / "ranking.parquet", index=False)
        annotations, annotation_metadata = module_annotations(modules, paths["processed"])
        evidence, evidence_audit, evidence_metadata = external_evidence(
            paths["processed"], query.disease_id, targets, config["evidence"], graph.manifest["graph_sources"],
        )
        annotations.to_parquet(folder / "module_annotations.parquet", index=False)
        evidence.to_parquet(folder / "external_evidence.parquet", index=False)
        evidence_audit.to_parquet(folder / "evidence_audit.parquet", index=False)
        statistics_metadata = {"status": "not_enabled"}
        if config.get("statistics", {}).get("enabled"):
            settings = config["statistics"]
            enrichment, enrichment_audit, enrichment_metadata = module_enrichment(
                modules, candidates, paths["processed"],
                minimum_genes=int(settings.get("annotation_minimum_genes", 5)),
            )
            controls, null_runs, control_metadata = degree_controls(
                modules, nodes, graph.relations["gene_gene"], mechanism.scores,
                runs=int(settings.get("degree_null_runs", 200)), seed=config["seed"],
            )
            enrichment.to_parquet(folder / "module_enrichment.parquet", index=False)
            enrichment_audit.to_parquet(folder / "enrichment_audit.parquet", index=False)
            controls.to_parquet(folder / "degree_controls.parquet", index=False)
            null_runs.to_parquet(folder / "degree_null_runs.parquet", index=False)
            statistics_metadata = {
                "status": "descriptive_only", "enrichment": enrichment_metadata, "degree_controls": control_metadata,
                "fdr_threshold": float(settings.get("fdr_threshold", .05)),
                "fdr_below_threshold_count": int(enrichment.q_value.le(settings.get("fdr_threshold", .05)).sum()),
                "post_selection_calibrated": False, "independent_disease_validation": False,
            }
        metrics = None
        if evaluate:
            metrics, evaluation_audit = _evaluate(query, {
                "primary": ranking, "rwr": rwr_ranking, "mechanism": mechanism_ranking,
            }, paths["processed"])
            write_json(folder / "metrics.json", metrics)
            evaluation_audit.to_parquet(folder / "evaluation_audit.parquet", index=False)
        provenance = {
            **status, "status": "complete", "system_version": __version__, "disease_id": query.disease_id,
            "fold": query.fold, "seed": config["seed"], "query": query_qc, "graph": graph.manifest,
            "source_data_root": str(paths["data_root"]),
            "disease_name": disease_name, "display_labels": display_metadata, "runtime": runtime_versions(),
            "ranking": ranking_metadata, "mechanism": mechanism.diagnostics,
            "config_sha256": file_hash(config["config_path"]), "external_evidence": evidence_metadata,
            "module_annotations": annotation_metadata,
            "module_statistics": statistics_metadata,
            "effective_parameters": {k: config[k] for k in (
                "relation_budget", "propagation", "modules", "stability", "explanations", "statistics",
            ) if k in config},
            "effective_ranking": config["ranking"],
            "effective_evidence": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in config["evidence"].items()
            },
            "evaluation_labels_sha256": (
                file_hash(paths["processed"] / "cardiovascular_disease_genes.parquet") if evaluate else None
            ),
            "graph_artifact_id": f"{run_id}/{query_id}",
            "clinical_mode": "schema_only_not_used_for_prediction",
            "known_labels_read_after_prediction_freeze": evaluate,
            "path_search": {
                "target_count": len(targets), "path_count": len(path_table),
                "primary_top_k": config["explanations"]["top_ranked_genes"],
                "primary_top_k_coverage": float(
                    ranking.head(config["explanations"]["top_ranked_genes"]).has_mechanism_path.mean()
                ),
                "bounded_beam_search": True, "all_paths_exhaustive": False,
            },
            "output_sha256": {},
            "graph_output_sha256": {
                file.name: file_hash(file) for file in sorted(graph_folder.iterdir()) if file.is_file()
            },
        }
        write_report(
            folder, provenance, ranking, modules, contributions, path_table, evidence, annotations,
            metrics, query.phenotypes, labels, edge_table,
        )
        provenance["output_sha256"] = {
            file.name: file_hash(file) for file in sorted(folder.iterdir())
            if file.is_file() and file.name != "manifest.json"
        }
        write_json(folder / "manifest.json", provenance)
        logger.info("stage=complete query=%s report=%s", query_id, folder / "report.html")
        return folder
    except Exception as error:
        write_json(folder / "manifest.json", {**status, "status": "failed", "stage": stage, "error": str(error)})
        raise
