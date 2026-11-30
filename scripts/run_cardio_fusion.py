"""Run the frozen cross-score CAD fusion, mechanism diagnostics and evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.fusion import background_adjustment, fuse_rankings
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.ranking import load_frozen_hiphive
from cardio_mechanism_system.simplified import clamped_diffusion, current_paths
from phenotype_network_v0.data.cardio_l2g import map_l2g_records
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from phenotype_network_v0.models.rwr import run_rwr

ROOT = Path(__file__).resolve().parents[1]
NEW_CODE = ["scripts/run_cardio_fusion.py", "scripts/fetch_cardio_l2g.py",
    "src/cardio_mechanism_system/fusion.py", "src/phenotype_network_v0/data/cardio_l2g.py"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_entries(entries: dict[str, str]) -> None:
    for path, expected in entries.items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f"Frozen artifact differs: {path}")


def load_context(run_id: str) -> tuple[Path, Path, dict[str, Any], dict[str, Any], Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Unsafe run identifier")
    out = ROOT / "outputs/cardio_fusion" / run_id
    protocol = read_json(out / "protocol.json")
    verify_entries(protocol["input_sha256"])
    settings = protocol["configuration"]
    parent = read_json(ROOT / settings["parent_run"] / "completion_manifest.json")
    for key in ("code_sha256", "input_raw_sha256", "artifact_sha256"):
        verify_entries(parent[key])
    freeze = out / "prediction_freeze.json"
    if freeze.exists():
        frozen = read_json(freeze)
        verify_entries(frozen["code_sha256"])
        verify_entries(frozen["input_sha256"])
        verify_entries(frozen["prediction_sha256"])
    spec = importlib.util.spec_from_file_location("simplified_fusion_parent", ROOT / "scripts/run_cardio_simplified.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    config = module.load_config(ROOT / settings["baseline_config"])
    data = ROOT / settings["processed_root"] / run_id
    return out, data, settings, config, module


def predict(out: Path, data: Path, settings: dict[str, Any], config: dict[str, Any], module: Any) -> None:
    if (out / "prediction_freeze.json").exists():
        raise FileExistsError("Predictions already frozen")
    data.mkdir(parents=True, exist_ok=False)
    query, candidates, _, query_qc = module.ranking_inputs(config)
    primary, _, metadata = load_frozen_hiphive(config["hiphive_store"], query, candidates.gene_id.tolist(),
        expected_params=config["ranking"]["prioritiser_params"])
    parent_data = ROOT / settings["parent_data"]
    historical = pd.read_parquet(parent_data / "hiphive_baseline.parquet")
    if not primary.equals(historical):
        raise ValueError("HiPhive baseline replay differs")
    pops = pd.read_parquet(parent_data / "published_pops_gene_evidence.parquet").rename(columns={"pops_score": "evidence_score"})
    evidence = {"pops": pops}
    pops.to_parquet(data / "pops_evidence.parquet", index=False)
    methods = {"hiphive": ["hiphive"], "pops_cad2022": ["pops"], "rrf_hiphive_cad2022": ["hiphive", "pops"]}
    raw_root = ROOT / settings["raw_root"] / out.name
    l2g_root = raw_root / "l2g_v2"
    inputs = [config["candidate_file"], config["query_file"], config["hpo_nodes"],
        config["hiphive_store"] / "manifest.json", config["hiphive_store"] / "scores.parquet",
        parent_data / "published_pops_gene_evidence.parquet"]
    source_status = {"pops_cad2022": "published_partial_window_available",
        "full_pops": "official_Google_Docs_and_Dropbox_routes_timed_out_not_obtained", "l2g": "unavailable"}
    if (l2g_root / "acquisition_complete.json").exists():
        receipt = read_json(l2g_root / "acquisition_complete.json")
        verify_entries({str(l2g_root / name): digest for name, digest in receipt["raw_file_sha256"].items()})
        l2g, lineage, audit, qc = map_l2g_records(read_json(l2g_root / "collected_credible_sets.json"),
            read_json(l2g_root / "collected_studies.json"), candidates,
            minimum_score=settings["supplemental"]["l2g_minimum_score"])
        if not qc["row_accounting_passed"] or l2g.empty:
            raise ValueError("Acquired L2G channel failed mapping/counts")
        l2g.to_parquet(data / "l2g_gene_evidence.parquet", index=False)
        lineage.to_parquet(data / "l2g_record_lineage.parquet", index=False)
        audit.to_parquet(data / "l2g_identifier_audit.parquet", index=False)
        write_json(out / "l2g_mapping_qc.json", qc)
        studies = pd.DataFrame(read_json(l2g_root / "collected_studies.json"))
        studies["shares_cad2022_pmid"] = studies.pubmedId.fillna("").eq("36474045")
        studies["used_as_independent_validation"] = False
        studies["sample_overlap_status"] = "not_independently_reviewed"
        studies.to_parquet(data / "l2g_study_inventory.parquet", index=False)
        evidence["l2g"] = l2g
        methods.update({"l2g_only": ["l2g"], "rrf_hiphive_l2g": ["hiphive", "l2g"],
            "rrf_hiphive_cad2022_l2g": ["hiphive", "pops", "l2g"]})
        source_status["l2g"] = "complete_API_26_09_direct_broader_CAD_parent_maximum_locus_score"
        inputs += [p for p in l2g_root.iterdir() if p.is_file()]
    out_rank, metadata_by_method = out / "rankings", {}
    out_rank.mkdir(exist_ok=False)
    for name, channels in methods.items():
        frame, qc = fuse_rankings(primary, evidence, channels, k=float(settings["ranking"]["k"]))
        if name == "hiphive":
            # Preserve the exact legacy ranking and raw scores as comparator.
            frame = frame.drop(columns=["rank", "score", "scored"]).merge(
                primary[["gene_id", "rank", "score", "scored"]], on="gene_id", validate="one_to_one").sort_values("rank")
        frame.to_parquet(out_rank / f"{name}.parquet", index=False)
        frame.head(100).merge(candidates[["gene_id", "gene_symbol"]], on="gene_id", validate="one_to_one").to_parquet(
            out_rank / f"{name}_top100.parquet", index=False)
        metadata_by_method[name] = qc
    selected = pd.read_parquet(out_rank / (settings["ranking"]["primary_method"] + ".parquet"))
    selected.to_parquet(out / "primary_ranking.parquet", index=False)
    write_json(out / "prediction_freeze.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_hash(out / "protocol.json"), "methods": metadata_by_method,
        "source_status": source_status, "primary_method": settings["ranking"]["primary_method"],
        "existing_labels_and_prior_metrics_exposed": True, "this_run_labels_read_before_freeze": False,
        "independent_validation": False, "default_global_engine_changed": False,
        "query_hpo_ids": list(query.hpo_ids), "query_qc": query_qc, "hiphive_provenance": metadata,
        "code_sha256": {str(ROOT / name): file_hash(ROOT / name) for name in NEW_CODE},
        "input_sha256": {str(p): file_hash(p) for p in inputs},
        "prediction_sha256": {str(p): file_hash(p) for p in list(out_rank.glob("*.parquet")) +
            list(data.glob("*.parquet")) + [out / "primary_ranking.parquet"]}})
    configure_logger().info("stage=fusion_predictions_frozen methods=%s candidates=%s", len(methods), len(primary))


def background(out: Path, data: Path, settings: dict[str, Any], config: dict[str, Any], module: Any) -> None:
    if not (out / "prediction_freeze.json").exists():
        raise ValueError("Freeze rankings before running background stage")
    if (out / "background_summary.json").exists():
        raise FileExistsError("Background diagnostics already exist")
    query, candidates, _, _ = module.ranking_inputs(config)
    nodes, relations, seeds, graph_qc = module.load_graph(config, query, candidates)
    controls = pd.read_parquet(ROOT / settings["parent_data"] / "matched_hpo_controls.parquet")
    if len(controls) != 100 or controls.hpo_id.duplicated().any():
        raise ValueError("Expected exact 100 fixed parent controls")
    genes = nodes.loc[nodes.node_type.eq("gene")]
    indices, gene_ids = genes.node_index.to_numpy(dtype=int), genes.node_id.tolist()
    transition = compose_transition_matrix(relations, config["relation_budget"])
    logger = configure_logger()

    def fit(vector: np.ndarray, method: str) -> np.ndarray:
        if method == "clamped":
            scores = clamped_diffusion(relations, vector, config["relation_budget"], **config["diffusion"]).scores
        else:
            result = run_rwr(transition, vector, alpha=.3, tolerance=1e-10, max_iterations=500)
            if not result.converged:
                raise ValueError("RWR failed to converge")
            scores = result.scores[:, 0]
        values = scores[indices]
        if values.sum() <= 0:
            raise ValueError("No gene signal")
        return values / values.sum()

    metrics = []
    for method in settings["background"]["solvers"]:
        target = fit(seeds, method)
        background_values = np.zeros((len(controls), len(genes)))
        for number, row in enumerate(controls.itertuples(index=False)):
            vector = np.zeros(len(nodes)); vector[int(row.node_index)] = 1.
            background_values[number] = fit(vector, method)
            if (number + 1) % 20 == 0:
                logger.info("stage=gene_background method=%s completed=%s total=%s", method, number + 1, len(controls))
        pd.DataFrame({"gene_id": gene_ids, "control_signals": list(background_values.T)}).to_parquet(
            data / f"{method}_gene_control_signals.parquet", index=False)
        pd.DataFrame({"gene_id": gene_ids, "target_signal": target}).to_parquet(data / f"{method}_target_signal.parquet", index=False)
        adjusted = background_adjustment(gene_ids, target, background_values)
        adjusted.to_parquet(out / f"{method}_background_adjusted.parquet", index=False)
        adjusted.head(100).merge(candidates[["gene_id", "gene_symbol"]], on="gene_id").to_parquet(
            out / f"{method}_background_top100.parquet", index=False)
        metrics.append({"method": method, "input_controls": len(controls), "output_candidates": len(adjusted),
            "removed_candidates": 0, "unresolved_identifiers": 0,
            "undefined_z_scores": int(adjusted.z_score.isna().sum()), "target_supported_genes": int(adjusted.target_supported.sum())})
    controls.to_parquet(data / "background_control_order.parquet", index=False)
    write_json(out / "background_prediction_freeze.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "controls_sha256": file_hash(ROOT / settings["parent_data"] / "matched_hpo_controls.parquet"),
        "files": {str(p): file_hash(p) for p in list(data.glob("*signal*.parquet")) +
            list(out.glob("*background*.parquet")) + [data / "background_control_order.parquet"]},
        "current_labels_read": False, "existing_labels_exposed": True,
        "target_modules_changed": False, "added_as_fusion_channel": False})
    write_json(out / "background_summary.json", {"counts": metrics, "graph_qc": graph_qc,
        "empirical_tail_is_corrected_p_value": False, "new_control_partitions_computed": False,
        "parent_full_discovery_controls_retained": True, "target_modules_changed": False,
        "ranking_effect_established": False, "unlabelled_is_negative": False})


def explain(out: Path, data: Path, settings: dict[str, Any], config: dict[str, Any], module: Any) -> None:
    if (out / "explanation_summary.json").exists():
        raise FileExistsError("Explanations already exist")
    query, candidates, _, _ = module.ranking_inputs(config)
    nodes, relations, seeds, _ = module.load_graph(config, query, candidates)
    result = clamped_diffusion(relations, seeds, config["relation_budget"], **config["diffusion"])
    methods = list(read_json(out / "prediction_freeze.json")["methods"])
    rankings = {name: pd.read_parquet(out / "rankings" / f"{name}.parquet") for name in methods}
    target_genes = sorted(set().union(*(set(frame.head(100).gene_id) for frame in rankings.values())), key=int)
    paths, path_audit = current_paths(result, nodes, seeds, target_genes)
    paths.to_parquet(out / "fusion_mechanism_paths.parquet", index=False)
    path_audit.to_parquet(out / "fusion_mechanism_path_audit.parquet", index=False)
    modules = pd.read_parquet(ROOT / settings["baseline_run"] / "all_candidate_modules.parquet")
    stable = modules.loc[modules.passes_stability_gate]
    core_genes = set().union(*(set(v) for v in stable.stable_core_gene_ids))
    module_genes = set().union(*(set(v) for v in stable.gene_ids))
    path_genes = set(paths.gene_id)
    records = []
    for name, frame in rankings.items():
        for row in frame.head(100).itertuples(index=False):
            records.append({"method": name, "gene_id": row.gene_id, "rank": int(row.rank),
                "has_model_support_path": row.gene_id in path_genes,
                "in_stable_module": row.gene_id in module_genes, "in_stable_core": row.gene_id in core_genes,
                "support_status": "path_and_stable_module" if row.gene_id in path_genes and row.gene_id in module_genes
                    else "model_path_only" if row.gene_id in path_genes else "mechanism_path_not_established",
                "scope": "clamped_model_support_not_HiPhive_internal_or_causal"})
    pd.DataFrame(records).to_parquet(out / "fusion_mechanism_support.parquet", index=False)
    write_json(out / "explanation_summary.json", {"requested_unique_genes": len(target_genes),
        "path_found_count": len(paths), "path_missing_count": len(path_audit),
        "target_modules_recomputed_or_changed": False, "node_contributions_recomputed": False,
        "model_paths_are_causal_explanations": False,
        "per_method_top20": {name: {"with_path": int(sum(g in path_genes for g in frame.head(20).gene_id)),
            "in_stable_module": int(sum(g in module_genes for g in frame.head(20).gene_id))} for name, frame in rankings.items()}})


def evaluate(out: Path, data: Path, settings: dict[str, Any], config: dict[str, Any], module: Any) -> None:
    if (out / "evaluation_summary.json").exists():
        raise FileExistsError("Evaluation already exists")
    if not (out / "background_prediction_freeze.json").exists():
        raise ValueError("Finish frozen background diagnostics before evaluation")
    frozen = read_json(out / "prediction_freeze.json")
    verify_entries(read_json(out / "background_prediction_freeze.json")["files"])
    labels = pd.read_parquet(ROOT / settings["parent_data"] / "ST29_positive_control_lineage.parquet")
    if len(labels) != 30 or labels.published_symbol.duplicated().any():
        raise ValueError("30 unique published controls required")
    methods = {name: pd.read_parquet(out / "rankings" / f"{name}.parquet") for name in frozen["methods"]}
    for method in settings["background"]["solvers"]:
        raw = pd.read_parquet(data / f"{method}_target_signal.parquet")
        raw["numeric_gene_id"] = raw.gene_id.astype("int64")
        raw = raw.sort_values(["target_signal", "numeric_gene_id"], ascending=[False, True], kind="stable")
        raw["rank"] = np.arange(1, len(raw) + 1)
        methods[method + "_raw_mechanism"] = raw
        methods[method + "_background_adjusted"] = pd.read_parquet(out / f"{method}_background_adjusted.parquet")
    lineage, metrics = labels[["published_symbol", "gene_id", "mapping_status", "source_excel_row"]].copy(), []
    for name, frame in methods.items():
        ranks = frame.set_index("gene_id")["rank"]
        lineage[name + "_rank"] = lineage.gene_id.map(ranks)
        positions = lineage[name + "_rank"].dropna().astype(int).tolist()
        values = evaluate_positive_ranks(positions, candidate_gene_count=len(frame), reference_positive_count=30,
            recall_ks=tuple(settings["evaluation"]["recall_ks"]))
        metrics.append({"method": name, **values, "candidate_count": len(frame), "reference_positive_count": 30,
            "mapped_positive_count": len(positions), "independent_validation": False,
            "scope": "retrospective_same_paper_development_not_new_blind_test",
            "score_is_calibrated_probability": False})
    lineage.to_parquet(data / "evaluation_positive_rank_lineage.parquet", index=False)
    pd.DataFrame(metrics).to_parquet(out / "evaluation_metrics.parquet", index=False)
    write_json(out / "evaluation_summary.json", {"metrics": metrics, "label_input_rows": len(labels),
        "label_output_rows": len(lineage), "removed_labels": 0,
        "unresolved_identifiers": int(lineage.gene_id.eq("").sum()), "denominator": 30,
        "primary_candidate_declared_before_this_run": settings["ranking"]["primary_method"],
        "global_default_changed": False, "independent_improvement_established": False,
        "approved_independent_validation_records": 0, "patient_observations_used": 0,
        "evaluation_pr_area": "known_positive_rank_proxy_not_patient_classification_AUPRC"})
    configure_logger().info("stage=fusion_evaluation_complete methods=%s denominator=30", len(metrics))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="fusion_20261027_v1")
    parser.add_argument("--stage", choices=("predict", "background", "explain", "evaluate"), required=True)
    args = parser.parse_args()
    context = load_context(args.run_id)
    {"predict": predict, "background": background, "explain": explain, "evaluate": evaluate}[args.stage](*context)


if __name__ == "__main__":
    main()
