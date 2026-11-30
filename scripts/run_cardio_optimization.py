"""Evaluate frozen public CAD evidence and full-workflow matched HPO controls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.mechanism import learn_mechanism
from cardio_mechanism_system.ranking import rank_scores
from cardio_mechanism_system.simplified import clamped_diffusion, partition_potentials
from phenotype_network_v0.evaluation.cardio_optimization import (
    gene_lookups, matched_hpo_controls, module_connectivity, read_xlsx_sheet,
    resolve_published_gene, sheet_table,
)
from phenotype_network_v0.evaluation.cardio_optimization_v2 import rerank_scored_exact_ties
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hashes(items: dict[str, str], *, relative: bool = False) -> None:
    for name, digest in items.items():
        path = ROOT / name if relative else Path(name)
        if file_hash(path) != digest:
            raise ValueError(f"Frozen artifact changed: {path}")


def load_parent(run_id: str) -> tuple[Path, Path, dict[str, Any], Any, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Unsafe run identifier")
    out = ROOT / "outputs/cardio_optimization" / run_id
    data = ROOT / "data/processed/cardio_optimization" / run_id
    protocol, frozen = read_json(out / "protocol.json"), read_json(out / "prediction_freeze.json")
    verify_hashes(protocol["sha256"])
    if file_hash(out / "protocol.json") != frozen["protocol_sha256"]:
        raise ValueError("Protocol identity mismatch")
    verify_hashes(frozen["source_code"])
    verify_hashes(frozen["prediction_artifacts"], relative=True)
    baseline = ROOT / protocol["config"]["baseline_run"]
    contract = read_json(baseline / "contract.json")
    verify_hashes(contract["code"])
    spec = importlib.util.spec_from_file_location("cardio_simplified_runner", ROOT / "scripts/run_cardio_simplified.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.load_config(ROOT / protocol["config"]["baseline_config"])
    return out, data, protocol["config"], config, module


def evaluate_ranking(out: Path, data: Path, settings: dict[str, Any], config: Any, module: Any) -> None:
    """Freeze corrected predictions before reading the full positive-control table."""
    query, candidates, _, _ = module.ranking_inputs(config)
    baseline = pd.read_parquet(data / "hiphive_baseline.parquet")
    evidence = pd.read_parquet(data / "published_pops_gene_evidence.parquet")
    corrected = rerank_scored_exact_ties(baseline, evidence)
    prediction = data / "hiphive_pops_scored_ties_v2.parquet"
    if prediction.exists():
        raise FileExistsError(prediction)
    corrected.to_parquet(prediction, index=False)
    write_json(out / "prediction_correction_v2.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reason": "v1 changed unscored tail contrary to scored-only protocol; restore original tail",
        "original_v1_retained": True, "full_ST29_evaluation_not_yet_run": True,
        "label_exposure_before_correction": "ST29 header and first six symbols previewed in prior session; not fully blinded",
        "correction_selected_using_label_metrics": False,
        "prediction_sha256": file_hash(prediction),
        "source_code": {str(ROOT / "src/phenotype_network_v0/evaluation/cardio_optimization_v2.py"):
            file_hash(ROOT / "src/phenotype_network_v0/evaluation/cardio_optimization_v2.py")},
        "changed_scored_genes": int(corrected.loc[corrected.scored, "rank_delta"].ne(0).sum()),
        "changed_unscored_genes": int(corrected.loc[~corrected.scored, "rank_delta"].ne(0).sum()),
        "independent_validation": False,
    })
    table = sheet_table(read_xlsx_sheet(ROOT / "data/raw/cardio_optimization/cad2022_20261027/supplementary_tables.xlsx", "ST29"),
                        {"positive_control_gene", "rsID", "Locus"})
    ensembl, symbols = gene_lookups(candidates)
    records = []
    for row in table.to_dict("records"):
        symbol = str(row["positive_control_gene"]).strip()
        gene, status = resolve_published_gene("", symbol, ensembl, symbols)
        records.append({"published_symbol": symbol, "gene_id": gene or "", "mapping_status": status,
            "source_excel_row": row["source_excel_row"], "locus": str(row["Locus"]), "rsID": str(row["rsID"]),
            "source_pmid": "36474045", "role": "same_paper_development_positive_control",
            "independent_validation": False})
    labels = pd.DataFrame(records)
    if labels.published_symbol.duplicated().any() or len(labels) != 30:
        raise ValueError("Expected 30 unique published positive-control symbols")
    if labels.loc[labels.gene_id.ne(""), "gene_id"].duplicated().any():
        raise ValueError("Duplicate canonical positive controls")
    metrics = []
    for name, ranking in [("hiphive", baseline), ("hiphive_pops_scored_ties_v2", corrected)]:
        ranks = ranking.set_index("gene_id")["rank"].to_dict()
        labels[name + "_rank"] = labels.gene_id.map(ranks)
        positive_ranks = labels[name + "_rank"].dropna().astype(int).tolist()
        item = evaluate_positive_ranks(positive_ranks, candidate_gene_count=len(ranking),
            reference_positive_count=len(labels), recall_ks=(1, 5, 10, 20, 50, 100))
        metrics.append({"method": name, **item, "reference_positive_count": len(labels),
            "mapped_positive_count": len(positive_ranks), "candidate_count": len(ranking),
            "metric_scope": "single_CAD_same_publication_development_controls_not_independent",
            "auprc_definition": "trapezoidal_known_positive_rank_PR_area_unlabelled_not_confirmed_negatives"})
    labels.to_parquet(data / "ST29_positive_control_lineage.parquet", index=False)
    pd.DataFrame(metrics).to_parquet(out / "ranking_development_metrics.parquet", index=False)
    corrected.head(100).merge(candidates[["gene_id", "gene_symbol"]], on="gene_id", validate="one_to_one").to_parquet(
        out / "augmented_top100.parquet", index=False)
    write_json(out / "ranking_development_summary.json", {"metrics": metrics,
        "label_mapping": {"input_rows": len(table), "output_rows": len(labels), "removed_rows": 0,
            "unresolved_identifiers": int(labels.gene_id.eq("").sum()), "denominator_preserved": True},
        "recall_at_20_delta": metrics[1]["recall_at_20"] - metrics[0]["recall_at_20"],
        "promoted_to_default": False, "independent_accuracy_improvement_established": False,
        "patient_or_ivus_claim_allowed": False, "query_hpo_ids": list(query.hpo_ids)})


def run_specificity(out: Path, data: Path, settings: dict[str, Any], config: Any, module: Any) -> None:
    logger = configure_logger()
    query, candidates, _, _ = module.ranking_inputs(config)
    nodes, relations, seeds, graph_qc = module.load_graph(config, query, candidates)
    controls, audit, selection = matched_hpo_controls(nodes, pd.read_parquet(config["hpo_nodes"]),
        pd.read_parquet(config["ic_file"]), pd.read_parquet(ROOT / "data/processed/hpo_edges.parquet"),
        relations["hpo_gene"], query.hpo_ids[0], settings["specificity"], seed=settings["seed"])
    controls.to_parquet(data / "matched_hpo_controls.parquet", index=False)
    audit.to_parquet(data / "hpo_control_selection_audit.parquet", index=False)
    write_json(out / "control_selection.json", {**selection, "graph_qc": graph_qc})
    genes = nodes.loc[nodes.node_type.eq("gene")]
    indices = genes.node_index.to_numpy(dtype=int)
    lookup = genes.set_index("node_id").node_index.to_dict()
    baseline = ROOT / settings["baseline_run"]
    targets = {"clamped": pd.read_parquet(baseline / "all_candidate_modules.parquet"),
               "rwr": pd.read_parquet(baseline / "rwr_candidate_modules.parquet")}
    old_config = {"relation_budget": config["relation_budget"],
        "propagation": {"alpha": .3, "tolerance": 1e-10, "max_iterations": 500},
        "modules": {**config["modules"], "rounds": 3, "feedback_strength": 0.}}

    def fit(vector: np.ndarray, method: str) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
        if method == "clamped":
            result = clamped_diffusion(relations, vector, config["relation_budget"], **config["diffusion"])
            modules = partition_potentials(result.scores, relations, nodes, config["modules"], seed=settings["seed"])
        else:
            result = learn_mechanism(relations, nodes, vector, old_config, seed=settings["seed"], trace=False)
            modules = result.modules
        return result.scores, modules, result.diagnostics

    target_scores, target_top, target_statistics, connectivity = {}, {}, [], []
    for method, frame in targets.items():
        scores, regenerated, diagnostics = fit(seeds, method)
        if set(frozenset(v) for v in frame.gene_ids) != set(frozenset(v) for v in regenerated.gene_ids):
            raise ValueError("Target module replay differs")
        if method == "clamped":
            stored = pd.read_parquet(baseline / "node_potentials.parquet").potential.to_numpy()
            if not np.array_equal(scores, stored):
                raise ValueError("Target potential replay differs")
        gene_signal = scores[indices] / scores[indices].sum()
        target_scores[method] = dict(zip(genes.node_id, gene_signal))
        target_top[method] = set(rank_scores(genes.node_id.tolist(), scores[indices]).head(300).gene_id)
        connectivity.append(module_connectivity(frame, relations, nodes).assign(method=method))
        for row in frame.itertuples(index=False):
            values = [target_scores[method][gene] for gene in row.gene_ids]
            target_statistics.append({"method": method, "module_id": row.module_id,
                "gene_count": len(values), "target_mean_normalized_gene_signal": float(np.mean(values)),
                "passes_stability_gate": bool(row.passes_stability_gate)})
    pd.concat(connectivity, ignore_index=True).to_parquet(out / "module_connectivity.parquet", index=False)
    samples, memberships, diagnostics_rows = [], [], []
    checkpoint = out / "control_checkpoints"
    checkpoint.mkdir(exist_ok=True)
    for number, control in enumerate(controls.itertuples(index=False), 1):
        vector = np.zeros(len(nodes)); vector[int(control.node_index)] = 1.
        for method, frame in targets.items():
            start = time.perf_counter()
            scores, modules, diagnostics = fit(vector, method)
            gene_signal = scores[indices] / scores[indices].sum()
            normalized = np.zeros(len(nodes)); normalized[indices] = gene_signal
            control_top = set(rank_scores(genes.node_id.tolist(), scores[indices]).head(300).gene_id)
            control_sets = [set(v) for v in modules.gene_ids]
            for row in frame.itertuples(index=False):
                selected = [lookup[g] for g in row.gene_ids]
                target_set = set(row.gene_ids)
                best = max((len(target_set & other) / len(target_set | other) for other in control_sets), default=0.)
                samples.append({"method": method, "control_hpo": control.hpo_id, "module_id": row.module_id,
                    "mean_normalized_gene_signal": float(normalized[selected].mean()),
                    "best_discovered_module_gene_jaccard": best,
                    "top300_overlap_count": len(control_top & target_top[method]),
                    "control_module_count": len(modules)})
            for row in modules.itertuples(index=False):
                memberships.append({"method": method, "control_hpo": control.hpo_id, "module_id": row.module_id,
                    "gene_ids": list(row.gene_ids), "pathway_ids": list(row.pathway_ids),
                    "node_indices": list(map(int, row.node_indices)), "gene_count": len(row.gene_ids)})
            diagnostics_rows.append({"method": method, "control_hpo": control.hpo_id,
                "elapsed_seconds": time.perf_counter() - start, "diagnostics_json": json.dumps(diagnostics)})
        if number % 10 == 0 or number == len(controls):
            logger.info("stage=matched_hpo_controls completed=%s total=%s", number, len(controls))
            write_json(checkpoint / f"progress_{number:03d}.json", {"completed_controls": number,
                "total_controls": len(controls), "sample_rows": len(samples), "membership_rows": len(memberships)})
    sample_frame = pd.DataFrame(samples)
    sample_frame.to_parquet(data / "specificity_control_statistics.parquet", index=False)
    pd.DataFrame(memberships).to_parquet(data / "control_discovered_modules.parquet", index=False)
    pd.DataFrame(diagnostics_rows).to_parquet(out / "control_solver_diagnostics.parquet", index=False)
    statistics = pd.DataFrame(target_statistics)
    for i, row in statistics.iterrows():
        group = sample_frame.loc[sample_frame.method.eq(row.method) & sample_frame.module_id.eq(row.module_id)]
        exceed = int(group.mean_normalized_gene_signal.ge(row.target_mean_normalized_gene_signal).sum())
        statistics.loc[i, "control_count"] = len(group)
        statistics.loc[i, "control_signal_ge_target_count"] = exceed
        statistics.loc[i, "empirical_control_tail_fraction"] = (1 + exceed) / (1 + len(group))
        statistics.loc[i, "median_best_control_module_jaccard"] = group.best_discovered_module_gene_jaccard.median()
        statistics.loc[i, "median_control_top300_overlap_count"] = group.top300_overlap_count.median()
    statistics.to_parquet(out / "module_specificity.parquet", index=False)
    write_json(out / "specificity_summary.json", {"control_selection": selection,
        "all_modules": statistics.to_dict("records"), "statistic": settings["specificity"]["statistic"],
        "full_propagation_and_leiden_recomputed_per_control": True,
        "full_stability_perturbations_recomputed_per_control": False,
        "tail_fraction_is_postselection_corrected_p_value": False,
        "control_matching_includes_all_covariates": False,
        "caveat": "Fixed target modules selected on target signal; controls match IC/degree only, ontology exclusions do not establish biological negatives",
        "independent_validation": False})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="optimization_20261027_v1")
    parser.add_argument("--stage", choices=("ranking", "specificity"), required=True)
    args = parser.parse_args()
    out, data, settings, config, module = load_parent(args.run_id)
    if args.stage == "ranking":
        evaluate_ranking(out, data, settings, config, module)
    else:
        if (out / "specificity_summary.json").exists():
            raise FileExistsError("Specificity result already exists")
        run_specificity(out, data, settings, config, module)


if __name__ == "__main__":
    main()
