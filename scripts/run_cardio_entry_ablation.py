"""Audit direct HPO entry dependence while retaining gene interaction topology."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.entry_ablation import (
    block_fixed_kernel_entries, mask_query_gene_edges, propagate_fixed_kernel, support_change,
)
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.node_contribution import best_survivor_match
from cardio_mechanism_system.simplified import clamped_diffusion, current_paths, partition_potentials

ROOT = Path(__file__).resolve().parents[1]
CODE = ["configs/cardio_entry_ablation.yaml", "docs/cardio_entry_ablation_plan.md",
        "src/cardio_mechanism_system/entry_ablation.py", "scripts/run_cardio_entry_ablation.py"]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hashes(entries: dict[str, str]) -> None:
    for path, expected in entries.items():
        if file_hash(Path(path)) != expected:
            raise ValueError("Frozen file changed: " + path)


def context() -> tuple:
    settings = yaml.safe_load((ROOT / "configs/cardio_entry_ablation.yaml").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("entry_parent_runner", ROOT / "scripts/run_cardio_node_contribution.py")
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    prior, config, nodes, relations, seeds, modules, candidates, _, _, qc = parent.context()
    out, data = (ROOT / settings[x] for x in ("output", "processed"))
    return settings, prior, config, nodes, relations, seeds, modules, candidates, out, data, qc, parent


def prepare() -> None:
    settings, _, config, nodes, relations, _, modules, candidates, out, data, qc, _ = context()
    manifest_file = ROOT / settings["parent_run"] / "completion_manifest.json"
    manifest = read(manifest_file)
    for key in ("code_sha256", "artifact_sha256"):
        verify_hashes(manifest[key])
    query = nodes[nodes.node_type.eq("phenotype") & nodes.node_id.eq(settings["query_hpo"])]
    if len(query) != 1:
        raise ValueError("Query HPO not uniquely mapped")
    hpo_index = int(query.node_index.iloc[0])
    gene_nodes = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
    symbols = candidates.set_index("gene_id").gene_symbol
    targets = []
    for target in settings["targets"]:
        if symbols[target["gene_id"]] != target["symbol"]:
            raise ValueError("Gene symbol/identifier differs")
        node = int(gene_nodes[target["gene_id"]])
        if relations["hpo_gene"][hpo_index, node] <= 0:
            raise ValueError("Declared base entry edge is absent")
        targets.append({**target, "node_index": node, "query_node": hpo_index})
    lineage = pd.read_parquet(config["lineage_edges"])
    selected = lineage[lineage.hpo_id.eq(settings["query_hpo"]) & lineage.gene_id.isin([x["gene_id"] for x in targets])]
    if len(selected) != 3 or selected.gene_id.nunique() != 3:
        raise ValueError("Missing or duplicated masked-edge lineage")
    out.mkdir(parents=True, exist_ok=False)
    data.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(targets).to_parquet(data / "targets.parquet", index=False)
    selected.to_parquet(data / "masked_edge_source_lineage.parquet", index=False)
    lineage[lineage.gene_id.isin(selected.gene_id)].to_parquet(data / "all_target_phenotype_lineage.parquet", index=False)
    modules.to_parquet(data / "original_modules.parquet", index=False)
    inputs = [manifest_file, ROOT / settings["baseline_config"], config["draft_file"],
        config["lineage_edges"], config["graph_dir"] / "node_map.parquet",
        config["graph_dir"] / "graph_qc.json", ROOT / settings["parent_data"] / "targets.parquet"]
    inputs += list(config["graph_dir"].glob("A_*.npz"))
    write_json(out / "protocol.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": settings, "new_edge_intervention_outcomes_read": False,
        "previous_whole_node_outcomes_exposed": True, "target_count": 3,
        "intervention_count": 5, "original_stable_gene_count": 56,
        "input_count": 3, "output_count": 3, "removed_count": 0, "unresolved_identifiers": 0,
        "input_sha256": {str(p): file_hash(p) for p in inputs},
        "code_sha256": {str(ROOT / p): file_hash(ROOT / p) for p in CODE},
        "input_qc": qc, "independent_validation_records": 0})
    (out / "checkpoints").mkdir()
    (data / "scenarios").mkdir()
    configure_logger().info("stage=entry_ablation_prepared targets=3 interventions=5")


def compare_case(
    base_scores: np.ndarray, after_scores: np.ndarray, before_diag: dict, after_diag: dict,
    before_modules: pd.DataFrame, after_modules: pd.DataFrame,
    modules: pd.DataFrame, gene_index: pd.Series, target_nodes: set[int], target_genes: set[str],
    continuation: float, metadata: dict,
) -> list[dict]:
    """Compare full modules and identical other-gene reference sets separately."""
    rows = []
    for module in modules.itertuples(index=False):
        genes = set(map(str, module.gene_ids))
        for kind in ("full_original_module", "other_module_genes"):
            exclude = set() if kind == "full_original_module" else target_nodes
            reference = genes if kind == "full_original_module" else genes - target_genes
            measured = support_change(base_scores, after_scores, [int(gene_index[g]) for g in genes], exclude,
                before_residual=before_diag["free_equation_max_residual"],
                after_residual=after_diag["free_equation_max_residual"], continuation=continuation)
            rows.append({**metadata, "module_id": module.module_id, "reference_kind": kind, **measured,
                **{"before_" + k: v for k, v in best_survivor_match(reference, before_modules, "__none__").items()},
                **{"after_" + k: v for k, v in best_survivor_match(reference, after_modules, "__none__").items()}})
    return rows


def run() -> None:
    settings, prior, config, nodes, relations, seeds, modules, _, out, data, _, parent = context()
    protocol = read(out / "protocol.json")
    verify_hashes(protocol["code_sha256"])
    verify_hashes(protocol["input_sha256"])
    if (out / "prediction_freeze.json").exists():
        raise FileExistsError("Entry intervention predictions already frozen")
    # Parent checkpoints include the exact historical paired node endpoints.
    parent_freeze = read(ROOT / settings["parent_run"] / "prediction_freeze.json")
    verify_hashes(parent_freeze["artifact_sha256"])
    targets = pd.read_parquet(data / "targets.parquet")
    hpo = int(targets.query_node.iloc[0])
    gene_index = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
    stable = pd.read_parquet(ROOT / settings["parent_data"] / "targets.parquet")
    stable_indices = stable.node_index.astype(int).tolist()
    condition_cache: dict[str, Any] = {}
    fixed_rows, fixed_vectors, source_paths, source_path_audits = [], [], [], []
    logger = configure_logger()
    for mode, number, graph, partition_seed in parent.scenario_stream(relations, prior, config):
        scenario = f"{mode}_{number:02d}"
        receipt = out / "checkpoints" / (scenario + ".json")
        if receipt.exists():
            verify_hashes(read(receipt)["artifact_sha256"])
            logger.info("stage=entry_checkpoint_reused scenario=%s", scenario)
            continue
        started = time.perf_counter()
        baseline = (condition_cache["__baseline__"] if mode == "leiden_seed" and "__baseline__" in condition_cache
                    else clamped_diffusion(graph, seeds, config["relation_budget"], **config["diffusion"]))
        if mode in ("baseline", "leiden_seed"):
            condition_cache["__baseline__"] = baseline
        found_before = partition_potentials(baseline.scores, graph, nodes, config["modules"], seed=partition_seed)
        original_endpoints = pd.read_parquet(ROOT / settings["parent_data"] / "scenarios" / (scenario + "_endpoints.parquet"))
        expected = original_endpoints[original_endpoints.deleted_gene_id.eq("__none__")].iloc[0]
        if list(expected.target_gene_ids) != stable.gene_id.tolist() or not np.allclose(expected.target_potentials, baseline.scores[stable_indices], rtol=0, atol=1e-14):
            raise ValueError("Historical base endpoint replay differs: " + scenario)
        endpoint_rows = [{"scenario_id": scenario, "mode": mode, "run": number,
            "intervention": "__baseline__", "stable_gene_ids": stable.gene_id.tolist(),
            "potentials": baseline.scores[stable_indices].tolist(), "diagnostics_json": json.dumps(baseline.diagnostics)}]
        effects, edge_rows = [], []
        for case in settings["interventions"]:
            name, genes = case["name"], set(case["genes"])
            target_indices = {int(gene_index[g]) for g in genes}
            changed_graph, edge_audit = mask_query_gene_edges(graph, hpo, sorted(target_indices))
            effective_count = sum(int(x["effective_mask"]) for x in edge_audit)
            for key in graph:
                if key not in ("hpo_gene", "gene_hpo") and changed_graph[key] is not graph[key]:
                    raise ValueError("Non-association relation changed")
            if effective_count == 0:
                changed, found_after = baseline, found_before
            else:
                changed = condition_cache[name] if mode == "leiden_seed" and name in condition_cache else clamped_diffusion(changed_graph, seeds, config["relation_budget"], **config["diffusion"])
                found_after = partition_potentials(changed.scores, changed_graph, nodes, config["modules"], seed=partition_seed)
            if mode in ("baseline", "leiden_seed"):
                condition_cache[name] = changed
            meta = {"scenario_id": scenario, "mode": mode, "run": number,
                "intervention": name, "operator": "structural_edge_removal_renormalized",
                "target_gene_ids": sorted(genes, key=int), "effective_edges_removed": effective_count,
                "planned_edges": len(genes), "is_effective_intervention": effective_count > 0,
                "partition_seed": partition_seed}
            effects.extend(compare_case(baseline.scores, changed.scores, baseline.diagnostics, changed.diagnostics,
                found_before, found_after, modules, gene_index, target_indices, genes, config["diffusion"]["continuation"], meta))
            edge_rows.extend([{**meta, **record} for record in edge_audit])
            endpoint_rows.append({"scenario_id": scenario, "mode": mode, "run": number,
                "intervention": name, "stable_gene_ids": stable.gene_id.tolist(),
                "potentials": changed.scores[stable_indices].tolist(), "diagnostics_json": json.dumps(changed.diagnostics)})
            if mode == "baseline":
                blocked_kernel = block_fixed_kernel_entries(baseline.kernel, hpo, sorted(target_indices))
                blocked, diag = propagate_fixed_kernel(blocked_kernel, seeds, **config["diffusion"])
                fixed_meta = {**meta, "operator": "fixed_operator_direct_entry_block"}
                # Fixed-operator outcomes use unchanged relation topology, without refitting modules.
                for module in modules.itertuples(index=False):
                    for kind in ("full_original_module", "other_module_genes"):
                        measured = support_change(baseline.scores, blocked, [int(gene_index[g]) for g in module.gene_ids],
                            set() if kind == "full_original_module" else target_indices,
                            before_residual=baseline.diagnostics["free_equation_max_residual"],
                            after_residual=diag["free_equation_max_residual"], continuation=config["diffusion"]["continuation"])
                        fixed_rows.append({**fixed_meta, "module_id": module.module_id, "reference_kind": kind,
                            **measured, "diagnostics_json": json.dumps(diag)})
                fixed_vectors.append({"intervention": name, "potentials": blocked.tolist(), "diagnostics_json": json.dumps(diag)})
                paths, audits = current_paths(changed, nodes, seeds, stable.gene_id.tolist())
                source_paths.append(paths.assign(intervention=name))
                source_path_audits.append(audits.assign(intervention=name))
        paths_to_save = []
        for label, frame in [("effects", pd.DataFrame(effects)), ("endpoints", pd.DataFrame(endpoint_rows)), ("edge_audit", pd.DataFrame(edge_rows))]:
            path = data / "scenarios" / (scenario + "_" + label + ".parquet")
            frame.to_parquet(path, index=False)
            paths_to_save.append(path)
        if mode == "baseline":
            for label, frame in [("fixed_operator_effects", pd.DataFrame(fixed_rows)),
                ("fixed_operator_full_vectors", pd.DataFrame(fixed_vectors)),
                ("baseline_changed_support_paths", pd.concat(source_paths, ignore_index=True)),
                ("baseline_changed_path_audit", pd.concat(source_path_audits, ignore_index=True)),
                ("baseline_structural_full_vectors", pd.DataFrame([{"intervention": key,
                    "potentials": value.scores.tolist(), "diagnostics_json": json.dumps(value.diagnostics)} for key, value in condition_cache.items()]))]:
                path = data / (label + ".parquet")
                frame.to_parquet(path, index=False)
                paths_to_save.append(path)
        write_json(receipt, {"scenario_id": scenario, "effect_rows": len(effects),
            "edge_audit_rows": len(edge_rows), "endpoint_rows": len(endpoint_rows),
            "elapsed_seconds": time.perf_counter() - started,
            "artifact_sha256": {str(p): file_hash(p) for p in paths_to_save}})
        logger.info("stage=entry_ablation_scenario_complete scenario=%s interventions=5 seconds=%.2f", scenario, time.perf_counter() - started)
    checkpoints = list((out / "checkpoints").glob("*.json"))
    if len(checkpoints) != 51:
        raise ValueError("Missing planned scenario")
    verify_hashes(protocol["code_sha256"])
    write_json(out / "prediction_freeze.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_hash(out / "protocol.json"), "scenarios": 51,
        "planned_edge_interventions": 255, "fixed_operator_diagnostics": 5,
        "artifact_sha256": {str(p): file_hash(p) for p in list(data.rglob("*.parquet")) + checkpoints},
        "independent_validation_records": 0, "fusion_ranking_changed": False})


def summarize() -> None:
    settings, _, _, _, _, _, _, _, out, data, _, _ = context()
    if (out / "analysis_freeze.json").exists():
        raise FileExistsError("Analysis already frozen")
    freeze = read(out / "prediction_freeze.json")
    verify_hashes(freeze["artifact_sha256"])
    effects = pd.concat([pd.read_parquet(p) for p in sorted((data / "scenarios").glob("*_effects.parquet"))], ignore_index=True)
    effects.to_parquet(data / "all_structural_edge_effects.parquet", index=False)
    fixed = pd.read_parquet(data / "fixed_operator_effects.parquet")
    summary_rows = []
    for (intervention, module, kind), rows in effects.groupby(["intervention", "module_id", "reference_kind"]):
        base = rows[rows["mode"].eq("baseline")].iloc[0]
        record = {"intervention": intervention, "module_id": module, "reference_kind": kind,
            **{key: base[key] for key in ["reference_gene_count", "signal_before", "signal_after", "signed_signal_drop", "relative_signal_drop",
                "effect_sign", "numerical_sum_error_bound", "before_matched_jaccard", "after_matched_jaccard"]}}
        for mode in ("edge_noise", "network_subsample"):
            all_graph = rows[rows["mode"].eq(mode)]
            active = all_graph[all_graph.is_effective_intervention]
            record[mode + "_planned_runs"] = len(all_graph)
            record[mode + "_effective_runs"] = len(active)
            record[mode + "_effective_positive_fraction"] = float(active.effect_sign.eq("positive").mean()) if len(active) else None
            record[mode + "_effective_negative_fraction"] = float(active.effect_sign.eq("negative").mean()) if len(active) else None
            record[mode + "_all_runs_median_relative_drop"] = float(all_graph.relative_signal_drop.median())
            record[mode + "_effective_median_relative_drop"] = float(active.relative_signal_drop.median()) if len(active) else None
        record["minimum_partition_mode_jaccard"] = float(rows[rows["mode"].ne("baseline")].groupby("mode").after_matched_jaccard.mean().min())
        diagnostic = fixed[fixed.intervention.eq(intervention) & fixed.module_id.eq(module) & fixed.reference_kind.eq(kind)].iloc[0]
        record["fixed_operator_relative_drop"] = float(diagnostic.relative_signal_drop)
        summary_rows.append(record)
    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_parquet(data / "edge_effect_summary.parquet", index=False)
    parent_effects = pd.read_parquet(ROOT / settings["parent_data"] / "all_paired_effects.parquet")
    comparison_rows = []
    for target in settings["targets"]:
        intervention = target["symbol"] + "_entry"
        edge = effects[effects.intervention.eq(intervention) & effects.module_id.eq(target["module"]) & effects.reference_kind.eq("other_module_genes")]
        whole = parent_effects[parent_effects.gene_id.eq(target["gene_id"]) & parent_effects.reference_module_id.eq(target["module"])]
        pairs = edge.merge(whole, on=["scenario_id", "mode", "run"], suffixes=("_edge", "_node"), validate="one_to_one")
        if len(pairs) != 51 or not np.allclose(pairs.signal_before_edge, pairs.signal_before_node, rtol=0, atol=1e-14):
            raise ValueError("Whole-node comparison has different references")
        for row in pairs.itertuples(index=False):
            valid = row.signed_signal_drop_node > row.numerical_sum_error_bound_node
            comparison_rows.append({"gene_id": target["gene_id"], "gene_symbol": target["symbol"],
                "module_id": target["module"], "scenario_id": row.scenario_id, "mode": row.mode, "run": row.run,
                "is_effective_edge_mask": row.is_effective_intervention,
                "base_signal": row.signal_before_edge, "edge_removed_signal": row.signal_after_edge,
                "node_removed_signal": row.signal_after_node,
                "edge_relative_drop": row.relative_signal_drop,
                "node_relative_drop": row.relative_signed_signal_drop,
                "edge_signed_drop": row.signed_signal_drop_edge,
                "node_signed_drop": row.signed_signal_drop_node,
                "remaining_node_drop_after_edge_mask": row.signal_after_edge - row.signal_after_node,
                "edge_to_node_signed_drop_ratio": row.signed_signal_drop_edge / row.signed_signal_drop_node if valid else None,
                "ratio_defined_above_numeric_error": valid,
                "scope": "same_reference_algebraic_comparison_not_causal_mediation_or_biological_fraction"})
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_parquet(data / "edge_vs_whole_node_comparison.parquet", index=False)
    write_json(out / "summary.json", {"scenarios": 51, "target_genes": 3, "interventions": 5,
        "input_count": 3, "output_count": 3, "removed_count": 0, "unresolved_identifiers": 0,
        "planned_intervention_fits": 255, "structural_effect_rows": len(effects),
        "comparison_rows": len(comparison), "fixed_operator_rows": len(fixed),
        "ineffective_graph_interventions": int(effects[effects.module_id.eq("M005") & effects.reference_kind.eq("full_original_module") & effects["mode"].isin(["edge_noise", "network_subsample"])].is_effective_intervention.eq(False).sum()),
        "gene_interaction_and_pathway_relations_unchanged": True,
        "indirect_phenotype_knowledge_still_available": True,
        "fusion_ranking_changed": False, "labels_used": False,
        "independent_validation_records": 0, "patient_data_used": False})
    write_json(out / "analysis_freeze.json", {"prediction_freeze_sha256": file_hash(out / "prediction_freeze.json"),
        "artifact_sha256": {str(p): file_hash(p) for p in [data / "all_structural_edge_effects.parquet",
            data / "edge_effect_summary.parquet", data / "edge_vs_whole_node_comparison.parquet", out / "summary.json"]}})
    configure_logger().info("stage=entry_ablation_analysis_complete effects=%s comparisons=%s", len(effects), len(comparison))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run", "summarize"])
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "summarize": summarize}[args.stage]()


if __name__ == "__main__":
    main()
