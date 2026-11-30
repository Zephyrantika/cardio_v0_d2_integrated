"""Measure all stable-module gene deletions with matched full-pipeline perturbations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time
from typing import Any
from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.mechanism import delete_node, perturb_relations, MECHANISM_RELATIONS
from cardio_mechanism_system.node_contribution import (
    best_survivor_match, connectivity, fixed_kernel_zero_clamp, retention_summary, signal_effect,
)
from cardio_mechanism_system.simplified import clamped_diffusion, current_paths, partition_potentials

ROOT = Path(__file__).resolve().parents[1]
CODE = ["scripts/run_cardio_node_contribution.py", "src/cardio_mechanism_system/node_contribution.py",
        "configs/cardio_node_contribution.yaml", "docs/cardio_node_contribution_plan.md"]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hashes(entries: dict[str, str]) -> None:
    for name, expected in entries.items():
        if file_hash(Path(name)) != expected:
            raise ValueError("Frozen file changed: " + name)


def context() -> tuple:
    settings = yaml.safe_load((ROOT / "configs/cardio_node_contribution.yaml").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("contribution_parent", ROOT / "scripts/run_cardio_simplified.py")
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    config = parent.load_config(ROOT / settings["baseline_config"])
    query, candidates, _, query_qc = parent.ranking_inputs(config)
    nodes, relations, seeds, graph_qc = parent.load_graph(config, query, candidates)
    baseline = ROOT / settings["baseline_run"]
    modules = pd.read_parquet(baseline / "accepted_modules.parquet")
    observed = dict(zip(modules.module_id, modules.gene_count.astype(int)))
    if observed != settings["expected_modules"]:
        raise ValueError("Preselected stable modules differ from protocol")
    out, data = (ROOT / settings[x] for x in ("output", "processed"))
    return settings, config, nodes, relations, seeds, modules, candidates, out, data, {"query": query_qc, "graph": graph_qc}


def prepare() -> None:
    settings, config, nodes, _, _, modules, candidates, out, data, qc = context()
    out.mkdir(parents=True, exist_ok=False)
    data.mkdir(parents=True, exist_ok=False)
    for manifest_name in [ROOT / settings["review_run"] / "completion_manifest.json",
                          ROOT / "outputs/cardio_fusion/fusion_20261027_v1/completion_manifest.json"]:
        manifest = read(manifest_name)
        for field in ("code_sha256", "artifact_sha256"):
            verify_hashes(manifest[field])
    review = pd.read_parquet(ROOT / settings["review_data"] / "candidate_screening_union.parquet")
    previous = set(review[review.screen_group.str.startswith(("A", "B"))].gene_id)
    by_gene = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
    symbols = candidates.set_index("gene_id").gene_symbol
    records = []
    for row in modules.itertuples(index=False):
        for gene in row.gene_ids:
            records.append({"gene_id": str(gene), "gene_symbol": symbols[gene],
                "node_index": int(by_gene[gene]), "module_id": row.module_id,
                "in_original_stable_core": gene in set(row.stable_core_gene_ids),
                "in_previous_nine_shortlist": gene in previous})
    targets = pd.DataFrame(records).sort_values(["module_id", "node_index"]).reset_index(drop=True)
    if len(targets) != 56 or targets.gene_id.duplicated().any() or int(targets.in_previous_nine_shortlist.sum()) != 9:
        raise ValueError("Incomplete target selection")
    targets.to_parquet(data / "targets.parquet", index=False)
    modules.to_parquet(data / "original_modules.parquet", index=False)
    inputs = [ROOT / settings["baseline_config"], config["draft_file"],
        ROOT / settings["baseline_run"] / "node_potentials.parquet",
        ROOT / settings["baseline_run"] / "stability_matches.parquet",
        ROOT / settings["baseline_run"] / "node_sensitivity.parquet",
        ROOT / settings["baseline_run"] / "accepted_modules.parquet",
        ROOT / settings["review_run"] / "completion_manifest.json",
        ROOT / settings["review_data"] / "candidate_screening_union.parquet",
        ROOT / "outputs/cardio_fusion/fusion_20261027_v1/completion_manifest.json"]
    inputs += [p for p in config["graph_dir"].iterdir() if p.is_file() and p.suffix in (".parquet", ".npz", ".json")]
    inputs += [config[x] for x in ("query_file", "candidate_file", "hpo_nodes", "ic_file", "case_embargo", "allowed_sources", "lineage_edges")]
    write_json(out / "protocol.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": settings, "baseline_configuration": read(ROOT / settings["baseline_run"] / "contract.json")["configuration"],
        "new_deletion_effects_read_before_protocol": False, "previous_ten_effects_and_nine_shortlist_already_exposed": True,
        "target_count": len(targets), "input_count": 56, "output_count": 56, "removed_count": 0,
        "unresolved_identifiers": 0, "patient_data_used": False, "independent_validation_records": 0,
        "input_sha256": {str(p.resolve()): file_hash(p) for p in inputs},
        "code_sha256": {str((ROOT / p).resolve()): file_hash(ROOT / p) for p in CODE}, "input_qc": qc})
    (data / "scenarios").mkdir()
    (out / "checkpoints").mkdir()
    configure_logger().info("stage=node_contribution_prepared targets=%s modules=%s", len(targets), len(modules))


def scenario_stream(
    relations: dict[str, csr_matrix], settings: dict[str, Any], config: dict[str, Any],
) -> Iterator[tuple[str, int, dict[str, csr_matrix], int]]:
    """Reproduce the exact parent RNG stream, excluding ineffective HPO dropouts."""
    yield "baseline", 0, relations, int(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    for mode, count in [("edge_noise", settings["robustness"]["edge_noise_runs"]),
                        ("network_subsample", settings["robustness"]["network_subsample_runs"])]:
        for run in range(count):
            graph = perturb_relations(relations, rng, mode=mode,
                drop_fraction=config["stability"]["drop_fraction"], noise_sigma=config["stability"]["edge_noise_sigma"])
            yield mode, run, graph, int(settings["seed"])
    for run in range(settings["robustness"]["leiden_seed_runs"]):
        yield "leiden_seed", run, relations, int(rng.integers(0, 2**31 - 1))


def run() -> None:
    settings, config, nodes, relations, seeds, modules, _, out, data, _ = context()
    protocol = read(out / "protocol.json")
    verify_hashes(protocol["code_sha256"])
    verify_hashes(protocol["input_sha256"])
    if (out / "prediction_freeze.json").exists():
        raise FileExistsError("Contribution predictions are already frozen")
    targets = pd.read_parquet(data / "targets.parquet")
    target_indices = targets.node_index.astype(int).tolist()
    module_dict = {r.module_id: r for r in modules.itertuples(index=False)}
    module_genes = {key: set(map(str, row.gene_ids)) for key, row in module_dict.items()}
    all_gene_indices = set(nodes.loc[nodes.node_type.eq("gene"), "node_index"].astype(int))
    gene_index = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
    diffusion = config["diffusion"]
    logger = configure_logger()
    original = clamped_diffusion(relations, seeds, config["relation_budget"], **diffusion)
    historical = pd.read_parquet(ROOT / settings["baseline_run"] / "node_potentials.parquet")
    if not np.allclose(original.scores, historical.potential.to_numpy(), rtol=0, atol=1e-14):
        raise ValueError("Base potentials differ from frozen historical values")
    full_cache: dict[str, tuple[np.ndarray, dict]] = {"__none__": (original.scores, original.diagnostics)}
    cache_file = data / "baseline_full_potentials.parquet"
    if cache_file.exists():
        baseline_receipt = out / "checkpoints/baseline_00.json"
        if not baseline_receipt.exists():
            raise ValueError("Unverified partial baseline cache; retain it for audit before restarting")
        verify_hashes(read(baseline_receipt)["artifact_sha256"])
        for row in pd.read_parquet(cache_file).itertuples(index=False):
            full_cache[row.deleted_gene_id] = (np.asarray(row.potentials), json.loads(row.diagnostics_json))
    fixed_file = data / "fixed_operator_diagnostic.parquet"
    if not fixed_file.exists():
        fixed_rows = []
        for row in targets.itertuples(index=False):
            blocked, diag = fixed_kernel_zero_clamp(original.kernel, seeds, row.node_index, **diffusion)
            measured = signal_effect(original.scores, blocked,
                [int(gene_index[g]) for g in module_genes[row.module_id]], row.node_index,
                before_residual=original.diagnostics["free_equation_max_residual"],
                after_residual=diag["free_equation_max_residual"], continuation=diffusion["continuation"])
            fixed_rows.append({"gene_id": row.gene_id, "module_id": row.module_id, **measured,
                "diagnostics_json": json.dumps(diag), "scope": diag["scope"]})
        pd.DataFrame(fixed_rows).to_parquet(fixed_file, index=False)
    replay_rows = []
    for mode, number, graph, partition_seed in scenario_stream(relations, settings, config):
        scenario_id = f"{mode}_{number:02d}"
        receipt_path = out / "checkpoints" / (scenario_id + ".json")
        if receipt_path.exists():
            verify_hashes(read(receipt_path)["artifact_sha256"])
            logger.info("stage=contribution_checkpoint_reused scenario=%s", scenario_id)
            continue
        started = time.perf_counter()
        base = original if mode in ("baseline", "leiden_seed") else clamped_diffusion(graph, seeds, config["relation_budget"], **diffusion)
        before_modules = partition_potentials(base.scores, graph, nodes, config["modules"], seed=partition_seed)
        # Check parent module matching before deletion/self-exclusion.
        if mode != "baseline":
            for module, genes in module_genes.items():
                match = best_survivor_match(genes, before_modules, "__none__")
                replay_rows.append({"scenario_id": scenario_id, "mode": mode, "run": number,
                    "module_id": module, "jaccard": match["matched_jaccard"], "partition_seed": partition_seed})
        adjacency = sum((graph[name] for name in MECHANISM_RELATIONS), csr_matrix(base.affinity.shape)).tocsr()
        before_structure = {key: connectivity(adjacency, list(row.node_indices), all_gene_indices) for key, row in module_dict.items()}
        endpoints = [{"deleted_gene_id": "__none__", "scenario_id": scenario_id, "mode": mode,
            "run": number, "target_gene_ids": targets.gene_id.tolist(), "target_potentials": base.scores[target_indices].tolist(),
            "diagnostics_json": json.dumps(base.diagnostics), "all_incident_edges_removed": None}]
        effect_rows = []
        for target in targets.itertuples(index=False):
            deleted = delete_node(graph, target.node_index)
            incident_zero = all(not matrix.getrow(target.node_index).nnz and not matrix.getcol(target.node_index).nnz for matrix in deleted.values())
            if not incident_zero:
                raise ValueError("Incident edge survived deletion")
            if mode in ("baseline", "leiden_seed") and target.gene_id in full_cache:
                scores, diag = full_cache[target.gene_id]
            else:
                changed = clamped_diffusion(deleted, seeds, config["relation_budget"], **diffusion)
                scores, diag = changed.scores, changed.diagnostics
                if mode == "baseline":
                    full_cache[target.gene_id] = (scores.copy(), diag)
            if scores[target.node_index] != 0 or not np.array_equal(scores[seeds > 0], (seeds / seeds.sum())[seeds > 0]):
                raise ValueError("Deletion or HPO boundary invariant failed")
            after_modules = partition_potentials(scores, deleted, nodes, config["modules"], seed=partition_seed)
            endpoints.append({"deleted_gene_id": target.gene_id, "scenario_id": scenario_id, "mode": mode,
                "run": number, "target_gene_ids": targets.gene_id.tolist(), "target_potentials": scores[target_indices].tolist(),
                "diagnostics_json": json.dumps(diag), "all_incident_edges_removed": incident_zero})
            for reference_id in [*module_dict, "ALL_STABLE_GENES"]:
                reference_genes = set(targets.gene_id) if reference_id == "ALL_STABLE_GENES" else module_genes[reference_id]
                measured = signal_effect(base.scores, scores, [int(gene_index[g]) for g in reference_genes], target.node_index,
                    before_residual=base.diagnostics["free_equation_max_residual"], after_residual=diag["free_equation_max_residual"],
                    continuation=diffusion["continuation"])
                record = {"scenario_id": scenario_id, "mode": mode, "run": number,
                    "gene_id": target.gene_id, "gene_symbol": target.gene_symbol,
                    "original_module_id": target.module_id, "reference_module_id": reference_id,
                    "is_own_module": reference_id == target.module_id, "partition_seed": partition_seed, **measured}
                if reference_id != "ALL_STABLE_GENES":
                    reference_nodes = list(module_dict[reference_id].node_indices)
                    after_structure = connectivity(adjacency, reference_nodes, all_gene_indices, target.node_index)
                    record.update({"before_" + k: v for k, v in before_structure[reference_id].items()})
                    record.update({"after_" + k: v for k, v in after_structure.items()})
                    record.update({"before_" + k: v for k, v in best_survivor_match(reference_genes, before_modules, target.gene_id).items()})
                    record.update({"after_" + k: v for k, v in best_survivor_match(reference_genes, after_modules, target.gene_id).items()})
                effect_rows.append(record)
        effect_path = data / "scenarios" / (scenario_id + "_effects.parquet")
        endpoint_path = data / "scenarios" / (scenario_id + "_endpoints.parquet")
        pd.DataFrame(effect_rows).to_parquet(effect_path, index=False)
        pd.DataFrame(endpoints).to_parquet(endpoint_path, index=False)
        replay_path = data / "scenarios" / (scenario_id + "_parent_replay.parquet")
        pd.DataFrame([r for r in replay_rows if r["scenario_id"] == scenario_id], columns=["scenario_id", "mode", "run", "module_id", "jaccard", "partition_seed"]).to_parquet(replay_path, index=False)
        if mode == "baseline":
            pd.DataFrame([{"deleted_gene_id": key, "potentials": values[0].tolist(), "diagnostics_json": json.dumps(values[1])}
                for key, values in full_cache.items()]).to_parquet(cache_file, index=False)
        checkpoint_artifacts = [effect_path, endpoint_path, replay_path]
        if mode == "baseline":
            checkpoint_artifacts += [cache_file, fixed_file]
        write_json(receipt_path, {"scenario_id": scenario_id, "deletion_fits": 56,
            "propagation_reused_for_leiden_seed_only": mode == "leiden_seed",
            "gene_effect_rows": len(effect_rows), "endpoint_rows": len(endpoints),
            "elapsed_seconds": time.perf_counter() - started,
            "artifact_sha256": {str(p): file_hash(p) for p in checkpoint_artifacts}})
        logger.info("stage=paired_node_deletions_completed scenario=%s targets=56 seconds=%.2f", scenario_id, time.perf_counter() - started)
    checkpoints = list((out / "checkpoints").glob("*.json"))
    if len(checkpoints) != 51:
        raise ValueError("Incomplete paired perturbations")
    paths, path_audit = current_paths(original, nodes, seeds, targets.gene_id.tolist())
    paths.to_parquet(data / "baseline_support_paths.parquet", index=False)
    path_audit.to_parquet(data / "baseline_support_path_audit.parquet", index=False)
    verify_hashes(protocol["code_sha256"])
    write_json(out / "prediction_freeze.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_hash(out / "protocol.json"), "scenarios": len(checkpoints),
        "target_count": 56, "paired_deletion_evaluations": 2856,
        "actual_clamped_propagations": 2337, "fixed_operator_additional_propagations": 56,
        "hpo_dropout_evaluable": False, "signal_robustness_graph_runs": 40,
        "independent_validation_records": 0, "fusion_ranking_changed": False,
        "artifact_sha256": {str(p): file_hash(p) for p in list(data.rglob("*.parquet")) + checkpoints}})


def summarize() -> None:
    settings, _, _, _, _, modules, _, out, data, _ = context()
    frozen = read(out / "prediction_freeze.json")
    verify_hashes(frozen["artifact_sha256"])
    if (out / "analysis_freeze.json").exists():
        raise FileExistsError("Contribution analysis already frozen")
    targets = pd.read_parquet(data / "targets.parquet")
    effects = pd.concat([pd.read_parquet(p) for p in sorted((data / "scenarios").glob("*_effects.parquet"))], ignore_index=True)
    effects.to_parquet(data / "all_paired_effects.parquet", index=False)
    module_genes = {r.module_id: set(map(str, r.gene_ids)) for r in modules.itertuples(index=False)}
    fixed = pd.read_parquet(data / "fixed_operator_diagnostic.parquet").set_index("gene_id")
    records = []
    for target in targets.to_dict("records"):
        gene, module = target["gene_id"], target["module_id"]
        own = effects[effects.gene_id.eq(gene) & effects.reference_module_id.eq(module)]
        base = own[own["mode"].eq("baseline")].iloc[0]
        record = {**target, **{key: base[key] for key in ["signal_before", "signal_after", "signed_signal_drop",
            "relative_signed_signal_drop", "absolute_signal_change", "positive_drop_sum", "redistributed_gain_sum",
            "numerical_sum_error_bound", "effect_sign", "before_gene_component_count", "after_gene_component_count",
            "before_largest_gene_component_fraction", "after_largest_gene_component_fraction",
            "before_matched_jaccard", "after_matched_jaccard"]}}
        for prefix in ("before", "after"):
            subset = own[["mode", prefix + "_matched_jaccard", prefix + "_retained_reference_genes"]].rename(columns={
                prefix + "_matched_jaccard": "matched_jaccard", prefix + "_retained_reference_genes": "retained_reference_genes"})
            retained = retention_summary(subset, module_genes[module], gene, settings["robustness"])
            record.update({prefix + "_" + key: value for key, value in retained.items()})
        for mode in ("edge_noise", "network_subsample"):
            subset = own[own["mode"].eq(mode)]
            record[mode + "_positive_fraction"] = float(subset.effect_sign.eq("positive").mean())
            record[mode + "_negative_fraction"] = float(subset.effect_sign.eq("negative").mean())
            record[mode + "_numerically_indeterminate_fraction"] = float(subset.effect_sign.eq("numerically_indeterminate").mean())
            values = subset.relative_signed_signal_drop.to_numpy(dtype=float)
            record[mode + "_median_relative_drop"] = float(np.median(values))
            record[mode + "_relative_drop_q05"] = float(np.quantile(values, .05))
            record[mode + "_relative_drop_q95"] = float(np.quantile(values, .95))
        record["minimum_mode_retention_delta"] = record["after_minimum_mode_jaccard"] - record["before_minimum_mode_jaccard"]
        record["fixed_operator_relative_drop"] = float(fixed.loc[gene, "relative_signed_signal_drop"])
        record["fixed_operator_effect_sign"] = str(fixed.loc[gene, "effect_sign"])
        record["normalization_changes_effect_direction"] = record["effect_sign"] == "negative" and record["fixed_operator_effect_sign"] == "positive"
        record["passes_contribution_followup_gate"] = bool(record["effect_sign"] == "positive"
            and record["after_passes_remaining_module_gate"]
            and all(record[mode + "_positive_fraction"] >= settings["robustness"]["positive_effect_frequency_each_graph_mode"]
                    for mode in ("edge_noise", "network_subsample")))
        union = effects[effects.gene_id.eq(gene) & effects.reference_module_id.eq("ALL_STABLE_GENES") & effects["mode"].eq("baseline")].iloc[0]
        record["union_relative_signed_signal_drop"] = float(union.relative_signed_signal_drop)
        record["scope"] = "paired_graph_node_ablation_not_biological_knockout_or_validated_target"
        records.append(record)
    result = pd.DataFrame(records).sort_values(["module_id", "relative_signed_signal_drop", "node_index"], ascending=[True, False, True], kind="stable")
    result["within_module_contribution_rank"] = result.groupby("module_id").cumcount() + 1
    result.to_parquet(data / "node_contribution_summary.parquet", index=False)
    old = pd.read_parquet(ROOT / settings["baseline_run"] / "node_sensitivity.parquet")
    replay = effects[effects["mode"].eq("baseline") & effects.reference_module_id.eq("ALL_STABLE_GENES")].merge(old, on="gene_id", validate="one_to_one")
    if len(replay) != len(old) or not np.allclose(replay.relative_signed_signal_drop, replay.relative_support_delta, atol=1e-14, rtol=0):
        raise ValueError("Historical ten-gene union effects were not reproduced")
    replay.to_parquet(data / "historical_ten_effect_replay.parquet", index=False)
    parent_trials = pd.read_parquet(ROOT / settings["baseline_run"] / "stability_matches.parquet")
    replay_frames = [pd.read_parquet(p) for p in sorted((data / "scenarios").glob("*_parent_replay.parquet"))]
    replay_parent = pd.concat(replay_frames, ignore_index=True)
    paired = replay_parent.merge(parent_trials, on=["mode", "run", "module_id"], validate="one_to_one")
    if len(paired) != 100 or not np.allclose(paired.jaccard, paired.matched_gene_jaccard, atol=1e-14, rtol=0):
        raise ValueError("Parent disturbance/partition replay differs")
    paired.to_parquet(data / "parent_stability_replay.parquet", index=False)
    summary = {"target_count": len(result), "input_count": 56, "output_count": len(result), "removed_count": 0,
        "unresolved_identifiers": int(result.gene_symbol.isna().sum()), "scenarios": 51, "paired_deletions": 2856,
        "graph_perturbations_for_signal_robustness": 40, "leiden_partition_runs": 10,
        "effect_rows": len(effects), "previous_nine_shortlist_count": int(result.in_previous_nine_shortlist.sum()),
        "previous_nine_passing_followup_gate": int(result.loc[result.in_previous_nine_shortlist, "passes_contribution_followup_gate"].sum()),
        "all_genes_passing_followup_gate": int(result.passes_contribution_followup_gate.sum()),
        "negative_base_effects": int(result.effect_sign.eq("negative").sum()),
        "normalization_direction_changes": int(result.normalization_changes_effect_direction.sum()),
        "remaining_module_gate_pass_count": int(result.after_passes_remaining_module_gate.sum()),
        "historical_ten_replayed": len(replay), "parent_stability_records_replayed": len(paired),
        "fusion_ranking_changed": False, "labels_used": False, "independent_validation_records": 0,
        "biological_knockout_equivalence": False, "patient_data_used": False}
    write_json(out / "summary.json", summary)
    paths = list(data.glob("*.parquet")) + [out / "summary.json"]
    write_json(out / "analysis_freeze.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_freeze_sha256": file_hash(out / "prediction_freeze.json"),
        "artifact_sha256": {str(p): file_hash(p) for p in paths}})
    configure_logger().info("stage=node_contribution_summarized targets=%s followup=%s", len(result), summary["all_genes_passing_followup_gate"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run", "summarize"])
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "summarize": summarize}[args.stage]()


if __name__ == "__main__":
    main()
