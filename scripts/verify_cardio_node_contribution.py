"""Independent arithmetic, counterfactual-equation and provenance checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz
from scipy.sparse.csgraph import connected_components
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def hashes_match(entries: dict[str, str]) -> bool:
    return all(file_hash(Path(name)) == digest for name, digest in entries.items())


def independent_kernel(relations: dict[str, csr_matrix], weights: dict[str, float], deleted: int | None) -> csr_matrix:
    """Rebuild normalization from edge coordinates, independently of production deletion."""
    size = next(iter(relations.values())).shape[0]
    normalized = {}
    available = np.zeros(size)
    for name, matrix in relations.items():
        coo = matrix.tocoo()
        keep = np.ones(coo.nnz, dtype=bool) if deleted is None else ((coo.row != deleted) & (coo.col != deleted))
        changed = csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=coo.shape)
        mass = np.asarray(changed.sum(axis=1)).ravel()
        inv = np.divide(1., mass, out=np.zeros(size), where=mass > 0)
        normalized[name] = diags(inv) @ changed
        available += (mass > 0) * weights[name]
    transition = csr_matrix((size, size))
    for name, matrix in normalized.items():
        scale = np.divide(weights[name], available, out=np.zeros(size), where=available > 0)
        transition += diags(scale) @ matrix
    isolated = np.flatnonzero(available == 0)
    transition += csr_matrix((np.ones(len(isolated)), (isolated, isolated)), shape=(size, size))
    affinity = ((transition + transition.T) / 2).tocsr()
    affinity.setdiag(0)
    affinity.eliminate_zeros()
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    return (diags(np.divide(1., degree, out=np.zeros(size), where=degree > 0)) @ affinity).tocsr()


def verify() -> dict[str, Any]:
    settings = yaml.safe_load((ROOT / "configs/cardio_node_contribution.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / settings["baseline_config"]).read_text(encoding="utf-8"))
    out, data = (ROOT / settings[x] for x in ("output", "processed"))
    protocol, prediction, analysis = (read(out / name) for name in ("protocol.json", "prediction_freeze.json", "analysis_freeze.json"))
    checks: dict[str, bool] = {}
    for key in ("code_sha256", "input_sha256"):
        checks["protocol_" + key] = hashes_match(protocol[key])
    checks["prediction_protocol_identity"] = prediction["protocol_sha256"] == file_hash(out / "protocol.json")
    checks["prediction_artifacts_unchanged"] = hashes_match(prediction["artifact_sha256"])
    checks["analysis_prediction_identity"] = analysis["prediction_freeze_sha256"] == file_hash(out / "prediction_freeze.json")
    checks["analysis_artifacts_unchanged"] = hashes_match(analysis["artifact_sha256"])
    targets = pd.read_parquet(data / "targets.parquet")
    modules = pd.read_parquet(data / "original_modules.parquet")
    result = pd.read_parquet(data / "node_contribution_summary.parquet")
    expected_genes = {str(g) for members in modules.gene_ids for g in members}
    checks["all_56_genes_preserved_without_duplicates"] = len(targets) == len(result) == 56 and targets.gene_id.nunique() == result.gene_id.nunique() == 56 and set(result.gene_id) == expected_genes
    checks["45_and_11_module_sizes"] = targets.groupby("module_id").size().to_dict() == {"M005": 45, "M008": 11}
    checkpoints = list((out / "checkpoints").glob("*.json"))
    checks["all_51_checkpoints_verified"] = len(checkpoints) == 51 and all(hashes_match(read(p)["artifact_sha256"]) for p in checkpoints)
    indices = {gene: i for i, gene in enumerate(targets.gene_id)}
    by_module = {r.module_id: set(map(str, r.gene_ids)) for r in modules.itertuples(index=False)}
    effects = pd.read_parquet(data / "all_paired_effects.parquet")
    sums_ok = signs_ok = bounds_ok = memberships_ok = endpoints_ok = True
    expected_scenarios = {"baseline_00"} | {f"{mode}_{i:02d}" for mode, count in [("edge_noise", 20), ("network_subsample", 20), ("leiden_seed", 10)] for i in range(count)}
    checks["all_expected_scenarios_present"] = set(effects.scenario_id) == expected_scenarios
    for scenario in sorted(expected_scenarios):
        endpoint = pd.read_parquet(data / "scenarios" / (scenario + "_endpoints.parquet"))
        e = effects[effects.scenario_id.eq(scenario)]
        endpoints_ok &= len(endpoint) == 57 and len(e) == 168 and endpoint.deleted_gene_id.nunique() == 57
        endpoint = endpoint.set_index("deleted_gene_id")
        before = np.asarray(endpoint.loc["__none__", "target_potentials"])
        before_diag = json.loads(endpoint.loc["__none__", "diagnostics_json"])
        for row in e.itertuples(index=False):
            after = np.asarray(endpoint.loc[row.gene_id, "target_potentials"])
            diag = json.loads(endpoint.loc[row.gene_id, "diagnostics_json"])
            ref = expected_genes if row.reference_module_id == "ALL_STABLE_GENES" else by_module[row.reference_module_id]
            members = sorted(ref - {row.gene_id}, key=lambda g: indices[g])
            pos = [indices[g] for g in members]
            original_sum, changed_sum = float(before[pos].sum()), float(after[pos].sum())
            delta = original_sum - changed_sum
            bound = len(pos) * (before_diag["free_equation_max_residual"] + diag["free_equation_max_residual"]) / (1 - config["diffusion"]["continuation"])
            expected_sign = "positive" if delta > bound else "negative" if delta < -bound else "numerically_indeterminate"
            sums_ok &= np.allclose([row.signal_before, row.signal_after, row.signed_signal_drop], [original_sum, changed_sum, delta], atol=1e-14, rtol=0)
            sums_ok &= row.other_gene_count == len(pos)
            sums_ok &= (np.isclose(row.relative_signed_signal_drop, delta / original_sum, atol=1e-14, rtol=0)
                        if original_sum > 0 else pd.isna(row.relative_signed_signal_drop))
            signs_ok &= row.effect_sign == expected_sign
            bounds_ok &= np.isclose(row.numerical_sum_error_bound, bound, atol=1e-18, rtol=1e-12)
            endpoints_ok &= after[indices[row.gene_id]] == 0 and bool(endpoint.loc[row.gene_id, "all_incident_edges_removed"])
            endpoints_ok &= diag["converged"] and diag["maximum_boundary_error_all_iterations"] == 0
            if row.reference_module_id != "ALL_STABLE_GENES":
                for prefix in ("before", "after"):
                    found = set(getattr(row, prefix + "_matched_genes"))
                    retained = set(getattr(row, prefix + "_retained_reference_genes"))
                    surviving = ref - {row.gene_id}
                    value = len(found & surviving) / len(found | surviving) if found else 0.
                    memberships_ok &= row.gene_id not in found and retained == (found & surviving)
                    memberships_ok &= np.isclose(value, getattr(row, prefix + "_matched_jaccard"), atol=1e-14, rtol=0)
    checks["all_8568_signal_effects_exclude_self_and_match_endpoints"] = sums_ok and len(effects) == 8568
    checks["all_effect_signs_recomputed"] = signs_ok
    checks["all_conservative_numerical_bounds_recomputed"] = bounds_ok
    checks["all_2907_endpoint_and_boundary_invariants"] = endpoints_ok
    checks["all_matched_memberships_and_jaccards_recomputed"] = memberships_ok
    # Recompute retention and consistency from primitive per-run rows.
    retention_ok = consistency_ok = ranks_ok = gates_ok = True
    for row in result.itertuples(index=False):
        own = effects[effects.gene_id.eq(row.gene_id) & effects.reference_module_id.eq(row.module_id)]
        for prefix in ("before", "after"):
            active = own[own["mode"].ne("baseline")]
            means = active.groupby("mode")[prefix + "_matched_jaccard"].mean()
            core = by_module[row.module_id] - {row.gene_id}
            for mode in ("edge_noise", "network_subsample", "leiden_seed"):
                rows = active[active["mode"].eq(mode)]
                frequency = {g: sum(g in set(x) for x in rows[prefix + "_retained_reference_genes"]) / len(rows) for g in core}
                core = {g for g in core if frequency[g] >= .8}
            passed = float(means.min()) >= .6 and len(core) >= 5
            retention_ok &= set(getattr(row, prefix + "_stable_remaining_core")) == core
            retention_ok &= getattr(row, prefix + "_passes_remaining_module_gate") == passed
            retention_ok &= np.isclose(getattr(row, prefix + "_minimum_mode_jaccard"), means.min(), atol=1e-14)
        frequencies = {}
        for mode in ("edge_noise", "network_subsample"):
            subset = own[own["mode"].eq(mode)]
            frequencies[mode] = float(subset.effect_sign.eq("positive").mean())
            consistency_ok &= len(subset) == 20 and frequencies[mode] == getattr(row, mode + "_positive_fraction")
        expected_gate = row.effect_sign == "positive" and row.after_passes_remaining_module_gate and min(frequencies.values()) >= .8
        gates_ok &= row.passes_contribution_followup_gate == expected_gate
    for module in ("M005", "M008"):
        found = result[result.module_id.eq(module)].sort_values("within_module_contribution_rank")
        expected = found.sort_values(["relative_signed_signal_drop", "node_index"], ascending=[False, True], kind="stable")
        ranks_ok &= found.gene_id.tolist() == expected.gene_id.tolist()
    checks["all_retention_cores_and_gates_recomputed"] = retention_ok
    checks["leiden_duplicates_excluded_from_40_graph_sign_runs"] = consistency_ok
    checks["original_declared_followup_gate_recomputed"] = gates_ok
    checks["within_module_contribution_order_recomputed"] = ranks_ok
    # Full base-graph equations for every saved counterfactual, independent deletion implementation.
    graph_dir = ROOT / config["graph_dir"]
    names = ["hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway"]
    relations = {name: load_npz(graph_dir / ("A_" + name + ".npz")).tocsr() for name in names}
    budget = config["relation_budget"]
    weights = dict(zip(names, [budget["phenotype"]["phenotype_is_a_phenotype"], budget["phenotype"]["phenotype_associated_with_gene"],
        budget["gene"]["gene_associated_with_phenotype"], budget["gene"]["gene_interacts_with_gene"], budget["gene"]["gene_participates_in_pathway"],
        budget["pathway"]["pathway_contains_gene"], budget["pathway"]["pathway_part_of_pathway"]]))
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    anchors = np.flatnonzero(nodes.node_type.eq("phenotype") & nodes.node_id.eq("HP:0001677"))
    by_gene_node = targets.set_index("gene_id").node_index
    equations_ok = True
    cached = pd.read_parquet(data / "baseline_full_potentials.parquet")
    for row in cached.itertuples(index=False):
        deleted = None if row.deleted_gene_id == "__none__" else int(by_gene_node[row.deleted_gene_id])
        kernel = independent_kernel(relations, weights, deleted)
        score = np.asarray(row.potentials)
        residual = score - config["diffusion"]["continuation"] * (kernel @ score)
        residual[anchors] = 0
        equations_ok &= np.max(np.abs(residual)) < 1e-10 and np.array_equal(score[anchors], np.ones(len(anchors)))
        if deleted is not None:
            equations_ok &= score[deleted] == 0 and kernel[deleted].nnz == 0 and kernel[:, deleted].nnz == 0
    checks["all_57_full_counterfactual_equations_independently_rebuilt"] = equations_ok and len(cached) == 57
    # Structural fragmentation checked on unperturbed induced graphs.
    adjacency = sum((relations[name] for name in ["gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway"]), csr_matrix(relations["gene_gene"].shape))
    gene_nodes = set(nodes.loc[nodes.node_type.eq("gene"), "node_index"])
    connectivity_ok = True
    for row in effects[effects["mode"].eq("baseline") & effects.is_own_module].itertuples(index=False):
        module_nodes = list(modules.set_index("module_id").loc[row.reference_module_id, "node_indices"])
        for prefix in ("before", "after"):
            kept = sorted(set(module_nodes) - (set() if prefix == "before" else {int(by_gene_node[row.gene_id])}))
            small = adjacency[kept][:, kept]
            _, labels = connected_components(small, directed=False)
            locations = [i for i, node in enumerate(kept) if node in gene_nodes]
            _, sizes = np.unique(labels[locations], return_counts=True)
            connectivity_ok &= len(sizes) == getattr(row, prefix + "_gene_component_count")
            connectivity_ok &= np.isclose(sizes.max() / len(locations), getattr(row, prefix + "_largest_gene_component_fraction"))
    checks["all_base_structural_fragmentation_recomputed"] = connectivity_ok
    fixed = pd.read_parquet(data / "fixed_operator_diagnostic.parquet")
    checks["all_56_fixed_operator_effects_nonnegative_within_error_bound"] = len(fixed) == 56 and (fixed.signed_signal_drop >= -fixed.numerical_sum_error_bound).all()
    replay = pd.read_parquet(data / "historical_ten_effect_replay.parquet")
    checks["historical_ten_effects_preserved"] = len(replay) == 10 and np.allclose(replay.relative_signed_signal_drop, replay.relative_support_delta, atol=1e-14, rtol=0)
    parent_replay = pd.read_parquet(data / "parent_stability_replay.parquet")
    checks["parent_100_stability_matches_reproduced"] = len(parent_replay) == 100 and np.allclose(parent_replay.jaccard, parent_replay.matched_gene_jaccard, atol=1e-14, rtol=0)
    previous = pd.read_parquet(ROOT / settings["review_data"] / "candidate_screening_union.parquet")
    previous_ids = set(previous[previous.screen_group.str.startswith(("A", "B"))].gene_id)
    checks["previous_nine_shortlist_preserved"] = set(result.loc[result.in_previous_nine_shortlist, "gene_id"]) == previous_ids and len(previous_ids) == 9
    interpreted_file = data / "interpreted_node_contributions.parquet"
    if interpreted_file.exists():
        interpreted = pd.read_parquet(interpreted_file)
        expected_robust = interpreted.effect_sign.eq("positive") & interpreted.edge_noise_positive_fraction.ge(.8) & interpreted.network_subsample_positive_fraction.ge(.8)
        checks["interpretation_retains_all_56_targets"] = len(interpreted) == 56 and set(interpreted.gene_id) == expected_genes
        checks["signal_contribution_and_module_resilience_kept_separate"] = interpreted.robust_positive_signal_contribution.equals(expected_robust)
        checks["previous_nine_export_complete"] = len(pd.read_csv(out / "原9个候选贡献复核.csv")) == 9
        checks["reader_export_complete"] = len(pd.read_csv(out / "全部56基因贡献分析.csv")) == 56
        graph_context = pd.read_parquet(data / "graph_input_context.parquet")
        query_node = int(anchors[0])
        context_ok = True
        for row in graph_context.itertuples(index=False):
            node = int(by_gene_node[row.gene_id])
            context_ok &= row.direct_query_hpo_gene_edge == bool(relations["hpo_gene"][query_node, node] > 0)
            context_ok &= row.gene_interaction_neighbor_count == relations["gene_gene"].getrow(node).nnz
        checks["query_entrance_and_graph_degree_context_recomputed"] = context_ok
    summary = read(out / "summary.json")
    checks["no_clinical_causal_or_independent_accuracy_claim"] = summary["independent_validation_records"] == 0 and not summary["patient_data_used"] and not summary["biological_knockout_equivalence"] and not summary["fusion_ranking_changed"] and not summary["labels_used"]
    if (out / "completion_manifest.json").exists():
        manifest = read(out / "completion_manifest.json")
        for field in ("code_sha256", "artifact_sha256"):
            checks["completion_" + field] = hashes_match(manifest[field])
    result_document = {"all_passed": bool(all(checks.values())), "check_count": len(checks),
        "checks": {key: bool(value) for key, value in checks.items()},
        "scope": "counterfactual_graph_arithmetic_and_provenance_not_biological_validation"}
    if not result_document["all_passed"]:
        raise AssertionError({key: value for key, value in result_document["checks"].items() if not value})
    return result_document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        write_json(args.output, result)
    configure_logger().info("stage=node_contribution_verification passed=%s checks=%s", result["all_passed"], result["check_count"])


if __name__ == "__main__":
    main()
