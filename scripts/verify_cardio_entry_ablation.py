"""Independently check association masks, fixed-point equations and paired accounting."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def hashes_match(entries: dict[str, str]) -> bool:
    return all(file_hash(Path(name)) == expected for name, expected in entries.items())


def verify() -> dict[str, Any]:
    settings = yaml.safe_load((ROOT / "configs/cardio_entry_ablation.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / settings["baseline_config"]).read_text(encoding="utf-8"))
    out, data = (ROOT / settings[x] for x in ("output", "processed"))
    checks: dict[str, bool] = {}
    protocol, prediction, analysis = (read(out / name) for name in ("protocol.json", "prediction_freeze.json", "analysis_freeze.json"))
    checks["protocol_code_unchanged"] = hashes_match(protocol["code_sha256"])
    checks["protocol_inputs_unchanged"] = hashes_match(protocol["input_sha256"])
    checks["prediction_protocol_identity"] = prediction["protocol_sha256"] == file_hash(out / "protocol.json")
    checks["prediction_artifacts_unchanged"] = hashes_match(prediction["artifact_sha256"])
    checks["analysis_prediction_identity"] = analysis["prediction_freeze_sha256"] == file_hash(out / "prediction_freeze.json")
    checks["analysis_artifacts_unchanged"] = hashes_match(analysis["artifact_sha256"])
    parent = read(ROOT / settings["parent_run"] / "completion_manifest.json")
    checks["parent_code_and_complete_results_unchanged"] = hashes_match(parent["code_sha256"]) and hashes_match(parent["artifact_sha256"])
    modules = pd.read_parquet(data / "original_modules.parquet")
    module_genes = {r.module_id: set(map(str, r.gene_ids)) for r in modules.itertuples(index=False)}
    stable = pd.read_parquet(ROOT / settings["parent_data"] / "targets.parquet")
    position = {gene: i for i, gene in enumerate(stable.gene_id)}
    cases = {c["name"]: set(c["genes"]) for c in settings["interventions"]}
    effects = pd.read_parquet(data / "all_structural_edge_effects.parquet")
    expected_scenarios = {"baseline_00"} | {f"{mode}_{i:02d}" for mode, count in [("edge_noise", 20), ("network_subsample", 20), ("leiden_seed", 10)] for i in range(count)}
    checks["51_complete_scenarios_and_1020_effect_rows"] = set(effects.scenario_id) == expected_scenarios and len(effects) == 1020
    arithmetic_ok = self_exclusion_ok = bounds_ok = absent_ok = baseline_replay_ok = edge_accounting_ok = matches_ok = True
    for scenario in sorted(expected_scenarios):
        endpoint = pd.read_parquet(data / "scenarios" / (scenario + "_endpoints.parquet")).set_index("intervention")
        audits = pd.read_parquet(data / "scenarios" / (scenario + "_edge_audit.parquet"))
        reference = pd.read_parquet(ROOT / settings["parent_data"] / "scenarios" / (scenario + "_endpoints.parquet"))
        oldbase = reference[reference.deleted_gene_id.eq("__none__")].iloc[0]
        baseline = np.asarray(endpoint.loc["__baseline__", "potentials"])
        before_diag = json.loads(endpoint.loc["__baseline__", "diagnostics_json"])
        baseline_replay_ok &= list(endpoint.loc["__baseline__", "stable_gene_ids"]) == stable.gene_id.tolist()
        baseline_replay_ok &= np.allclose(oldbase.target_potentials, baseline, atol=1e-14, rtol=0)
        edge_accounting_ok &= len(endpoint) == 6 and len(audits) == 8
        for row in effects[effects.scenario_id.eq(scenario)].itertuples(index=False):
            after = np.asarray(endpoint.loc[row.intervention, "potentials"])
            diag = json.loads(endpoint.loc[row.intervention, "diagnostics_json"])
            excluded = cases[row.intervention] if row.reference_kind == "other_module_genes" else set()
            genes = module_genes[row.module_id] - excluded
            indices = [position[g] for g in sorted(genes, key=lambda g: position[g])]
            original_sum, after_sum = float(baseline[indices].sum()), float(after[indices].sum())
            delta = original_sum - after_sum
            bound = len(indices) * (before_diag["free_equation_max_residual"] + diag["free_equation_max_residual"]) / (1 - config["diffusion"]["continuation"])
            sign = "positive" if delta > bound else "negative" if delta < -bound else "numerically_indeterminate"
            arithmetic_ok &= np.allclose([row.signal_before, row.signal_after, row.signed_signal_drop], [original_sum, after_sum, delta], rtol=0, atol=1e-14)
            arithmetic_ok &= row.effect_sign == sign
            arithmetic_ok &= np.isclose(row.relative_signal_drop, delta / original_sum, rtol=0, atol=1e-14) if original_sum > 0 else pd.isna(row.relative_signal_drop)
            bounds_ok &= np.isclose(row.numerical_sum_error_bound, bound, rtol=1e-12, atol=1e-18)
            self_exclusion_ok &= row.reference_gene_count == len(genes)
            case_audit = audits[audits.intervention.eq(row.intervention)]
            active = int(case_audit.forward_weight_before.gt(0).sum())
            edge_accounting_ok &= row.effective_edges_removed == active and row.planned_edges == len(cases[row.intervention])
            edge_accounting_ok &= row.is_effective_intervention == (active > 0)
            edge_accounting_ok &= np.allclose(case_audit.forward_weight_before, case_audit.reverse_weight_before, atol=1e-14, rtol=0)
            if active == 0:
                absent_ok &= np.array_equal(baseline, after) and row.signed_signal_drop == 0
            for prefix in ("before", "after"):
                matched = set(getattr(row, prefix + "_matched_genes"))
                value = len(genes & matched) / len(genes | matched) if matched else 0.
                matches_ok &= set(getattr(row, prefix + "_retained_reference_genes")) == genes & matched
                matches_ok &= np.isclose(value, getattr(row, prefix + "_matched_jaccard"), atol=1e-14, rtol=0)
    checks["all_51_baseline_gene_vectors_replay_parent"] = baseline_replay_ok
    checks["all_structural_signal_sums_ratios_and_signs_recomputed"] = arithmetic_ok
    checks["all_reference_exclusions_correct"] = self_exclusion_ok
    checks["all_numeric_error_bounds_recomputed"] = bounds_ok
    checks["all_edge_presence_and_intervention_counts_recomputed"] = edge_accounting_ok
    checks["already_absent_edges_have_zero_effect_not_false_replication"] = absent_ok
    checks["all_full_and_other_reference_jaccards_recomputed"] = matches_ok
    summarized = pd.read_parquet(data / "edge_effect_summary.parquet")
    frequency_ok = True
    for row in summarized.itertuples(index=False):
        selected = effects[effects.intervention.eq(row.intervention) & effects.module_id.eq(row.module_id) & effects.reference_kind.eq(row.reference_kind)]
        for mode in ("edge_noise", "network_subsample"):
            planned = selected[selected["mode"].eq(mode)]
            active = planned[planned.is_effective_intervention]
            frequency_ok &= getattr(row, mode + "_planned_runs") == 20
            frequency_ok &= getattr(row, mode + "_effective_runs") == len(active)
            frequency_ok &= np.isclose(getattr(row, mode + "_effective_positive_fraction"), active.effect_sign.eq("positive").mean()) if len(active) else pd.isna(getattr(row, mode + "_effective_positive_fraction"))
    checks["effective_graph_frequencies_exclude_leiden_duplicates_and_absent_edges"] = frequency_ok and len(summarized) == 20
    comparison = pd.read_parquet(data / "edge_vs_whole_node_comparison.parquet")
    checks["all_153_algebraic_comparisons_preserve_identity"] = len(comparison) == 153 and np.allclose(comparison.edge_signed_drop + comparison.remaining_node_drop_after_edge_mask, comparison.node_signed_drop, rtol=0, atol=1e-14)
    ratio_ok = True
    for row in comparison.itertuples(index=False):
        if row.ratio_defined_above_numeric_error:
            ratio_ok &= np.isclose(row.edge_to_node_signed_drop_ratio, row.edge_signed_drop / row.node_signed_drop, rtol=0, atol=1e-14)
        else:
            ratio_ok &= pd.isna(row.edge_to_node_signed_drop_ratio)
    checks["comparison_ratios_unclipped_and_undefined_values_preserved"] = ratio_ok
    parent_effects = pd.read_parquet(ROOT / settings["parent_data"] / "all_paired_effects.parquet")
    comparison_endpoints_ok = True
    for row in comparison.itertuples(index=False):
        edge = effects[effects.scenario_id.eq(row.scenario_id) & effects.intervention.eq(row.gene_symbol + "_entry")
            & effects.module_id.eq(row.module_id) & effects.reference_kind.eq("other_module_genes")].iloc[0]
        whole = parent_effects[parent_effects.scenario_id.eq(row.scenario_id) & parent_effects.gene_id.eq(row.gene_id)
            & parent_effects.reference_module_id.eq(row.module_id)].iloc[0]
        comparison_endpoints_ok &= np.allclose([row.base_signal, row.edge_removed_signal, row.node_removed_signal,
            row.edge_signed_drop, row.node_signed_drop], [edge.signal_before, edge.signal_after, whole.signal_after,
            edge.signed_signal_drop, whole.signed_signal_drop], atol=1e-14, rtol=0)
        comparison_endpoints_ok &= row.ratio_defined_above_numeric_error == (whole.signed_signal_drop > whole.numerical_sum_error_bound)
        comparison_endpoints_ok &= row.is_effective_edge_mask == edge.is_effective_intervention
    checks["all_153_comparisons_reproduce_both_original_intervention_endpoints"] = comparison_endpoints_ok
    # Use an independently implemented transition construction from the parent verifier.
    spec = importlib.util.spec_from_file_location("entry_equation_verifier", ROOT / "scripts/verify_cardio_node_contribution.py")
    independent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(independent)
    graph_dir = ROOT / config["graph_dir"]
    names = ["hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway"]
    relations = {name: load_npz(graph_dir / ("A_" + name + ".npz")).tocsr() for name in names}
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    query = int(nodes[nodes.node_type.eq("phenotype") & nodes.node_id.eq(settings["query_hpo"])].node_index.iloc[0])
    gene_index = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
    budget = config["relation_budget"]
    weights = dict(zip(names, [budget["phenotype"]["phenotype_is_a_phenotype"], budget["phenotype"]["phenotype_associated_with_gene"],
        budget["gene"]["gene_associated_with_phenotype"], budget["gene"]["gene_interacts_with_gene"], budget["gene"]["gene_participates_in_pathway"],
        budget["pathway"]["pathway_contains_gene"], budget["pathway"]["pathway_part_of_pathway"]]))
    vectors = pd.read_parquet(data / "baseline_structural_full_vectors.parquet").set_index("intervention")
    base_kernel = independent.independent_kernel(relations, weights, None)
    operator_ok = equation_ok = fixed_ok = paths_ok = True
    for name, genes in cases.items():
        gene_nodes = {int(gene_index[g]) for g in genes}
        # Set coordinate values in LIL matrices, separate from production COO filtering.
        changed = dict(relations)
        changed["hpo_gene"] = relations["hpo_gene"].tolil(copy=True)
        changed["gene_hpo"] = relations["gene_hpo"].tolil(copy=True)
        for gene in gene_nodes:
            changed["hpo_gene"][query, gene] = 0
            changed["gene_hpo"][gene, query] = 0
        changed["hpo_gene"] = changed["hpo_gene"].tocsr()
        changed["gene_hpo"] = changed["gene_hpo"].tocsr()
        operator_ok &= all(changed[key] is relations[key] for key in names if key not in ("hpo_gene", "gene_hpo"))
        kernel = independent.independent_kernel(changed, weights, None)
        score = np.asarray(vectors.loc[name, "potentials"])
        residual = score - config["diffusion"]["continuation"] * (kernel @ score)
        residual[query] = 0
        equation_ok &= np.abs(residual).max() < 1e-10 and score[query] == 1.
        fixed_vectors = pd.read_parquet(data / "fixed_operator_full_vectors.parquet").set_index("intervention")
        blocked = base_kernel.tolil(copy=True)
        for gene in gene_nodes:
            blocked[query, gene] = 0
            blocked[gene, query] = 0
        blocked = blocked.tocsr()
        fixed_score = np.asarray(fixed_vectors.loc[name, "potentials"])
        fixed_residual = fixed_score - config["diffusion"]["continuation"] * (blocked @ fixed_score)
        fixed_residual[query] = 0
        fixed_ok &= fixed_score[query] == 1 and np.abs(fixed_residual).max() < 1e-10
        fixed_ok &= np.all(fixed_score <= np.asarray(vectors.loc["__baseline__", "potentials"]) + 1e-9)
        paths = pd.read_parquet(data / "baseline_changed_support_paths.parquet")
        adjacency = sum(changed.values(), csr_matrix(base_kernel.shape))
        for path in paths[paths.intervention.eq(name)].itertuples(index=False):
            path_nodes = list(path.node_indices)
            paths_ok &= path_nodes[0] == query and nodes.iloc[path_nodes[-1]].node_id == path.gene_id
            paths_ok &= all(adjacency[a, b] > 0 and score[a] > score[b] for a, b in zip(path_nodes, path_nodes[1:]))
            paths_ok &= all(not ((a == query and b in gene_nodes) or (b == query and a in gene_nodes)) for a, b in zip(path_nodes, path_nodes[1:]))
    checks["only_query_association_directions_removed_gene_topology_preserved"] = operator_ok
    checks["all_five_full_structural_equations_rebuilt_independently"] = equation_ok
    checks["all_five_fixed_operator_equations_and_monotonicity_checked"] = fixed_ok
    baseline_endpoints = pd.read_parquet(data / "scenarios/baseline_00_endpoints.parquet")
    checks["full_structural_vectors_match_all_six_baseline_endpoints"] = all(
        np.allclose(np.asarray(vectors.loc[row.intervention, "potentials"])[[int(gene_index[g]) for g in stable.gene_id]],
            row.potentials, rtol=0, atol=1e-14) for row in baseline_endpoints.itertuples(index=False))
    fixed_effects = pd.read_parquet(data / "fixed_operator_effects.parquet")
    fixed_sums_ok = True
    for row in fixed_effects.itertuples(index=False):
        genes = module_genes[row.module_id] - (cases[row.intervention] if row.reference_kind == "other_module_genes" else set())
        indices = [int(gene_index[g]) for g in sorted(genes, key=int)]
        before_sum = float(np.asarray(vectors.loc["__baseline__", "potentials"])[indices].sum())
        after_sum = float(np.asarray(fixed_vectors.loc[row.intervention, "potentials"])[indices].sum())
        fixed_sums_ok &= row.reference_gene_count == len(genes)
        fixed_sums_ok &= np.allclose([row.signal_before, row.signal_after, row.signed_signal_drop, row.relative_signal_drop],
            [before_sum, after_sum, before_sum - after_sum, (before_sum - after_sum) / before_sum], atol=1e-14, rtol=0)
    checks["all_20_fixed_operator_effects_recomputed_from_checked_full_vectors"] = fixed_sums_ok and len(fixed_effects) == 20
    checks["all_changed_model_paths_follow_real_remaining_edges_and_potentials"] = paths_ok
    paths = pd.read_parquet(data / "baseline_changed_support_paths.parquet")
    missing = pd.read_parquet(data / "baseline_changed_path_audit.parquet")
    checks["all_280_path_requests_accounted_with_missingness"] = len(paths) + len(missing) == 280 and len(pd.concat([paths[["intervention", "gene_id"]], missing[["intervention", "gene_id"]]]).drop_duplicates()) == 280
    lineage = pd.read_parquet(data / "masked_edge_source_lineage.parquet")
    allowed = set(pd.read_parquet(ROOT / config["allowed_sources"]).disease_id)
    blocked_diseases = set(pd.read_parquet(ROOT / config["case_embargo"]).disease_id)
    checks["three_masked_edge_lineages_complete_and_case_embargo_preserved"] = len(lineage) == 3 and all(set(values) <= allowed and not set(values) & blocked_diseases for values in lineage.contributing_disease_ids)
    summary = read(out / "summary.json")
    checks["no_independent_causal_or_clinical_accuracy_claim"] = summary["independent_validation_records"] == 0 and not summary["fusion_ranking_changed"] and not summary["labels_used"] and not summary["patient_data_used"]
    if (out / "report_freeze.json").exists():
        report = read(out / "report_freeze.json")
        checks["report_artifacts_and_analysis_identity_frozen"] = (hashes_match(report["artifact_sha256"])
            and report["analysis_freeze_sha256"] == file_hash(out / "analysis_freeze.json")
            and report["report_code_sha256"] == file_hash(ROOT / "scripts/report_cardio_entry_ablation.py"))
        visible = pd.read_csv(out / "五组入口屏蔽结果.csv")
        export_ok = len(visible) == 10
        for row in visible.to_dict(orient="records"):
            original = summarized[summarized.intervention.eq(row["干预ID"]) & summarized.module_id.eq(row["原模块"])
                & summarized.reference_kind.eq("other_module_genes")].iloc[0]
            full = summarized[summarized.intervention.eq(row["干预ID"]) & summarized.module_id.eq(row["原模块"])
                & summarized.reference_kind.eq("full_original_module")].iloc[0]
            export_ok &= np.allclose([row["其余基因信号下降_%"], row["其余基因剩余信号_%"], row["固定算子入口屏蔽下降_%"],
                row["包含目标基因的全模块信号下降_%"], row["全原模块匹配Jaccard"]],
                [100 * original.relative_signal_drop, 100 * (1 - original.relative_signal_drop), 100 * original.fixed_operator_relative_drop,
                100 * full.relative_signal_drop, full.after_matched_jaccard], rtol=1e-12, atol=1e-12)
            for mode, label in (("edge_noise", "边权扰动"), ("network_subsample", "网络子采样")):
                export_ok &= row[label + "有效次数"] == original[mode + "_effective_runs"]
                export_ok &= row[label + "正效应次数"] == round(original[mode + "_effective_positive_fraction"] * original[mode + "_effective_runs"])
        checks["all_10_human_primary_exports_match_frozen_numbers_and_effective_counts"] = export_ok
        single = pd.read_csv(out / "三个基因与整节点删除对照.csv", dtype={"NCBI基因ID": str})
        single_ok = len(single) == 3
        for row in single.to_dict(orient="records"):
            original = comparison[comparison.gene_id.eq(row["NCBI基因ID"]) & comparison.scenario_id.eq("baseline_00")].iloc[0]
            single_ok &= np.allclose([row["屏蔽直接入口后其余信号下降_%"], row["整节点删除后其余信号下降_%"],
                row["边效应除以整节点效应_非生物学比例"]], [100 * original.edge_relative_drop, 100 * original.node_relative_drop,
                original.edge_to_node_signed_drop_ratio], rtol=1e-12, atol=1e-12)
        checks["all_three_human_comparisons_match_unclipped_ratios"] = single_ok
        human_paths = pd.read_csv(out / "剩余模型解释路径.csv", dtype={"gene_id": str})
        path_export_ok = len(human_paths) == 280 and not human_paths.gene_symbol.isna().any()
        originals = paths.set_index(["intervention", "gene_id"])
        for row in human_paths.itertuples(index=False):
            path_export_ok &= row.node_ids == " → ".join(originals.loc[(row.intervention, row.gene_id), "node_ids"])
        checks["all_280_human_paths_reproduce_checked_remaining_graph_paths"] = path_export_ok
        human_lineage = pd.read_csv(out / "入口关联来源追溯.csv", dtype={"gene_id": str})
        source_export_ok = len(human_lineage) == 3
        for row in human_lineage.itertuples(index=False):
            original = lineage[lineage.gene_id.eq(row.gene_id)].iloc[0]
            source_export_ok &= row.contributing_disease_ids == ";".join(original.contributing_disease_ids)
            source_export_ok &= np.isclose(row.weight, original.weight, atol=1e-14, rtol=0)
        checks["all_three_human_lineages_reproduce_original_disease_sources"] = source_export_ok
        report_summary = read(out / "report_summary.json")
        checks["report_keeps_validation_missingness_and_accuracy_limit_explicit"] = (
            report_summary["independent_validation_records"] == 0 and not report_summary["accuracy_improvement_demonstrated"]
            and report_summary["paths"] == len(paths) and report_summary["missing_paths"] == len(missing)
            and report_summary["unresolved_identifiers"] == 0)
    if (out / "completion_manifest.json").exists():
        for key, entries in read(out / "completion_manifest.json").items():
            if key in ("code_sha256", "artifact_sha256"):
                checks["completion_" + key] = hashes_match(entries)
    result = {"all_passed": bool(all(checks.values())), "check_count": len(checks),
        "checks": {key: bool(value) for key, value in checks.items()},
        "scope": "graph_intervention_arithmetic_and_provenance_not_independent_biomedical_validation"}
    if not result["all_passed"]:
        raise AssertionError({key: value for key, value in result["checks"].items() if not value})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        write_json(args.output, result)
    configure_logger().info("stage=entry_ablation_verification passed=%s checks=%s", result["all_passed"], result["check_count"])


if __name__ == "__main__":
    main()
