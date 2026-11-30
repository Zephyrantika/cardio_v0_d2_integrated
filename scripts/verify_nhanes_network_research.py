"""Independently check reference isolation, graph equations, modules and recovery."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import diags, eye, load_npz
from scipy.sparse.linalg import bicgstab
from scipy.stats import false_discovery_control, fisher_exact, spearmanr
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("ldl_c", "uric_acid", "hs_crp")


def verify(sealed: bool = False) -> dict:
    """Recompute reference weights, rankings and stability gates without new helpers."""
    config_path = ROOT / "configs/nhanes_network_research.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    checks = []

    def check(name: str, condition: bool) -> None:
        if not bool(condition):
            raise AssertionError(name)
        checks.append({"name": name, "passed": True})

    check("frozen_policy", file_hash(config_path) == protocol["config_sha256"] and
        file_hash(ROOT / "docs/nhanes_network_research_plan.md") == protocol["plan_sha256"])
    for path, expected in protocol["input_sha256"].items():
        check("input_hash_" + Path(path).name, file_hash(Path(path)) == expected)
    frozen = json.loads((out / "prediction_freeze.json").read_text(encoding="utf-8"))
    for path, expected in frozen["files"].items():
        check("frozen_prediction_" + Path(path).parent.name + "_" + Path(path).name, file_hash(Path(path)) == expected)
    check("development_only_no_retuning", not frozen["retuned_using_outcomes"] and not frozen["new_blind_validation"])
    source = pd.read_parquet(ROOT / config["measurements"])
    encoded = pd.read_parquet(data / "encoded_measurements.parquet")
    people = pd.read_parquet(data / "participant_research_signals.parquet")
    reference = pd.read_parquet(data / "reference_knots.parquet")
    profiles = pd.read_parquet(data / "research_profiles.parquet")
    check("all_common_support_people_accounted", len(people) == 4289 and len(source) == len(encoded) == len(people) * 3 and
        set(people.participant_id) == set(source.participant_id) and not people.participant_id.duplicated().any())
    check("outcomes_not_in_encoding", not any(c.startswith(("MCQ", "BPQ")) for c in encoded.columns) and
        not encoded.hpo_asserted.any() and not encoded.clinical_calibration_approved.any())
    check("positive_use_flag_matches_actual_proxy", encoded.research_reference_encoded.all() and
        np.array_equal(encoded.research_proxy_used_for_network, encoded.research_signal.gt(0)))
    check("no_missingness_imputation", encoded.value_2017_scale.notna().all() and encoded.research_signal.notna().all())
    for feature in FEATURES:
        training = source.loc[source.cycle.eq("2015-2016") & source.feature.eq(feature)]
        x, inverse = np.unique(training.value_2017_scale.to_numpy(), return_inverse=True)
        masses = np.bincount(inverse, weights=training.WTSAF2YR.to_numpy())
        cumulative = np.cumsum(masses)
        cdf = (cumulative - masses / 2) / np.sum(masses)
        knots = reference.loc[reference.feature.eq(feature)].sort_values("value")
        check("reference_2015_only_" + feature, np.array_equal(x, knots.value) and
            np.allclose(masses, knots.weight, rtol=1e-13) and np.allclose(cdf, knots.cdf, atol=1e-13) and
            knots.reference_cycle.eq("2015-2016").all() and knots.reference_n.eq(len(training)).all())
        applied = encoded.loc[encoded.feature.eq(feature)].copy()
        v = applied.value_2017_scale.to_numpy()
        expected = np.empty(len(v))
        index = np.searchsorted(x, v, side="right")
        middle = (index > 0) & (index < len(x))
        lo, hi = index[middle] - 1, index[middle]
        expected[middle] = cdf[lo] + (v[middle] - x[lo]) / (x[hi] - x[lo]) * (cdf[hi] - cdf[lo])
        expected[v < x[0]] = 0
        expected[v > x[-1]] = 1
        expected[v == x[-1]] = cdf[-1]
        signal = np.maximum(0., 2 * expected - 1)
        signal[signal <= 1e-12] = 0
        check("fixed_reference_application_" + feature, np.allclose(expected, applied.reference_cdf, atol=1e-13) and
            np.allclose(signal, applied.research_signal, atol=1e-13))
        src = source.loc[source.feature.eq(feature)].set_index("participant_id").reindex(applied.participant_id)
        check("measurements_weights_design_preserved_" + feature, all(np.array_equal(applied[v].to_numpy(), src[v].to_numpy())
            for v in ["value_2017_scale", "WTSAF2YR", "SDMVSTRA", "SDMVPSU"]))
    positive = people[list(FEATURES)].to_numpy() > 0
    patterns = ["".join("1" if bit else "0" for bit in row) for row in positive]
    check("positive_patterns_not_diagnoses", patterns == people.active_pattern.tolist() and not people.clinical_HPO_assertion.any())
    total = people[list(FEATURES)].sum(axis=1).to_numpy()
    expected_ratios = np.divide(people[list(FEATURES)].to_numpy(), total[:, None], out=np.zeros((len(total), 3)), where=total[:, None] > 0)
    check("individual_ratios_and_no_active_status", np.allclose(expected_ratios, people[[f + "_proportion" for f in FEATURES]]) and
        np.array_equal(total > 0, people.network_evaluable))
    counts = pd.read_parquet(data / "active_pattern_counts.parquet")
    check("all_patterns_including_no_signal", len(counts) == 16 and counts.n.sum() == len(people) and
        not profiles.active_pattern.eq("000").any() and
        all(int(row.n) == int((people.cycle.eq(row.cycle) & people.active_pattern.eq(row.active_pattern)).sum()) for row in counts.itertuples()))
    for profile in profiles.itertuples(index=False):
        if profile.scope == "weighted_group_profile":
            members = people.loc[people.cycle.eq(profile.cycle) & people.active_pattern.eq(profile.active_pattern)]
            w = members.WTSAF2YR.to_numpy()
            p = members[[f + "_proportion" for f in FEATURES]].to_numpy()
            expected = (p * w[:, None]).sum(axis=0) / w.sum() if profile.encoding == "continuous" else np.array(list(map(int, profile.active_pattern)), float) / profile.active_pattern.count("1")
            check("group_profile_" + profile.profile_id, np.allclose(profile.seed_weights, expected, atol=1e-13) and profile.n == len(members))
        else:
            member = people.loc[people.participant_id.eq(profile.source_participant_id)].iloc[0]
            feature = profile.profile_id.removeprefix("example_")
            members = people.loc[people.cycle.eq("2015-2016") & people.active_pattern.eq("111")]
            max_weight = members[feature + "_proportion"].max()
            expected_id = members.loc[members[feature + "_proportion"].eq(max_weight)].sort_values("SEQN").iloc[0].participant_id
            check("input_only_extreme_" + feature, profile.source_participant_id == expected_id and
                np.allclose(profile.seed_weights, member[[f + "_proportion" for f in FEATURES]].to_numpy(float)))
    graph = ROOT / baseline["graph_dir"]
    nodes = pd.read_parquet(graph / "node_map.parquet")
    relation_names = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
    relations = {name: load_npz(graph / ("A_" + name + ".npz")).tocsr() for name in relation_names}
    p = compose_transition_matrix(relations, baseline["relation_budget"])
    affinity = ((p + p.T) / 2).tocsr()
    affinity.setdiag(0)
    affinity.eliminate_zeros()
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    q = diags(np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)) @ affinity
    hpo_indices = pd.read_parquet(data / "proxy_node_map.parquet").node_index.to_numpy(int)
    gene_nodes = nodes.loc[nodes.node_type.eq("gene")]
    gene_indices = gene_nodes.node_index.to_numpy(int)
    gene_ids = gene_nodes.node_id.astype(str).to_numpy()
    rankings, modules = {}, {}
    core_audit = []
    for profile in profiles.itertuples(index=False):
        folder = out / "profiles" / profile.profile_id
        scores = pd.read_parquet(folder / "node_potentials.parquet").potential.to_numpy()
        vector = np.zeros(len(nodes))
        vector[hpo_indices] = profile.seed_weights
        vector /= vector.sum()
        active = vector > 0
        residual = scores - baseline["diffusion"]["continuation"] * (q @ scores)
        check("graph_boundary_and_free_equations_" + profile.profile_id,
            np.allclose(scores[active], vector[active], atol=1e-14) and np.max(np.abs(residual[~active])) < 2e-10 and np.isfinite(scores).all())
        ranking = pd.read_parquet(folder / "mechanism_support_ranking.parquet")
        order = np.lexsort((gene_ids.astype(int), -scores[gene_indices]))
        check("rank_scores_full_candidates_" + profile.profile_id,
            ranking.gene_id.tolist() == gene_ids[order].tolist() and np.array_equal(ranking["rank"], np.arange(1, len(gene_ids) + 1)) and
            np.allclose(ranking.score, scores[gene_indices][order], atol=1e-14))
        rankings[profile.profile_id] = ranking
        module = pd.read_parquet(folder / "all_modules.parquet")
        modules[profile.profile_id] = module
        accepted = pd.read_parquet(folder / "accepted_modules.parquet")
        if not profile.primary:
            check("unassessed_modules_not_accepted_" + profile.profile_id, accepted.empty and not module.passes_stability_gate.any())
            continue
        free = np.flatnonzero(~active)
        anchors = np.flatnonzero(active)
        matrix = eye(len(free), format="csr") - .7 * q[free][:, free]
        rhs = .7 * (q[free][:, anchors] @ vector[anchors])
        solution, flag = bicgstab(matrix, rhs, rtol=1e-10, atol=1e-13, maxiter=1000)
        check("independent_sparse_linear_solution_" + profile.profile_id, flag == 0 and np.max(np.abs(scores[free] - solution)) < 1e-9)
        matches = pd.read_parquet(folder / "stability_matches.parquet")
        attempts = pd.read_parquet(folder / "stability_attempts.parquet")
        check("full_stability_modes_" + profile.profile_id, len(attempts) == 70 and attempts.effective_perturbation.all() and
            attempts.groupby("mode").size().to_dict() == {"edge_noise": 20, "hpo_dropout": 20, "leiden_seed": 10, "network_subsample": 20})
        expected_accept = []
        for row in module.itertuples(index=False):
            base_genes = set(map(str, row.gene_ids))
            selected = matches.loc[matches.module_id.eq(row.module_id)]
            similarities = [len(base_genes & set(map(str, values))) / len(base_genes | set(map(str, values))) for values in selected.matched_gene_ids]
            check("actual_jaccard_values_" + profile.profile_id + "_" + row.module_id, len(selected) == 70 and np.allclose(similarities, selected.matched_gene_jaccard))
            core = set(base_genes)
            mode_means = []
            for mode, group in selected.groupby("mode"):
                stable = {g for g in base_genes if sum(g in set(map(str, values)) for values in group.matched_gene_ids) / len(group) >= .8}
                core &= stable
                mode_means.append(float(group.matched_gene_jaccard.mean()))
            passed = len(core) >= baseline["modules"]["minimum_genes"] and min(mode_means) >= .6
            expected_accept.append(row.module_id) if passed else None
            check("independent_stability_gate_" + profile.profile_id + "_" + row.module_id,
                core == set(map(str, row.stable_core_gene_ids)) and row.stable_core_gene_count == len(core) and row.passes_stability_gate == passed)
            core_audit.append({"profile_id": profile.profile_id, "module_id": row.module_id, "stable_core": len(core), "passed": passed})
        check("accepted_modules_exact_" + profile.profile_id, accepted.module_id.tolist() == expected_accept)
        paths = pd.read_parquet(folder / "explanation_paths.parquet")
        for row in paths.itertuples(index=False):
            indices = list(row.node_indices)
            conductances = [float(affinity[a, b]) for a, b in zip(indices, indices[1:])]
            currents = [float(affinity[a, b] * (scores[a] - scores[b])) for a, b in zip(indices, indices[1:])]
            check("explanation_graph_path_" + profile.profile_id + "_" + row.gene_id, indices[0] in anchors and
                nodes.iloc[indices[-1]].node_id == row.gene_id and all(c > 0 for c in conductances) and all(c > 0 for c in currents) and
                np.allclose(conductances, row.edge_conductances) and np.allclose(currents, row.edge_currents))
    comparisons = pd.read_parquet(data / "primary_ranking_comparisons.parquet")
    for row in comparisons.itertuples(index=False):
        a, b = rankings[row.left_profile], rankings[row.right_profile]
        for k in [20, 100, 500]:
            x, y = set(a.head(k).gene_id), set(b.head(k).gene_id)
            check("top_overlap_" + row.left_profile + "_" + row.right_profile + "_" + str(k),
                getattr(row, f"top{k}_overlap") == len(x & y) and np.isclose(getattr(row, f"top{k}_jaccard"), len(x & y) / len(x | y)))
        aligned = b.set_index("gene_id").reindex(a.gene_id)
        check("rank_correlation_" + row.left_profile + "_" + row.right_profile, np.isclose(row.score_spearman, spearmanr(a.score, aligned.score).statistic))
    check("identical_equal_profiles_expected_not_generalization", rankings["I_111_equal"].equals(rankings["J_111_equal"]))
    dropout = pd.read_parquet(data / "exact_feature_dropout.parquet")
    check("all_exact_feature_drops", len(dropout) == 12 and not dropout[["profile_id", "removed_feature"]].duplicated().any())
    for row in dropout.itertuples(index=False):
        changed = pd.read_parquet(out / "profiles" / row.profile_id / ("drop_" + row.removed_feature + "_ranking.parquet"))
        check("feature_dropout_top100_" + row.profile_id + "_" + row.removed_feature,
            row.top100_overlap == len(set(changed.head(100).gene_id) & set(rankings[row.profile_id].head(100).gene_id)))
    metrics = pd.read_parquet(data / "development_functional_recovery.parquet")
    check("all_45_predeclared_development_comparisons", len(metrics) == 45 and not metrics[["method", "assay_endpoint", "scope", "k"]].duplicated().any())
    rankings["historical_CAD_fusion_context"] = pd.read_parquet(ROOT / config["baseline_ranking"])
    for endpoint, group in metrics.groupby("assay_endpoint"):
        assay = pd.read_parquet(ROOT / config["functional_data"] / (endpoint + "_measured_universe.parquet"))
        for row in group.itertuples(index=False):
            rank = rankings[row.method]
            measured = rank.merge(assay[["gene_id", "assay_hit"]], on="gene_id", how="inner", validate="one_to_one").sort_values("rank")
            selected = rank.head(row.k).merge(assay[["gene_id", "assay_hit"]], on="gene_id", how="inner") if row.scope == "global_top" else measured.head(row.k)
            n, hits, N, H = len(selected), int(selected.assay_hit.sum()), len(assay), int(assay.assay_hit.sum())
            _, pvalue = fisher_exact([[hits, n-hits], [H-hits, N-H-n+hits]], alternative="greater")
            check("independent_Fisher_" + "_".join([row.method, endpoint, row.scope, str(row.k)]), n == row.measured_selected and hits == row.assay_hits_selected and
                H == row.assay_hits_in_universe and N == row.measured_universe and np.isclose(pvalue, row.enrichment_p_nominal) and not row.disease_accuracy)
    check("BH_all_45", np.allclose(false_discovery_control(metrics.enrichment_p_nominal.to_numpy()), metrics.enrichment_q_all_45))
    source_edges = pd.read_parquet(ROOT / baseline["lineage_edges"])
    direct = pd.read_parquet(data / "direct_proxy_gene_source_audit.parquet")
    check("source_audit_preserves_disease_contributors", direct.equals(source_edges.loc[source_edges.hpo_id.isin(["HP:0003141", "HP:0002149", "HP:0011227"])].reset_index(drop=True)))
    check("historical_primary_preserved", file_hash(ROOT / config["baseline_ranking"]) == protocol["historical_ranking_sha256"])
    if sealed:
        manifest = json.loads((out / "completion_manifest.json").read_text(encoding="utf-8"))
        for record in manifest["files"]:
            path = ROOT / record["path"]
            check("sealed_hash_" + record["path"], path.exists() and file_hash(path) == record["sha256"] and path.stat().st_size == record["bytes"])
        tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
        check("full_project_tests_passed", tests["exit_code"] == 0 and tests["tests_passed"] >= 897)
    return {"status": "passed", "verified_utc": datetime.now(timezone.utc).isoformat(), "checks_passed": len(checks),
        "sealed_hashes_checked": sealed, "checks": checks, "primary_module_gates": core_audit,
        "scope": "research_input_numerics_and_structure_not_clinical_accuracy"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    result = verify(args.sealed)
    config = yaml.safe_load((ROOT / "configs/nhanes_network_research.yaml").read_text(encoding="utf-8"))
    write_json(ROOT / config["output"] / ("verification_sealed.json" if args.sealed else "verification_analysis.json"), result)
    configure_logger().info("stage=research_verification status=passed checks=%s sealed=%s", result["checks_passed"], args.sealed)


if __name__ == "__main__":
    main()
