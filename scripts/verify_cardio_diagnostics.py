"""Independently verify continuous signatures and actual paired family perturbations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, eye, load_npz, triu
from scipy.sparse.linalg import bicgstab
import yaml

from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from verify_cardio_branch_modules import projection

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def kernel_for(relations: dict, budget: dict) -> csr_matrix:
    """Rebuild the sparse harmonic operator without calling either solver."""
    p = compose_transition_matrix(relations, budget)
    w = ((p + p.T) / 2).tocsr(); w.setdiag(0); w.eliminate_zeros()
    d = np.asarray(w.sum(axis=1)).ravel()
    return (diags(np.divide(1., d, out=np.zeros_like(d), where=d > 0)) @ w).tocsr()


def reference_subsample(relations: dict, seed: int, fraction: float) -> dict:
    """Generate canonical masks independently, preserving the historical draw order."""
    rng, result = np.random.default_rng(seed), {}
    for forward, reverse in [("hpo_hpo", "hpo_hpo"), ("hpo_gene", "gene_hpo"), ("gene_gene", "gene_gene"),
                             ("gene_pathway", "pathway_gene"), ("pathway_pathway", "pathway_pathway")]:
        source = (triu(relations[forward], k=0) if forward == reverse else relations[forward]).tocoo()
        values = source.data * (rng.random(len(source.data)) >= fraction)
        a = csr_matrix((values, (source.row, source.col)), shape=source.shape); a.eliminate_zeros()
        if forward == reverse:
            result[forward] = (a + a.T - diags(a.diagonal())).tocsr()
        else:
            result[forward], result[reverse] = a, a.T.tocsr()
    return result


def verify(sealed: bool = False) -> dict:
    """Check every person, basis, perturbed graph, trial partition and matching."""
    config = yaml.safe_load((ROOT / "configs/cardio_diagnostics.yaml").read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ["processed", "output"]]
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    protocol, freeze = read(out / "protocol.json"), read(out / "prediction_freeze.json")
    checks, partition_audit = [], []

    def check(name: str, value: bool) -> None:
        if not bool(value):
            raise AssertionError(name)
        checks.append({"name": name, "passed": True})

    for key in ["input_sha256", "source_sha256"]:
        for path, digest in protocol[key].items():
            check(key + path, file_hash(Path(path)) == digest)
    for path, digest in freeze["files"].items():
        check("frozen_" + path, file_hash(Path(path)) == digest)
    check("no_functional_outcomes_or_gain_claim", not freeze["functional_outcomes_opened"] and freeze["no_new_accuracy_claim"] and
          not protocol["accuracy_gain_from_scaling_claimed"] and not config["acceptance"]["change_default_algorithm"])
    graph_dir = ROOT / baseline["graph_dir"]
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    genes = nodes.loc[nodes.node_type.eq("gene")]
    gene_indices = genes.node_index.to_numpy(int)
    gene_map = genes.set_index("node_id").node_index.to_dict()
    relations = {r: load_npz(graph_dir / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}
    lineage = pd.read_parquet(ROOT / baseline["lineage_edges"])
    allowed = set(pd.read_parquet(ROOT / baseline["allowed_sources"]).disease_id)
    embargoed = set(pd.read_parquet(ROOT / baseline["case_embargo"]).disease_id)
    check("source_disease_embargo", allowed.isdisjoint(embargoed) and all(set(x) <= allowed for x in lineage.contributing_disease_ids))
    hpo = pd.read_parquet(ROOT / baseline["hpo_nodes"]).set_index("hpo_id")
    check("research_HPO_mapping", all(term in hpo.index and not bool(hpo.loc[term, "is_obsolete"]) for term in config["hpo_ids"]))
    kernel = kernel_for(relations, baseline["relation_budget"])
    anchor_map = {feature: int(nodes.loc[nodes.node_type.eq("phenotype") & nodes.node_id.eq(term), "node_index"].iloc[0])
                  for feature, term in zip(config["features"], config["hpo_ids"])}
    targets = pd.read_parquet(data / "fixed_module_targets.parquet")
    parent, network = [ROOT / config[k] for k in ["parent_branch", "parent_network"]]
    base = {}
    for branch in config["branches"]:
        folder = parent / "branches" / branch
        table = pd.read_parquet(folder / "weighted_leiden/all_modules.parquet")
        base[branch] = {"modules": table, "scores": pd.read_parquet(folder / "node_potentials.parquet").potential.to_numpy(),
            "candidates": set(pd.read_parquet(folder / "candidate_vertices.parquet").node_index),
            "top100": set(pd.read_parquet(folder / "mechanism_support_ranking.parquet").head(100).gene_id)}
        selected = targets.loc[targets.branch.eq(branch)]
        expected = table.loc[table.passes_graph_and_seed_gate]
        check("fixed_target_identity_" + branch, selected.module_id.tolist() == expected.module_id.tolist() and
              all(list(a) == list(b) for a, b in zip(selected.gene_ids, expected.gene_ids)) and
              all(list(a) == list(b) for a, b in zip(selected.core_gene_ids, expected.stable_core_gene_ids)))
    check("eight_targets", len(targets) == 8 and not targets[["branch", "module_id"]].duplicated().any())
    bases, coefficient_map = {}, {}
    coeff = pd.read_parquet(data / "support_coefficients.parquet")
    for pattern in config["amplitude"]["basis_patterns"]:
        frame = pd.read_parquet(out / "boundary_bases" / (pattern + ".parquet"))
        active_features = [f for f, bit in zip(config["features"], pattern) if bit == "1"]
        anchors = [anchor_map[f] for f in active_features]
        free = np.array(sorted(set(range(len(nodes))) - set(anchors)), dtype=int)
        values = frame[active_features].to_numpy()
        bases[pattern] = values
        residual = values - .7 * (kernel @ values); residual[anchors] = 0
        check("basis_boundaries_equations_" + pattern, np.array_equal(values[anchors], np.eye(len(anchors))) and np.max(np.abs(residual)) < 2e-10 and
              np.array_equal(frame.node_index, np.arange(len(nodes))) and all(frame[f].eq(0).all() for f in config["features"] if f not in active_features))
        matrix = eye(len(free), format="csr") - .7 * kernel[free][:, free]
        for i, anchor in enumerate(anchors):
            rhs = .7 * kernel[free][:, [anchor]].toarray().ravel()
            solution, flag = bicgstab(matrix, rhs, rtol=1e-10, atol=1e-13, maxiter=1000)
            check("independent_basis_linear_solve_" + pattern + str(anchor), flag == 0 and np.max(np.abs(values[free, i] - solution)) < 1e-9)
        expected_coeff = {"all_genes": values[gene_indices].sum(axis=0)}
        for row in targets.itertuples(index=False):
            for scope, members in [("all", row.gene_ids), ("core", row.core_gene_ids)]:
                expected_coeff[row.branch + ":" + row.module_id + ":" + scope] = values[[gene_map[str(g)] for g in members]].sum(axis=0)
        coefficient_map[pattern] = expected_coeff
        for label, vector in expected_coeff.items():
            selected = coeff.loc[coeff.pattern.eq(pattern) & coeff.support_target.eq(label)].set_index("feature").reindex(active_features)
            check("basis_support_coefficient_" + pattern + label, np.allclose(vector, selected.unit_boundary_support, rtol=1e-12, atol=1e-14))
    profiles = pd.read_parquet(ROOT / config["profiles"])
    equivalence = pd.read_parquet(data / "amplitude_equivalence.parquet").set_index("profile_id")
    check("all_31_profiles_accounted", set(equivalence.index) == set(profiles.profile_id) and len(equivalence) == 31)
    for profile in profiles.itertuples(index=False):
        weights = np.asarray(profile.seed_weights, float); weights = weights[weights > 0]
        score = bases[profile.active_pattern] @ weights
        old = pd.read_parquet(network / "profiles" / profile.profile_id / "node_potentials.parquet").potential.to_numpy()
        row = equivalence.loc[profile.profile_id]
        maximum = float(np.max(np.abs(score-old)))
        scaled = bases[profile.active_pattern] @ (weights * float(profile.mean_raw_signal_total))
        order = np.lexsort((genes.node_id.to_numpy().astype(int), -score[gene_indices]))
        scaled_order = np.lexsort((genes.node_id.to_numpy().astype(int), -scaled[gene_indices]))
        old_top = set(pd.read_parquet(network / "profiles" / profile.profile_id / "mechanism_support_ranking.parquet").head(100).gene_id)
        top = set(genes.node_id.iloc[order[:100]])
        top_scaled = set(genes.node_id.iloc[scaled_order[:100]])
        vertices, projected = projection(score, relations, nodes, baseline["modules"])
        raw_vertices, raw_projected = projection(scaled, relations, nodes, baseline["modules"])
        delta = (projected-raw_projected).tocsr()
        weight_error = float(np.max(np.abs(delta.data))) if delta.nnz else 0.
        check("old_profile_equivalence_" + profile.profile_id, np.isclose(row.legacy_maximum_node_error, maximum, atol=1e-15) and maximum < 1e-9 and
              row.top100_overlap_old_vs_basis == len(top & old_top) == 100 and row.top100_overlap_normalized_vs_raw == len(top & top_scaled) == 100 and
              np.isclose(row.raw_vs_scaled_maximum_error, float(np.max(np.abs(scaled-float(profile.mean_raw_signal_total)*score))), atol=1e-15) and
              row.candidate_vertices_equal_after_scaling and np.array_equal(vertices, raw_vertices) and
              np.isclose(row.projection_maximum_weight_error_after_scaling, weight_error, atol=1e-14) and weight_error < 1e-12 and not row.scale_is_group_mean_reconstruction)
    people = pd.read_parquet(ROOT / config["participant_signals"]).set_index("participant_id")
    signatures = pd.read_parquet(data / "participant_amplitude_signatures.parquet").set_index("participant_id")
    support = pd.read_parquet(data / "participant_fixed_module_support.parquet")
    check("all_people_modules_accounted", len(people) == len(signatures) == 4289 and set(people.index) == set(signatures.index) and not signatures.index.duplicated().any() and
          len(support) == 4289 * 8 and not support[["participant_id", "branch", "module_id"]].duplicated().any())
    check("no_clinical_output", not signatures.clinical_risk_score.any() and not signatures.clinical_calibration_approved.any())
    check("person_inputs_preserved", all(np.array_equal(signatures[c], people.reindex(signatures.index)[c]) for c in config["features"] + ["cycle", "SEQN", "WTSAF2YR", "active_pattern"]))
    for pattern, selected in signatures.groupby("active_pattern"):
        values = selected[config["features"]].to_numpy(float)
        sums = values.sum(axis=1)
        check("pattern_signal_accounting_" + pattern, all("".join("1" if x > 0 else "0" for x in row) == pattern for row in values) and
              np.array_equal(sums, selected.signal_total) and np.array_equal(sums > 0, selected.network_evaluable))
        if pattern == "000":
            check("no_signal_not_imputed_to_negative_" + pattern, len(selected) == 687 and selected.raw_total_gene_potential.isna().all() and
                  selected.normalized_total_gene_potential.isna().all() and support.loc[support.participant_id.isin(selected.index), ["raw_module_gene_potential", "raw_core_gene_potential", "normalized_module_gene_potential"]].isna().all().all())
            continue
        active = np.array(list(pattern)) == "1"
        raw = values[:, active] @ coefficient_map[pattern]["all_genes"]
        check("person_absolute_normalized_support_" + pattern, np.allclose(raw, selected.raw_total_gene_potential, rtol=1e-12, atol=1e-14) and
              np.allclose(raw/sums, selected.normalized_total_gene_potential, rtol=1e-12, atol=1e-14))
        for target in targets.itertuples(index=False):
            actual = support.loc[support.participant_id.isin(selected.index) & support.branch.eq(target.branch) & support.module_id.eq(target.module_id)].set_index("participant_id").reindex(selected.index)
            raw_module = values[:, active] @ coefficient_map[pattern][target.branch + ":" + target.module_id + ":all"]
            core = values[:, active] @ coefficient_map[pattern][target.branch + ":" + target.module_id + ":core"]
            check("person_fixed_module_support_" + pattern + target.branch + target.module_id,
                  np.allclose(raw_module, actual.raw_module_gene_potential, rtol=1e-12, atol=1e-14) and
                  np.allclose(core, actual.raw_core_gene_potential, rtol=1e-12, atol=1e-14) and
                  np.allclose(raw_module/sums, actual.normalized_module_gene_potential, rtol=1e-12, atol=1e-14))
    attempts = pd.read_parquet(data / "family_attempts.parquet")
    audit = pd.read_parquet(data / "edge_entry_audit.parquet")
    matches = pd.read_parquet(data / "module_sensitivity_matches.parquet")
    check("trial_accounting", len(attempts) == 100 and len(audit) == 700 and len(matches) == 38 * 20 * 8 and
          not attempts[["family", "run"]].duplicated().any() and not matches[["branch", "family", "condition", "run", "module_id"]].duplicated().any())

    def check_trial(branch: str, family: str, condition: str, run: int, scores: np.ndarray, graph: dict, modules: pd.DataFrame) -> None:
        label = branch + ":" + family + ":" + condition + ":" + str(run)
        vertices, weighted = projection(scores, graph, nodes, baseline["modules"])
        edges = triu(weighted, k=1).tocoo()
        g = ig.Graph(n=len(vertices), edges=list(zip(edges.row.tolist(), edges.col.tolist())), directed=False)
        partition = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights=edges.data.tolist(),
            resolution_parameter=baseline["modules"]["resolution"], seed=config["seed"])
        expected = []
        for community_index, community in enumerate(partition):
            members = sorted(int(vertices[i]) for i in community)
            gene_ids = tuple(sorted(int(nodes.iloc[i].node_id) for i in members if nodes.iloc[i].node_type == "gene"))
            eligible = 5 <= len(gene_ids) <= 150
            partition_audit.append({"branch": branch, "family": family, "condition": condition, "run": run,
                "community_index": community_index, "node_indices": members, "gene_count": len(gene_ids), "included": eligible,
                "exclusion_reason": "" if eligible else "below_minimum_genes" if len(gene_ids) < 5 else "above_maximum_genes"})
            if eligible:
                expected.append((float(scores[members].sum()), gene_ids, members))
        expected.sort(key=lambda x: (-x[0], x[1]))
        check("independent_partition_" + label, [list(x) for x in modules.node_indices] == [x[2] for x in expected] and
              [tuple(map(int, x)) for x in modules.gene_ids] == [x[1] for x in expected])
        order = np.lexsort((genes.node_id.to_numpy().astype(int), -scores[gene_indices]))
        top100 = set(genes.node_id.iloc[order[:100]])
        actual = matches.loc[matches.branch.eq(branch) & matches.family.eq(family) & matches.condition.eq(condition) & matches.run.eq(run)]
        check("match_row_accounting_" + label, len(actual) == len(base[branch]["modules"]))
        options = [set(map(str, x)) for x in modules.gene_ids]
        for old in base[branch]["modules"].itertuples(index=False):
            left = set(map(str, old.gene_ids))
            jaccard = [len(left & x) / len(left | x) for x in options]
            best = int(np.argmax(jaccard)) if options else None
            row = actual.loc[actual.module_id.eq(old.module_id)].iloc[0]
            candidate = set(vertices); before = base[branch]["candidates"]
            check("independent_matching_" + label + old.module_id, np.isclose(row.matched_gene_jaccard, jaccard[best] if best is not None else 0.) and
                  set(map(str, row.matched_gene_ids)) == (options[best] if best is not None else set()) and
                  row.top100_overlap == len(top100 & base[branch]["top100"]) and row.candidate_overlap == len(candidate & before) and
                  np.isclose(row.candidate_jaccard, len(candidate & before) / len(candidate | before)) and
                  np.isclose(row.primary_gene_jaccard, jaccard[0] if options else 0.))

    for run in range(20):
        first = attempts.loc[attempts.run.eq(run)].iloc[0]
        full = reference_subsample(relations, int(first.graph_seed), baseline["stability"]["drop_fraction"])
        full_digests = {k: matrix_hash(a) for k, a in full.items()}
        for branch in config["branches"]:
            parent_attempts = pd.read_parquet(parent / "branches" / branch / "stability_attempts.parquet")
            old_trial = parent_attempts.loc[parent_attempts["mode"].eq("network_subsample") & parent_attempts.run.eq(run)].iloc[0]
            check("independent_parent_mask_" + branch + str(run), old_trial.graph_seed == first.graph_seed and json.loads(old_trial.relation_sha256_json) == full_digests)
            old_folder = parent / "branches" / branch / "trials" / f"network_subsample_{run:02d}"
            potentials = pd.read_parquet(old_folder / "node_potentials.parquet").potential.to_numpy()
            modules = pd.read_parquet(old_folder / "weighted_leiden_modules.parquet")
            check_trial(branch, "all", "joint", run, potentials, full, modules)
            controls = pd.read_parquet(out / "trials" / f"all_{run:02d}_control_modules.parquet")
            for condition, score, graph in [("propagation_only", potentials, relations), ("module_edges_only", base[branch]["scores"], full)]:
                subset = controls.loc[controls.branch.eq(branch) & controls.condition.eq(condition)]
                check_trial(branch, "all", condition, run, score, graph, subset)
        for family, keys in config["edge_attribution"]["families"].items():
            graph = {k: full[k] if k in keys else relations[k] for k in RELATIONS}
            expected_digests = {k: matrix_hash(a) for k, a in graph.items()}
            attempt = attempts.loc[attempts.run.eq(run) & attempts.family.eq(family)].iloc[0]
            check("family_actual_graph_" + family + str(run), expected_digests == json.loads(attempt.relation_sha256_json))
            for key in RELATIONS:
                row = audit.loc[audit.family.eq(family) & audit.run.eq(run) & audit.relation.eq(key)].iloc[0]
                delta = (graph[key]-relations[key]).tocsr(); delta.eliminate_zeros()
                check("edge_accounting_" + family + str(run) + key, row.input_nonzero_entries == relations[key].nnz and row.output_nonzero_entries == graph[key].nnz and
                      row.removed_entries == relations[key].nnz-graph[key].nnz and row.changed_entries == delta.nnz and row.unresolved_identifiers == 0 and
                      (key in keys or row.changed_entries == 0))
            q = kernel_for(graph, baseline["relation_budget"])
            frame = pd.read_parquet(out / "trials" / f"{family}_{run:02d}_node_potentials.parquet")
            module_table = pd.read_parquet(out / "trials" / f"{family}_{run:02d}_modules.parquet")
            for branch, feature in zip(config["branches"], config["features"]):
                values = frame[branch].to_numpy(); anchor = anchor_map[feature]
                residual = values-.7*(q@values); residual[anchor] = 0
                check("trial_harmonic_equations_" + branch + family + str(run), values[anchor] == 1 and np.max(np.abs(residual)) < 2e-10 and np.isfinite(values).all())
                check_trial(branch, family, "joint", run, values, graph, module_table.loc[module_table.branch.eq(branch)])
        if run % 5 == 4:
            configure_logger().info("stage=diagnostics_verification runs=%s checks=%s", run+1, len(checks))
    expected_audit = pd.DataFrame(partition_audit)
    audit_path = out / "partition_size_audit.parquet"
    if sealed:
        stored_audit = pd.read_parquet(audit_path)
        # Parquet list columns deserialize to ndarrays, while the reference
        # reconstruction uses Python lists. Compare canonical tuple values.
        expected_audit["node_indices"] = expected_audit.node_indices.map(tuple)
        stored_audit["node_indices"] = stored_audit.node_indices.map(tuple)
        check("complete_partition_exclusion_audit", expected_audit.equals(stored_audit))
    else:
        expected_audit.to_parquet(audit_path, index=False)
    qc = read(out / "transformation_qc.json")
    check("qc_no_unresolved_or_outcomes", qc["input_people"] == qc["output_people"] == 4289 and qc["people_without_positive_proxy"] == 687 and
          qc["new_family_propagations"] == 300 and qc["functional_tests"] == 0 and qc["unresolved_identifiers"] == 0 and not qc["clinical_prediction"])
    if (out / "decision.json").exists():
        primary = matches.loc[matches.module_id.eq("M001")]
        reported = pd.read_parquet(data / "primary_diagnostic_summary.parquet")
        check("primary_summary_rows", len(reported) == 24 and not reported[["branch", "family", "condition"]].duplicated().any())
        for row in reported.itertuples(index=False):
            actual = primary.loc[primary.branch.eq(row.branch) & primary.family.eq(row.family) & primary.condition.eq(row.condition)]
            check("primary_summary_" + row.branch + row.family + row.condition, row.runs == len(actual) == 20 and
                  np.isclose(row.mean_jaccard, actual.matched_gene_jaccard.mean()) and
                  np.isclose(row.minimum_jaccard, actual.matched_gene_jaccard.min()) and
                  np.isclose(row.maximum_jaccard, actual.matched_gene_jaccard.max()) and
                  np.isclose(row.primary_to_primary_mean, actual.primary_gene_jaccard.mean()) and
                  np.isclose(row.mean_top100_overlap, actual.top100_overlap.mean()) and
                  np.isclose(row.mean_candidate_jaccard, actual.candidate_jaccard.mean()))
        secondary = pd.read_parquet(data / "secondary_diagnostic_summary.parquet")
        check("secondary_summary_rows", len(secondary) == 8 * 8 and not secondary[["branch", "module_id", "family", "condition"]].duplicated().any())
        for row in secondary.itertuples(index=False):
            actual = matches.loc[matches.branch.eq(row.branch) & matches.module_id.eq(row.module_id) & matches.family.eq(row.family) & matches.condition.eq(row.condition)]
            check("secondary_summary_" + row.branch + row.module_id + row.family + row.condition,
                  row.runs == len(actual) == 20 and np.isclose(row.mean_jaccard, actual.matched_gene_jaccard.mean()) and
                  np.isclose(row.minimum_jaccard, actual.matched_gene_jaccard.min()) and np.isclose(row.maximum_jaccard, actual.matched_gene_jaccard.max()))
        differences = pd.read_parquet(data / "paired_stage_differences.parquet")
        for row in differences.itertuples(index=False):
            selected = primary.loc[primary.branch.eq(row.branch) & primary.family.eq("all")].pivot(index="run", columns="condition", values="matched_gene_jaccard")
            delta = selected[row.comparison]-selected["joint"]
            check("paired_difference_" + row.branch + row.comparison, row.paired_runs == len(delta) == 20 and
                  np.isclose(row.mean_jaccard_difference_from_joint, delta.mean()) and np.isclose(row.minimum_difference, delta.min()) and
                  np.isclose(row.maximum_difference, delta.max()) and not row.biological_causal_effect)
        cycle_support = pd.read_parquet(data / "descriptive_module_support_by_cycle.parquet")
        for row in cycle_support.itertuples(index=False):
            selected = support.loc[support.network_evaluable & support.cycle.eq(row.cycle) & support.branch.eq(row.branch) & support.module_id.eq(row.module_id)]
            weights = people.reindex(selected.participant_id).WTSAF2YR.to_numpy()
            check("weighted_descriptive_support_" + row.cycle + row.branch + row.module_id,
                  row.n == len(selected) and np.isclose(row.weighted_raw_support_mean, np.average(selected.raw_module_gene_potential, weights=weights)) and
                  np.isclose(row.weighted_normalized_support_mean, np.average(selected.normalized_module_gene_potential, weights=weights)))
        decision = read(out / "decision.json")
        check("decision_no_false_upgrade", decision["amplitude_signatures"] == 3602 and decision["no_positive_signal_people"] == 687 and
              decision["legacy_profiles_top100_preserved"] == decision["normalized_vs_raw_top100_preserved"] == 31 and
              not decision["accuracy_improvement_established"] and not decision["default_promoted"] and decision["functional_tests"] == 0)
    if sealed:
        manifest = read(out / "completion_manifest.json")
        for row in manifest["files"]:
            path = ROOT / row["path"]
            check("sealed_" + row["path"], path.stat().st_size == row["bytes"] and file_hash(path) == row["sha256"])
        tests = read(out / "pytest_receipt.json")
        check("full_project_tests", tests["exit_code"] == 0 and tests["tests_passed"] >= 917)
    return {"status": "passed", "verified_utc": datetime.now(timezone.utc).isoformat(), "checks_passed": len(checks),
        "checks": checks, "sealed_hashes_checked": sealed, "functional_outcomes_used": False,
        "scope": "research_amplitude_and_computational_sensitivity_not_accuracy_or_biological_causation"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args(); result = verify(args.sealed)
    config = yaml.safe_load((ROOT / "configs/cardio_diagnostics.yaml").read_text(encoding="utf-8"))
    write_json(ROOT / config["output"] / ("verification_sealed.json" if args.sealed else "verification_analysis.json"), result)
    configure_logger().info("stage=diagnostics_verified checks=%s sealed=%s", result["checks_passed"], args.sealed)


if __name__ == "__main__":
    main()
