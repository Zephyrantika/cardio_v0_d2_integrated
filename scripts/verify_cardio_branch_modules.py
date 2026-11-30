"""Independent sparse-equation, rooted-scan, module and assay verification."""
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
from scipy.stats import false_discovery_control, fisher_exact
import yaml

from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.mechanism import perturb_relations
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
MECHANISM = ("gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
METHODS = ("weighted_leiden", "local_conductance")


def projection(scores: np.ndarray, relations: dict, nodes: pd.DataFrame, settings: dict, *, full: bool = False) -> tuple[np.ndarray, csr_matrix]:
    """Independent reconstruction of the documented shared weighted projection."""
    values = scores / np.sum(scores)
    selected = []
    for kind, cap in [("gene", settings["top_genes"]), ("pathway", settings["top_pathways"])]:
        indices = nodes.loc[nodes.node_type.eq(kind), "node_index"].tolist()
        selected.extend(i for i in sorted(indices, key=lambda i: (-values[i], i))[:cap] if values[i] > 0)
    vertices = np.arange(len(nodes), dtype=int) if full else np.array(sorted(selected), dtype=int)
    adjacency = csr_matrix((len(nodes), len(nodes)))
    for key in MECHANISM:
        adjacency = adjacency + relations[key]
    edges = triu(adjacency[vertices][:, vertices], k=1).tocoo()
    factors = np.log1p(len(nodes) * values[vertices])
    weights = edges.data * np.sqrt(factors[edges.row] * factors[edges.col])
    upper = csr_matrix((weights, (edges.row, edges.col)), shape=(len(vertices), len(vertices)))
    upper.eliminate_zeros()
    return vertices, (upper + upper.T).tocsr()


def metric(graph: csr_matrix, members: list[int] | np.ndarray) -> dict:
    """Sum crossing edges explicitly, independently of volume-minus-internal."""
    indices = np.array(members, dtype=int)
    mask = np.ones(graph.shape[0], dtype=bool); mask[indices] = False
    cut = float(graph[indices][:, mask].sum())
    volume = float(graph[indices].sum())
    complement = float(graph[mask].sum())
    return {"cut": cut, "volume": volume, "complement_volume": complement,
            "conductance": cut / min(volume, complement) if min(volume, complement) > 0 else None}


def reference_local(scores: np.ndarray, selected: np.ndarray, graph: csr_matrix, nodes: pd.DataFrame, settings: dict) -> tuple[list[tuple[int, ...]], int | None]:
    """Independent prefix sweep with union-find rather than repeated component calls."""
    size = len(selected)
    gene = nodes.iloc[selected].node_type.eq("gene").to_numpy()
    neighbors = [graph.indices[graph.indptr[i]:graph.indptr[i+1]] for i in range(size)]
    order = sorted(range(size), key=lambda i: (-scores[selected[i]], selected[i]))
    components, visited = [], set()
    for i in range(size):
        if i in visited:
            continue
        stack, found = [i], set()
        while stack:
            j = stack.pop()
            if j in found:
                continue
            found.add(j); stack.extend(int(k) for k in neighbors[j] if k not in found)
        visited |= found
        if sum(gene[list(found)]) >= settings["minimum_genes"]:
            components.extend(found)
    eligible_roots = set(components)
    root = next((i for i in order if gene[i] and i in eligible_roots), None)
    if root is None:
        return [], None
    parent, active, sets, seen = list(range(size)), set(), [], set()

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for i in order:
        active.add(i)
        for j in neighbors[i]:
            if int(j) in active:
                parent[find(int(j))] = find(i)
        if root not in active:
            continue
        representative = find(root)
        signature = tuple(sorted(int(selected[j]) for j in active if find(j) == representative))
        if signature not in seen:
            seen.add(signature); sets.append(signature)
    return sets, int(selected[root])


def leiden_reference(scores: np.ndarray, selected: np.ndarray, graph: csr_matrix, nodes: pd.DataFrame, settings: dict, seed: int) -> list[list[int]]:
    """Call the external Leiden solver directly on the independently rebuilt graph."""
    edges = triu(graph, k=1).tocoo()
    network = ig.Graph(n=len(selected), edges=list(zip(edges.row.tolist(), edges.col.tolist())), directed=False)
    partition = leidenalg.find_partition(network, leidenalg.RBConfigurationVertexPartition,
        weights=edges.data.tolist(), seed=int(seed), resolution_parameter=settings["resolution"])
    modules = []
    for part in partition:
        members = sorted(int(selected[i]) for i in part)
        genes = nodes.iloc[members].loc[lambda f: f.node_type.eq("gene"), "node_id"].astype(str).tolist()
        if settings["minimum_genes"] <= len(genes) <= settings["maximum_genes"]:
            modules.append((float(scores[members].sum()), tuple(sorted(map(int, genes))), members))
    return [m[2] for m in sorted(modules, key=lambda m: (-m[0], m[1]))]


def verify(sealed: bool = False) -> dict:
    """Audit every trial against its actual graph and independently recompute outcomes."""
    config = yaml.safe_load((ROOT / "configs/cardio_branch_modules.yaml").read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    checks = []

    def check(label: str, condition: bool) -> None:
        if not bool(condition):
            raise AssertionError(label)
        checks.append({"name": label, "passed": True})

    for kind in ["input_sha256", "source_sha256"]:
        for path, digest in protocol[kind].items():
            check(kind + "_" + path, file_hash(Path(path)) == digest)
    freeze = json.loads((out / "prediction_freeze.json").read_text(encoding="utf-8"))
    check("freeze_before_assay_and_no_retuning", not freeze["retuned_using_outcomes"] and not freeze["new_blind_validation"])
    for path, digest in freeze["files"].items():
        check("frozen_" + path, file_hash(Path(path)) == digest)
    graph_dir = ROOT / baseline["graph_dir"]
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    relations = {r: load_npz(graph_dir / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}
    quality = pd.read_parquet(data / "module_quality.parquet")
    summary = pd.read_parquet(data / "primary_summary.parquet")
    counts = pd.read_parquet(data / "branch_population_counts.parquet")
    people = pd.read_parquet(ROOT / config["parent_profiles"])
    source_edges = pd.read_parquet(ROOT / baseline["lineage_edges"])
    allowed = set(pd.read_parquet(ROOT / baseline["allowed_sources"]).disease_id)
    embargoed = set(pd.read_parquet(ROOT / baseline["case_embargo"]).disease_id)
    check("source_disease_embargo", allowed.isdisjoint(embargoed) and all(set(x) <= allowed for x in source_edges.contributing_disease_ids))
    modules_by_key, ranks = {}, {}
    for branch in config["branches"]:
        name, folder = branch["branch"], out / "branches" / branch["branch"]
        scores = pd.read_parquet(folder / "node_potentials.parquet").potential.to_numpy()
        previous = ROOT / config["parent_network"] / "profiles" / branch["prior_profile"]
        check("exact_old_scores_" + name, np.array_equal(scores, pd.read_parquet(previous / "node_potentials.parquet").potential))
        ranking = pd.read_parquet(folder / "mechanism_support_ranking.parquet")
        ranks[name] = ranking
        check("exact_old_ranks_" + name, ranking.equals(pd.read_parquet(previous / "mechanism_support_ranking.parquet")))
        genes = nodes.loc[nodes.node_type.eq("gene")]
        ordered = sorted(genes.node_index, key=lambda i: (-scores[i], int(nodes.iloc[i].node_id)))
        check("full_gene_rank_order_" + name, ranking.gene_id.tolist() == nodes.iloc[ordered].node_id.tolist() and np.array_equal(ranking.score, scores[ordered]))
        anchor = int(nodes.loc[nodes.node_id.eq(branch["hpo_id"]) & nodes.node_type.eq("phenotype"), "node_index"].iloc[0])
        vector = np.zeros(len(nodes)); vector[anchor] = 1.
        selected, graph = projection(scores, relations, nodes, baseline["modules"])
        _, full_graph = projection(scores, relations, nodes, baseline["modules"], full=True)
        check("candidate_projection_" + name, np.array_equal(selected, pd.read_parquet(folder / "candidate_vertices.parquet").node_index) and
              matrix_hash(graph) == matrix_hash(load_npz(folder / "candidate_graph.npz").tocsr()))
        for row in counts.loc[counts.branch.eq(name)].itertuples(index=False):
            group = people.loc[people.cycle.eq(row.cycle)]
            check("population_count_" + name + row.cycle, len(group) == row.input_people == row.active_proxy_people + row.inactive_proxy_people and
                  row.active_proxy_people == int(group[branch["feature"]].gt(0).sum()) and not row.clinical_HPO_assertion)
        scan = pd.read_parquet(folder / "local_scan.parquet")
        reference_sets, root = reference_local(scores, selected, graph, nodes, baseline["modules"])
        root_meta = json.loads((folder / "local_selection.json").read_text(encoding="utf-8"))
        check("direct_seed_source_audit_" + name, pd.read_parquet(folder / "direct_proxy_gene_source_audit.parquet").equals(
              source_edges.loc[source_edges.hpo_id.eq(branch["hpo_id"])].reset_index(drop=True)))
        check("independent_all_root_prefixes_" + name, reference_sets == [tuple(x) for x in scan.node_indices] and root == root_meta["root_node_index"])
        for i, row in enumerate(scan.itertuples(index=False)):
            expected = metric(graph, np.searchsorted(selected, row.node_indices))
            valid = expected["conductance"] is not None and 5 <= row.gene_count <= 150
            check("local_scan_metric_" + name + str(i), all(np.isclose(getattr(row, k), v, atol=1e-12) if v is not None else pd.isna(getattr(row, k)) for k, v in expected.items()) and row.eligible == valid)
        modules = {m: pd.read_parquet(folder / m / "all_modules.parquet") for m in METHODS}
        for method in METHODS:
            table = modules[method]; modules_by_key[name, method] = table
            primary = summary.loc[summary.branch.eq(name) & summary.method.eq(method)].iloc[0]
            check("summary_count_" + name + method, primary.total_modules == len(table) and primary.all_graph_pass_count == int(table.passes_graph_gate.sum()) and
                  primary.primary_gene_count == (table.iloc[0].gene_count if len(table) else 0) and primary.primary_graph_pass == (table.iloc[0].passes_graph_gate if len(table) else False))
            if method == "weighted_leiden":
                check("base_leiden_direct_" + name, [list(x) for x in table.node_indices] == leiden_reference(scores, selected, graph, nodes, baseline["modules"], config["seed"]))
            else:
                eligible = scan.loc[scan.eligible].to_dict("records")
                best = min(eligible, key=lambda r: (r["conductance"], r["gene_count"], r["vertex_count"], tuple(r["node_indices"]))) if eligible else None
                check("base_local_minimum_" + name, (best is None and table.empty) or (len(table) == 1 and list(table.iloc[0].node_indices) == list(best["node_indices"])))
            for module in table.itertuples(index=False):
                chosen = nodes.iloc[list(module.node_indices)]
                actual_genes = sorted(chosen.loc[chosen.node_type.eq("gene"), "node_id"].astype(str), key=int)
                check("members_" + name + method + module.module_id, list(module.gene_ids) == actual_genes and module.gene_count == len(actual_genes) and
                      np.isclose(module.signal_mass, scores[list(module.node_indices)].sum() / scores.sum()))
                record = quality.loc[quality.branch.eq(name) & quality.method.eq(method) & quality.module_id.eq(module.module_id)].iloc[0]
                for scope, a, inds in [("candidate", graph, np.searchsorted(selected, module.node_indices)), ("full", full_graph, module.node_indices)]:
                    expected = metric(a, inds)
                    check("quality_" + name + method + module.module_id + scope,
                        all(np.isclose(record[scope + "_" + k], v, atol=1e-12) if v is not None else pd.isna(record[scope + "_" + k]) for k, v in expected.items()))
        attempts = pd.read_parquet(folder / "stability_attempts.parquet")
        check("paired_trial_design_" + name, len(attempts) == 50 and attempts.effective_perturbation.all() and attempts.groupby("mode").size().to_dict() ==
              {"algorithm_seed": 10, "edge_noise": 20, "network_subsample": 20})
        matches = {m: pd.read_parquet(folder / m / "stability_matches.parquet") for m in METHODS}
        base_p = compose_transition_matrix(relations, baseline["relation_budget"])
        base_affinity = ((base_p + base_p.T) / 2).tocsr(); base_affinity.setdiag(0); base_affinity.eliminate_zeros()
        free = np.array([i for i in range(len(nodes)) if i != anchor])
        for trial in attempts.itertuples(index=False):
            label = name + trial.mode + str(trial.run)
            changed = relations if trial.mode == "algorithm_seed" else perturb_relations(relations, np.random.default_rng(trial.graph_seed),
                mode=trial.mode, drop_fraction=baseline["stability"]["drop_fraction"], noise_sigma=baseline["stability"]["edge_noise_sigma"])
            check("actual_graph_digests_" + label, {k: matrix_hash(v) for k, v in changed.items()} == json.loads(trial.relation_sha256_json))
            trial_dir = folder / "trials" / f"{trial.mode}_{trial.run:02d}"
            potentials = pd.read_parquet(trial_dir / "node_potentials.parquet").potential.to_numpy()
            transition = compose_transition_matrix(changed, baseline["relation_budget"])
            affinity = ((transition + transition.T) / 2).tocsr(); affinity.setdiag(0); affinity.eliminate_zeros()
            degree = np.asarray(affinity.sum(axis=1)).ravel()
            kernel = diags(np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)) @ affinity
            residual = potentials - baseline["diffusion"]["continuation"] * (kernel @ potentials)
            check("trial_harmonic_equations_" + label, potentials[anchor] == 1 and np.max(np.abs(residual[free])) < 2e-10 and np.isfinite(potentials).all())
            if trial.mode == "algorithm_seed" and trial.run == 0:
                matrix = eye(len(free), format="csr") - baseline["diffusion"]["continuation"] * kernel[free][:, free]
                rhs = baseline["diffusion"]["continuation"] * kernel[free][:, [anchor]].toarray().ravel()
                solution, flag = bicgstab(matrix, rhs, rtol=1e-10, atol=1e-13, maxiter=1000)
                check("independent_linear_solver_" + name, flag == 0 and np.max(np.abs(scores[free] - solution)) < 1e-9)
            vertices, weighted = projection(potentials, changed, nodes, baseline["modules"])
            check("paired_projection_" + label, matrix_hash(weighted) == trial.candidate_graph_sha256)
            refsets, _ = reference_local(potentials, vertices, weighted, nodes, baseline["modules"])
            eligible = []
            for members in refsets:
                n = int(nodes.iloc[list(members)].node_type.eq("gene").sum())
                value = metric(weighted, np.searchsorted(vertices, members))["conductance"]
                if 5 <= n <= 150 and value is not None:
                    eligible.append((value, n, len(members), members))
            for method in METHODS:
                actual = pd.read_parquet(trial_dir / (method + "_modules.parquet"))
                if method == "weighted_leiden":
                    check("trial_leiden_" + label, [list(x) for x in actual.node_indices] == leiden_reference(potentials, vertices, weighted, nodes, baseline["modules"], trial.partition_seed))
                else:
                    minimum = min((x[0] for x in eligible), default=None)
                    check("trial_root_sweep_minimum_" + label, actual.empty if minimum is None else len(actual) == 1 and
                          tuple(actual.iloc[0].node_indices) in [x[3] for x in eligible] and
                          np.isclose(metric(weighted, np.searchsorted(vertices, actual.iloc[0].node_indices))["conductance"], minimum, atol=1e-12))
                options = [set(map(str, x)) for x in actual.gene_ids]
                observed = matches[method].loc[matches[method]["mode"].eq(trial.mode) & matches[method].run.eq(trial.run)]
                check("matching_row_accounting_" + label + method, len(observed) == len(modules[method]) and not observed.module_id.duplicated().any())
                for base in modules[method].itertuples(index=False):
                    members = set(map(str, base.gene_ids))
                    values = [len(members & other) / len(members | other) for other in options]
                    best = int(np.argmax(values)) if values else None
                    row = observed.loc[observed.module_id.eq(base.module_id)].iloc[0]
                    check("best_matching_" + label + method + base.module_id,
                        np.isclose(row.matched_gene_jaccard, values[best] if best is not None else 0.) and
                        set(map(str, row.matched_gene_ids)) == (options[best] if best is not None else set()) and
                        np.isclose(row.primary_gene_jaccard, values[0] if values else 0.))
        for method in METHODS:
            membership = pd.read_parquet(folder / method / "membership_consensus.parquet")
            for module in modules[method].itertuples(index=False):
                rows = matches[method].loc[matches[method].module_id.eq(module.module_id)]
                means, cores = {}, {}
                for mode, group in rows.groupby("mode"):
                    means[mode] = group.matched_gene_jaccard.mean()
                    cores[mode] = {str(g) for g in module.gene_ids if sum(str(g) in set(map(str, x)) for x in group.matched_gene_ids) / len(group) >= .8}
                    for g in map(str, module.gene_ids):
                        frequency = sum(g in set(map(str, x)) for x in group.matched_gene_ids) / len(group)
                        record = membership.loc[membership.module_id.eq(module.module_id) & membership["mode"].eq(mode) & membership.gene_id.eq(g)].iloc[0]
                        check("membership_" + name + method + module.module_id + mode + g, record.frequency == frequency and record.effective_runs == len(group))
                core = cores["edge_noise"] & cores["network_subsample"]
                passed = len(core) >= 5 and means["edge_noise"] >= .6 and means["network_subsample"] >= .6
                extra = passed and means["algorithm_seed"] >= .6 and len(core & cores["algorithm_seed"]) >= 5 if method == "weighted_leiden" else passed
                check("separate_gates_" + name + method + module.module_id, set(map(str, module.stable_core_gene_ids)) == core and
                      module.stable_core_gene_count == len(core) and module.passes_graph_gate == passed and module.passes_graph_and_seed_gate == extra and
                      not module.hpo_dropout_evaluable and module.effective_graph_runs == 40 and module.algorithm_seed_is_determinism_only == (method == "local_conductance"))
            paths = pd.read_parquet(folder / method / "explanation_paths.parquet")
            audit = pd.read_parquet(folder / method / "path_audit.parquet")
            contributions = pd.read_parquet(folder / method / "node_sensitivity.parquet")
            targets = set(ranking.head(10).gene_id) | set(contributions.gene_id)
            check("explanation_accounting_" + name + method, set(paths.gene_id).isdisjoint(set(audit.gene_id)) and set(paths.gene_id) | set(audit.gene_id) == targets)
            for path in paths.itertuples(index=False):
                indices = list(path.node_indices)
                conductances = [float(base_affinity[a, b]) for a, b in zip(indices, indices[1:])]
                currents = [c * (scores[a] - scores[b]) for c, a, b in zip(conductances, indices, indices[1:])]
                check("current_paths_" + name + method + path.gene_id, indices[0] == anchor and nodes.iloc[indices[-1]].node_id == path.gene_id and
                      all(c > 0 for c in currents) and np.allclose(currents, path.edge_currents) and np.allclose(conductances, path.edge_conductances))
            accepted = modules[method].loc[modules[method].passes_graph_and_seed_gate]
            target_indices = {int(i) for values in accepted.node_indices for i in values if nodes.iloc[int(i)].node_type == "gene"}
            expected_deleted = sorted(target_indices, key=lambda i: (-scores[i], i))[:10]
            check("sensitivity_target_selection_" + name + method, contributions.node_index.tolist() == expected_deleted)
            for row in contributions.itertuples(index=False):
                keep = np.ones(len(nodes)); keep[row.node_index] = 0
                mask = diags(keep)
                changed = {k: (mask @ a @ mask).tocsr() for k, a in relations.items()}
                p = compose_transition_matrix(changed, baseline["relation_budget"])
                w = ((p + p.T) / 2).tocsr(); w.setdiag(0); w.eliminate_zeros()
                degree = np.asarray(w.sum(axis=1)).ravel()
                q = diags(np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)) @ w
                a = eye(len(free), format="csr") - .7 * q[free][:, free]
                x, flag = bicgstab(a, .7 * q[free][:, [anchor]].toarray().ravel(), rtol=1e-10, atol=1e-13, maxiter=1000)
                output = vector.copy(); output[free] = x
                other = list(target_indices - {row.node_index})
                before, after = float(scores[other].sum()), float(output[other].sum())
                # The production solver stops on maximum iteration difference, whereas
                # this solver estimates the limiting solution. Bound the SUM error
                # using the continuation contraction, not a per-node absolute cutoff.
                continuation = baseline["diffusion"]["continuation"]
                linear_residual = float(np.max(np.abs(a @ x - .7 * q[free][:, [anchor]].toarray().ravel())))
                sum_error_bound = len(other) * (continuation * baseline["diffusion"]["tolerance"] + linear_residual) / (1-continuation)
                check("independent_deletion_" + name + method + row.gene_id, flag == 0 and np.isclose(before, row.other_module_gene_support_before) and
                      abs(after - row.other_module_gene_support_after) <= sum_error_bound and
                      abs(before-after - row.signed_support_delta) <= sum_error_bound)
        configure_logger().info("stage=branch_independent_check branch=%s checks=%s", name, len(checks))
    overlap = pd.read_parquet(data / "cross_branch_overlap.parquet")
    for row in overlap.itertuples(index=False):
        a, b = [modules_by_key[key, row.method] for key in [row.left_branch, row.right_branch]]
        left = set(map(str, a.iloc[0].gene_ids)) if len(a) else set()
        right = set(map(str, b.iloc[0].gene_ids)) if len(b) else set()
        check("crossbranch_" + row.left_branch + row.right_branch + row.method,
              set(map(str, row.primary_shared_gene_ids)) == left & right and row.primary_overlap == len(left & right) and not row.independent_experiments and
              row.top100_overlap == len(set(ranks[row.left_branch].head(100).gene_id) & set(ranks[row.right_branch].head(100).gene_id)))
    metrics = pd.read_parquet(data / "development_functional_tests.parquet")
    check("multiplicity_33", len(metrics) == 33 and metrics.test_type.value_counts().to_dict() == {"ranking": 27, "module": 6} and
          not metrics[["method", "scope", "k", "assay_endpoint"]].duplicated().any())
    controls = {"lipid_branch": ranks["lipid"],
        "mixed_profile": pd.read_parquet(ROOT / config["parent_network"] / "profiles/I_111_continuous/mechanism_support_ranking.parquet"),
        "CAD_fusion_context": pd.read_parquet(ROOT / "outputs/cardio_fusion/fusion_20261027_v1/primary_ranking.parquet")}
    for row in metrics.itertuples(index=False):
        assay = pd.read_parquet(ROOT / config["functional"]["data"] / (row.assay_endpoint + "_measured_universe.parquet"))
        if row.test_type == "module":
            module = modules_by_key["lipid", row.method]
            members = set(map(str, module.iloc[0].gene_ids)) if len(module) else set()
            selected_assay = assay.loc[assay.gene_id.isin(members)]
            total_selected = len(members)
            check("module_hit_identities_" + row.method + row.assay_endpoint,
                  set(map(str, row.selected_hit_gene_ids)) == set(selected_assay.loc[selected_assay.assay_hit, "gene_id"].astype(str)))
        else:
            rank = controls[row.method]
            chosen = rank.head(row.k) if row.scope == "global_top" else rank.loc[rank.gene_id.isin(set(assay.gene_id))].head(row.k)
            selected_assay = assay.loc[assay.gene_id.isin(set(chosen.gene_id))]
            total_selected = len(chosen)
        n, h, N, H = len(selected_assay), int(selected_assay.assay_hit.sum()), len(assay), int(assay.assay_hit.sum())
        pvalue = fisher_exact([[h, n-h], [H-h, N-H-n+h]], alternative="greater").pvalue if n else 1.
        check("independent_fisher_" + row.method + row.scope + str(row.k) + row.assay_endpoint,
              n == row.measured_selected and h == row.assay_hits_selected and total_selected-n == row.unmeasured_selected and
              N == row.measured_universe and H == row.assay_hits_in_universe and np.isclose(pvalue, row.enrichment_p_nominal) and not row.disease_accuracy)
    check("BH_joint_33", np.allclose(false_discovery_control(metrics.enrichment_p_nominal.to_numpy()), metrics.enrichment_q_all_33))
    check("functional_read_after_freeze", (data / "development_functional_tests.parquet").stat().st_mtime >= datetime.fromisoformat(freeze["frozen_utc"]).timestamp())
    if (out / "supplemental_transformation_qc.json").exists():
        audit = pd.read_parquet(data / "leiden_size_filter_audit.parquet")
        named = pd.read_parquet(data / "named_module_members.parquet")
        symbol = pd.read_parquet(ROOT / baseline["candidate_file"]).set_index("gene_id").gene_symbol.to_dict()
        check("named_member_mapping", all(symbol[r.gene_id] == r.gene_symbol for r in named.itertuples(index=False)) and not named.biological_validation_passed.any())
        for key, modules in modules_by_key.items():
            name, method = key
            if method == "weighted_leiden":
                rows = audit.loc[audit.branch.eq(name)]
                vertices = pd.read_parquet(out / "branches" / name / "candidate_vertices.parquet").node_index.tolist()
                all_vertices = [int(i) for members in rows.node_indices for i in members]
                check("complete_partition_accounting_" + name, sorted(all_vertices) == vertices and len(set(all_vertices)) == len(all_vertices) and
                      {tuple(x) for x in rows.loc[rows.included].node_indices} == {tuple(x) for x in modules.node_indices})
                for row in rows.itertuples(index=False):
                    count = int(nodes.iloc[list(row.node_indices)].node_type.eq("gene").sum())
                    check("size_filter_accounting_" + name + str(row.partition_label), count == row.gene_count and row.included == (5 <= count <= 150))
            expected_members = {(str(r.module_id), str(g)) for r in modules.itertuples(index=False) for g in r.gene_ids}
            found = named.loc[named.branch.eq(name) & named.method.eq(method)]
            check("named_member_accounting_" + name + method, set(zip(found.module_id, found.gene_id)) == expected_members and
                  len(found) == len(expected_members))
        decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
        total_stable = sum(int(m.passes_graph_and_seed_gate.sum()) for (b, method), m in modules_by_key.items() if method == "weighted_leiden")
        check("decision_matches_results", decision["leiden_secondary_structural_candidates"] == total_stable and
              decision["functional_significant_q_lt_0_05"] == int(metrics.enrichment_q_all_33.lt(.05).sum()) and
              np.isclose(decision["minimum_functional_q"], metrics.enrichment_q_all_33.min()) and not decision["accuracy_improvement_established"])
    if sealed:
        manifest = json.loads((out / "completion_manifest.json").read_text(encoding="utf-8"))
        for item in manifest["files"]:
            path = ROOT / item["path"]
            check("sealed_" + item["path"], path.stat().st_size == item["bytes"] and file_hash(path) == item["sha256"])
        tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
        check("full_tests", tests["exit_code"] == 0 and tests["tests_passed"] >= 908)
    return {"status": "passed", "checks_passed": len(checks), "checks": checks,
            "verified_utc": datetime.now(timezone.utc).isoformat(), "sealed_hashes_checked": sealed,
            "scope": "structure_numerics_and_exposed_functional_tests_not_clinical_accuracy"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    result = verify(args.sealed)
    config = yaml.safe_load((ROOT / "configs/cardio_branch_modules.yaml").read_text(encoding="utf-8"))
    write_json(ROOT / config["output"] / ("verification_sealed.json" if args.sealed else "verification_analysis.json"), result)
    configure_logger().info("stage=branch_verification status=passed checks=%s sealed=%s", result["checks_passed"], args.sealed)


if __name__ == "__main__":
    main()
