"""Fixed-score comparison of raw molecular and C0-affinity module readouts."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, triu

from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator
from cardio_mechanism_system.mechanism import MECHANISM_RELATIONS, perturb_relations
from cardio_mechanism_system.network_methods_cycle import NetworkMethodsCycle
from cardio_mechanism_system.node_calibrated_modules import process_memory
from cardio_mechanism_system.public_background import empirical_upper_p
from cardio_mechanism_system.simplified import partition_potentials
from cardio_mechanism_system.statistics import benjamini_hochberg
from cardio_mechanism_system.task_evidence import task_boundary
from cardio_mechanism_system.typed_graph import delete_kernel_node, typed_paths, typed_solve

LOGGER = logging.getLogger(__name__)
METHODS = ("C0_raw_A", "A1_C0_affinity")
STAGES = ("freeze", "prepare", "budget", "predict", "nulls", "stability", "explain", "report")
MODULE_COLUMNS = ["module_id", "node_indices", "gene_ids", "pathway_ids", "gene_count",
    "signal_mass", "uniform_occupancy_ratio", "module_statistic"]


def partition_from_adjacency(
    scores: np.ndarray, adjacency: csr_matrix, nodes: pd.DataFrame,
    config: dict[str, Any], *, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep established selection/Leiden rules and audit every size rejection."""
    x, a = np.asarray(scores, float), csr_matrix(adjacency, dtype=float)
    if (x.shape != (len(nodes),) or a.shape != (len(nodes), len(nodes))
            or not np.array_equal(nodes.node_index, np.arange(len(nodes)))
            or not np.isfinite(x).all() or (x < 0).any() or not np.isfinite(a.data).all()
            or (a.data < 0).any() or (a-a.T).nnz or a.diagonal().any()):
        raise ValueError("Symmetric nonnegative loop-free adjacency and aligned nonnegative scores required")
    normalized = x/x.sum() if x.sum() else x
    selected = []
    for kind, cap in (("gene", config["top_genes"]), ("pathway", config["top_pathways"])):
        indices = nodes.loc[nodes.node_type.eq(kind), "node_index"].to_numpy(int)
        order = np.lexsort((indices, -normalized[indices]))
        selected.extend(int(i) for i in indices[order[:int(cap)]] if normalized[i] > 0)
    selected = sorted(selected)
    audit_columns = ["community_index", "node_indices", "gene_ids", "pathway_ids", "gene_count", "eligible", "reason"]
    if not selected:
        return pd.DataFrame(columns=MODULE_COLUMNS), pd.DataFrame(columns=audit_columns)
    small = triu(a[selected][:, selected], k=1).tocoo()
    if not small.nnz:
        audit = pd.DataFrame([dict(community_index=-1, node_indices=selected, gene_ids=[], pathway_ids=[],
            gene_count=0, eligible=False, reason="selected_graph_has_no_edges")], columns=audit_columns)
        return pd.DataFrame(columns=MODULE_COLUMNS), audit
    graph = ig.Graph(n=len(selected), edges=list(zip(small.row.tolist(), small.col.tolist())), directed=False)
    signal = np.log1p(normalized[np.asarray(selected)] * len(nodes))
    weights = small.data * np.sqrt(signal[small.row]*signal[small.col])
    partition = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition,
        weights=weights.tolist(), seed=int(seed), resolution_parameter=float(config["resolution"]))
    kinds, ids = nodes.node_type.to_numpy(), nodes.node_id.astype(str).to_numpy()
    records, decisions = [], []
    for number, community in enumerate(partition):
        indices = sorted(selected[int(i)] for i in community)
        genes = sorted((ids[i] for i in indices if kinds[i] == "gene"), key=int)
        pathways = sorted(ids[i] for i in indices if kinds[i] == "pathway")
        reason = ("below_minimum_genes" if len(genes) < int(config["minimum_genes"])
            else "above_maximum_genes" if len(genes) > int(config["maximum_genes"]) else "eligible")
        decisions.append(dict(community_index=number, node_indices=indices, gene_ids=genes,
            pathway_ids=pathways, gene_count=len(genes), eligible=reason == "eligible", reason=reason))
        if reason != "eligible":
            continue
        mass = float(normalized[indices].sum())
        records.append(dict(node_indices=indices, gene_ids=genes, pathway_ids=pathways, gene_count=len(genes),
            signal_mass=mass, uniform_occupancy_ratio=mass/(len(indices)/len(nodes)),
            module_statistic=float(x[[i for i in indices if kinds[i] == "gene"]].sum()/np.sqrt(len(genes)))))
    records.sort(key=lambda row: (-row["signal_mass"], tuple(map(int, row["gene_ids"]))))
    for i, row in enumerate(records, start=1):
        row["module_id"] = f"M{i:03d}"
    return pd.DataFrame(records, columns=MODULE_COLUMNS), pd.DataFrame(decisions, columns=audit_columns)


def partition_with_affinity(
    scores: np.ndarray, affinity: csr_matrix, nodes: pd.DataFrame,
    config: dict[str, Any], *, seed: int,
) -> pd.DataFrame:
    """Read molecular modules from symmetric C0 W, retaining the same score signal."""
    molecular = nodes.node_type.isin(["gene", "pathway"]).to_numpy(float)
    w = (diags(molecular) @ affinity @ diags(molecular)).tocsr()
    return partition_from_adjacency(scores, w, nodes, config, seed=seed)[0]


class AffinityModulesCycle(NetworkMethodsCycle):
    """Share unchanged C0 predictions; recompute selection and tests for both arms."""

    def __init__(self, root: Path, config: Path) -> None:
        super().__init__(root, config)
        self.nodes, self.relations, self.settings = self.graph()
        self.genes = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        self.operator = JointOperator.from_relations(self.relations, self.settings["relation_budget"])

    def boundary(self, terms: list[str], weights: list[float]) -> np.ndarray:
        return task_boundary(self.nodes, terms, weights)

    def readout(
        self, scores: np.ndarray, method: str, graph: dict[str, csr_matrix] | None = None,
        operator: JointOperator | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Change only the module adjacency, including under graph disturbances."""
        relations = self.relations if graph is None else graph
        if method == METHODS[0]:
            adjacency = sum((relations[r] for r in MECHANISM_RELATIONS), csr_matrix(self.operator.kernel.shape))
        elif method == METHODS[1]:
            current = operator if operator is not None else (self.operator if graph is None
                else JointOperator.from_relations(relations, self.settings["relation_budget"]))
            molecular = self.nodes.node_type.isin(["gene", "pathway"]).to_numpy(float)
            adjacency = (diags(molecular) @ current.affinity @ diags(molecular)).tocsr()
        else:
            raise ValueError("Unknown module readout")
        return partition_from_adjacency(scores, adjacency, self.nodes, self.settings["modules"], seed=self.c["seed"])

    def freeze(self) -> None:
        if self.done("freeze"):
            return
        for path in (self.config_path, self.c["plan"], self.c["task_config"], "AGENTS.md",
                "src/cardio_mechanism_system/affinity_modules.py", "scripts/run_cardio_affinity_modules.py",
                "tests/cardio_system/test_affinity_modules.py", "tests/cardio_system/test_affinity_modules_cycle.py",
                "src/cardio_mechanism_system/mechanism.py", "src/cardio_mechanism_system/joint_model.py",
                "src/cardio_mechanism_system/simplified.py", "src/cardio_mechanism_system/typed_graph.py",
                "src/cardio_mechanism_system/network_methods_cycle.py", "src/cardio_mechanism_system/context_effect_cycle.py",
                "src/phenotype_network_v0/graph/graph_builder.py"):
            self.input(path)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        for key in ("inputs", "outputs"):
            verify_hashes(self.root, parent[key]); self.inputs.update(parent[key])
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, methods=METHODS, frozen_utc=datetime.now(timezone.utc).isoformat(),
            only_intervention="raw_molecular_A_to_C0_symmetric_affinity_W_for_posthoc_Leiden",
            same_C0_predictions=True, functional_labels_used=False, parameter_search=False,
            null_reselection_both_arms=True, new_independent_validation=False, default_changed=False))
        self.count("frozen_module_readouts", len(METHODS), len(METHODS))
        self.complete("freeze", [path])

    def prepare(self) -> None:
        if self.done("prepare"):
            return
        donor = self.c["pool_processed"]
        donor_config = json.loads(self.input(self.c["pool_config"]).read_text(encoding="utf-8"))
        if self.c["queries"] != donor_config["queries"] or self.c["pool_counts"] != donor_config["pool_counts"]:
            raise ValueError("Frozen donor queries or null counts differ")
        paths = []
        for name in ("matched_profiles", "matching_qualification", "semantic_family_audit", "matching_candidates"):
            frame = self.read(donor+"/"+name+".parquet")
            paths.append(self.save(name, frame, readable=name == "matching_qualification"))
            self.count("reuse_frozen_"+name, len(frame), len(frame))
        profiles = self.read(self.proc/"matched_profiles.parquet")
        for query in self.c["queries"]:
            part = profiles.loc[profiles["query"].eq(query["name"])]
            if part.groupby("role").size().to_dict() != self.c["pool_counts"]:
                raise ValueError("Incomplete frozen source profiles")
        families = {role: {v for xs in profiles.loc[profiles.role.eq(role), "semantic_families"] for v in xs}
            for role in self.c["pool_counts"]}
        if any(families[a] & families[b] for i, a in enumerate(families) for b in list(families)[i+1:]):
            raise ValueError("Source pool semantic family leakage")
        self.complete("prepare", paths, original_matching_failures_retained=True, unchanged_role_assignment=True)

    def solve(self, boundary: np.ndarray, operator: JointOperator | None = None) -> Any:
        return typed_solve((self.operator if operator is None else operator).kernel,
            boundary, np.zeros(len(self.nodes)), **self.c["solver"])

    def budget(self) -> None:
        if self.done("budget"):
            return
        pools = self.read(self.proc/"matched_profiles.parquet")
        rows = []
        for q in self.c["queries"]:
            part = pools.loc[pools["query"].eq(q["name"]) & pools.role.eq("development")].head(4)
            b = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights)) for r in part.itertuples()])
            began = time.perf_counter(); value = self.solve(b)
            for i in range(len(part)):
                for method in METHODS:
                    self.readout(value.scores[:, i], method)
            rows.append(dict(query=q["name"], profiles=len(part), elapsed_seconds=time.perf_counter()-began,
                shared_prediction_both_readouts=True, **process_memory()))
        estimate = float(sum(r["elapsed_seconds"]/r["profiles"]*self.c["pool_counts"]["evaluation"] for r in rows))
        path = self.out/"compute_budget_frozen.json"
        write_json(path, dict(estimated_final_null_seconds=estimate, null_predictions=4*self.c["pool_counts"]["evaluation"],
            null_readouts=8*self.c["pool_counts"]["evaluation"], workers=1, BLAS_threads=1,
            batch_size=self.c["batch_size"], formal_null_count_changed=False, method_parameters_selected=False))
        self.count("pilot_profiles", sum(r["profiles"] for r in rows), sum(r["profiles"] for r in rows))
        self.complete("budget", [self.save("pilot_timing", pd.DataFrame(rows), readable=True), path])

    def predict(self) -> None:
        if self.done("predict"):
            return
        modules, audits, diagnostics, comparisons, paths = [], [], [], [], []
        for q in self.c["queries"]:
            name, b = q["name"], self.boundary(q["hpo_ids"], q["weights"])
            result = self.solve(b)
            old = self.read(self.c["pool_processed"]+"/potentials/"+name+"/C0.parquet")
            if not np.array_equal(result.scores, old.score.to_numpy(float)) or not np.array_equal(result.trajectory, old.trajectory.to_numpy(float)):
                raise ValueError("C0 node scores or trajectories changed")
            paths.append(self.save("potentials/"+name, pd.DataFrame(dict(node_index=self.nodes.node_index,
                score=result.scores, trajectory=result.trajectory))))
            for method in METHODS:
                found, audit = self.readout(result.scores, method)
                if method == METHODS[0]:
                    original = partition_potentials(result.scores, self.relations, self.nodes, self.settings["modules"], seed=self.c["seed"])
                    if not all(found[c].astype(str).tolist() == original[c].astype(str).tolist() for c in original.columns):
                        raise ValueError("Raw-A readout no longer reproduces original Leiden")
                for frame in (found, audit):
                    frame["query"], frame["method"] = name, method
                found["module_key"] = [name+"|"+method+"|"+v for v in found.module_id]
                modules.append(found); audits.append(audit)
                diagnostics.append(dict(query=name, method=method, active_genes=int((result.scores[self.genes]>0).sum()),
                    modules=len(found), scores_exact=True, trajectory_exact=True, **result.diagnostics))
                LOGGER.info("affinity_prediction query=%s method=%s modules=%d", name, method, len(found))
            comparisons.append(dict(query=name, nodes=len(self.nodes), scores_exact=True, trajectory_exact=True,
                gene_order_exact=True, functional_metrics_unchanged=True, maximum_score_difference=0.))
        paths += [self.save("modules", pd.concat(modules, ignore_index=True)), self.save("module_size_audit", pd.concat(audits, ignore_index=True)),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics), readable=True), self.save("prediction_equality", pd.DataFrame(comparisons), readable=True)]
        p = self.out/"predictions_frozen.json"
        write_json(p, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths), functional_labels_read=False))
        self.count("shared_C0_full_node_predictions", len(self.nodes)*len(self.c["queries"]), sum(r["nodes"] for r in comparisons))
        self.count("module_size_qualification", sum(len(a) for a in audits), sum(len(m) for m in modules))
        self.complete("predict", [*paths, p], scores_and_trajectories_exact=True)

    def nulls(self) -> None:
        if self.done("nulls"):
            return
        pools, paths, frames = self.read(self.proc/"matched_profiles.parquet"), [], []
        for q in self.c["queries"]:
            name = q["name"]
            for role in ("development", "evaluation"):
                part = pools.loc[pools["query"].eq(name) & pools.role.eq(role)]
                for start in range(0, len(part), self.c["batch_size"]):
                    cache = self.proc/"null_batches"/name/role/(str(start)+".parquet")
                    receipt = cache.with_suffix(".json")
                    if receipt.exists():
                        old = json.loads(receipt.read_text(encoding="utf-8"))
                        verify_hashes(self.root, old["inputs"]); verify_hashes(self.root, old["outputs"])
                        frames.append(pd.read_parquet(cache)); paths += [cache, receipt]; continue
                    subset = part.iloc[start:start+self.c["batch_size"]]
                    b = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights)) for r in subset.itertuples()])
                    began = time.perf_counter(); values = self.solve(b)
                    rows = []
                    for j, row in enumerate(subset.itertuples()):
                        for method in METHODS:
                            found, audit = self.readout(values.scores[:, j], method)
                            rows.append(dict(query=name, role=role, method=method, draw=int(row.draw), modules=len(found),
                                rejected_modules=int((~audit.eligible).sum()), maximum_statistic=float(found.module_statistic.max()) if len(found) else 0.,
                                residual=values.diagnostics["fixed_point_max_residual"], boundary_error=values.diagnostics["boundary_error"],
                                prediction_shared=True, batch_seconds=time.perf_counter()-began))
                    frame = pd.DataFrame(rows); cache.parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(cache, index=False)
                    write_json(receipt, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, [cache])))
                    paths += [cache, receipt]; frames.append(frame)
                    LOGGER.info("affinity_null query=%s role=%s completed=%d/%d", name, role, min(start+self.c["batch_size"], len(part)), len(part))
        null = pd.concat(frames, ignore_index=True)
        observed, quality = self.read(self.proc/"modules.parquet"), self.read(self.proc/"matching_qualification.parquet")
        tests, registries = [], []
        for q in self.c["queries"]:
            name = q["name"]
            qualified = bool(quality.loc[quality["query"].eq(name)].passes_matching.all())
            for method in METHODS:
                values = null.loc[null["query"].eq(name) & null.method.eq(method) & null.role.eq("evaluation"), "maximum_statistic"].to_numpy(float)
                if len(values) != self.c["pool_counts"]["evaluation"]:
                    raise ValueError("Incomplete null population")
                found = observed.loc[observed["query"].eq(name) & observed.method.eq(method)].copy()
                statistic = float(found.module_statistic.max()) if len(found) else 0.
                tests.append(dict(query=name, method=method, modules=len(found), p_value=empirical_upper_p(statistic, values),
                    observed_maximum=statistic, matching_qualified=qualified, exploratory=True))
                found["selection_adjusted_p"] = [empirical_upper_p(v, values) for v in found.module_statistic]
                found["matching_qualified"] = qualified; registries.append(found)
        table = pd.DataFrame(tests); table["q_value"] = benjamini_hochberg(table.p_value.to_numpy())
        registry = pd.concat(registries, ignore_index=True)
        registry["module_q"] = benjamini_hochberg(registry.selection_adjusted_p.to_numpy()) if len(registry) else np.array([], float)
        registry = registry.merge(table[["query", "method", "q_value"]].rename(columns={"q_value":"profile_q"}), on=["query", "method"], validate="many_to_one")
        registry["passes_phenotype_gate"] = registry.module_q.le(.05) & registry.profile_q.le(.05) & registry.matching_qualified
        paths += [self.save("matched_nulls", null), self.save("phenotype_tests", table, readable=True), self.save("tested_modules", registry)]
        self.count("complete_null_readouts", 2*len(self.c["queries"])*self.c["pool_counts"]["evaluation"], int(null.role.eq("evaluation").sum()))
        self.complete("nulls", paths, both_arms_full_reselection=True, development_not_used_for_fitting=True)

    def stability(self) -> None:
        if self.done("stability"):
            return
        base, paths, frames = self.read(self.proc/"tested_modules.parquet"), [], []
        for mode_number, mode in enumerate(("edge_noise", "network_subsample")):
            for run in range(self.c["stability"]["runs_per_mode"]):
                cache = self.proc/"stability_batches"/(mode+"_"+str(run)+".parquet"); receipt = cache.with_suffix(".json")
                if receipt.exists():
                    old = json.loads(receipt.read_text(encoding="utf-8"))
                    verify_hashes(self.root, old["inputs"]); verify_hashes(self.root, old["outputs"])
                    frames.append(pd.read_parquet(cache)); paths += [cache, receipt]; continue
                rng = np.random.default_rng(self.c["seed"]+1000*mode_number+run)
                graph = perturb_relations(self.relations, rng, mode=mode, drop_fraction=self.c["stability"]["drop_fraction"], noise_sigma=self.c["stability"]["edge_noise_sigma"])
                operator = JointOperator.from_relations(graph, self.settings["relation_budget"])
                rows = []
                for q in self.c["queries"]:
                    name = q["name"]; value = self.solve(self.boundary(q["hpo_ids"], q["weights"]), operator)
                    for method in METHODS:
                        found, _ = self.readout(value.scores, method, graph, operator)
                        choices = [set(v) for v in found.gene_ids]
                        for row in base.loc[base["query"].eq(name) & base.method.eq(method)].itertuples(index=False):
                            original = set(row.gene_ids); overlap = [len(original & c)/len(original | c) for c in choices]
                            best = int(np.argmax(overlap)) if overlap else None
                            rows.append(dict(module_key=row.module_key, query=name, method=method, mode=mode, run=run,
                                jaccard=float(overlap[best]) if best is not None else 0., matched_gene_ids=sorted(choices[best], key=int) if best is not None else []))
                frame = pd.DataFrame(rows, columns=["module_key", "query", "method", "mode", "run", "jaccard", "matched_gene_ids"])
                cache.parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(cache, index=False)
                write_json(receipt, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, [cache])))
                frames.append(frame); paths += [cache, receipt]
                LOGGER.info("affinity_stability mode=%s completed=%d/%d", mode, run+1, self.c["stability"]["runs_per_mode"])
        trials, registry = pd.concat(frames, ignore_index=True), []
        for row in base.to_dict("records"):
            part = trials.loc[trials.module_key.eq(row["module_key"])]; core, passed = set(row["gene_ids"]), True
            for mode in ("edge_noise", "network_subsample"):
                group = part.loc[part["mode"].eq(mode)]; mean = float(group.jaccard.mean()) if len(group) else 0.
                row[mode+"_mean_jaccard"] = mean
                core &= {g for g in row["gene_ids"] if len(group) and sum(g in set(xs) for xs in group.matched_gene_ids)/len(group) >= self.c["stability"]["core_frequency"]}
                passed &= len(group) == self.c["stability"]["runs_per_mode"] and mean >= self.c["stability"]["minimum_mean_jaccard"]
            row["stable_core_genes"], row["stable_core_gene_count"] = sorted(core, key=int), len(core)
            row["passes_stability_gate"] = bool(passed and len(core) >= self.settings["modules"]["minimum_genes"])
            row["passes_both_gates"] = bool(row["passes_stability_gate"] and row["passes_phenotype_gate"]); registry.append(row)
        dropout = []
        for q in self.c["queries"]:
            for removed in q["hpo_ids"]:
                remaining = [(h,w) for h,w in zip(q["hpo_ids"], q["weights"], strict=True) if h != removed]
                value = self.solve(self.boundary([x[0] for x in remaining], [x[1] for x in remaining])) if remaining else None
                for method in METHODS:
                    found, _ = self.readout(value.scores, method) if value is not None else ([], [])
                    dropout.append(dict(query=q["name"], method=method, removed_hpo=removed,
                        status="input_dependence_not_invariance" if remaining else "not_evaluable_single_HPO", modules=len(found) if remaining else None))
        extra = ["edge_noise_mean_jaccard", "network_subsample_mean_jaccard", "stable_core_genes", "stable_core_gene_count", "passes_stability_gate", "passes_both_gates"]
        paths += [self.save("stability_matches", trials), self.save("module_registry", pd.DataFrame(registry, columns=list(base.columns)+extra)),
            self.save("phenotype_dropout", pd.DataFrame(dropout), readable=True)]
        self.count("full_graph_disturbances", 2*self.c["stability"]["runs_per_mode"], 2*self.c["stability"]["runs_per_mode"])
        self.complete("stability", paths, perturbed_affinity_rebuilt=True, predictions_shared_both_readouts=True)

    def explain(self) -> None:
        if self.done("explain"):
            return
        registry = self.read(self.proc/"module_registry.parquet")
        contributions, paths, audits = [], [], []
        for q in self.c["queries"]:
            name, b = q["name"], self.boundary(q["hpo_ids"], q["weights"])
            potential = self.read(self.proc/"potentials"/(name+".parquet")); score, trace = potential.score.to_numpy(float), potential.trajectory.to_numpy(float)
            for method in METHODS:
                part = registry.loc[registry["query"].eq(name) & registry.method.eq(method)]
                available = sorted({int(i) for xs in part.node_indices for i in xs if self.nodes.iloc[int(i)].node_type == "gene"})
                selected = sorted(available, key=lambda i: (-trace[i], i))[:self.c["explanations"]["nodes_per_method"]]
                for target in selected:
                    related = part.loc[part.gene_ids.map(lambda gs: self.nodes.iloc[target].node_id in gs)]
                    others = sorted({int(i) for xs in related.node_indices for i in xs if int(i) != target and self.nodes.iloc[int(i)].node_type == "gene"})
                    changed = typed_solve(delete_kernel_node(self.operator.kernel, target), b, np.zeros(len(self.nodes)), **self.c["solver"])
                    before, after = float(score[others].sum()), float(changed.scores[others].sum())
                    contributions.append(dict(query=name, method=method, gene_id=str(self.nodes.iloc[target].node_id),
                        finite_trajectory_support=float(trace[target]), support_mass_before=before, support_mass_after=after,
                        support_loss=before-after, validated_module=bool(related.passes_both_gates.any()), mass_redistributed=False, biological_causality=False))
                active = diags((score > 0).astype(float))
                found, audit = typed_paths((active@self.operator.kernel@active).tocsr(), b, selected,
                    continuation=self.c["solver"]["continuation"], maximum_edges=self.c["explanations"]["maximum_edges"])
                found["query"], found["method"] = name, method
                found["node_ids"] = [self.nodes.iloc[list(xs)].node_id.tolist() for xs in found.node_indices]
                audit["query"], audit["method"] = name, method; paths.append(found); audits.append(audit)
        files = [self.save("node_contributions", pd.DataFrame(contributions), readable=True), self.save("explanation_paths", pd.concat(paths, ignore_index=True)),
            self.save("explanation_path_audit", pd.concat(audits, ignore_index=True))]
        self.count("explanation_targets", len(contributions), sum(len(p) for p in paths), sum(len(a) for a in audits))
        self.complete("explain", files, posthoc_module_readout_not_propagation_internal_learning=True)

    def report(self) -> None:
        if self.done("report"):
            return
        modules, tests = self.read(self.proc/"module_registry.parquet"), self.read(self.proc/"phenotype_tests.parquet")
        quality = self.read(self.proc/"matching_qualification.parquet")
        equality = self.read(self.proc/"prediction_equality.parquet")
        decision = self.out/"decision.json"; new = modules.loc[modules.method.eq(METHODS[1])]
        write_json(decision, dict(default_changed=False, candidate_modules=len(new), stable_modules=int(new.passes_stability_gate.sum()),
            both_gate_modules=int(new.passes_both_gates.sum()), matching_all_qualified=bool(quality.passes_matching.all()),
            scores_exact=bool(equality.scores_exact.all()), trajectory_exact=bool(equality.trajectory_exact.all()),
            posthoc_readout_only=True, independent_studies_added=0, draft_complete=False, stop_parameter_search=True))
        functional = json.loads(self.input(self.c["reference_output"]+"/evaluate_complete.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, functional["outputs"])
        references = self.out/"unchanged_functional_result_references.json"
        write_json(references, dict(source=self.c["reference_output"]+"/evaluate_complete.json", outputs=functional["outputs"],
            score_identity_established=True, new_functional_evaluation=False, ranking_changed=False,
            attribution="reuse_only_C0_rows_not_N1_rows", no_new_independent_validation=True))
        lines = ["# 模块图与传播边权一致性：结果", "", "运行："+self.c["run_id"]+"。默认C0保持。", "",
            "两臂使用同一C0全节点分数和20轮轨迹；唯一改变是Leiden的基础边权：原始分子A，或C0实际对称亲和W。Top300基因/Top80通路、节点信号项、seed、resolution和5–150基因范围均相同。W不是非对称Q。", "",
            "每画像复用冻结的999个正式null与角色资格，但重新传播及两臂完整成模，以最大模块统计校正选择，再跨8项画像×方法及全部候选模块分别BH。匹配失败保留，跨语义族随机池只能探索性解释。", "",
            "| 画像 | 方法 | 候选 | 稳定 | 双门槛 | p | 画像q | 匹配合格 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for r in tests.itertuples(index=False):
            part = modules.loc[modules["query"].eq(r.query) & modules.method.eq(r.method)]
            lines.append(f"| {r.query} | {r.method} | {len(part)} | {int(part.passes_stability_gate.sum())} | {int(part.passes_both_gates.sum())} | {r.p_value:.6f} | {r.q_value:.6f} | {bool(r.matching_qualified)} |")
        lines += ["", "边噪声与15%删边各20轮完整重建C0算子、W、传播和两臂模块。稳定门槛为各模式平均Jaccard≥0.6、核心频率≥0.8、核心≥5基因；另须画像/模块q≤0.05和全部角色匹配合格。尺寸排除见module_size_audit；逐模块q、大小与核心见module_registry。", "",
            "全节点分数与轨迹精确复现旧C0，故基因排序和功能指标不变，不把模块差异称作AP提升。固定C0：Emmer 19,353基因/75阳性，AP=0.013378122958662968，Top500=9/75；Goedeke降低摄取19,322基因/314阳性，AP=0.01928291915216536，Top500=13/314。完整5研究13条件的C0行及哈希见unchanged_functional_result_references.json。", "",
            "真实边路径、轨迹与不重分配质量的删点仅解释模型支持；本试验仍为传播后模块读出，不是传播内机制学习，不新增独立功能、临床或因果验证。无双门槛模块则停止本支线，不扫描参数。", "",
            "复现：python scripts/run_cardio_affinity_modules.py --stage verify。Python3.11/CPU，路径清单相对仓库根；已封存目录只读。", ""]
        report = self.out/"report_zh.md"; report.write_text("\n".join(lines), encoding="utf-8")
        self.count("reported_profile_method_tests", len(tests), len(tests))
        self.complete("report", [report, decision, references])

    def seal(self) -> None:
        for stage in STAGES:
            if not self.done(stage):
                raise ValueError("Incomplete experiment stage "+stage)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(status="complete", run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), software=runtime_versions(), relative_paths_only=True,
            full_tests_recorded_by_parent_delivery=True, default_changed=False, new_independent_validation=False))
        self.verify()

    def run(self, stage: str = "all") -> None:
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify(); return
        if stage != "all" and stage not in STAGES:
            raise ValueError("Unknown affinity module stage")
        for name in STAGES:
            getattr(self, name)()
            if stage == name:
                return
        self.seal()
