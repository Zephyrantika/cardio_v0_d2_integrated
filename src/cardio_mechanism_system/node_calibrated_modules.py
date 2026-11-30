"""A finite, outcome-free test of node-specific penalties inside C0 diffusion."""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator, sparse_components
from cardio_mechanism_system.mechanism import MECHANISM_RELATIONS, perturb_relations
from cardio_mechanism_system.network_methods_cycle import NetworkMethodsCycle
from cardio_mechanism_system.public_background import empirical_upper_p
from cardio_mechanism_system.simplified import partition_potentials
from cardio_mechanism_system.statistics import benjamini_hochberg
from cardio_mechanism_system.task_evidence import task_boundary
from cardio_mechanism_system.typed_graph import delete_kernel_node, typed_paths, typed_solve

LOGGER = logging.getLogger(__name__)
METHODS = ("C0", "N1_node_calibrated")
ROLES = ("calibration", "development", "evaluation")
MATCH_COLUMNS = ("log_gene_degree", "log_ontology_degree", "log_direct_support", "depth", "direct_assertion_IC")


def process_memory() -> dict[str, int | None]:
    """Read process memory when psutil is present; absence is explicit."""
    try:
        import psutil
    except ImportError:
        return {"sampled_rss_bytes": None, "os_peak_working_set_bytes": None}
    information = psutil.Process().memory_info()
    return {"sampled_rss_bytes": int(information.rss),
        "os_peak_working_set_bytes": int(information.peak_wset) if hasattr(information, "peak_wset") else None}


def node_penalties(calibration: np.ndarray, molecular: np.ndarray, *, quantile: float = .95, factor: float = .1) -> np.ndarray:
    """Fit fixed penalties from calibration states, never from assay labels."""
    x = np.asarray(calibration, float)
    mask = np.asarray(molecular, bool)
    if (x.ndim != 2 or x.shape[1] < 3 or mask.shape != (x.shape[0],)
            or not np.isfinite(x).all() or (x < 0).any()
            or not 0 < quantile < 1 or not np.isfinite(factor) or factor < 0):
        raise ValueError("Invalid node-calibration states or settings")
    return np.quantile(x, quantile, axis=1) * factor * mask


def semantic_family_audit(nodes: pd.DataFrame, ontology: pd.DataFrame, queries: list[dict[str, Any]]) -> pd.DataFrame:
    """Coarse HPO families are kept intact across roles; ambiguity is audited.

    Families are direct children of Phenotypic abnormality. This conservative
    split excludes all observed families; it is NOT an exchangeable random-HPO
    population and all downstream tests must state that limitation.
    """
    children: dict[str, set[str]] = defaultdict(set)
    for row in ontology.itertuples(index=False):
        children[str(row.parent_hpo_id)].add(str(row.child_hpo_id))
    roots = sorted(children["HP:0000118"])
    memberships: dict[str, set[str]] = defaultdict(set)
    for root in roots:
        pending, seen = [root], set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            memberships[current].add(root)
            pending.extend(children[current])
    depth, pending = {"HP:0000118": 0}, deque(["HP:0000118"])
    while pending:
        parent = pending.popleft()
        for child in children[parent]:
            if child not in depth:
                depth[child] = depth[parent] + 1
                pending.append(child)
    actual = {h for q in queries for h in q["hpo_ids"]}
    blocked = {family for h in actual for family in memberships[h]}
    rows = []
    for row in nodes.loc[nodes.node_type.eq("phenotype")].itertuples(index=False):
        groups = sorted(memberships[str(row.node_id)])
        reason = ("unresolved_semantic_family" if not groups else "multiple_semantic_families" if len(groups) > 1
                  else "observed_semantic_family" if groups[0] in blocked else "eligible_family")
        rows.append(dict(node_index=int(row.node_index), hpo_id=str(row.node_id), semantic_families=groups,
            semantic_family=groups[0] if len(groups) == 1 else "", depth=depth.get(str(row.node_id), -1),
            eligibility_reason=reason, observed=str(row.node_id) in actual))
    return pd.DataFrame(rows)


def assign_family_roles(frame: pd.DataFrame, *, counts: dict[str, int], seed: int) -> pd.DataFrame:
    """Balance whole semantic families without splitting sibling families."""
    if set(counts) != set(ROLES) or any(v < 1 for v in counts.values()):
        raise ValueError("All three positive role budgets are required")
    rng = np.random.default_rng(seed)
    sizes = frame.loc[frame.eligibility_reason.eq("eligible_family") & frame.direct_gene_degree.gt(0)].groupby("semantic_family").size()
    tie = {family: float(rng.random()) for family in sorted(sizes.index)}
    ordered = sorted(sizes.index, key=lambda family: (-int(sizes[family]), tie[family], family))
    assigned = {role: 0 for role in ROLES}
    roles = {}
    for family in ordered:
        role = min(ROLES, key=lambda r: (assigned[r] / counts[r], -counts[r], r))
        roles[family] = role
        assigned[role] += int(sizes[family])
    result = frame.copy()
    result["role"] = result.semantic_family.map(roles).fillna("excluded")
    result.loc[~result.eligibility_reason.eq("eligible_family"), "role"] = "excluded"
    result.loc[result.direct_gene_degree.le(0) & result.role.ne("excluded"), "eligibility_reason"] = "no_direct_gene_support"
    result.loc[result.direct_gene_degree.le(0), "role"] = "excluded"
    for role in ROLES:
        if int(result.role.eq(role).sum()) < counts[role]:
            raise ValueError("Insufficient semantic-family-separated candidates for " + role)
    return result


def matched_profiles(features: pd.DataFrame, queries: list[dict[str, Any]], *, counts: dict[str, int], seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample unique profiles from nearest role-specific candidates.

    Whole-family role assignment ensures term and family separation. Matching
    uses graph-only support and background-assertion IC, not assay outcomes.
    """
    axes = features[list(MATCH_COLUMNS)].to_numpy(float)
    scale = axes.std(axis=0)
    scale[scale < 1e-12] = 1.
    index = features.set_index("hpo_id", drop=False)
    profiles, distances = [], []
    rng = np.random.default_rng(seed)
    for query in queries:
        for role in ROLES:
            allowed = features.loc[features.role.eq(role)].copy()
            candidates = {}
            for slot, original in enumerate(query["hpo_ids"]):
                target = index.loc[original, list(MATCH_COLUMNS)].to_numpy(float)
                delta = (allowed[list(MATCH_COLUMNS)].to_numpy(float) - target) / scale
                part = allowed[["hpo_id", "semantic_family", *MATCH_COLUMNS]].copy()
                part["distance"] = np.linalg.norm(delta, axis=1)
                part["max_standardized_difference"] = np.max(np.abs(delta), axis=1)
                for j, column in enumerate(MATCH_COLUMNS):
                    part[column + "_difference_sd"] = delta[:, j]
                part = part.sort_values(["distance", "hpo_id"], kind="stable").reset_index(drop=True)
                # Wide enough to draw unique single-HPO profiles without replacing
                # draws; joint profiles draw from the same outcome-free pool.
                part = part.head(max(counts[role], min(len(part), 2 * counts[role])))
                candidates[slot] = part
                audit = part.copy()
                audit["query"], audit["role"], audit["slot"], audit["target_hpo"] = query["name"], role, slot, original
                distances.append(audit)
            seen: set[tuple[str, ...]] = set()
            attempts = 0
            while len(seen) < counts[role]:
                attempts += 1
                if attempts > counts[role] * 100:
                    raise ValueError("Unable to sample unique matched profiles")
                chosen = [part.iloc[int(rng.integers(len(part)))] for part in candidates.values()]
                terms = tuple(str(row.hpo_id) for row in chosen)
                if len(set(terms)) != len(terms) or terms in seen:
                    continue
                seen.add(terms)
                profiles.append(dict(query=query["name"], role=role, draw=len(seen)-1, hpo_ids=list(terms),
                    weights=query["weights"], semantic_families=[str(r.semantic_family) for r in chosen],
                    maximum_distance=max(float(r.distance) for r in chosen),
                    maximum_standardized_difference=max(float(r.max_standardized_difference) for r in chosen)))
    result = pd.DataFrame(profiles)
    families = {role: {v for xs in result.loc[result.role.eq(role), "semantic_families"] for v in xs} for role in ROLES}
    if any(families[a] & families[b] for i, a in enumerate(ROLES) for b in ROLES[i+1:]):
        raise ValueError("Semantic family crosses calibration/development/evaluation roles")
    return result, pd.concat(distances, ignore_index=True)


class NodeCalibratedCycle(NetworkMethodsCycle):
    """One resumable experiment; sealed runs are read-only and CPU-portable."""

    def __init__(self, root: Path, config: Path) -> None:
        super().__init__(root, config)
        self.nodes, self.relations, self.settings = self.graph()
        self.genes = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        self.molecular = self.nodes.node_type.isin(["gene", "pathway"]).to_numpy()
        self.operator = JointOperator.from_relations(self.relations, self.settings["relation_budget"])
        self.adjacency = sum((self.relations[r] for r in MECHANISM_RELATIONS), csr_matrix(self.operator.kernel.shape))

    def boundary(self, terms: list[str], weights: list[float]) -> np.ndarray:
        """Use the original canonical, normalized task boundary."""
        return task_boundary(self.nodes, terms, weights)

    def penalty(self, query: str, method: str) -> np.ndarray:
        """Thresholds are immutable after calibration, including under deletion."""
        if method == "C0":
            return np.zeros(len(self.nodes))
        return self.read(self.proc/"thresholds"/(query+".parquet")).penalty.to_numpy(float)

    def readout(self, scores: np.ndarray, method: str, graph: dict[str, csr_matrix] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """C0 retains Leiden; N1 reads all positive-state components directly."""
        relations = self.relations if graph is None else graph
        if method == "C0":
            found = partition_potentials(scores, relations, self.nodes, self.settings["modules"], seed=self.c["seed"])
            found["module_statistic"] = [float(scores[self.nodes.loc[self.nodes.node_type.eq("gene") & self.nodes.node_id.isin(gs), "node_index"].to_numpy(int)].sum()/np.sqrt(len(gs))) for gs in found.gene_ids]
            found["eligible"], found["reason"] = True, "eligible_Leiden_comparator"
            return found, found.copy()
        adjacency = self.adjacency if graph is None else sum((relations[r] for r in MECHANISM_RELATIONS), csr_matrix(self.operator.kernel.shape))
        return sparse_components(scores, adjacency, self.nodes, **self.c["modules"])

    def freeze(self) -> None:
        if self.done("freeze"):
            return
        for path in (self.config_path, self.c["plan"], self.c["task_config"], "AGENTS.md",
                "src/cardio_mechanism_system/node_calibrated_modules.py", "scripts/run_cardio_node_calibrated_modules.py",
                "tests/cardio_system/test_node_calibrated_modules.py", "src/cardio_mechanism_system/typed_graph.py",
                "src/cardio_mechanism_system/network_methods_cycle.py", "src/cardio_mechanism_system/context_effect_cycle.py",
                "src/cardio_mechanism_system/joint_model.py", "src/cardio_mechanism_system/simplified.py"):
            self.input(path)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        for key in ("inputs", "outputs"):
            verify_hashes(self.root, parent[key])
            self.inputs.update(parent[key])
        p = self.out/"protocol_frozen.json"
        write_json(p, dict(config=self.c, methods=METHODS, frozen_utc=datetime.now(timezone.utc).isoformat(),
            functional_labels_used=False, parameter_search=False, previous_endpoints_exposed=True,
            new_independent_validation=False, default_changed=False))
        self.count("frozen_methods", len(METHODS), len(METHODS))
        self.complete("freeze", [p])

    def prepare(self) -> None:
        if self.done("prepare"):
            return
        ontology = self.read(self.c["ontology"])
        features = semantic_family_audit(self.nodes, ontology, self.c["queries"])
        ix = features.node_index.to_numpy(int)
        features["direct_gene_degree"] = self.relations["hpo_gene"].getnnz(axis=1)[ix]
        features["log_gene_degree"] = np.log1p(features.direct_gene_degree)
        features["log_ontology_degree"] = np.log1p(self.relations["hpo_hpo"].getnnz(axis=1)[ix])
        features["log_direct_support"] = np.log1p(np.asarray(self.relations["hpo_gene"].sum(axis=1)).ravel()[ix])
        assertions = self.read(self.c["phenotype_assertions"])
        allowed = set(self.read(self.c["allowed_diseases"]).disease_id.astype(str))
        assertions = assertions.loc[assertions.disease_id.isin(allowed)]
        frequency = assertions.groupby("hpo_id").disease_id.nunique()
        features["direct_assertion_IC"] = -np.log((features.hpo_id.map(frequency).fillna(0)+1)/(len(allowed)+1))
        features = assign_family_roles(features, counts=self.c["pool_counts"], seed=self.c["seed"])
        pools, matching = matched_profiles(features, self.c["queries"], counts=self.c["pool_counts"], seed=self.c["seed"]+1)
        quality = []
        for (query, role), part in pools.groupby(["query", "role"], sort=False):
            within = float(part.maximum_standardized_difference.le(self.c["matching"]["maximum_component_sd"]).mean())
            median = float(part.maximum_distance.median())
            quality.append(dict(query=query, role=role, profiles=len(part), fraction_within_component_limit=within,
                median_distance=median, passes_matching=within >= self.c["matching"]["minimum_fraction_within"] and median <= self.c["matching"]["maximum_median_distance"],
                limitation="whole_observed_metabolic_family_excluded_cross_family_null_not_perfect_exchangeability"))
        paths = [self.save("semantic_family_audit", features), self.save("matched_profiles", pools),
            self.save("matching_candidates", matching), self.save("matching_qualification", pd.DataFrame(quality), readable=True)]
        self.count("semantic_HPO_qualification", len(features), int(features.role.ne("excluded").sum()), int(features.eligibility_reason.eq("unresolved_semantic_family").sum()))
        self.count("generated_matched_profiles", len(features), len(pools))
        self.complete("prepare", paths, semantic_family_roles_disjoint=True, functional_labels_used=False)

    def calibrate(self) -> None:
        if self.done("calibrate"):
            return
        pools = self.read(self.proc/"matched_profiles.parquet")
        records, paths = [], []
        for q in self.c["queries"]:
            part = pools.loc[pools["query"].eq(q["name"]) & pools.role.eq("calibration")]
            chunks = []
            for start in range(0, len(part), self.c["batch_size"]):
                subset = part.iloc[start:start+self.c["batch_size"]]
                boundary = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights)) for r in subset.itertuples()])
                began = time.perf_counter()
                value = typed_solve(self.operator.kernel, boundary, np.zeros(len(self.nodes)), **self.c["solver"])
                chunks.append(value.scores)
                records.append(dict(query=q["name"], start=start, count=len(subset), seconds=time.perf_counter()-began,
                    maximum_residual=value.diagnostics["fixed_point_max_residual"], boundary_error=value.diagnostics["boundary_error"], **process_memory()))
                LOGGER.info("node_calibration query=%s completed=%d/%d", q["name"], min(start+self.c["batch_size"], len(part)), len(part))
            values = np.column_stack(chunks)
            tau = node_penalties(values, self.molecular, **self.c["penalty"])
            paths.append(self.save("thresholds/"+q["name"], pd.DataFrame(dict(node_index=self.nodes.node_index, penalty=tau,
                calibration_positive_draws=(values>0).sum(axis=1), observed_labels_used=False))))
            self.count(q["name"]+"_calibration_draws", len(part), values.shape[1])
        paths.append(self.save("calibration_timing", pd.DataFrame(records), readable=True))
        self.complete("calibrate", paths, node_thresholds_fitted_once=True)

    def budget(self) -> None:
        """Time actual fixed-method development batches before final nulls."""
        if self.done("budget"):
            return
        pools = self.read(self.proc/"matched_profiles.parquet")
        rows = []
        for query in self.c["queries"]:
            name = query["name"]
            part = pools.loc[pools["query"].eq(name) & pools.role.eq("development")].head(4)
            boundary = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights)) for r in part.itertuples()])
            for method in METHODS:
                began = time.perf_counter()
                value = typed_solve(self.operator.kernel, boundary, self.penalty(name, method), **self.c["solver"])
                for i in range(len(part)):
                    self.readout(value.scores[:, i], method)
                rows.append(dict(query=name, method=method, profiles=len(part), elapsed_seconds=time.perf_counter()-began,
                    **process_memory()))
        timing = pd.DataFrame(rows)
        estimate = float(sum(r.elapsed_seconds/r.profiles*self.c["pool_counts"]["evaluation"] for r in timing.itertuples()))
        p = self.out/"compute_budget_frozen.json"
        write_json(p, dict(final_null_profiles_per_query=self.c["pool_counts"]["evaluation"], final_null_method_runs=self.c["pool_counts"]["evaluation"]*len(METHODS)*len(self.c["queries"]),
            estimated_final_null_seconds=estimate, pilot_profiles=4, threads=1, workers=1, batch_size=self.c["batch_size"],
            formula="sum(per_profile_pilot_seconds*999)_for_8_query_method_pairs", measured_under_current_host_load=True,
            peak_memory=process_memory(), formal_null_count_changed=False, method_parameters_selected=False))
        self.count("pilot_profiles", int(timing.profiles.sum()), int(timing.profiles.sum()))
        self.complete("budget", [self.save("pilot_timing", timing, readable=True), p])

    def predict(self) -> None:
        if self.done("predict"):
            return
        scores, modules, audits, diagnostics, paths = [], [], [], [], []
        for q in self.c["queries"]:
            name, boundary = q["name"], self.boundary(q["hpo_ids"], q["weights"])
            for method in METHODS:
                began = time.perf_counter()
                value = typed_solve(self.operator.kernel, boundary, self.penalty(name, method), **self.c["solver"])
                if method == "C0" and name in {x["name"] for x in self.t["queries"]}:
                    original = self.read(self.t["processed"]+"/node_scores/"+name+".parquet")
                    if not np.array_equal(value.scores, original.B_C0_score.to_numpy(float)):
                        raise ValueError("C0 reference differs")
                found, audit = self.readout(value.scores, method)
                for frame in (found, audit):
                    frame["query"], frame["method"] = name, method
                    frame["module_key"] = [name+"|"+method+"|"+m for m in frame.module_id]
                modules.append(found); audits.append(audit)
                scores.append(pd.DataFrame(dict(query=name, method=method, gene_id=self.nodes.iloc[self.genes].node_id.to_numpy(), score=value.scores[self.genes])))
                paths.append(self.save("potentials/"+name+"/"+method, pd.DataFrame(dict(node_index=self.nodes.node_index, score=value.scores, trajectory=value.trajectory))))
                diagnostics.append(dict(query=name, method=method, active_genes=int((value.scores[self.genes]>0).sum()), modules=len(found),
                    seconds=time.perf_counter()-began, **value.diagnostics))
                LOGGER.info("node_prediction query=%s method=%s modules=%d", name, method, len(found))
        paths += [self.save("gene_scores", pd.concat(scores, ignore_index=True)), self.save("modules", pd.concat(modules, ignore_index=True)),
            self.save("all_component_decisions", pd.concat(audits, ignore_index=True)), self.save("solver_diagnostics", pd.DataFrame(diagnostics), readable=True)]
        p = self.out/"predictions_frozen.json"
        write_json(p, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths), functional_labels_read=False))
        self.count("full_candidate_predictions", len(self.genes), sum(len(f) for f in scores))
        self.complete("predict", [*paths, p])

    def nulls(self) -> None:
        if self.done("nulls"):
            return
        pools = self.read(self.proc/"matched_profiles.parquet")
        paths, frames = [], []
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
                        frames.append(pd.read_parquet(cache)); paths += [cache, receipt]
                        continue
                    subset = part.iloc[start:start+self.c["batch_size"]]
                    boundary = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights)) for r in subset.itertuples()])
                    rows = []
                    for method in METHODS:
                        began = time.perf_counter()
                        values = typed_solve(self.operator.kernel, boundary, self.penalty(name, method), **self.c["solver"])
                        for j, row in enumerate(subset.itertuples()):
                            found, _ = self.readout(values.scores[:, j], method)
                            rows.append(dict(query=name, role=role, method=method, draw=int(row.draw), modules=len(found),
                                maximum_statistic=max(0., float(found.module_statistic.max())) if len(found) else 0.,
                                active_genes=int((values.scores[self.genes, j]>0).sum()), residual=values.diagnostics["fixed_point_max_residual"],
                                batch_seconds=time.perf_counter()-began))
                    frame = pd.DataFrame(rows)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    frame.to_parquet(cache, index=False)
                    write_json(receipt, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, [cache])))
                    paths += [cache, receipt]; frames.append(frame)
                    LOGGER.info("node_null query=%s role=%s completed=%d/%d", name, role, min(start+self.c["batch_size"], len(part)), len(part))
        null = pd.concat(frames, ignore_index=True)
        observed = self.read(self.proc/"modules.parquet")
        qualification = self.read(self.proc/"matching_qualification.parquet")
        tests, registries = [], []
        for q in self.c["queries"]:
            name = q["name"]
            qualified = bool(qualification.loc[qualification["query"].eq(name)].passes_matching.all())
            for method in METHODS:
                values = null.loc[null["query"].eq(name) & null.method.eq(method) & null.role.eq("evaluation"), "maximum_statistic"].to_numpy(float)
                if len(values) != self.c["pool_counts"]["evaluation"]:
                    raise ValueError("Incomplete final-null family")
                found = observed.loc[observed["query"].eq(name) & observed.method.eq(method)].copy()
                statistic = max(0., float(found.module_statistic.max())) if len(found) else 0.
                tests.append(dict(query=name, method=method, modules=len(found), p_value=empirical_upper_p(statistic, values),
                    observed_maximum=statistic, matching_qualified=qualified, exploratory=True))
                found["selection_adjusted_p"] = [empirical_upper_p(v, values) for v in found.module_statistic]
                found["matching_qualified"] = qualified
                registries.append(found)
        tests_frame = pd.DataFrame(tests)
        tests_frame["q_value"] = benjamini_hochberg(tests_frame.p_value.to_numpy())
        registry = pd.concat(registries, ignore_index=True)
        registry["module_q"] = benjamini_hochberg(registry.selection_adjusted_p.to_numpy()) if len(registry) else np.array([], float)
        registry = registry.merge(tests_frame[["query", "method", "q_value"]].rename(columns={"q_value":"profile_q"}), on=["query", "method"], validate="many_to_one")
        registry["passes_phenotype_gate"] = registry.module_q.le(.05) & registry.profile_q.le(.05) & registry.matching_qualified
        paths += [self.save("matched_nulls", null), self.save("phenotype_tests", tests_frame, readable=True), self.save("tested_modules", registry)]
        self.count("complete_final_null_runs", self.c["pool_counts"]["evaluation"]*len(self.c["queries"])*len(METHODS), int(null.role.eq("evaluation").sum()))
        self.complete("nulls", paths, complete_reselection=True, development_not_used_for_parameter_search=True)

    def stability(self) -> None:
        if self.done("stability"):
            return
        base = self.read(self.proc/"tested_modules.parquet")
        paths, frames = [], []
        for mode_number, mode in enumerate(("edge_noise", "network_subsample")):
            for run in range(self.c["stability"]["runs_per_mode"]):
                cache = self.proc/"stability_batches"/(mode+"_"+str(run)+".parquet")
                receipt = cache.with_suffix(".json")
                if receipt.exists():
                    old = json.loads(receipt.read_text(encoding="utf-8"))
                    verify_hashes(self.root, old["inputs"]); verify_hashes(self.root, old["outputs"])
                    frames.append(pd.read_parquet(cache)); paths += [cache, receipt]
                    continue
                rng = np.random.default_rng(self.c["seed"]+1000*mode_number+run)
                graph = perturb_relations(self.relations, rng, mode=mode, drop_fraction=self.c["stability"]["drop_fraction"], noise_sigma=self.c["stability"]["edge_noise_sigma"])
                kernel = JointOperator.from_relations(graph, self.settings["relation_budget"]).kernel
                rows = []
                for q in self.c["queries"]:
                    name, boundary = q["name"], self.boundary(q["hpo_ids"], q["weights"])
                    for method in METHODS:
                        value = typed_solve(kernel, boundary, self.penalty(name, method), **self.c["solver"])
                        found, _ = self.readout(value.scores, method, graph)
                        choices = [set(v) for v in found.gene_ids]
                        for row in base.loc[base["query"].eq(name) & base.method.eq(method)].itertuples(index=False):
                            original = set(row.gene_ids)
                            overlaps = [len(original & current)/len(original | current) for current in choices]
                            best = int(np.argmax(overlaps)) if overlaps else None
                            rows.append(dict(module_key=row.module_key, query=name, method=method, mode=mode, run=run,
                                jaccard=float(overlaps[best]) if best is not None else 0., matched_gene_ids=sorted(choices[best], key=int) if best is not None else []))
                frame = pd.DataFrame(rows, columns=["module_key", "query", "method", "mode", "run", "jaccard", "matched_gene_ids"])
                cache.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(cache, index=False)
                write_json(receipt, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, [cache])))
                frames.append(frame); paths += [cache, receipt]
                LOGGER.info("node_stability mode=%s run=%d/%d", mode, run+1, self.c["stability"]["runs_per_mode"])
        trials = pd.concat(frames, ignore_index=True)
        registry = []
        for row in base.to_dict("records"):
            part = trials.loc[trials.module_key.eq(row["module_key"])]
            core, passed = set(row["gene_ids"]), True
            for mode in ("edge_noise", "network_subsample"):
                group = part.loc[part["mode"].eq(mode)]
                mean = float(group.jaccard.mean()) if len(group) else 0.
                row[mode+"_mean_jaccard"] = mean
                core &= {g for g in row["gene_ids"] if len(group) and sum(g in set(xs) for xs in group.matched_gene_ids)/len(group) >= self.c["stability"]["core_frequency"]}
                passed &= len(group) == self.c["stability"]["runs_per_mode"] and mean >= self.c["stability"]["minimum_mean_jaccard"]
            row["stable_core_genes"] = sorted(core, key=int)
            row["passes_stability_gate"] = bool(passed and len(core) >= self.c["modules"]["minimum_genes"])
            row["passes_both_gates"] = bool(row["passes_stability_gate"] and row["passes_phenotype_gate"])
            registry.append(row)
        dropout = []
        for q in self.c["queries"]:
            for removed in q["hpo_ids"]:
                remaining = [(h, w) for h, w in zip(q["hpo_ids"], q["weights"], strict=True) if h != removed]
                for method in METHODS:
                    if not remaining:
                        dropout.append(dict(query=q["name"], method=method, removed_hpo=removed, status="not_evaluable_single_HPO", modules=None))
                        continue
                    b = self.boundary([v[0] for v in remaining], [v[1] for v in remaining])
                    value = typed_solve(self.operator.kernel, b, self.penalty(q["name"], method), **self.c["solver"])
                    found, _ = self.readout(value.scores, method)
                    dropout.append(dict(query=q["name"], method=method, removed_hpo=removed, status="input_dependence_not_invariance", modules=len(found)))
        columns = list(base.columns)+["edge_noise_mean_jaccard", "network_subsample_mean_jaccard", "stable_core_genes", "passes_stability_gate", "passes_both_gates"]
        paths += [self.save("stability_matches", trials), self.save("module_registry", pd.DataFrame(registry, columns=columns)), self.save("phenotype_dropout", pd.DataFrame(dropout), readable=True)]
        self.count("complete_graph_disturbances", 2*self.c["stability"]["runs_per_mode"]*len(METHODS)*len(self.c["queries"]), 2*self.c["stability"]["runs_per_mode"]*len(METHODS)*len(self.c["queries"]))
        self.complete("stability", paths, thresholds_not_refitted=True)

    def explain(self) -> None:
        if self.done("explain"):
            return
        registry = self.read(self.proc/"module_registry.parquet")
        contributions, path_frames, audits = [], [], []
        for q in self.c["queries"]:
            name, boundary = q["name"], self.boundary(q["hpo_ids"], q["weights"])
            for method in METHODS:
                part = registry.loc[registry["query"].eq(name) & registry.method.eq(method)]
                potential = self.read(self.proc/"potentials"/name/(method+".parquet"))
                score, trace = potential.score.to_numpy(float), potential.trajectory.to_numpy(float)
                available = sorted({int(i) for xs in part.node_indices for i in xs if self.nodes.iloc[int(i)].node_type == "gene"})
                if not available:
                    available = [int(i) for i in self.genes if score[i] > 0]
                selected = sorted(available, key=lambda i: (-trace[i], i))[:self.c["explanations"]["nodes_per_method"]]
                for target in selected:
                    related = part.loc[part.gene_ids.map(lambda gs: self.nodes.iloc[target].node_id in gs)]
                    others = sorted({int(i) for xs in related.node_indices for i in xs if int(i) != target and self.nodes.iloc[int(i)].node_type == "gene"})
                    if not others:
                        others = [int(i) for i in sorted(self.genes, key=lambda i: (-score[i], i))[:100] if int(i) != target and score[i] > 0]
                    changed = typed_solve(delete_kernel_node(self.operator.kernel, target), boundary, self.penalty(name, method), **self.c["solver"])
                    before, after = float(score[others].sum()), float(changed.scores[others].sum())
                    contributions.append(dict(query=name, method=method, gene_id=str(self.nodes.iloc[target].node_id), finite_trajectory_support=float(trace[target]),
                        support_mass_before=before, support_mass_after=after, support_loss=before-after,
                        validated_module=bool(related.passes_both_gates.any()), mass_redistributed=False, biological_causality=False))
                active = diags((score>0).astype(float))
                found, audit = typed_paths((active@self.operator.kernel@active).tocsr(), boundary, selected, continuation=self.c["solver"]["continuation"], maximum_edges=self.c["explanations"]["maximum_edges"])
                found["query"], found["method"] = name, method
                found["node_ids"] = [self.nodes.iloc[list(xs)].node_id.tolist() for xs in found.node_indices]
                audit["query"], audit["method"] = name, method
                path_frames.append(found); audits.append(audit)
        paths = [self.save("node_contributions", pd.DataFrame(contributions), readable=True), self.save("explanation_paths", pd.concat(path_frames, ignore_index=True)), self.save("explanation_path_audit", pd.concat(audits, ignore_index=True))]
        self.count("explanation_targets", len(contributions), sum(len(f) for f in path_frames), sum(len(f) for f in audits))
        self.complete("explain", paths)

    def evaluate(self) -> None:
        for stage in ("predict", "nulls", "stability", "explain"):
            if not self.done(stage):
                raise ValueError("Prediction and mechanism must finish before label evaluation")
        super().evaluate()

    def report(self) -> None:
        if self.done("report"):
            return
        metrics = self.read(self.proc/"primary_metrics.parquet")
        modules = self.read(self.proc/"module_registry.parquet")
        tests = self.read(self.proc/"phenotype_tests.parquet")
        quality = self.read(self.proc/"matching_qualification.parquet")
        solvers = self.read(self.proc/"solver_diagnostics.parquet")
        receipt = self.out/"decision.json"
        new = modules.loc[modules.method.eq(METHODS[1])]
        write_json(receipt, dict(default_changed=False, candidate_modules=len(new), stable_modules=int(new.passes_stability_gate.sum()),
            both_gate_modules=int(new.passes_both_gates.sum()), matching_all_qualified=bool(quality.passes_matching.all()),
            null_scope="exploratory_cross_semantic_family_not_independent_confirmation", independent_studies_added=0,
            stop_threshold_search=True, causal_biology_demonstrated=False, draft_complete=False))
        lines = ["# 逐节点背景抑制：真实实验结果", "", "运行："+self.c["run_id"]+"。原C0默认保持；本试验无功能标签拟合。", "",
            "128组匹配HPO校准、逐节点95%稳态分位数×0.1，每轮x=max(0.7Kx−tau,0)，每轮重新固定输入HPO边界；K为原C0核。N1模块从正状态分量直接读出，不做Top-k截断或后验切块。", "",
            "## 资格与限制", "", "按Phenotypic abnormality直接子类划分完整语义族；多重族、未解析族及整个实际代谢族逐条排除并审计。校准、诊断开发、最终null的术语与粗语义族互不交叉。因为角色来自不同语义域，即使度、深度、支持量、IC匹配通过，也只能作探索性检验，不能视为完美可交换或独立生物确认。匹配不合格时不得升级模块。", "",
            "development的16组画像只作数值诊断，没有据此选择参数；每画像999正式null都重新传播和成模，以最大模块统计校正选择，再跨8项画像×方法BH；全部候选模块另行BH。", "",
            "| 画像 | 方法 | 活跃基因 | 模块 | 残差 |", "| --- | --- | ---: | ---: | ---: |"]
        for r in solvers.itertuples(index=False):
            lines.append(f"| {r.query} | {r.method} | {r.active_genes} | {r.modules} | {r.fixed_point_max_residual:.3g} |")
        lines += ["", "## 完整实测总体主终点", "", "| 终点 | 方法 | 基因 | 阳性 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in metrics.itertuples(index=False):
            lines.append(f"| {r.assay}/{r.direction} | {r.method} | {r.measured_genes} | {r.assay_hits} | {r.AP:.8f} | {r.top10_hits} | {r.top20_hits} | {r.top100_hits} | {r.top500_hits} | {r.recall_at_500:.6f} |")
        lines += ["", "完整两输入/13条件/方向及去除跨研究已知命中敏感性见functional_metrics.csv，连续终点见continuous_metrics.csv；AP与区间是已暴露研究中的描述结果，不是新的独立泛化验证。", "",
            "## 模块验收", "", "| 画像 | 方法 | 候选 | 结构稳定 | 双门槛 | q |", "| --- | --- | ---: | ---: | ---: | ---: |"]
        for r in tests.itertuples(index=False):
            part = modules.loc[modules["query"].eq(r.query) & modules.method.eq(r.method)]
            lines.append(f"| {r.query} | {r.method} | {len(part)} | {int(part.passes_stability_gate.sum())} | {int(part.passes_both_gates.sum())} | {r.q_value:.6f} |")
        lines += ["", "边权噪声和15%删边各20轮，完整重建算子、传播、成模；逐节点阈值不重拟合。平均Jaccard≥0.6、两模式核心保留频率≥0.8、核心至少5基因，并且模块/画像q≤0.05及匹配合格才计双门槛。单HPO删减无剩余输入记不可评价；联合删减是输入依赖检查。", "",
            "无双门槛模块则按预定条件停止，不扫描阈值。真实边路径、有限数值轨迹和不重分配质量的删点只说明模型支持，不是因果生物机制。未新增患者、IVUS或未暴露研究；本试验不能宣称完成draft。", "",
            "## 复现", "", "python scripts/run_cardio_node_calibrated_modules.py --stage verify；Python3.11/CPU，复制相对路径清单并重建环境。已封存目录只读；新试验必须使用新run_id。", ""]
        path = self.out/"report_zh.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        self.count("reported_primary_rows", len(metrics), len(metrics))
        self.complete("report", [path, receipt])

    def seal(self) -> None:
        for stage in ("freeze", "prepare", "calibrate", "budget", "predict", "nulls", "stability", "explain", "evaluate", "report"):
            if not self.done(stage):
                raise ValueError("Incomplete experiment stage " + stage)
        paths = [p for directory in (self.proc, self.out) for p in directory.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(status="complete", run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), software=runtime_versions(), relative_paths_only=True,
            full_tests_recorded_by_parent_delivery=True, default_changed=False, new_independent_validation=False))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Resume verified batches and never mutate completed experiments."""
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify(); return
        actions = dict(freeze=self.freeze, prepare=self.prepare, calibrate=self.calibrate, budget=self.budget, predict=self.predict,
            nulls=self.nulls, stability=self.stability, explain=self.explain, evaluate=self.evaluate, report=self.report)
        if stage != "all" and stage not in actions:
            raise ValueError("Unknown stage " + stage)
        for name, action in actions.items():
            action()
            if stage == name:
                return
        self.seal()
