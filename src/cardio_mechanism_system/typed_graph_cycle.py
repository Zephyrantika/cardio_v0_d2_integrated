"""Frozen graph-construction ablations plus a draft-aligned mechanism cycle."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz, save_npz

from cardio_mechanism_system.graph_audit import effective_relation_mass
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS, relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator, sparse_components
from cardio_mechanism_system.mechanism import MECHANISM_RELATIONS, perturb_relations
from cardio_mechanism_system.network_methods_cycle import NetworkMethodsCycle
from cardio_mechanism_system.public_background import assert_pool_separation, empirical_upper_p
from cardio_mechanism_system.simplified import partition_potentials
from cardio_mechanism_system.statistics import benjamini_hochberg
from cardio_mechanism_system.task_evidence import task_boundary
from cardio_mechanism_system.typed_graph import (
    METHODS, PRIMARY, delete_kernel_node, specific_memberships, typed_operator, typed_paths, typed_solve,
)

LOGGER = logging.getLogger(__name__)


class TypedGraphCycle(NetworkMethodsCycle):
    """Separate graph interventions and carry them through module validation."""

    def __init__(self, root: Path, config: Path) -> None:
        super().__init__(root, config)
        self.nodes, self.relations, self.settings = self.graph()
        self.genes = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        self.molecular = self.nodes.node_type.isin(["gene", "pathway"]).to_numpy()
        self.pools = {q["name"]:self.read(self.c["pool_dir"]+"/"+q["name"]+".parquet") for q in self.c["queries"]}
        self._kernels: dict[str, csr_matrix] = {}
        self._specific: csr_matrix | None = None
        self._thresholds: dict[str, float] | None = None

    def variant(self, method: str, graph: dict[str, csr_matrix] | None = None) -> dict[str, csr_matrix]:
        """Apply one frozen membership mask to original or shared disturbed data."""
        g = dict(self.relations if graph is None else graph)
        if method in {"T2_specific", "T3_active"}:
            if self._specific is None:
                self._specific = load_npz(self.input(self.proc/"specific_membership_mask.npz")).tocsr()
            g["gene_pathway"] = g["gene_pathway"].multiply(self._specific).tocsr()
            g["gene_pathway"].eliminate_zeros()
            g["pathway_gene"] = g["gene_pathway"].T.tocsr()
        return g

    def kernel(self, method: str, graph: dict[str, csr_matrix] | None = None) -> csr_matrix:
        """Return receiving entries; transpose is computational flow direction."""
        if graph is None and method in self._kernels:
            return self._kernels[method]
        g = self.variant(method, graph)
        if method=="C0":
            k = JointOperator.from_relations(g, self.settings["relation_budget"]).kernel
        else:
            k, _ = typed_operator(g, self.settings["relation_budget"], block_feedback=method!="T0_typed")
        if graph is None:
            self._kernels[method] = k
        return k

    def boundary(self, hpos: list[str], weights: list[float]) -> np.ndarray:
        """Use the same HPO identity and positive normalized boundary contract."""
        return task_boundary(self.nodes, hpos, weights)

    def penalty(self, query: str, method: str) -> np.ndarray:
        """Only the active-set arm subtracts a calibration-only fixed threshold."""
        tau = 0.
        if method=="T3_active":
            if self._thresholds is None:
                thresholds = self.read(self.proc/"thresholds.parquet")
                self._thresholds = dict(zip(thresholds["query"], thresholds.tau, strict=True))
            tau = float(self._thresholds[query])
        return self.molecular.astype(float)*tau

    def readout(
        self, scores: np.ndarray, method: str, graph: dict[str, csr_matrix] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Active components are read out without top-k or a second clustering."""
        g = self.variant(method, graph)
        if method=="T3_active":
            molecular = sum((g[r] for r in MECHANISM_RELATIONS), csr_matrix((len(self.nodes), len(self.nodes))))
            result, audit = sparse_components(scores, molecular, self.nodes, **self.c["modules"])
        else:
            result = partition_potentials(scores, g, self.nodes, self.settings["modules"], seed=self.c["seed"])
            result["module_statistic"] = [float(scores[self.nodes.loc[self.nodes.node_type.eq("gene")&self.nodes.node_id.isin(members), "node_index"].to_numpy(int)].sum()/np.sqrt(len(members))) for members in result.gene_ids]
            result["eligible"], result["reason"] = True, "eligible_Leiden_comparator"
            audit = result.copy()
        return result, audit

    def freeze(self) -> None:
        """Freeze exact source bytes and outcome-independent method parameters."""
        if self.done("freeze"):
            return
        for p in [self.config_path, self.c["plan"], self.c["task_config"], "AGENTS.md", "CARDIO_TYPED_GRAPH_ENTRY.md",
                "scripts/run_cardio_typed_graph.py", "src/cardio_mechanism_system/typed_graph.py",
                "src/cardio_mechanism_system/typed_graph_cycle.py", "tests/cardio_system/test_typed_graph.py",
                "src/cardio_mechanism_system/network_methods_cycle.py", "src/cardio_mechanism_system/simplified.py"]:
            self.input(p)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        for key in ["inputs", "outputs"]:
            verify_hashes(self.root, parent[key]); self.inputs.update(parent[key])
        seen: dict[str, set[str]] = {}
        actual = {h for q in self.c["queries"] for h in q["hpo_ids"]}
        for name, pool in self.pools.items():
            cal, evaluation = [pool.loc[pool.role.eq(role)] for role in ["calibration", "evaluation"]]
            if len(cal)!=self.c["sparse"]["calibration_draws"] or len(evaluation)!=self.c["nulls"]["draws"]:
                raise ValueError("Incorrect matched pool sizes")
            assert_pool_separation([list(v) for v in cal.hpo_ids], [list(v) for v in evaluation.hpo_ids])
            for role, part in [("calibration", cal), ("evaluation", evaluation)]:
                seen.setdefault(role, set()).update(h for xs in part.hpo_ids for h in xs)
            for row in pool.itertuples(index=False):
                self.boundary(list(row.hpo_ids), list(row.weights))
        if seen["calibration"]&seen["evaluation"] or actual&(seen["calibration"]|seen["evaluation"]):
            raise ValueError("Observed/calibration/evaluation phenotype overlap")
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, created_utc=datetime.now(timezone.utc).isoformat(),
            methods=list(METHODS), primary=list(PRIMARY), previous_results_exposed=True,
            functional_labels_used_for_construction=False, graph_changes_selected_from_outcomes=False,
            new_independent_validation=False, default_changed=False))
        self.count("calibration_evaluation_pool_profiles", sum(len(p) for p in self.pools.values()), sum(len(p) for p in self.pools.values()))
        self.complete("freeze", [path])

    def prepare(self) -> None:
        """Build graph assets and verify projected knowledge against embargoes."""
        if self.done("prepare"):
            return
        hierarchy = self.read(self.t["reactome"]+"/hierarchy.parquet")
        specific, decisions, hierarchy_audit = specific_memberships(self.nodes, self.relations["gene_pathway"], hierarchy)
        paths = [self.save("membership_decisions", decisions), self.save("hierarchy_audit", hierarchy_audit)]
        mask = self.proc/"specific_membership_mask.npz"
        save_npz(mask, specific.sign()); paths.append(mask)
        lineage = self.read(self.c["lineage"])
        allowed = set(self.read(self.c["allowed"]).disease_id.astype(str))
        blocked = set(self.read(self.c["blocked"]).disease_id.astype(str))
        case_blocked = set(self.read(self.c["case_blocked"]).disease_id.astype(str))
        if lineage.duplicated(["hpo_id", "gene_id"]).any():
            raise ValueError("Duplicate projected association")
        lineage["all_contributors_allowed"] = lineage.contributing_disease_ids.map(lambda xs: set(xs)<=allowed)
        lineage["embargo_violation"] = lineage.contributing_disease_ids.map(lambda xs: bool(set(xs)&(blocked|case_blocked)))
        lineage["evidence_kind"] = "disease_projected_association_direct_experimental_status_unknown"
        lineage["individual_directness_resolved"] = False
        lookup = self.nodes.set_index("node_id").node_index
        a, b = lineage.hpo_id.map(lookup), lineage.gene_id.map(lookup)
        lineage["identifiers_resolved"] = a.notna()&b.notna()
        paths.append(self.save("HPO_gene_evidence_audit", lineage))
        if (not lineage.all_contributors_allowed.all() or lineage.embargo_violation.any()
                or not lineage.identifiers_resolved.all()):
            raise ValueError("Projected evidence failed identity or disease isolation audit")
        reconstructed = csr_matrix((lineage.weight.to_numpy(float), (a.to_numpy(int), b.to_numpy(int))), shape=(len(self.nodes), len(self.nodes)))
        delta = reconstructed-self.relations["hpo_gene"]
        if delta.nnz and np.max(np.abs(delta.data))>1e-14:
            raise ValueError("Projected source weights do not reconstruct the frozen graph")
        ledger, kernel_summary, masses = [], [], []
        for method in METHODS:
            k = self.kernel(method)
            p = self.proc/"kernels"/(method+".npz"); p.parent.mkdir(parents=True, exist_ok=True)
            save_npz(p, k); paths.append(p)
            g = self.variant(method)
            for relation in RELATIONS:
                if relation not in {"gene_pathway", "pathway_gene"} and (g[relation]!=self.relations[relation]).nnz:
                    raise ValueError("Unexpected graph mutation")
                coo = g[relation].tocoo()
                ledger.append(dict(method=method, relation=relation, original_entries=self.relations[relation].nnz,
                    retained_entries=coo.nnz, removed_entries=self.relations[relation].nnz-coo.nnz,
                    computational_role="blocked_gene_to_HPO" if method not in {"C0", "T0_typed"} and relation=="hpo_gene" else "receiving_neighbor_states"))
            row_mass = np.asarray(k.sum(axis=1)).ravel()
            kernel_summary.append(dict(method=method, nodes=len(self.nodes), entries=k.nnz,
                row_mass_max=float(row_mass.max()), symmetric=not (k-k.T).nnz,
                phenotype_reading_gene_entries=k.multiply(g["hpo_gene"].sign()).nnz,
                isolated_genes=int((np.diff(k.indptr)[self.genes]==0).sum())))
            mass = effective_relation_mass(JointOperator(k, k, np.ones(len(self.nodes))), self.nodes)
            for kind in ["phenotype", "gene", "pathway"]:
                part = mass.loc[mass.node_type.eq(kind)&mass.total_mass.gt(0)]
                for column in [v for v in mass if v.endswith("_mass")]:
                    masses.append(dict(method=method, node_type=kind, relation=column, mean=float(part[column].mean()), active_nodes=len(part)))
        paths += [self.save("construction_ledger", pd.DataFrame(ledger), readable=True),
            self.save("kernel_summary", pd.DataFrame(kernel_summary), readable=True),
            self.save("relation_mass_summary", pd.DataFrame(masses), readable=True), self.save("node_map", self.nodes)]
        self.count("specific_direct_memberships", self.relations["gene_pathway"].nnz, specific.nnz)
        self.count("projected_HPO_gene_source_edges", len(lineage), len(lineage), int((~lineage.identifiers_resolved).sum()))
        self.count("canonical_nodes", len(self.nodes), len(self.nodes))
        self.complete("prepare", paths, PPI_unchanged=True, direct_experimental_annotations_invented=0,
            blocked_disease_contributors=0, original_HPO_gene_weights_reproduced=True)

    def calibrate(self) -> None:
        """Set one sparse threshold per profile from separate random HPOs."""
        if self.done("calibrate"):
            return
        records, thresholds = [], []
        for query, pool in self.pools.items():
            cal = pool.loc[pool.role.eq("calibration")]
            for start in range(0, len(cal), self.c["nulls"]["batch_size"]):
                part = cal.iloc[start:start+self.c["nulls"]["batch_size"]]
                b = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights)) for r in part.itertuples()])
                result = typed_solve(self.kernel("T2_specific"), b, np.zeros(len(self.nodes)), **self.c["solver"])
                for j, row in enumerate(part.itertuples()):
                    positive = result.scores[self.genes, j]; positive = positive[positive>0]
                    value = float(np.quantile(positive, self.c["sparse"]["positive_gene_quantile"])) if len(positive) else 0.
                    records.append(dict(query=query, draw=int(row.draw), positive_genes=len(positive), scale=value))
            values = [r["scale"] for r in records if r["query"]==query]
            scale = float(np.median(values))
            if scale<=0:
                raise ValueError("Unusable calibration scale")
            thresholds.append(dict(query=query, scale=scale, tau=scale*self.c["sparse"]["factor"], functional_labels_used=0))
        paths = [self.save("calibration_draws", pd.DataFrame(records)), self.save("thresholds", pd.DataFrame(thresholds), readable=True)]
        self.count("random_HPO_calibration", len(records), len(records))
        self.complete("calibrate", paths, no_parameter_search=True)

    def predict(self) -> None:
        """Freeze every score, module and relation inflow before assay evaluation."""
        if self.done("predict"):
            return
        scores, modules, components, diagnostic, paths, inflows = [], [], [], [], [], []
        for query in self.c["queries"]:
            name = query["name"]
            b = self.boundary(query["hpo_ids"], query["weights"])
            for method in METHODS:
                k = self.kernel(method)
                result = typed_solve(k, b, self.penalty(name, method), **self.c["solver"])
                if method=="C0" and name in {q["name"] for q in self.t["queries"]}:
                    original = self.read(self.t["processed"]+"/node_scores/"+name+".parquet")
                    if not np.array_equal(result.scores, original.B_C0_score.to_numpy(float)):
                        raise ValueError("Original C0 is not reproduced exactly")
                found, all_components = self.readout(result.scores, method)
                for table in [found, all_components]:
                    table["query"], table["method"] = name, method
                    table["module_key"] = [name+"|"+method+"|"+v for v in table.module_id]
                modules.append(found); components.append(all_components)
                scores.append(pd.DataFrame(dict(query=name, method=method, gene_id=self.nodes.iloc[self.genes].node_id.to_numpy(), score=result.scores[self.genes])))
                paths.append(self.save("potentials/"+name+"/"+method, pd.DataFrame(dict(node_index=self.nodes.node_index,
                    score=result.scores, trajectory=result.trajectory))))
                diagnostic.append(dict(query=name, method=method, active_genes=int((result.scores[self.genes]>0).sum()), modules=len(found), **result.diagnostics))
                g = self.variant(method)
                table = pd.DataFrame(dict(query=name, method=method, gene_id=self.nodes.iloc[self.genes].node_id.to_numpy(), score=result.scores[self.genes]))
                for kind in ["phenotype", "gene", "pathway"]:
                    source = np.where(self.nodes.node_type.eq(kind), result.scores, 0.)
                    table[kind+"_inflow"] = self.c["solver"]["continuation"]*(k@source)[self.genes]
                total = table[[v+"_inflow" for v in ["phenotype", "gene", "pathway"]]].sum(axis=1).to_numpy()
                expected = np.maximum(total-self.penalty(name, method)[self.genes], 0.)
                table["penalty"] = self.penalty(name, method)[self.genes]
                table["reconstruction_error"] = expected-result.scores[self.genes]
                if np.max(np.abs(table.reconstruction_error))>self.c["solver"]["tolerance"]:
                    raise ValueError("Typed inflows fail to reconstruct node scores")
                inflows.append(table)
                LOGGER.info("typed_prediction query=%s method=%s modules=%d", name, method, len(found))
        paths += [self.save("gene_scores", pd.concat(scores, ignore_index=True)), self.save("modules", pd.concat(modules, ignore_index=True)),
            self.save("all_component_decisions", pd.concat(components, ignore_index=True)), self.save("solver_diagnostics", pd.DataFrame(diagnostic), readable=True),
            self.save("gene_inflows", pd.concat(inflows, ignore_index=True))]
        p = self.out/"predictions_frozen.json"
        write_json(p, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths),
            functional_labels_read=False, automatic_default_promotion=False, module_readout_in_active_arm="positive_state_connected_components_no_topk_no_Leiden"))
        self.count("all_gene_predictions", len(self.genes), sum(len(s) for s in scores))
        self.complete("predict", [*paths, p])

    def nulls(self) -> None:
        """Repeat full propagation and module selection for 199 matched inputs."""
        if self.done("nulls"):
            return
        frames, paths = [], []
        for query, pool in self.pools.items():
            evaluation = pool.loc[pool.role.eq("evaluation")]
            for start in range(0, len(evaluation), self.c["nulls"]["batch_size"]):
                part = evaluation.iloc[start:start+self.c["nulls"]["batch_size"]]
                b = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights)) for r in part.itertuples()])
                rows = []
                for method in PRIMARY:
                    result = typed_solve(self.kernel(method), b, self.penalty(query, method), **self.c["solver"])
                    for j, row in enumerate(part.itertuples()):
                        found, _ = self.readout(result.scores[:, j], method)
                        rows.append(dict(query=query, method=method, draw=int(row.draw),
                            maximum_statistic=float(found.module_statistic.max()) if len(found) else 0., modules=len(found)))
                frame = pd.DataFrame(rows)
                paths.append(self.save(f"null_batches/{query}_{start:03d}", frame)); frames.append(frame)
                if start%32==0:
                    LOGGER.info("typed_nulls query=%s completed=%d/%d", query, min(start+len(part), len(evaluation)), len(evaluation))
        null = pd.concat(frames, ignore_index=True)
        observed = self.read(self.proc/"modules.parquet")
        tests, registry = [], []
        for query in self.pools:
            for method in PRIMARY:
                values = null.loc[null["query"].eq(query)&null.method.eq(method), "maximum_statistic"].to_numpy(float)
                if len(values)!=self.c["nulls"]["draws"]:
                    raise ValueError("Incomplete matched null family")
                part = observed.loc[observed["query"].eq(query)&observed.method.eq(method)].copy()
                statistic = float(part.module_statistic.max()) if len(part) else 0.
                tests.append(dict(query=query, method=method, modules=len(part), observed_maximum=statistic,
                    p_value=empirical_upper_p(statistic, values), approximate_graph_degree_matching=True))
                part["selection_adjusted_p"] = [empirical_upper_p(v, values) for v in part.module_statistic]
                registry.append(part)
        tests_frame = pd.DataFrame(tests)
        tests_frame["q_value"] = benjamini_hochberg(tests_frame.p_value.to_numpy())
        all_modules = pd.concat(registry, ignore_index=True)
        all_modules["module_q"] = benjamini_hochberg(all_modules.selection_adjusted_p.to_numpy())
        all_modules = all_modules.merge(tests_frame[["query", "method", "q_value"]].rename(columns={"q_value":"profile_q"}), on=["query", "method"], validate="many_to_one")
        all_modules["passes_phenotype_gate"] = all_modules.module_q.le(.05)&all_modules.profile_q.le(.05)
        paths += [self.save("matched_nulls", null), self.save("phenotype_tests", tests_frame, readable=True), self.save("tested_modules", all_modules)]
        self.count("complete_selection_nulls", self.c["nulls"]["draws"]*len(PRIMARY)*len(self.pools), len(null))
        self.complete("nulls", paths, null_pool_used_to_fit_thresholds=False)

    def stability(self) -> None:
        """Recompute graph propagation and modules under shared disturbances."""
        if self.done("stability"):
            return
        base = self.read(self.proc/"tested_modules.parquet")
        records, paths, dropout = [], [], []
        for mode_number, mode in enumerate(["edge_noise", "network_subsample"]):
            for run in range(self.c["stability"]["runs_per_mode"]):
                rng = np.random.default_rng(self.c["seed"]+1000*mode_number+run)
                graph = perturb_relations(self.relations, rng, mode=mode, drop_fraction=self.c["stability"]["drop_fraction"], noise_sigma=self.c["stability"]["edge_noise_sigma"])
                for method in PRIMARY:
                    kernel = self.kernel(method, graph)
                    for query in self.c["queries"]:
                        name = query["name"]
                        result = typed_solve(kernel, self.boundary(query["hpo_ids"], query["weights"]), self.penalty(name, method), **self.c["solver"])
                        found, _ = self.readout(result.scores, method, graph)
                        choices = [set(gs) for gs in found.gene_ids]
                        for row in base.loc[base["query"].eq(name)&base.method.eq(method)].itertuples(index=False):
                            original = set(row.gene_ids)
                            overlaps = [len(original&g)/len(original|g) for g in choices]
                            best = int(np.argmax(overlaps)) if overlaps else None
                            records.append(dict(module_key=row.module_key, query=name, method=method, mode=mode, run=run,
                                jaccard=float(overlaps[best]) if best is not None else 0.,
                                matched_gene_ids=sorted(choices[best], key=int) if best is not None else []))
                LOGGER.info("typed_stability mode=%s run=%d/%d", mode, run+1, self.c["stability"]["runs_per_mode"])
        trials = pd.DataFrame(records, columns=["module_key", "query", "method", "mode", "run", "jaccard", "matched_gene_ids"])
        registry = []
        for row in base.to_dict("records"):
            part = trials.loc[trials.module_key.eq(row["module_key"])]
            core = set(row["gene_ids"])
            passed = True
            for mode in ["edge_noise", "network_subsample"]:
                group = part.loc[part["mode"].eq(mode)]
                mean = float(group.jaccard.mean()) if len(group) else 0.
                row[mode+"_mean_jaccard"] = mean
                retained = {g for g in core if len(group) and sum(g in set(xs) for xs in group.matched_gene_ids)/len(group)>=self.c["stability"]["core_frequency"]}
                core &= retained
                passed &= len(group)==self.c["stability"]["runs_per_mode"] and mean>=self.c["stability"]["minimum_mean_jaccard"]
            row["stable_core_genes"] = sorted(core, key=int)
            row["passes_stability_gate"] = bool(passed and len(core)>=self.c["modules"]["minimum_genes"])
            row["passes_both_gates"] = bool(row["passes_stability_gate"] and row["passes_phenotype_gate"])
            registry.append(row)
        for query in self.c["queries"]:
            for removed in query["hpo_ids"]:
                kept = [(h, w) for h, w in zip(query["hpo_ids"], query["weights"], strict=True) if h!=removed]
                for method in PRIMARY:
                    meta = dict(query=query["name"], method=method, removed_hpo=removed)
                    if not kept:
                        dropout.append(dict(**meta, status="not_evaluable_single_HPO", remaining_HPOs=0, modules=None, active_genes=None))
                        continue
                    b = self.boundary([v[0] for v in kept], [v[1] for v in kept])
                    result = typed_solve(self.kernel(method), b, self.penalty(query["name"], method), **self.c["solver"])
                    found, _ = self.readout(result.scores, method)
                    dropout.append(dict(**meta, status="input_dependence_not_invariance", remaining_HPOs=len(kept), modules=len(found), active_genes=int((result.scores[self.genes]>0).sum())))
        columns = list(base.columns)+["edge_noise_mean_jaccard", "network_subsample_mean_jaccard", "stable_core_genes", "passes_stability_gate", "passes_both_gates"]
        paths += [self.save("stability_matches", trials), self.save("module_registry", pd.DataFrame(registry, columns=columns)),
            self.save("phenotype_dropout", pd.DataFrame(dropout), readable=True)]
        self.count("graph_disturbance_trials", 2*self.c["stability"]["runs_per_mode"]*len(PRIMARY)*len(self.pools), 2*self.c["stability"]["runs_per_mode"]*len(PRIMARY)*len(self.pools))
        self.complete("stability", paths, sparse_threshold_refit=False, full_graph_scores_recomputed=True)

    def explain(self) -> None:
        """Trace actual typed edges and measure fixed-mass deletion contributions."""
        if self.done("explain"):
            return
        modules = self.read(self.proc/"module_registry.parquet")
        contributions, path_tables, path_audits, coverage = [], [], [], []
        for query in self.c["queries"]:
            name = query["name"]
            b = self.boundary(query["hpo_ids"], query["weights"])
            for method in PRIMARY:
                state = self.read(self.proc/"potentials"/name/(method+".parquet"))
                score, trajectory = state.score.to_numpy(float), state.trajectory.to_numpy(float)
                k = self.kernel(method)
                part = modules.loc[modules["query"].eq(name)&modules.method.eq(method)]
                members = set(g for gs in part.gene_ids for g in gs)
                eligible = self.nodes.loc[self.nodes.node_type.eq("gene")&self.nodes.node_id.isin(members), "node_index"].to_numpy(int)
                scope = "candidate_module_not_necessarily_validated"
                if not len(eligible):
                    eligible = self.genes[score[self.genes]>0]
                    scope = "diagnostic_top_nodes_no_eligible_module"
                order = sorted(eligible, key=lambda i:(-trajectory[i], int(i)))[:self.c["explanations"]["nodes_per_method"]]
                for index in order:
                    gene = str(self.nodes.iloc[index].node_id)
                    related = part.loc[part.gene_ids.map(lambda gs: gene in gs)]
                    targets = sorted({int(v) for values in related.node_indices for v in values if int(v)!=index and self.nodes.iloc[int(v)].node_type=="gene"})
                    if not targets:
                        targets = [int(v) for v in sorted(self.genes, key=lambda v:(-score[v], int(v)))[:100] if v!=index and score[v]>0]
                    changed_k = delete_kernel_node(k, int(index))
                    changed = typed_solve(changed_k, b, self.penalty(name, method), **self.c["solver"])
                    before, after = float(score[targets].sum()), float(changed.scores[targets].sum())
                    contributions.append(dict(query=name, method=method, gene_id=gene, scope=scope,
                        node_score=float(score[index]), finite_trajectory_support=float(trajectory[index]),
                        other_genes=len(targets), other_mass_before=before, other_mass_after=after,
                        support_loss=before-after, relative_loss=(before-after)/before if before>0 else None,
                        validated_module=bool(related.passes_both_gates.any()),
                        mass_redistributed=False, threshold_refit=False, biological_causality=False))
                # Active-arm explanations use only positive-state intermediate nodes.
                active = (score>0).astype(float)
                pk = (diags(active)@k@diags(active)).tocsr()
                found, audit = typed_paths(pk, b, [int(i) for i in order], continuation=self.c["solver"]["continuation"], maximum_edges=self.c["explanations"]["maximum_edges"])
                found["query"], found["method"] = name, method
                found["node_ids"] = [self.nodes.iloc[list(xs)].node_id.astype(str).tolist() for xs in found.node_indices]
                found["node_types"] = [self.nodes.iloc[list(xs)].node_type.astype(str).tolist() for xs in found.node_indices]
                for row in found.itertuples(index=False):
                    if any(k[v, u]<=0 for u, v in zip(row.node_indices, row.node_indices[1:])):
                        raise ValueError("Path edge is not a real typed receiving entry")
                audit["query"], audit["method"] = name, method
                path_tables.append(found); path_audits.append(audit)
                coverage.append(dict(query=name, method=method, requested_nodes=len(order), paths=len(found), unresolved_paths=len(audit)))
        paths = [self.save("node_contributions", pd.DataFrame(contributions), readable=True),
            self.save("explanation_paths", pd.concat(path_tables, ignore_index=True)), self.save("explanation_path_audit", pd.concat(path_audits, ignore_index=True)),
            self.save("explanation_coverage", pd.DataFrame(coverage), readable=True)]
        self.count("explanation_targets", sum(r["requested_nodes"] for r in coverage), sum(r["paths"] for r in coverage), sum(r["unresolved_paths"] for r in coverage))
        self.complete("explain", paths, regulatory_directions_inferred=False, module_validity_not_implied_by_paths=True)

    def evaluate(self) -> None:
        """Reuse the complete 13-condition evaluator, after the mechanism cycle."""
        for stage in ["predict", "nulls", "stability", "explain"]:
            if not self.done(stage):
                raise ValueError("Mechanism outputs must freeze before functional evaluation")
        super().evaluate()

    def report(self) -> None:
        """Report construction changes, absolute scores and all mechanism gates."""
        if self.done("report"):
            return
        metrics = self.read(self.proc/"primary_metrics.parquet")
        intervals = self.read(self.proc/"paired_bootstrap.parquet")
        phenotype = self.read(self.proc/"phenotype_tests.parquet")
        registry = self.read(self.proc/"module_registry.parquet")
        diagnostic = self.read(self.proc/"solver_diagnostics.parquet")
        memberships = self.read(self.proc/"membership_decisions.parquet")
        coverage = self.read(self.proc/"explanation_coverage.parquet")
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        decisions = []
        for method in METHODS[1:]:
            checks = []
            for assay, direction in [("LDL_rich", "any"), ("goedeke2021", "decrease")]:
                part = metrics.loc[metrics.assay.eq(assay)&metrics.direction.eq(direction)].set_index("method")
                ci = intervals.loc[intervals.assay.eq(assay)&intervals.arm.eq(method)].iloc[0]
                checks.append(bool(part.loc[method, "AP"]>part.loc["C0", "AP"] and
                    part.loc[method, "top500_hits"]>=part.loc["C0", "top500_hits"] and ci.difference_ci_low>0))
            decisions.append(dict(method=method, descriptive_ranking_gate=all(checks)))
        decision = self.out/"decision.json"
        summary = dict(default_changed=False, ranking=decisions, phenotype_q_pass=int(phenotype.q_value.le(.05).sum()),
            candidate_modules=len(registry), stable_modules=int(registry.passes_stability_gate.sum()),
            both_gate_modules=int(registry.passes_both_gates.sum()), independent_studies_added=0,
            causal_biology_demonstrated=False, clinical_validation_complete=False, protein_layer="NCBI_gene_proxy",
            projected_association_directness_resolved=False, draft_complete=False)
        write_json(decision, summary)
        lines = ["# 异质图关系分工与持续表型约束 实测结果", "", f"运行 {self.c['run_id']}。默认C0+Leiden保持；全部终点已暴露，仅开发比较。", "",
            "## 构图与算法对照", "", "| 方法 | 相对前一方法的改动 |", "| --- | --- |",
            "| C0 | 原始图、对称化持续边界传播、Leiden |",
            "| T0_typed | 取消对称化；原关系内归一化和预算保持 |",
            "| T1_roles | 在T0上阻断基因状态回写表型层，其余项保持，不重分配被阻断质量 |",
            "| T2_specific | 在T1上移除基因已有后代成员支持的祖先直接成员边；保留层级、节点、剩余原边权；重新关系内归一化 |",
            "| T3_active | 在T2上每次传播更新中加入非负稀疏阈值；正状态分量直接读出模块，不使用Top-k或Leiden |", "",
            f"原直接成员边{len(memberships):,}，保留{int(memberships.included.sum()):,}，按祖先冗余规则移除{int((~memberships.included).sum()):,}。不是判定这些Reactome关系错误；每条决定含后代见证。所有87,664节点、65,692基因保留，PPI未改。", "",
            "272,014条HPO—gene关联逐条重建原权重、核验贡献疾病属于允许背景且不在fold/病例embargo。它们是疾病投影关联，不能自动当作逐表型逐基因的直接实验证据；本轮只审计，不虚构direct标签或按未知可靠性加权。", "",
            "## 持续约束与收敛", "", "K[接收节点,提供状态的邻居]；实际计算信息流是列→行，不能当生物调控方向。表型边界在每次更新中保持，其他状态x=max(0.7Kx−tau,0)。K非负、行和≤1，故无穷范数收缩；有向版本不声称对称图能量凸目标。孤立行不添加自环。",
            "T3阈值由每个画像独立的32个匹配随机HPO、正分基因95%分位数中位数×0.1确定，未读取筛选结果，未搜索阈值。校准与199评价随机画像的HPO分离。阈值在扰动及删点时冻结。", "",
            "| 画像 | 方法 | 活跃基因 | 候选模块 | 固定点残差 |", "| --- | --- | ---: | ---: | ---: |"]
        for r in diagnostic.itertuples(index=False):
            lines.append(f"| {r.query} | {r.method} | {r.active_genes} | {r.modules} | {r.fixed_point_max_residual:.3g} |")
        lines += ["", "## 全实测总体内的绝对结果", "", "脂质输入；Emmer为LDL_rich/any，Goedeke为降低摄取。两种输入、13条件、方向及跨研究命中排除敏感性见functional_metrics.csv；连续终点不人为二值化。", "",
            "| 终点 | 方法 | 实测基因 | 阳性 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 阳性名次中位数 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in metrics.itertuples(index=False):
            lines.append(f"| {r.assay}/{r.direction} | {r.method} | {r.measured_genes} | {r.assay_hits} | {r.AP:.8f} | {r.top10_hits} | {r.top20_hits} | {r.top100_hits} | {r.top500_hits} | {r.recall_at_500:.6f} | {r.positive_rank_median} |")
        lines += ["", "AP差的500次配对基因bootstrap区间见paired_bootstrap.csv，仅描述既有研究，不是独立研究置信度。未命中不等于确认疾病阴性。T3模块与排名在相同稀疏状态上生成，因此需同时检查全候选零分和并列指标，不能只在活跃基因内缩小评价总体。", "",
            "## 表型针对性与模块稳定性", "", "每个随机画像完整重跑传播、稀疏选择及模块读出，以最大模块统计进行选择校正；对12项画像×方法检验及全部候选模块分别BH。统计量为模块基因分数和/√基因数。匹配为既有近似图连接度匹配，不能视作完美可交换的表型总体。", "",
            "| 画像 | 方法 | 模块数 | p | q |", "| --- | --- | ---: | ---: | ---: |"]
        for r in phenotype.itertuples(index=False):
            lines.append(f"| {r.query} | {r.method} | {r.modules} | {r.p_value:.6f} | {r.q_value:.6f} |")
        lines += ["", "| 画像 | 方法 | 候选模块 | 稳定模块 | 同时通过表型与稳定门槛 |", "| --- | --- | ---: | ---: | ---: |"]
        for q in self.c["queries"]:
            for method in PRIMARY:
                part = registry.loc[registry["query"].eq(q["name"])&registry.method.eq(method)]
                lines.append(f"| {q['name']} | {method} | {len(part)} | {int(part.passes_stability_gate.sum())} | {int(part.passes_both_gates.sum())} |")
        lines += ["", f"边权噪声和网络子采样各{self.c['stability']['runs_per_mode']}次，共享原始扰动，重新构建算子、全图传播及成模。分别要求平均Jaccard≥0.6、各模式80%保留稳定核心且至少5基因。单HPO删减没有剩余信号，登记不可评价；联合画像删一项是输入依赖检验，不能要求与原问题完全不变。", "",
            "## 节点贡献与解释", "", f"共检查{int(coverage.requested_nodes.sum())}个节点，找到{int(coverage.paths.sum())}条真实方向支持路径，缺失{int(coverage.unresolved_paths.sum())}条逐项审计。",
            "节点删除保留其他接收质量，不重分配、不重拟合阈值；记录对其他模块基因的支持变化。无合格尺寸模块时，只输出明确标记的诊断节点。路径只经过正状态节点，最多6条边，每条核验K[后节点,前节点]>0；不声称路径就是蛋白调控方向，有限迭代轨迹不是生物时间。未通过模块双门槛的节点不能叫已验证机制关键节点。", "",
            "## 与draft对应和剩余工作", "", "本轮实现表型持续约束、关系内归一化与跨关系分工、稀疏活跃区域在传播内求解、连通模块、完整选择随机对照、网络扰动、表型删减、节点贡献及可追溯路径。原Leiden为对照。稀疏活跃区域只是成模方式的一种具体数学实现，是否有生物机制价值由检验决定。",
            "蛋白仍用基因代理；HPO—gene直接实验依据未补齐；未新增外部独立研究、患者临床数据或IVUS验证。既有筛选只覆盖部分脂质功能，不代表尿酸、炎症及整体心血管机制真值。不能宣称完整完成draft、因果机制成立或临床有效。", "",
            "## 验收与使用", "", f"全套测试：{tests['summary']}。默认不变；所有历史文件与raw保留。",
            f"双门槛候选模块{summary['both_gate_modules']}条；是否通过排序门槛及全部拒绝结果见decision.json。",
            "复现：python scripts/run_cardio_typed_graph.py；只读核验追加 --stage verify。Python3.11，CPU，稀疏矩阵，相对路径清单支持迁移；不复制Windows虚拟环境。", ""]
        report = self.out/"report_zh.md"; report.write_text("\n".join(lines), encoding="utf-8")
        self.count("reported_graph_methods", len(METHODS), len(METHODS))
        self.complete("report", [report, decision])

    def seal(self) -> None:
        """Freeze code, graph, mechanism and functional results together."""
        for stage in ["freeze", "prepare", "calibrate", "predict", "nulls", "stability", "explain", "evaluate", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Incomplete stage "+stage)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name!="completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), software=runtime_versions(), relative_paths_only=True,
            default_changed=False, independent_studies_added=0, draft_complete=False))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Resume verified stages; completed experiments are read-only."""
        if stage=="verify" or (self.out/"completion_manifest.json").exists():
            self.verify(); return
        actions = dict(freeze=self.freeze, prepare=self.prepare, calibrate=self.calibrate, predict=self.predict,
            nulls=self.nulls, stability=self.stability, explain=self.explain, evaluate=self.evaluate, test=self.tests, report=self.report)
        if stage!="all" and stage not in actions:
            raise ValueError("Unknown typed graph stage")
        for name, action in actions.items():
            action()
            if stage==name:
                return
        self.seal()
