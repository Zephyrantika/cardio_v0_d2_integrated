"""Separate finite experiments for PPI enhancement, weighting, and modules."""
from __future__ import annotations

from datetime import datetime, timezone
import copy
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz, triu
from scipy.sparse.csgraph import connected_components
import yaml

from cardio_mechanism_system.context_effect import complete_metrics
from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle
from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS, relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.mechanism import MECHANISM_RELATIONS
from cardio_mechanism_system.network_methods import (
    learn_network_weights, normalized_gene_network, pair_features, pcsf_forest, supported_ne,
)
from cardio_mechanism_system.simplified import partition_potentials
from cardio_mechanism_system.task_evidence import borrowed_positives, task_boundary
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)
FOCUS = (("LDL_rich", "any"), ("goedeke2021", "decrease"))


def embed_gene_matrix(matrix: csr_matrix, indices: np.ndarray, total: int) -> csr_matrix:
    """Restore a canonical gene-only adjacency to full heterogeneous dimensions."""
    coo = matrix.tocoo()
    return csr_matrix((coo.data, (indices[coo.row], indices[coo.col])), shape=(total, total))


class NetworkMethodsCycle(ContextEffectCycle):
    """Prediction and module construction finish before assay evaluation starts."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.t = json.loads((self.root/self.c["task_config"]).read_text(encoding="utf-8"))
        self.proc, self.out = (self.root/self.c[k] for k in ("processed", "output"))
        for p in (self.proc, self.out):
            if not p.resolve().is_relative_to(self.root) or p.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe experiment output")
            p.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def graph(self) -> tuple[pd.DataFrame, dict[str, csr_matrix], dict[str, Any]]:
        """Load the same graph and budget as the sealed control."""
        nodes = self.read(self.t["graph"]+"/node_map.parquet")
        relations = {r:load_npz(self.input(self.t["graph"]+"/A_"+r+".npz")).tocsr() for r in RELATIONS}
        settings = yaml.safe_load(self.input(self.t["baseline_config"]).read_text(encoding="utf-8"))
        return nodes, relations, settings

    def freeze(self) -> None:
        """Freeze all routes before inspecting their assay results."""
        if self.done("freeze"):
            return
        for p in [self.config_path, self.c["task_config"], self.c["plan"], "AGENTS.md",
                "CARDIO_NETWORK_METHODS_ENTRY.md", "scripts/run_cardio_network_methods.py",
                "src/cardio_mechanism_system/network_methods.py", "src/cardio_mechanism_system/network_methods_cycle.py",
                "tests/cardio_system/test_network_methods.py"]:
            self.input(p)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        for key in ("inputs", "outputs"):
            verify_hashes(self.root, parent[key])
            self.inputs.update(parent[key])
        receipt = self.out/"protocol_frozen.json"
        write_json(receipt, dict(config=self.c, created_utc=datetime.now(timezone.utc).isoformat(),
            earlier_results_exposed=True, new_predictions_evaluated=False, new_blind_validation=False,
            independent_routes=True, default_changed=False, functional_labels_used_for_learning=False))
        self.count("frozen_method_routes", 3, 3)
        self.complete("freeze", [receipt])

    def prepare(self) -> None:
        """Enhance PPI only and prepare query-independent weighting kernels."""
        if self.done("prepare"):
            return
        nodes, relations, _ = self.graph()
        gi = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        genes = nodes.iloc[gi].node_id.astype(str).to_numpy()
        ppi = relations["gene_gene"][gi][:, gi].tocsr()
        matrices, diagnostics, edges = supported_ne(ppi, seed=self.c["seed"], **self.c["ne"])
        paths = [self.save("ne_components", diagnostics, readable=True), self.save("ne_edge_audit", edges)]
        for rank, matrix in matrices.items():
            for method, current in [(f"NE{rank}", matrix), (f"NE{rank}_support_control", ppi.multiply(matrix.sign()).tocsr())]:
                p = self.proc/(method+".npz")
                save_npz(p, current)
                paths.append(p)
                self.count(method+"_PPI_pairs", ppi.nnz//2, current.nnz//2)
        source = self.read(self.c["canonical_PPI"])
        lookup = pd.Series(np.arange(len(genes)), index=genes)
        a, b = source.gene_a.map(lookup), source.gene_b.map(lookup)
        valid = a.notna() & b.notna()
        source["resolved_pair"] = valid
        source["in_original_PPI"] = False
        ii = np.flatnonzero(valid)
        source.loc[valid, "in_original_PPI"] = np.asarray(ppi[a.loc[valid].to_numpy(int), b.loc[valid].to_numpy(int)]).ravel()>0
        source["included_experimental_kernel"] = source.in_original_PPI & source.experiments.gt(0)
        source["reason"] = np.select([~valid, ~source.in_original_PPI, source.experiments.eq(0)],
            ["unresolved_gene", "outside_original_PPI", "no_nontransferred_experimental_support"], default="included")
        keep = source.included_experimental_kernel
        ex = csr_matrix((source.loc[keep, "experiments"].to_numpy(float)/1000,
            (a.loc[keep].to_numpy(int), b.loc[keep].to_numpy(int))), shape=ppi.shape)
        ex = (ex+ex.T).tocsr()
        for name, matrix in [("combined_kernel", normalized_gene_network(ppi)), ("experimental_kernel", normalized_gene_network(ex))]:
            p = self.proc/(name+".npz")
            save_npz(p, matrix)
            paths.append(p)
        paths.append(self.save("experimental_source_audit", source))
        self.count("experimental_source_selection", len(source), int(keep.sum()), int((~valid).sum()))
        self.count("NE_candidate_universe", len(genes), len(genes))
        self.complete("prepare", paths, new_edges=0, complete_NE_reproduction=False, isolated_genes_retained=True)

    def weighting(
        self, query: dict[str, Any], nodes: pd.DataFrame, relations: dict[str, csr_matrix],
        settings: dict[str, Any],
    ) -> tuple[dict[str, tuple[dict[str, csr_matrix], dict[str, Any]]], list[Path]]:
        """Learn from query seeds with a held-out structural recovery diagnostic."""
        gi = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        genes = nodes.iloc[gi].node_id.astype(str).to_numpy()
        ppi = load_npz(self.input(self.proc/"combined_kernel.npz")).tocsr()
        ex = load_npz(self.input(self.proc/"experimental_kernel.npz")).tocsr()
        membership = relations["gene_pathway"][gi].tocsr()
        boundary = task_boundary(nodes, query["hpo_ids"], query["weights"], ())
        direct = np.asarray(relations["gene_hpo"]@boundary).ravel()[gi]
        degree = np.diff(relations["gene_gene"][gi][:, gi].indptr)
        available = np.flatnonzero((direct>0)&(degree>0))
        ordering = np.lexsort((genes[available].astype(np.int64), -direct[available]))
        eligible = available[ordering[:self.c["weighting"]["maximum_seeds"]]]
        if len(eligible)<self.c["weighting"]["minimum_seeds"]:
            raise ValueError("Too few query seeds for positive-pair weighting")
        rng = np.random.default_rng(self.c["seed"]+len(query["name"]))
        shuffled = rng.permutation(eligible)
        holdout_n = max(1, int(np.ceil(len(eligible)*self.c["weighting"]["holdout_fraction"])))
        heldout, train = shuffled[:holdout_n], shuffled[holdout_n:]
        left, right = np.triu_indices(len(train), k=1)
        positive_left, positive_right = train[left], train[right]
        bins = np.floor(np.log2(degree+1)).astype(int)
        pools = {v:np.flatnonzero((bins==v)&(degree>0)&~np.isin(np.arange(len(genes)), eligible)) for v in np.unique(bins[eligible])}
        null_left, null_right = [], []
        for s, d in zip(positive_left, positive_right, strict=True):
            pool_s, pool_d = pools[bins[s]], pools[bins[d]]
            if not len(pool_s) or not len(pool_d):
                raise ValueError("No degree-matched topology-null pool")
            u, v = int(rng.choice(pool_s)), int(rng.choice(pool_d))
            while u==v:
                v = int(rng.choice(pool_d))
            null_left.append(u); null_right.append(v)
        aa, bb = np.r_[positive_left, null_left], np.r_[positive_right, null_right]
        kind = np.r_[np.full(len(left), "positive_pair"), np.full(len(left), "topology_null_pair")]
        feature = pair_features(ppi, ex, membership, aa, bb)
        weights, diagnostics = learn_network_weights(feature, kind, ridge=self.c["weighting"]["ridge"])
        ledger = pd.DataFrame(dict(gene_id=genes, direct_HPO_weight=direct, degree=degree,
            role=np.select([np.isin(np.arange(len(genes)), train), np.isin(np.arange(len(genes)), heldout),
                (direct>0)&(degree==0), (direct>0)], ["weight_training_seed", "structural_holdout_seed",
                "excluded_isolated_seed", "excluded_seed_cap"], default="unlabelled_not_negative")))
        pairs = pd.DataFrame(dict(gene_a=genes[aa], gene_b=genes[bb], pair_kind=kind,
            combined=feature[:, 0], experimental=feature[:, 1], co_pathway=feature[:, 2]))
        paths = [self.save("weighting/"+query["name"]+"_seed_roles", ledger),
            self.save("weighting/"+query["name"]+"_pairs", pairs)]
        output, rows, recovery = {}, [], []
        for method, coeff in [("GM_prior", np.full(3, 1/3)), ("GM_learned", weights)]:
            graph = dict(relations)
            ppi_mass = float(coeff[0]+coeff[1])
            mixture = (coeff[0]*ppi+coeff[1]*ex)/ppi_mass if ppi_mass>0 else ppi*0
            graph["gene_gene"] = embed_gene_matrix(mixture.tocsr(), gi, len(nodes))
            budget = copy.deepcopy(settings["relation_budget"])
            old = budget["gene"]
            free = old["gene_interacts_with_gene"]+old["gene_participates_in_pathway"]
            old["gene_interacts_with_gene"] = free*ppi_mass
            old["gene_participates_in_pathway"] = free*float(coeff[2])
            output[method] = graph, budget
            for network, weight in zip(["STRING_combined", "STRING_experimental", "Reactome_copathway"], coeff, strict=True):
                rows.append(dict(query=query["name"], method=method, network=network, weight=float(weight),
                    gene_PPI_budget=old["gene_interacts_with_gene"], gene_pathway_budget=old["gene_participates_in_pathway"],
                    gene_HPO_budget=old["gene_associated_with_phenotype"]))
            # A graph-internal seed reconstruction check, never a generalization claim.
            for g in heldout:
                feature_h = pair_features(ppi, ex, membership, np.full(len(train), g), train)
                recovery.append(dict(query=query["name"], method=method, heldout_gene=genes[g],
                    mean_similarity_to_training_seeds=float((feature_h@coeff).mean()), external_validation=False))
        paths += [self.save("weighting/"+query["name"]+"_weights", pd.DataFrame(rows), readable=True),
            self.save("weighting/"+query["name"]+"_holdout_similarity", pd.DataFrame(recovery), readable=True)]
        p = self.out/(query["name"]+"_weight_learning.json")
        write_json(p, dict(**diagnostics, training_seeds=len(train), heldout_seeds=len(heldout), query_seeds=len(available),
            seed_cap_exclusions=max(0, len(available)-len(eligible)), pair_null_matching="floor(log2(PPI_degree+1))",
            adaptation="positive_pair_topology_null_ridge;convert_gene_kernels_to_heterogeneous_gene_relation_budget"))
        paths.append(p)
        self.count(query["name"]+"_seed_selection", len(available), len(eligible))
        self.count(query["name"]+"_training_pairs", len(positive_left), len(pairs))
        return output, paths

    def predict(self) -> None:
        """NE and weight learning are applied independently, with full gene output."""
        if self.done("predict"):
            return
        nodes, relations, settings = self.graph()
        gi = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        paths, scores, checks, solvers = [], [], [], []
        for query in self.t["queries"]:
            name = query["name"]
            methods = {"C0":(relations, settings["relation_budget"])}
            for rank in self.c["ne"]["ranks"]:
                for method in [f"NE{rank}", f"NE{rank}_support_control"]:
                    graph = dict(relations)
                    graph["gene_gene"] = embed_gene_matrix(load_npz(self.input(self.proc/(method+".npz"))).tocsr(), gi, len(nodes))
                    methods[method] = graph, settings["relation_budget"]
            gm, added = self.weighting(query, nodes, relations, settings)
            paths.extend(added)
            methods.update(gm)
            b = task_boundary(nodes, query["hpo_ids"], query["weights"], ())
            original = self.read(self.t["processed"]+"/node_scores/"+name+".parquet")
            for method, (graph, budget) in methods.items():
                op = JointOperator.from_relations(graph, budget)
                result = sparse_graph_solve(op, b, np.zeros(len(nodes)), **self.t["solver"])
                if method=="C0" and not np.array_equal(result.scores, original.B_C0_score.to_numpy()):
                    raise ValueError("Original C0 did not reproduce exactly")
                if method.startswith("NE"):
                    for relation in RELATIONS:
                        if relation!="gene_gene" and (graph[relation]!=relations[relation]).nnz:
                            raise ValueError("NE changed a non-PPI relation")
                checks.append(dict(query=name, method=method, gene_candidates=len(gi),
                    non_PPI_relations_unchanged=all((graph[r]!=relations[r]).nnz==0 for r in RELATIONS if r!="gene_gene"),
                    C0_exact=method=="C0", functional_labels_used=False))
                scores.append(pd.DataFrame(dict(query=name, method=method, gene_id=nodes.iloc[gi].node_id.to_numpy(), score=result.scores[gi])))
                paths.append(self.save("potentials/"+name+"/"+method, pd.DataFrame(dict(node_index=nodes.node_index, score=result.scores))))
                solvers.append(dict(query=name, method=method, **result.diagnostics))
                LOGGER.info("network_method_prediction query=%s method=%s", name, method)
        paths += [self.save("gene_scores", pd.concat(scores, ignore_index=True)), self.save("prediction_contract", pd.DataFrame(checks), readable=True),
            self.save("solver_diagnostics", pd.DataFrame(solvers))]
        p = self.out/"predictions_frozen.json"
        write_json(p, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths), functional_labels_read=False,
            default_changed=False, complete_NE_or_GeneMANIA_reproduction=False))
        self.count("full_gene_predictions", len(gi), sum(len(s) for s in scores))
        self.complete("predict", [*paths, p])

    def modules(self) -> None:
        """Compare PCSF to Leiden using original graph, C0 scores and same caps."""
        if self.done("modules"):
            return
        nodes, relations, settings = self.graph()
        module_config = settings["modules"]
        adjacency = sum((relations[r] for r in MECHANISM_RELATIONS), csr_matrix(relations["gene_gene"].shape))
        all_modules, component_audit, candidate_audit, diagnostics, edges_out, stability = [], [], [], [], [], []
        rng = np.random.default_rng(self.c["seed"])
        for query in self.t["queries"]:
            name = query["name"]
            score = self.read(self.proc/"potentials"/name/"C0.parquet").score.to_numpy(float)
            selected = []
            for kind, cap in [("gene", module_config["top_genes"]), ("pathway", module_config["top_pathways"])]:
                ix = nodes.loc[nodes.node_type.eq(kind), "node_index"].to_numpy(int)
                order = np.lexsort((ix, -score[ix]))
                selected.extend(i for i in ix[order[:cap]] if score[i]>0)
            selected = np.asarray(sorted(selected), int)
            ledger = nodes.loc[nodes.node_type.isin(["gene", "pathway"])].copy()
            ledger["query"], ledger["selected"] = name, ledger.node_index.isin(selected)
            ledger["reason"] = np.where(ledger.selected, "selected_same_Leiden_candidate_scope",
                np.where(score[ledger.node_index.to_numpy(int)]<=0, "zero_signal", "fixed_top_cap"))
            candidate_audit.append(ledger)
            small = triu(adjacency[selected][:, selected], k=1).tocoo()
            ed = np.column_stack([small.row, small.col])
            gene_local = np.flatnonzero(nodes.iloc[selected].node_type.eq("gene"))
            sorted_local = gene_local[np.lexsort((selected[gene_local], -score[selected[gene_local]]))]
            terminal = sorted_local[:self.c["pcsf"]["terminal_genes"]]
            prizes = np.zeros(len(selected))
            denom = float(np.quantile(score[selected[gene_local]], .90))
            prizes[terminal] = np.minimum(score[selected[terminal]]/denom, self.c["pcsf"]["prize_cap"])
            base_genes: dict[str, list[set[str]]] = {}
            for trial in range(self.c["pcsf"]["edge_noise_runs"]+1):
                weights = small.data.copy()
                if trial:
                    weights *= np.exp(rng.normal(0, self.c["pcsf"]["edge_noise_sigma"], len(weights)))
                costs = self.c["pcsf"]["edge_cost_floor"]+1-weights/max(weights.max(), 1e-15)
                forest = pcsf_forest(len(selected), ed, costs, prizes,
                    beta=self.c["pcsf"]["beta"], omega=self.c["pcsf"]["omega"], time_limit=self.c["pcsf"]["time_limit"])
                diagnostics.append(dict(query=name, trial=trial, **forest.diagnostics))
                if not forest.diagnostics["feasible"]:
                    raise ValueError("PCSF failed to produce a feasible incumbent")
                f = forest.edges
                graph = csr_matrix((np.ones(len(f)), (f[:, 0], f[:, 1])), shape=(len(selected), len(selected)))
                graph = graph+graph.T
                count, labels = connected_components(graph[forest.vertices][:, forest.vertices], directed=False)
                pcsf_rows = []
                for component in range(count):
                    local = forest.vertices[labels==component]
                    indices = selected[local]
                    part = nodes.iloc[indices]
                    genes = sorted(part.loc[part.node_type.eq("gene"), "node_id"].astype(str), key=int)
                    eligible = module_config["minimum_genes"]<=len(genes)<=module_config["maximum_genes"]
                    row = dict(query=name, method="PCSF", trial=trial, module_id=f"P{component+1:03d}",
                        gene_ids=genes, node_indices=indices.tolist(), gene_count=len(genes),
                        pathway_ids=part.loc[part.node_type.eq("pathway"), "node_id"].astype(str).tolist(),
                        signal_mass=float(score[indices].sum()), eligible=eligible,
                        reason="eligible" if eligible else "outside_fixed_gene_size_range",
                        terminal_genes=int((prizes[local]>0).sum()), steiner_nodes=int((prizes[local]==0).sum()))
                    component_audit.append(row)
                    if eligible:
                        pcsf_rows.append(row)
                changed = dict(relations)
                # Same undirected noise factor on every molecular pair, shared
                # with PCSF; reverse relations are preserved by the mask.
                factor = csr_matrix((weights/small.data, (selected[small.row], selected[small.col])), shape=adjacency.shape)
                factor = factor+factor.T
                if trial:
                    for r in MECHANISM_RELATIONS:
                        changed[r] = relations[r].multiply(factor).tocsr()
                leiden = partition_potentials(score, changed, nodes, module_config, seed=self.c["seed"])
                leiden_rows = []
                for row in leiden.to_dict("records"):
                    row.update(query=name, method="Leiden", trial=trial, eligible=True, reason="eligible",
                        terminal_genes=len(set(row["node_indices"])&set(selected[terminal])), steiner_nodes=None)
                    leiden_rows.append(row)
                for method, rows in [("PCSF", pcsf_rows), ("Leiden", leiden_rows)]:
                    sets = [set(r["gene_ids"]) for r in rows]
                    if trial==0:
                        base_genes[method] = sets
                        all_modules.extend(rows)
                    else:
                        for i, original in enumerate(base_genes[method]):
                            best = max((len(original&current)/len(original|current) for current in sets), default=0.)
                            stability.append(dict(query=name, method=method, module_number=i+1, trial=trial,
                                best_gene_Jaccard=best, mode="fixed_score_module_edge_noise_only"))
                if trial==0:
                    edges_out.append(pd.DataFrame(dict(query=name, from_node=selected[f[:, 0]], to_node=selected[f[:, 1]])))
                LOGGER.info("pcsf_comparison query=%s trial=%d gap=%s", name, trial, forest.diagnostics.get("relative_gap"))
            self.count(name+"_module_candidates", len(ledger), len(selected))
        paths = [self.save("modules", pd.DataFrame(all_modules)), self.save("pcsf_all_components", pd.DataFrame(component_audit)),
            self.save("module_candidate_audit", pd.concat(candidate_audit, ignore_index=True)),
            self.save("pcsf_solver", pd.DataFrame(diagnostics), readable=True), self.save("pcsf_forest_edges", pd.concat(edges_out, ignore_index=True)),
            self.save("module_stability", pd.DataFrame(stability), readable=True)]
        self.complete("modules", paths, input_scores="original_C0_only", combined_with_NE_or_weighting=False,
            full_phenotype_stability_validation=False, graph_noise_sigma=self.c["pcsf"]["edge_noise_sigma"])

    def evaluate(self) -> None:
        """Evaluate complete measured universes after both prediction stages."""
        if self.done("evaluate"):
            return
        predictions = self.read(self.proc/"gene_scores.parquet")
        facts = self.read(self.t["recovery"]+"/repaired_facts.parquet")
        registry = self.read(self.t["recovery"]+"/assay_registry.parquet")
        if facts.duplicated(["assay_id", "gene_id"]).any():
            raise ValueError("Duplicate measured assay genes")
        metrics, intervals, continuous, module_hits = [], [], [], []
        modules = self.read(self.proc/"modules.parquet")
        for query in self.t["queries"]:
            name = query["name"]
            table = predictions.loc[predictions["query"].eq(name)].pivot(index="gene_id", columns="method", values="score")
            for assay in registry.itertuples(index=False):
                original = facts.loc[facts.assay_id.eq(assay.assay_id)].copy()
                borrowed = borrowed_positives(facts, assay.study_id)
                for scope in ["all_measured", "no_borrowed_positive"]:
                    target = (original if scope=="all_measured" else original.loc[~original.gene_id.isin(borrowed)]).reset_index(drop=True)
                    aligned = table.reindex(target.gene_id)
                    if target.empty or aligned.isna().any().any():
                        raise ValueError("Incomplete evaluation universe")
                    meta = dict(query=name, assay=assay.assay_id, study_id=assay.study_id, scope=scope,
                        previously_exposed=True, independent_validation=False)
                    if assay.binary_kind=="none":
                        for method in aligned:
                            continuous.append(dict(**meta, method=method, measured_genes=len(target),
                                signed_spearman=rank_correlation(aligned[method].reset_index(drop=True), target.effect),
                                absolute_spearman=rank_correlation(aligned[method].reset_index(drop=True), target.effect.abs())))
                        continue
                    for direction in ["any", "increase", "decrease"]:
                        labels = ((target.detected_increase.fillna(False)|target.detected_decrease.fillna(False)) if direction=="any"
                            else target["detected_"+direction].fillna(False)).to_numpy(bool)
                        for method in aligned:
                            result = complete_metrics(target.gene_id.to_numpy(), labels, aligned[method].to_numpy(), top_k=self.c["evaluation"]["top_k"])
                            result["first_hit_reciprocal_rank"] = 1/result["first_hit_rank"] if result["first_hit_rank"] else None
                            metrics.append(dict(**meta, direction=direction, method=method, **result))
                        if scope!="all_measured" or name!="lipid" or (assay.assay_id, direction) not in FOCUS:
                            continue
                        scores = {method:aligned[method].to_numpy(float) for method in aligned}
                        ci = paired_ap_bootstrap(labels, scores, seed=self.c["seed"], draws=self.c["evaluation"]["bootstrap_draws"], baseline="C0")
                        ci["assay"], ci["direction"] = assay.assay_id, direction
                        intervals.append(ci)
                        for row in modules.loc[modules["query"].eq(name)].itertuples(index=False):
                            membership = target.gene_id.isin(row.gene_ids).to_numpy()
                            module_hits.append(dict(**meta, direction=direction, method=row.method, module_id=row.module_id,
                                genes=row.gene_count, measured_genes=int(membership.sum()), author_hits=int((membership&labels).sum()),
                                total_author_hits=int(labels.sum()), descriptive_only=True))
        frame = pd.DataFrame(metrics)
        focus = frame.loc[frame["query"].eq("lipid")&frame.scope.eq("all_measured")&
            ((frame.assay.eq("LDL_rich")&frame.direction.eq("any"))|(frame.assay.eq("goedeke2021")&frame.direction.eq("decrease")))]
        paths = [self.save("functional_metrics", frame, readable=True), self.save("primary_metrics", focus, readable=True),
            self.save("continuous_metrics", pd.DataFrame(continuous), readable=True), self.save("paired_bootstrap", pd.concat(intervals, ignore_index=True), readable=True),
            self.save("module_functional_overlap", pd.DataFrame(module_hits), readable=True)]
        self.count("complete_measured_functional_rows", len(facts), len(facts))
        self.complete("evaluate", paths, default_changed=False, new_independent_studies=0)

    def report(self) -> None:
        """Write absolute results and a bounded decision for each route."""
        if self.done("report"):
            return
        focus = self.read(self.proc/"primary_metrics.parquet")
        bootstrap = self.read(self.proc/"paired_bootstrap.parquet")
        ne = self.read(self.proc/"ne_components.parquet")
        solvers = self.read(self.proc/"pcsf_solver.parquet")
        modules = self.read(self.proc/"modules.parquet")
        stability = self.read(self.proc/"module_stability.parquet")
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        decisions = []
        for method in sorted(set(focus.method)-{"C0"}):
            checks = []
            for assay, direction in FOCUS:
                part = focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].set_index("method")
                ci = bootstrap.loc[bootstrap.assay.eq(assay)&bootstrap.arm.eq(method)].iloc[0]
                checks.append(bool(part.loc[method, "AP"]>part.loc["C0", "AP"] and
                    part.loc[method, "top500_hits"]>=part.loc["C0", "top500_hits"] and ci.difference_ci_low>0))
            decisions.append(dict(method=method, descriptive_two_endpoint_gate=all(checks)))
        decision = self.out/"decision.json"
        write_json(decision, dict(default_changed=False, ranking_gates=decisions, new_blind_validation=False,
            NE_status="original_support_spectral_approximation_not_full_NE",
            weighting_status="GeneMANIA_inspired_positive_only_adaptation",
            PCSF_status="alternative_MILP_solver_module_pilot", PCSF_all_solutions_proven_to_gap=bool(solvers.optimal_to_requested_gap.all()),
            module_validation_complete=False, exposed_endpoint_comparison_only=True))
        lines = ["# NE、GeneMANIA参考赋权与PCSF分模块比较", "", f"运行：{self.c['run_id']}。三条路线分别运行；默认版本未改。", "",
            "## 1. PPI单因素NE", "", "只改gene_gene边权；其余六种关系、HPO输入、候选全集、传播参数和关系预算不变。NE64/128为按连通分量的谱近似，局部K=20，alpha=0.9；仅给原有PPI边重新赋权，负的近似值/极小值排除并逐边记录。小分量精确计算。",
            "采用论文的T=P diag(1/column_sum(P)) P.T和f(lambda)=(1-alpha)lambda/(1-alpha lambda²)。原始支持约束、截负和谱截断是本项目的工程适配，不是官方完整NE复现；最终PPI不保持DSM。每个秩有保留完全相同边集合、使用原边权的support_control，检验单纯删边效应。完整图计算使用SciPy稀疏矩阵。", "",
            "| 谱秩 | 大分量最大截断误差谱范数上界（截负/限边前） | 保留无向PPI对数 |", "| --- | ---: | ---: |"]
        for rank, part in ne.groupby("rank"):
            lines.append(f"| {rank} | {part.tail_spectral_norm_bound.max():.6f} | {int(part.retained_pairs.sum())} |")
        lines += ["", "该上界用于揭示近似程度，不能把近似版本的结果外推为完整NE的优劣。", "",
            "## 2. GeneMANIA参考的权重学习", "", "构造STRING综合、非转移实验支持、Reactome共通路三个基因核。用输入HPO直接关联的已有基因，20%作为结构检查留出，最多80个种子；正种子对与PPI连接度分层匹配的随机基因对做非负ridge对齐，向等权先验收缩。随机对是拓扑参照，不是已证实阴性基因。未使用Emmer/Goedeke/其他筛选读数，也未使用外部验证GO注释。",
            "GM_prior为三个核等权对照；GM_learned为学习权重。两个PPI核按权重混合；保持gene→HPO原预算0.15，其余0.85分配给PPI和通路。将基因核权重转成异质图预算是本项目适配，与官方GeneMANIA的二分类回归、偏置和传播不完全相同。种子留出仍共享背景知识，只用于结构诊断。", "",
            "| 输入 | 方法 | 综合PPI | 实验PPI | 共通路 |", "| --- | --- | ---: | ---: | ---: |"]
        for query in self.t["queries"]:
            weights = self.read(self.proc/"weighting"/(query["name"]+"_weights.parquet"))
            for method, part in weights.groupby("method", sort=False):
                w = part.set_index("network").weight
                lines.append(f"| {query['name']} | {method} | {w['STRING_combined']:.6f} | {w['STRING_experimental']:.6f} | {w['Reactome_copathway']:.6f} |")
        lines += ["", "## 3. 绝对实验结果", "", "完整实测基因总体内排序；作者未检出不称确定阴性。以下脂质输入为主；两种输入、13个条件、方向与排除跨研究已知命中的敏感性结果均在functional_metrics.csv。AP是筛选检出排序的平均精确率。", "",
            "| 终点 | 方法 | 实测基因 | 作者阳性 | AP | Top500命中 | Recall@500 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in focus.itertuples(index=False):
            lines.append(f"| {row.assay}/{row.direction} | {row.method} | {row.measured_genes} | {row.assay_hits} | {row.AP:.8f} | {row.top500_hits} | {row.top500_hits/row.assay_hits if row.assay_hits else 0:.6f} |")
        lines += ["", "paired_bootstrap.csv记录与C0配对的AP差及区间；基因重采样是开发性描述，不能替代按研究外推或新的盲测。support_control只控制边集合，不能证明被排除的边是假边。", "",
            "## 4. PCSF独立模块比较", "", "固定原版C0分数、原图、前300基因+80通路候选；NE和学习权重均不参与。PCSF以固定前50基因作有奖终端，其余节点可作连接节点；边成本=0.05+1-边权/max边权，奖赏为相对候选90%分位数的分数，截顶5。beta=1、omega=2；dummy根仅连接终端。SciPy HiGHS求解真正PCSF目标，不声称复现OmicsIntegrator的msgsteiner或深度约束。",
            "优化目标为边成本+omega×树数-beta×已收集奖赏。MILP状态、时间上限、相对gap逐次保存；有可行解不等于已证最优。5–150基因范围外的组件保留审计。", "",
            "| 输入 | 方法 | 合格模块 | 不重复基因 | 固定分数边噪声Jaccard均值 |", "| --- | --- | ---: | ---: | ---: |"]
        for query in self.t["queries"]:
            for method in ["Leiden", "PCSF"]:
                part = modules.loc[modules["query"].eq(query["name"])&modules.method.eq(method)]
                genes = set(g for members in part.gene_ids for g in members)
                st = stability.loc[stability["query"].eq(query["name"])&stability.method.eq(method)]
                value = f"{st.best_gene_Jaccard.mean():.6f}" if len(st) else "NA"
                lines.append(f"| {query['name']} | {method} | {len(part)} | {len(genes)} | {value} |")
        lines += ["", f"PCSF基础及扰动求解共{len(solvers)}次，其中{int(solvers.optimal_to_requested_gap.sum())}次达到声明gap。每个输入做{self.c['pcsf']['edge_noise_runs']}次、sigma=0.1的共享边噪声比较，只检验模块算法在固定分数下的稳定性。尚未完成HPO删减、重算全图分数、匹配随机输入等完整机制验证；不能继承历史模块的验证结论。module_functional_overlap.csv仅描述覆盖作者命中，不用于选参，不是独立验证。", "",
            "## 5. 验收与决策", "", f"全套测试：{tests['summary']}。C0分数精确复现；所有65,692个基因仍输出；未覆盖原始数据及默认入口。", "",
            "当前不自动替换默认算法。先看NE与相同边集合对照、两个谱秩是否一致；权重学习需超过等权对照；PCSF根据目标、求解gap和独立稳定性决定是否进入下一轮。任何单个已暴露筛选的改善都不能作为独立泛化或因果机制证明。", "",
            "## 方法来源", "", "- NE：Nature Communications (2018), DOI 10.1038/s41467-018-05469-x，PMID 30082777，PMCID PMC6078978。",
            "- GeneMANIA：Genome Biology (2008), DOI 10.1186/gb-2008-9-s1-s4，PMID 18613948，PMCID PMC2447538。",
            "- Omics Integrator / PCSF：PLOS Computational Biology (2016), DOI 10.1371/journal.pcbi.1004879，PMID 27096930，PMCID PMC4838263。", "",
            "复现：python scripts/run_cardio_network_methods.py；核验：追加 --stage verify。路径相对于仓库，可迁移服务器；不需要GPU。", ""]
        p = self.out/"report_zh.md"
        p.write_text("\n".join(lines), encoding="utf-8")
        self.count("reported_ranking_methods", len(focus.method.unique()), len(focus.method.unique()))
        self.complete("report", [p, decision])

    def seal(self) -> None:
        """Seal finite results and verify all inherited input hashes."""
        for stage in ["freeze", "prepare", "predict", "modules", "evaluate", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Cannot seal incomplete stage "+stage)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name!="completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), software=runtime_versions(), default_changed=False,
            new_blind_validation=False, independent_routes=True, relative_paths_only=True))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Resume only verified stages and leave sealed historical bytes untouched."""
        if stage=="verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        actions = dict(freeze=self.freeze, prepare=self.prepare, predict=self.predict, modules=self.modules,
            evaluate=self.evaluate, test=self.tests, report=self.report)
        if stage!="all" and stage not in actions:
            raise ValueError("Unknown network methods stage")
        for name, action in actions.items():
            action()
            if stage==name:
                return
        self.seal()
