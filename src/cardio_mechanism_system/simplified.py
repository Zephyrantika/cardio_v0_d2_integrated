"""HiPhive-independent mechanism support with clamped phenotype diffusion.

This is regularized harmonic extension, closely related to absorbing random
walks. It is an alternative boundary condition, not a novel learning method
or a claim that network smoothing solves missing biological evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import dijkstra

from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from cardio_mechanism_system.mechanism import (
    _partition, delete_node, membership_consensus, perturb_relations,
)


@dataclass(frozen=True)
class ClampedResult:
    """Raw boundary potentials and finite numerical-trajectory support."""

    scores: np.ndarray
    accumulated_incoming: np.ndarray
    affinity: csr_matrix
    kernel: csr_matrix
    diagnostics: dict[str, Any]


def clamped_diffusion(
    relations: dict[str, csr_matrix], seeds: np.ndarray,
    budget: dict[str, dict[str, float]], *, continuation: float = .7,
    tolerance: float = 1e-10, max_iterations: int = 500,
) -> ClampedResult:
    """Hold observed HPO potentials fixed at every iteration, without RWR.

    P is relation-budgeted; W=(P+P.T)/2 without diagonal; Q=D^-1 W.
    x_A=y_A, x_F <- continuation * (Q x)_F.
    Equivalently minimize graph Dirichlet energy plus a degree-weighted
    quadratic penalty on free potentials. Zero initialization is numerical,
    not a claim that unlabelled genes are negative examples.
    """
    if not 0 < continuation < 1 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid clamped diffusion settings")
    transition = compose_transition_matrix(relations, budget)
    seeds = np.asarray(seeds, dtype=float)
    if (seeds.shape != (transition.shape[0],) or not np.isfinite(seeds).all()
            or (seeds < 0).any() or seeds.sum() <= 0):
        raise ValueError("Invalid boundary vector")
    boundary = seeds / seeds.sum()
    anchors = boundary > 0
    affinity = ((transition + transition.T) * .5).tocsr()
    affinity.setdiag(0)
    affinity.eliminate_zeros()
    degrees = np.asarray(affinity.sum(axis=1)).ravel()
    inv = np.divide(1., degrees, out=np.zeros_like(degrees), where=degrees > 0)
    kernel = (diags(inv) @ affinity).tocsr()
    scores, cumulative = boundary.copy(), np.zeros(len(seeds))
    maximum_error = 0.
    for iteration in range(1, max_iterations + 1):
        incoming = continuation * (kernel @ scores)
        cumulative += incoming
        updated = incoming.copy()
        updated[anchors] = boundary[anchors]
        maximum_error = max(maximum_error, float(np.max(np.abs(updated[anchors] - boundary[anchors]))))
        difference = float(np.max(np.abs(updated - scores)))
        scores = updated
        if difference <= tolerance:
            break
    else:
        raise ValueError("Clamped diffusion failed to converge")
    residual = scores - continuation * (kernel @ scores)
    residual[anchors] = 0
    return ClampedResult(scores, cumulative, affinity, kernel, {
        "algorithm": "regularized_harmonic_extension_clamped_positive_hpo",
        "converged": True, "iterations": iteration,
        "maximum_iteration_difference": difference,
        "free_equation_max_residual": float(np.max(np.abs(residual))),
        "maximum_boundary_error_all_iterations": maximum_error,
        "continuation": continuation, "boundary_nodes": int(anchors.sum()),
        "unobserved_hpo_clamped_negative": False,
        "relation_budget_before_symmetrization": True,
        "heterogeneous_directions_symmetrized_for_harmonic_energy": True,
        "trajectory_scope": "finite_numerical_diffusion_iterations_not_biological_time",
        "causal_interpretation_allowed": False,
    })


def partition_potentials(
    scores: np.ndarray, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    modules: dict[str, Any], *, seed: int,
) -> pd.DataFrame:
    """Reuse the established signal-weighted Leiden implementation unchanged."""
    normalized = scores / scores.sum() if scores.sum() else scores
    frame, _ = _partition(normalized, relations, nodes, modules, seed)
    return frame


def assess_stability(
    base_modules: pd.DataFrame, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    seeds: np.ndarray, module_config: dict[str, Any], settings: dict[str, Any],
    solver: Callable[[dict[str, csr_matrix], np.ndarray], np.ndarray], *, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use predeclared gates and identical disturbances for alternative solvers.

    All candidates remain available. Passing this gate means stability under
    tested disturbances, not increased accuracy or independent validation.
    """
    rng = np.random.default_rng(seed)
    records, trials = [], []
    modes = {mode: int(settings["runs_per_mode"]) for mode in (
        "hpo_dropout", "edge_noise", "network_subsample",
    )}
    modes["leiden_seed"] = int(settings["leiden_seed_runs"])
    for mode, repeats in modes.items():
        for run in range(repeats):
            vector, graph, partition_seed, effective = seeds.copy(), relations, seed, True
            if mode == "hpo_dropout":
                indices = np.flatnonzero(vector > 0)
                count = min(len(indices) - 1, max(1, round(len(indices) * settings["drop_fraction"])))
                effective = count > 0
                if effective:
                    vector[rng.choice(indices, count, replace=False)] = 0
                    vector /= vector.sum()
            elif mode == "leiden_seed":
                partition_seed = int(rng.integers(0, 2**31 - 1))
            else:
                graph = perturb_relations(
                    relations, rng, mode=mode, drop_fraction=settings["drop_fraction"],
                    noise_sigma=settings["edge_noise_sigma"],
                )
                effective = any((graph[key] - relations[key]).nnz for key in graph)
            found = partition_potentials(solver(graph, vector), graph, nodes, module_config,
                                         seed=partition_seed) if effective else base_modules
            options = [set(map(str, values)) for values in found.gene_ids]
            trials.append({"mode": mode, "run": run, "effective_perturbation": bool(effective),
                           "reason": "applied" if effective else "no_removable_hpo_or_unchanged_edges"})
            for row in base_modules.itertuples(index=False):
                members = set(map(str, row.gene_ids))
                similarities = [len(members & other) / len(members | other) for other in options]
                best = int(np.argmax(similarities)) if options else None
                records.append({
                    "module_id": row.module_id, "mode": mode, "run": run,
                    "effective_perturbation": bool(effective),
                    "matched_gene_jaccard": similarities[best] if best is not None else 0.,
                    "matched_gene_ids": sorted(options[best], key=int) if best is not None else [],
                })
    runs = pd.DataFrame(records, columns=["module_id", "mode", "run", "effective_perturbation",
                                         "matched_gene_jaccard", "matched_gene_ids"])
    trial_table = pd.DataFrame(trials)
    consensus = membership_consensus(base_modules, runs)
    selected = runs.loc[runs.effective_perturbation]
    active_modes = set(trial_table.loc[trial_table.effective_perturbation, "mode"])
    module_rows = []
    for row in base_modules.to_dict("records"):
        subset = selected.loc[selected.module_id.eq(row["module_id"])]
        mode_means = subset.groupby("mode").matched_gene_jaccard.mean().to_dict()
        core = set(map(str, row["gene_ids"]))
        for mode in sorted(active_modes):
            mode_runs = subset.loc[subset["mode"].eq(mode)]
            core &= {g for g in core if len(mode_runs) and
                     sum(g in set(map(str, members)) for members in mode_runs.matched_gene_ids)
                     / len(mode_runs) >= settings["core_frequency"]}
        required = {"edge_noise", "network_subsample", "leiden_seed"}
        stable = (required <= active_modes and len(core) >= int(module_config["minimum_genes"])
                  and all(value >= settings["minimum_mode_jaccard"] for value in mode_means.values()))
        row.update({
            "stability_mean_jaccard": float(subset.matched_gene_jaccard.mean()) if len(subset) else None,
            "minimum_mode_jaccard": min(mode_means.values()) if mode_means else None,
            "effective_stability_runs": len(subset),
            "stable_core_gene_ids": sorted(core, key=int), "stable_core_gene_count": len(core),
            "passes_stability_gate": bool(stable),
            "hpo_dropout_evaluable": "hpo_dropout" in active_modes,
            "stability_scope": "tested_modes_only_not_biological_validation",
            "stability_rejection_reasons": ([] if stable else
                (["missing_required_effective_modes"] if not required <= active_modes else [])
                + (["insufficient_core_genes"] if len(core) < int(module_config["minimum_genes"]) else [])
                + [f"{mode}_mean_jaccard_below_threshold" for mode, value in mode_means.items()
                   if value < settings["minimum_mode_jaccard"]]),
        })
        for mode in modes:
            row[f"{mode}_mean_jaccard"] = mode_means.get(mode)
        module_rows.append(row)
    columns = list(base_modules.columns) + [
        "stability_mean_jaccard", "minimum_mode_jaccard", "effective_stability_runs",
        "stable_core_gene_ids", "stable_core_gene_count", "passes_stability_gate",
        "hpo_dropout_evaluable", "stability_scope", "stability_rejection_reasons",
    ] + [f"{mode}_mean_jaccard" for mode in modes]
    return pd.DataFrame(module_rows, columns=columns), runs, consensus, trial_table


def current_paths(
    result: ClampedResult, nodes: pd.DataFrame, seeds: np.ndarray,
    targets: list[str], *, maximum_edges: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find model-aligned paths following decreasing potentials on actual edges.

    Each edge carries conductance times potential difference. A path shows
    support in this mechanism model, not the internals of HiPhive.
    """
    edges = result.affinity.tocoo()
    drops = result.scores[edges.row] - result.scores[edges.col]
    keep = drops > 0
    rows, cols, weights = edges.row[keep], edges.col[keep], edges.data[keep]
    probability = np.asarray(result.kernel[rows, cols]).ravel()
    costs = -np.log(np.clip(probability * result.diagnostics["continuation"], 1e-300, 1.))
    graph = csr_matrix((costs, (rows, cols)), shape=result.affinity.shape)
    anchors = np.flatnonzero(seeds > 0)
    boundary = seeds / seeds.sum()
    index = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    best: dict[str, tuple[float, list[int]]] = {}
    for anchor in anchors:
        distances, predecessor = dijkstra(graph, directed=True, indices=int(anchor), return_predecessors=True)
        for gene in targets:
            target = int(index[gene])
            if not np.isfinite(distances[target]):
                continue
            path, cursor = [target], target
            while cursor != anchor and len(path) <= maximum_edges:
                cursor = int(predecessor[cursor])
                if cursor < 0:
                    break
                path.append(cursor)
            if cursor != anchor or len(path) - 1 > maximum_edges:
                continue
            path.reverse()
            cost = float(distances[target] - np.log(boundary[anchor]))
            if gene not in best or (cost, path) < best[gene]:
                best[gene] = cost, path
    records, audits = [], []
    for gene in targets:
        if gene not in best:
            audits.append({"gene_id": gene, "reason": "no_descending_current_path_within_edge_limit"})
            continue
        cost, path = best[gene]
        records.append({
            "gene_id": gene, "node_indices": path,
            "node_ids": nodes.iloc[path].node_id.astype(str).tolist(),
            "node_types": nodes.iloc[path].node_type.astype(str).tolist(),
            "edge_conductances": [float(result.affinity[a, b]) for a, b in zip(path, path[1:])],
            "edge_currents": [float(result.affinity[a, b] * (result.scores[a] - result.scores[b]))
                              for a, b in zip(path, path[1:])],
            "path_cost": cost, "scope": "clamped_diffusion_support_not_hiphive_internal_or_causal",
        })
    return pd.DataFrame(records, columns=["gene_id", "node_indices", "node_ids", "node_types",
        "edge_conductances", "edge_currents", "path_cost", "scope"]), pd.DataFrame(audits, columns=["gene_id", "reason"])


def clamped_node_contributions(
    base: ClampedResult, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    seeds: np.ndarray, modules: pd.DataFrame, budget: dict[str, dict[str, float]],
    diffusion: dict[str, Any], *, maximum_nodes: int = 10,
) -> pd.DataFrame:
    """Delete candidate nodes and recompute support for other accepted-module genes."""
    targets = {int(i) for members in modules.node_indices for i in members
               if nodes.iloc[int(i)].node_type == "gene"}
    ordered = sorted(targets, key=lambda i: (-base.scores[i], i))[:maximum_nodes]
    records = []
    for node in ordered:
        changed = clamped_diffusion(delete_node(relations, node), seeds, budget, **diffusion)
        others = sorted(targets - {node})
        before, after = float(base.scores[others].sum()), float(changed.scores[others].sum())
        records.append({
            "gene_id": str(nodes.iloc[node].node_id), "node_index": node,
            "steady_potential": float(base.scores[node]),
            "finite_iteration_incoming_support": float(base.accumulated_incoming[node]),
            "other_module_gene_support_before": before, "other_module_gene_support_after": after,
            "signed_support_delta": before - after,
            "relative_support_delta": (before - after) / before if before else 0.,
            "scope": "network_sensitivity_not_biological_regulation_or_causation",
        })
    return pd.DataFrame(records, columns=["gene_id", "node_index", "steady_potential",
        "finite_iteration_incoming_support", "other_module_gene_support_before",
        "other_module_gene_support_after", "signed_support_delta", "relative_support_delta", "scope"])


def describe_pathways(
    modules: pd.DataFrame, candidates: list[str], gene_pathway: pd.DataFrame,
    names: pd.DataFrame, registry: pd.DataFrame, *, minimum_genes: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply ordinary ORA to every discovered module and eligible pathway.

    Reactome participates in graph construction and module selection; these
    p/q values are descriptive and do not control selection-induced bias.
    Unlabelled genes in this universe are a sampling background, not negatives.
    """
    from scipy.stats import hypergeom
    from cardio_mechanism_system.statistics import benjamini_hochberg
    source = gene_pathway[["gene_id", "pathway_id"]].copy()
    source["gene_id"] = source.gene_id.astype(str)
    outside = ~source.gene_id.isin(set(candidates))
    audit = source.loc[outside].copy()
    audit["reason"] = "outside_human_candidate_scope"
    selected = source.loc[~outside].copy()
    duplicate = selected.duplicated(["gene_id", "pathway_id"])
    duplicates = selected.loc[duplicate].copy()
    duplicates["reason"] = "duplicate_annotation"
    audit = pd.concat([audit, duplicates], ignore_index=True)
    selected = selected.loc[~duplicate]
    background = set(selected.gene_id)
    groups = {str(k): set(v.gene_id) for k, v in selected.groupby("pathway_id")}
    groups = {k: v for k, v in groups.items() if len(v) >= minimum_genes}
    name_map = names.set_index("pathway_id").pathway_name.to_dict()
    categories = registry.groupby("pathway_id").category.apply(lambda v: sorted(set(v))).to_dict()
    records = []
    for module in modules.itertuples(index=False):
        genes = set(map(str, module.gene_ids)) & background
        for term, members in sorted(groups.items()):
            overlap = genes & members
            records.append({
                "module_id": module.module_id, "pathway_id": term, "pathway_name": name_map.get(term, term),
                "categories": categories.get(term, []), "overlap_gene_count": len(overlap),
                "overlap_gene_ids": sorted(overlap, key=int), "module_annotated_genes": len(genes),
                "background_genes": len(background), "term_background_genes": len(members),
                "p_value": float(hypergeom.sf(len(overlap) - 1, len(background), len(members), len(genes))),
                "passes_module_stability_gate": bool(module.passes_stability_gate),
                "scope": "reused_graph_annotation_descriptive_not_independent_validation",
            })
    result = pd.DataFrame(records, columns=["module_id", "pathway_id", "pathway_name", "categories",
        "overlap_gene_count", "overlap_gene_ids", "module_annotated_genes", "background_genes",
        "term_background_genes", "p_value", "passes_module_stability_gate", "scope"])
    result["q_value"] = benjamini_hochberg(result.p_value.to_numpy(dtype=float))
    return result, audit, {
        "input_annotations": len(source), "output_annotations": len(selected), "removed_annotations": len(audit),
        "unresolved_identifiers": int(outside.sum()), "tested_module_term_pairs": len(result),
        "bh_family": "all_discovered_modules_x_all_eligible_reactome_terms_including_zero_overlaps",
        "background_gene_count": len(background), "post_selection_adjusted": False,
    }
