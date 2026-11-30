"""Alternating phenotype-constrained propagation and signal-weighted modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, triu

from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from phenotype_network_v0.models.rwr import run_rwr

MECHANISM_RELATIONS = ("gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
CANONICAL_PAIRS = {
    "hpo_hpo": "hpo_hpo", "hpo_gene": "gene_hpo", "gene_gene": "gene_gene",
    "gene_pathway": "pathway_gene", "pathway_pathway": "pathway_pathway",
}


@dataclass(frozen=True)
class MechanismResult:
    """Final sparse transition, occupancy, trajectory flow, and learned modules."""

    scores: np.ndarray
    transition: csr_matrix
    relations: dict[str, csr_matrix]
    modules: pd.DataFrame
    incoming_flow: np.ndarray
    diagnostics: dict[str, Any]


def _propagate(
    transition: csr_matrix, seeds: np.ndarray, config: dict[str, Any],
) -> tuple[np.ndarray, int, float]:
    result = run_rwr(
        transition, seeds, alpha=float(config["alpha"]),
        tolerance=float(config["tolerance"]), max_iterations=int(config["max_iterations"]),
    )
    if not result.converged:
        raise ValueError(f"Mechanism RWR did not converge in {result.iterations} iterations")
    return result.scores[:, 0], result.iterations, float(result.final_differences[0])


def traced_propagation(
    transition: csr_matrix, seeds: np.ndarray, config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Accumulate non-restart incoming flow along a convergent trajectory."""
    # Reuse the baseline validator before accumulating a trajectory.
    expected, iterations, _ = _propagate(transition, seeds, config)
    scores, flow = seeds.copy(), np.zeros(len(seeds))
    transpose = transition.T.tocsr()
    alpha = float(config["alpha"])
    for _ in range(iterations):
        incoming = (1 - alpha) * (transpose @ scores)
        flow += incoming
        scores = alpha * seeds + incoming
    if not np.allclose(scores, expected, atol=1e-12):
        raise ValueError("Trajectory and RWR endpoint disagree")
    return scores, flow, iterations


def _partition(
    scores: np.ndarray, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    config: dict[str, Any], seed: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    selected = []
    for kind, cap in (("gene", config["top_genes"]), ("pathway", config["top_pathways"])):
        indices = nodes.loc[nodes.node_type.eq(kind), "node_index"].to_numpy(dtype=int)
        order = np.lexsort((indices, -scores[indices]))
        selected.extend(int(i) for i in indices[order[:int(cap)]] if scores[i] > 0)
    selected = sorted(selected)
    columns = ["module_id", "node_indices", "gene_ids", "pathway_ids", "gene_count",
               "signal_mass", "uniform_occupancy_ratio"]
    if not selected:
        return pd.DataFrame(columns=columns), {"input_candidates": 0, "output_modules": 0, "removed_candidates": 0}
    adjacency = sum((relations[name] for name in MECHANISM_RELATIONS), csr_matrix(relations["gene_gene"].shape))
    small = triu(adjacency[selected][:, selected], k=1).tocoo()
    if not small.nnz:
        return pd.DataFrame(columns=columns), {"input_candidates": len(selected), "output_modules": 0,
                                              "removed_candidates": len(selected)}
    graph = ig.Graph(n=len(selected), edges=list(zip(small.row.tolist(), small.col.tolist())), directed=False)
    signal = np.log1p(scores[np.asarray(selected)] * len(nodes))
    weights = small.data * np.sqrt(signal[small.row] * signal[small.col])
    partition = leidenalg.find_partition(
        graph, leidenalg.RBConfigurationVertexPartition, weights=weights.tolist(),
        seed=int(seed), resolution_parameter=float(config["resolution"]),
    )
    types = nodes.node_type.to_numpy()
    ids = nodes.node_id.astype(str).to_numpy()
    records = []
    for community in partition:
        indices = sorted(selected[int(i)] for i in community)
        genes = sorted((ids[i] for i in indices if types[i] == "gene"), key=int)
        if not int(config["minimum_genes"]) <= len(genes) <= int(config["maximum_genes"]):
            continue
        mass = float(scores[indices].sum())
        records.append({
            "node_indices": indices, "gene_ids": genes,
            "pathway_ids": sorted(ids[i] for i in indices if types[i] == "pathway"),
            "gene_count": len(genes), "signal_mass": mass,
            "uniform_occupancy_ratio": mass / (len(indices) / len(nodes)),
        })
    records.sort(key=lambda row: (-row["signal_mass"], tuple(map(int, row["gene_ids"]))))
    for i, row in enumerate(records, start=1):
        row["module_id"] = f"M{i:03d}"
    return pd.DataFrame(records, columns=columns), {
        "input_candidates": len(partition), "output_modules": len(records),
        "removed_candidates": len(partition) - len(records), "unresolved_identifiers": 0,
    }


def _feedback(
    original: dict[str, csr_matrix], modules: pd.DataFrame, strength: float,
) -> dict[str, csr_matrix]:
    size = original["gene_gene"].shape[0]
    labels = np.full(size, -1, dtype=int)
    for label, members in enumerate(modules.node_indices):
        labels[np.asarray(members, dtype=int)] = label
    updated = dict(original)
    if strength == 0:
        return updated
    for name in MECHANISM_RELATIONS:
        matrix = original[name].tocoo(copy=True)
        same = (labels[matrix.row] >= 0) & (labels[matrix.row] == labels[matrix.col])
        matrix.data[same] *= 1 + strength
        updated[name] = matrix.tocsr()
    return updated


def learn_mechanism(
    relations: dict[str, csr_matrix], nodes: pd.DataFrame, seeds: np.ndarray,
    config: dict[str, Any], *, seed: int, trace: bool = True,
) -> MechanismResult:
    """Keep HPO restart fixed while modules and cross-layer propagation interact.

    This is an explicit heuristic alternating solver, not a trained GNN, a
    causal estimator, or proof that a detected module is immunometabolic.
    Feedback always starts from the original edges; it does not compound.
    """
    budget, propagation, module_config = config["relation_budget"], config["propagation"], config["modules"]
    transition = compose_transition_matrix(relations, budget)
    scores, iterations, difference = _propagate(transition, seeds, propagation)
    previous = None
    rounds, partition_fixed = [], False
    effective = relations
    for round_index in range(int(module_config["rounds"])):
        modules, counts = _partition(scores, effective, nodes, module_config, seed)
        signature = frozenset(frozenset(map(int, members)) for members in modules.node_indices)
        rounds.append({"round": round_index, **counts})
        if signature == previous:
            partition_fixed = True
            break
        previous = signature
        if float(module_config["feedback_strength"]) == 0:
            # The transition and deterministic partition are unchanged. Avoid
            # recomputing the same full-graph propagation during disturbances.
            continue
        effective = _feedback(relations, modules, float(module_config["feedback_strength"]))
        transition = compose_transition_matrix(effective, budget)
        scores, iterations, difference = _propagate(transition, seeds, propagation)
    modules, final_counts = _partition(scores, effective, nodes, module_config, seed)
    flow = np.zeros(len(nodes))
    if trace:
        scores, flow, iterations = traced_propagation(transition, seeds, propagation)
    return MechanismResult(scores, transition, effective, modules, flow, {
        "algorithm": "phenotype_constrained_alternating_signal_leiden",
        "propagation_converged": True, "propagation_iterations": iterations,
        "final_l1_difference": difference, "module_rounds": rounds,
        "partition_fixed_point": partition_fixed, "final_module_selection": final_counts,
        "phenotype_restart_persistent": True, "causal_interpretation_allowed": False,
        "trajectory_scope": "final_module_conditioned_transition",
    })


def perturb_relations(
    relations: dict[str, csr_matrix], rng: np.random.Generator, *, mode: str,
    drop_fraction: float, noise_sigma: float,
) -> dict[str, csr_matrix]:
    """Perturb canonical edges once and preserve all reverse/symmetric pairs."""
    if mode not in {"edge_noise", "network_subsample"}:
        raise ValueError("Unknown network perturbation")
    updated = {}
    for forward, reverse in CANONICAL_PAIRS.items():
        symmetric = forward == reverse
        coo = (triu(relations[forward], k=0) if symmetric else relations[forward]).tocoo()
        data = coo.data.copy()
        if mode == "edge_noise":
            data *= np.exp(rng.normal(0, noise_sigma, size=len(data)))
        else:
            data *= rng.random(len(data)) >= drop_fraction
        matrix = csr_matrix((data, (coo.row, coo.col)), shape=coo.shape)
        matrix.eliminate_zeros()
        if symmetric:
            matrix = matrix + matrix.T - diags(matrix.diagonal())
            updated[forward] = matrix.tocsr()
        else:
            updated[forward], updated[reverse] = matrix, matrix.T.tocsr()
    return updated


def module_stability(
    base: MechanismResult, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    seeds: np.ndarray, config: dict[str, Any], *, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rerun the entire alternating mechanism under three seeded disturbances."""
    rng = np.random.default_rng(seed)
    settings = config["stability"]
    logs = []
    modes = {mode: int(settings["runs_per_mode"]) for mode in (
        "hpo_dropout", "edge_noise", "network_subsample",
    )}
    if int(settings.get("leiden_seed_runs", 0)):
        modes["leiden_seed"] = int(settings["leiden_seed_runs"])
    for mode, repeats in modes.items():
        for run in range(repeats):
            vector, graph = seeds.copy(), relations
            effective = True
            partition_seed = seed
            if mode == "hpo_dropout":
                indices = np.flatnonzero(vector > 0)
                remove = min(len(indices) - 1, max(1, round(len(indices) * float(settings["drop_fraction"]))))
                effective = remove > 0
                if effective:
                    vector[rng.choice(indices, size=remove, replace=False)] = 0
                    vector /= vector.sum()
            elif mode == "leiden_seed":
                partition_seed = int(rng.integers(0, 2**31 - 1))
            else:
                graph = perturb_relations(
                    relations, rng, mode=mode, drop_fraction=float(settings["drop_fraction"]),
                    noise_sigma=float(settings["edge_noise_sigma"]),
                )
                effective = any(
                    (graph[name] - relations[name]).nnz > 0 for name in graph
                )
            perturbed = learn_mechanism(
                graph, nodes, vector, config, seed=partition_seed, trace=False,
            ) if effective else base
            for row in base.modules.itertuples(index=False):
                members = set(row.gene_ids)
                options = [set(values) for values in perturbed.modules.gene_ids]
                similarities = [len(members & other) / len(members | other) for other in options]
                best = int(np.argmax(similarities)) if similarities else None
                jaccard = similarities[best] if best is not None else 0.0
                logs.append({"module_id": row.module_id, "mode": mode, "run": run,
                             "effective_perturbation": effective, "matched_gene_jaccard": jaccard,
                             "perturbed_module_count": len(options), "partition_seed": partition_seed,
                             "matched_gene_ids": sorted(options[best], key=int) if best is not None else []})
    runs = pd.DataFrame(logs, columns=[
        "module_id", "mode", "run", "effective_perturbation", "matched_gene_jaccard", "perturbed_module_count",
        "partition_seed", "matched_gene_ids",
    ])
    modules = base.modules.copy()
    if runs.empty:
        modules["stability_mean_jaccard"] = pd.Series(dtype=float)
        modules["effective_stability_runs"] = pd.Series(dtype=int)
    else:
        effective_runs = runs.loc[runs.effective_perturbation]
        means = effective_runs.groupby("module_id").matched_gene_jaccard.mean()
        counts = effective_runs.groupby("module_id").size()
        modules["stability_mean_jaccard"] = modules.module_id.map(means)
        modules["effective_stability_runs"] = modules.module_id.map(counts).fillna(0).astype(int)
    for quantile, name in ((.05, "q05"), (.5, "median"), (.95, "q95")):
        distribution = (
            pd.Series(dtype=float) if runs.empty
            else runs.loc[runs.effective_perturbation].groupby("module_id").matched_gene_jaccard.quantile(quantile)
        )
        modules[f"stability_jaccard_{name}"] = modules.module_id.map(distribution)
    return modules, runs


def membership_consensus(modules: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Report frequency in a best-matched module, not a biological probability."""
    records = []
    for module in modules.itertuples(index=False):
        selected = runs.loc[runs.module_id.eq(module.module_id) & runs.effective_perturbation]
        for gene in module.gene_ids:
            retained = sum(str(gene) in set(map(str, genes)) for genes in selected.matched_gene_ids)
            records.append({
                "module_id": module.module_id, "gene_id": str(gene),
                "effective_runs": len(selected), "retained_runs": retained,
                "membership_frequency": retained / len(selected) if len(selected) else None,
                "scope": "best_match_stability_not_biological_probability",
            })
    return pd.DataFrame(records, columns=[
        "module_id", "gene_id", "effective_runs", "retained_runs", "membership_frequency", "scope",
    ])


def delete_node(relations: dict[str, csr_matrix], node_index: int) -> dict[str, csr_matrix]:
    """Remove all incident edges before rebuilding relation normalization."""
    size = next(iter(relations.values())).shape[0]
    if not 0 <= node_index < size:
        raise ValueError("Invalid deletion node")
    keep = np.ones(size)
    keep[node_index] = 0
    mask = diags(keep)
    return {name: (mask @ matrix @ mask).tocsr() for name, matrix in relations.items()}


def node_contributions(
    base: MechanismResult, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    seeds: np.ndarray, config: dict[str, Any], *, seed: int,
) -> pd.DataFrame:
    """Measure influence on *other* module genes after full mechanism refitting."""
    module_nodes = sorted({int(i) for members in base.modules.node_indices for i in members})
    targets = {int(i) for i in module_nodes if nodes.iloc[i].node_type == "gene"}
    ordered = sorted(module_nodes, key=lambda i: (-base.incoming_flow[i], i))
    records = []
    for index in ordered[:int(config["explanations"]["top_nodes"])]:
        response = sorted(targets - {index})
        removed = learn_mechanism(delete_node(relations, index), nodes, seeds, config, seed=seed, trace=False)
        baseline_mass = float(base.scores[response].sum())
        changed_mass = float(removed.scores[response].sum())
        records.append({
            "node_index": index, "node_id": str(nodes.iloc[index].node_id),
            "node_type": str(nodes.iloc[index].node_type),
            "steady_state_score": float(base.scores[index]),
            "trajectory_incoming_flow_sum": float(base.incoming_flow[index]),
            "other_module_gene_mass_before": baseline_mass,
            "other_module_gene_mass_after": changed_mass, "signed_mass_delta": baseline_mass - changed_mass,
            "relative_mass_delta": (baseline_mass - changed_mass) / baseline_mass if baseline_mass else 0.0,
            "explanation_scope": "refitted_mechanism_not_hiphive",
        })
    return pd.DataFrame(records, columns=[
        "node_index", "node_id", "node_type", "steady_state_score", "trajectory_incoming_flow_sum",
        "other_module_gene_mass_before", "other_module_gene_mass_after", "signed_mass_delta",
        "relative_mass_delta", "explanation_scope",
    ])
