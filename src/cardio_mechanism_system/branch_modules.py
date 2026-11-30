"""Paired module comparison on a fixed signal-weighted candidate projection."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components

from cardio_mechanism_system.mechanism import MECHANISM_RELATIONS

MODULE_COLUMNS = ["module_id", "node_indices", "gene_ids", "pathway_ids", "gene_count",
                  "signal_mass", "uniform_occupancy_ratio"]


def candidate_projection(
    scores: np.ndarray, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    config: dict[str, Any], *, full: bool = False,
) -> tuple[np.ndarray, csr_matrix]:
    """Reproduce the existing Leiden upper-triangle and signal weights exactly."""
    normalized = scores / scores.sum() if scores.sum() else scores
    if full:
        selected = np.arange(len(nodes), dtype=int)
    else:
        indices = []
        for kind, cap in (("gene", config["top_genes"]), ("pathway", config["top_pathways"])):
            available = nodes.loc[nodes.node_type.eq(kind), "node_index"].to_numpy(int)
            order = np.lexsort((available, -normalized[available]))
            indices.extend(int(i) for i in available[order[:int(cap)]] if normalized[i] > 0)
        selected = np.asarray(sorted(indices), dtype=int)
    adjacency = sum((relations[name] for name in MECHANISM_RELATIONS),
                    csr_matrix(relations["gene_gene"].shape))
    upper = triu(adjacency[selected][:, selected], k=1).tocoo()
    signal = np.log1p(normalized[selected] * len(nodes))
    weights = upper.data * np.sqrt(signal[upper.row] * signal[upper.col])
    weighted = csr_matrix((weights, (upper.row, upper.col)), shape=(len(selected), len(selected)))
    weighted.eliminate_zeros()
    return selected, (weighted + weighted.T).tocsr()


def conductance(graph: csr_matrix, members: list[int] | np.ndarray) -> dict[str, float | None]:
    """Compute cut/min(volume sides); a zero-volume side is undefined."""
    indices = np.asarray(members, dtype=int)
    if len(np.unique(indices)) != len(indices) or (indices < 0).any() or (indices >= graph.shape[0]).any():
        raise ValueError("Invalid module vertices")
    degree = np.asarray(graph.sum(axis=1)).ravel()
    volume = float(degree[indices].sum())
    complement = max(0., float(degree.sum() - volume))
    cut = max(0., volume - float(graph[indices][:, indices].sum()))
    denominator = min(volume, complement)
    return {"cut": cut, "volume": volume, "complement_volume": complement,
            "conductance": cut / denominator if denominator > 0 else None}


def local_modules(
    scores: np.ndarray, selected: np.ndarray, graph: csr_matrix, nodes: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Scan distinct root-connected prefixes, retaining an explicit exclusion audit."""
    columns = ["prefix_size", "node_indices", "gene_count", "vertex_count", "cut", "volume",
               "complement_volume", "conductance", "eligible", "exclusion_reason", "selected"]
    empty = pd.DataFrame(columns=MODULE_COLUMNS)
    minimum, maximum = int(config["minimum_genes"]), int(config["maximum_genes"])
    if not len(selected):
        return empty, pd.DataFrame(columns=columns), {"root_node_index": None, "reason": "empty_candidates"}
    _, labels = connected_components(graph, directed=False)
    genes = nodes.iloc[selected].node_type.eq("gene").to_numpy()
    component_genes = np.bincount(labels, weights=genes)
    order = np.lexsort((selected, -scores[selected]))
    roots = [i for i in order if genes[i] and component_genes[labels[i]] >= minimum]
    if not roots:
        return empty, pd.DataFrame(columns=columns), {"root_node_index": None, "reason": "no_component_with_minimum_genes"}
    root, seen, records = int(roots[0]), set(), []
    for stop in range(1, len(order) + 1):
        prefix = order[:stop]
        if root not in prefix:
            continue
        _, local_labels = connected_components(graph[prefix][:, prefix], directed=False)
        root_label = local_labels[int(np.flatnonzero(prefix == root)[0])]
        members = np.sort(prefix[local_labels == root_label])
        signature = tuple(selected[members].tolist())
        if signature in seen:
            continue
        seen.add(signature)
        count = int(genes[members].sum())
        metric = conductance(graph, members)
        reason = ("gene_count_below_minimum" if count < minimum else
                  "gene_count_above_maximum" if count > maximum else
                  "zero_volume_side" if metric["conductance"] is None else "")
        records.append({"prefix_size": stop, "node_indices": list(signature), "gene_count": count,
                        "vertex_count": len(members), **metric, "eligible": not reason,
                        "exclusion_reason": reason, "selected": False})
    eligible = [row for row in records if row["eligible"]]
    metadata = {"root_node_index": int(selected[root]), "root_gene_id": str(nodes.iloc[selected[root]].node_id),
                "distinct_sets": len(records), "eligible_sets": len(eligible),
                "reason": "selected" if eligible else "no_admissible_set"}
    if not eligible:
        return empty, pd.DataFrame(records, columns=columns), metadata
    best = min(eligible, key=lambda r: (r["conductance"], r["gene_count"], r["vertex_count"], tuple(r["node_indices"])))
    best["selected"] = True
    members = best["node_indices"]
    normalized = scores / scores.sum()
    mass = float(normalized[members].sum())
    chosen = nodes.iloc[members]
    record = {"module_id": "M001", "node_indices": members,
              "gene_ids": sorted(chosen.loc[chosen.node_type.eq("gene"), "node_id"].astype(str), key=int),
              "pathway_ids": sorted(chosen.loc[chosen.node_type.eq("pathway"), "node_id"].astype(str)),
              "gene_count": best["gene_count"], "signal_mass": mass,
              "uniform_occupancy_ratio": mass / (len(members) / len(nodes))}
    return pd.DataFrame([record], columns=MODULE_COLUMNS), pd.DataFrame(records, columns=columns), metadata


def match_trials(base: pd.DataFrame, trial: pd.DataFrame) -> list[dict[str, Any]]:
    """Match by maximum gene Jaccard; separately expose primary selection swaps."""
    options = [set(map(str, values)) for values in trial.gene_ids]
    records = []
    for row in base.itertuples(index=False):
        genes = set(map(str, row.gene_ids))
        values = [len(genes & other) / len(genes | other) for other in options]
        best = int(np.argmax(values)) if values else None
        records.append({"module_id": row.module_id,
            "matched_gene_jaccard": values[best] if best is not None else 0.,
            "matched_module_id": str(trial.iloc[best].module_id) if best is not None else "",
            "matched_gene_ids": sorted(options[best], key=int) if best is not None else [],
            "primary_gene_jaccard": values[0] if values else 0.})
    return records


def summarize_stability(
    base: pd.DataFrame, matches: pd.DataFrame, settings: dict[str, Any], *, method: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply paired graph gates and a distinct extra Leiden random-seed gate."""
    records, membership = [], []
    modes = list(settings["graph_modes"])
    for row in base.to_dict("records"):
        subset = matches.loc[matches.module_id.eq(row["module_id"]) & matches.effective_perturbation]
        means = subset.groupby("mode").matched_gene_jaccard.mean().to_dict()
        complete = all(len(subset.loc[subset["mode"].eq(m)]) == settings["runs_per_mode"] for m in modes)
        core = set(map(str, row["gene_ids"]))
        for mode in modes + ["algorithm_seed"]:
            runs = subset.loc[subset["mode"].eq(mode)]
            retained = set()
            for gene in map(str, row["gene_ids"]):
                frequency = sum(gene in set(map(str, x)) for x in runs.matched_gene_ids) / len(runs) if len(runs) else 0.
                membership.append({"module_id": row["module_id"], "gene_id": gene, "mode": mode,
                                   "frequency": frequency, "effective_runs": len(runs)})
                if frequency >= settings["core_frequency"]:
                    retained.add(gene)
            if mode in modes:
                core &= retained
        graph_pass = complete and len(core) >= settings["minimum_core_genes"] and all(
            means.get(m, 0.) >= settings["threshold_mode_mean_jaccard"] for m in modes)
        seed_runs = subset.loc[subset["mode"].eq("algorithm_seed")]
        seed_core = {g for g in core if len(seed_runs) and sum(g in set(map(str, x)) for x in seed_runs.matched_gene_ids)
                     / len(seed_runs) >= settings["core_frequency"]}
        seed_pass = (len(seed_runs) == settings["random_seed_runs"] and
                     means.get("algorithm_seed", 0.) >= settings["threshold_mode_mean_jaccard"] and
                     len(seed_core) >= settings["minimum_core_genes"])
        row.update({"stable_core_gene_ids": sorted(core, key=int), "stable_core_gene_count": len(core),
                    "passes_graph_gate": bool(graph_pass),
                    "passes_graph_and_seed_gate": bool(graph_pass and seed_pass) if method == "weighted_leiden" else bool(graph_pass),
                    "algorithm_seed_is_determinism_only": method == "local_conductance",
                    "hpo_dropout_evaluable": False, "hpo_dropout_status": "not_evaluable_single_active_HPO",
                    "effective_graph_runs": sum(len(subset.loc[subset["mode"].eq(m)]) for m in modes)})
        row.update({m + "_mean_jaccard": means.get(m) for m in modes + ["algorithm_seed"]})
        records.append(row)
    extra = ["stable_core_gene_ids", "stable_core_gene_count", "passes_graph_gate", "passes_graph_and_seed_gate",
             "algorithm_seed_is_determinism_only", "hpo_dropout_evaluable", "hpo_dropout_status", "effective_graph_runs"]
    extra += [m + "_mean_jaccard" for m in modes + ["algorithm_seed"]]
    return pd.DataFrame(records, columns=list(base.columns) + extra), pd.DataFrame(membership,
        columns=["module_id", "gene_id", "mode", "frequency", "effective_runs"])
