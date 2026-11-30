"""Bounded, relation-constrained paths and mechanistic edge ablations."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from phenotype_network_v0.models.explanations import remove_relation_edge
from cardio_mechanism_system.mechanism import MechanismResult, learn_mechanism

TEMPLATES = (
    ("hpo_gene",),
    ("hpo_hpo", "hpo_gene"),
    ("hpo_gene", "gene_gene"),
    ("hpo_gene", "gene_pathway", "pathway_gene"),
    ("hpo_hpo", "hpo_gene", "gene_gene"),
)
PATH_COLUMNS = ["gene_id", "path_rank", "node_indices", "node_ids", "node_types", "relations",
                "transition_probabilities", "path_cost", "path_score", "scope"]


def evidence_paths(
    result: MechanismResult, nodes: pd.DataFrame, seeds: np.ndarray,
    targets: Sequence[str], *, maximum_paths: int = 3, beam_width: int = 200,
) -> pd.DataFrame:
    """Search only graph-supported paths; bound intermediate search explicitly."""
    if maximum_paths < 1 or beam_width < 1:
        raise ValueError("Invalid path limits")
    probabilities = {
        name: matrix.sign().multiply(result.transition).tocsr()
        for name, matrix in result.relations.items()
    }
    index = nodes.set_index(["node_type", "node_id"]).node_index
    ids, types = nodes.node_id.astype(str).to_numpy(), nodes.node_type.astype(str).to_numpy()
    sources = np.flatnonzero(seeds > 0)
    records = []
    for gene in targets:
        target = int(index[("gene", str(gene))])
        candidates = {}
        for template in TEMPLATES:
            reachable = [None] * (len(template) + 1)
            reachable[-1] = np.zeros(len(nodes))
            reachable[-1][target] = 1
            for position in range(len(template) - 1, -1, -1):
                reachable[position] = np.asarray(
                    probabilities[template[position]] @ reachable[position + 1] > 0, dtype=float,
                )
            states = [
                ((int(source),), (), float(-np.log(seeds[source])))
                for source in sources if reachable[0][source]
            ]
            for position, relation in enumerate(template):
                next_states = []
                matrix = probabilities[relation]
                final = position == len(template) - 1
                for path, weights, cost in states:
                    row = matrix.getrow(path[-1])
                    for neighbor, probability in zip(row.indices, row.data, strict=True):
                        neighbor, probability = int(neighbor), float(probability)
                        if (
                            probability <= 0 or neighbor in path or not reachable[position + 1][neighbor]
                            or (final and neighbor != target)
                        ):
                            continue
                        next_states.append((
                            path + (neighbor,), weights + (probability,),
                            cost - float(np.log(probability)),
                        ))
                states = sorted(next_states, key=lambda state: (state[2], state[0]))[:beam_width]
            for path, weights, cost in states:
                if path[-1] == target:
                    key = (path, template)
                    candidates[key] = (path, weights, cost, template)
        selected = sorted(candidates.values(), key=lambda state: (state[2], state[0], state[3]))[:maximum_paths]
        for rank, (path, weights, cost, template) in enumerate(selected, start=1):
            records.append({
                "gene_id": str(gene), "path_rank": rank, "node_indices": list(path),
                "node_ids": [ids[i] for i in path], "node_types": [types[i] for i in path],
                "relations": list(template), "transition_probabilities": list(weights),
                "path_cost": cost, "path_score": float(np.exp(-cost)),
                "scope": "mechanism_support_not_hiphive_internal_explanation",
            })
    return pd.DataFrame(records, columns=PATH_COLUMNS)


def edge_contributions(
    base: MechanismResult, paths: pd.DataFrame, relations: dict[str, csr_matrix],
    nodes: pd.DataFrame, seeds: np.ndarray, config: dict[str, Any], *, seed: int,
) -> pd.DataFrame:
    """Relearn propagation/modules after edge removal and reverse-edge removal."""
    records, seen = [], set()
    gene_index = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    for row in paths.itertuples(index=False):
        for position, relation in enumerate(row.relations):
            source, target = int(row.node_indices[position]), int(row.node_indices[position + 1])
            canonical = (relation, source, target)
            if canonical in seen:
                continue
            seen.add(canonical)
            removed = learn_mechanism(
                remove_relation_edge(relations, relation, source, target), nodes, seeds,
                config, seed=seed, trace=False,
            )
            response = int(gene_index[row.gene_id])
            before, after = float(base.scores[response]), float(removed.scores[response])
            records.append({
                "relation": relation, "source_node_id": str(nodes.iloc[source].node_id),
                "target_node_id": str(nodes.iloc[target].node_id),
                "response_gene_id": row.gene_id, "score_before": before, "score_after": after,
                "signed_score_delta": before - after,
                "scope": "refitted_mechanism_not_hiphive",
            })
            if len(records) >= int(config["explanations"]["top_edges"]):
                return pd.DataFrame(records)
    return pd.DataFrame(records, columns=[
        "relation", "source_node_id", "target_node_id", "response_gene_id",
        "score_before", "score_after", "signed_score_delta", "scope",
    ])
