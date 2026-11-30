"""Typed receiving operators with persistent phenotypes and active-set modules.

Stored K[receiver,sender] reads a neighbour's state. Its transpose describes
computational signal flow, not biological causal or regulatory direction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import dijkstra

from phenotype_network_v0.graph.graph_builder import compose_transition_matrix


METHODS = ("C0", "T0_typed", "T1_roles", "T2_specific", "T3_active")
PRIMARY = ("C0", "T2_specific", "T3_active")


def specific_memberships(
    nodes: pd.DataFrame, membership: csr_matrix, hierarchy: pd.DataFrame,
) -> tuple[csr_matrix, pd.DataFrame, pd.DataFrame]:
    """Remove a direct ancestor membership only if a descendant has this gene.

    Retain the original hierarchy, all nodes, and remaining original weights.
    This is a structural anti-redundancy experiment, not correction of false
    Reactome records. Every original membership has an explicit decision.
    """
    if (membership.shape!=(len(nodes), len(nodes)) or not np.isfinite(membership.data).all()
            or (membership.data<=0).any() or hierarchy.duplicated(["parent_pathway_id", "child_pathway_id"]).any()):
        raise ValueError("Invalid membership or duplicate hierarchy")
    parents: dict[str, set[str]] = {}
    for row in hierarchy.itertuples(index=False):
        parents.setdefault(str(row.child_pathway_id), set()).add(str(row.parent_pathway_id))
    cache: dict[str, set[str]] = {}
    visiting: set[str] = set()

    def ancestors(term: str) -> set[str]:
        if term in cache:
            return cache[term]
        if term in visiting:
            raise ValueError("Reactome hierarchy contains a cycle")
        visiting.add(term)
        found: set[str] = set()
        for parent in sorted(parents.get(term, ())):
            found.add(parent)
            found.update(ancestors(parent))
        visiting.remove(term)
        cache[term] = found
        return found

    for term in set(parents)|{v for values in parents.values() for v in values}:
        ancestors(term)
    rows, cols, values, decisions = [], [], [], []
    ids, kinds = nodes.node_id.astype(str).to_numpy(), nodes.node_type.to_numpy()
    for gene in np.flatnonzero(np.diff(membership.indptr)>0):
        start, end = membership.indptr[gene:gene+2]
        terms, weights = membership.indices[start:end], membership.data[start:end]
        if kinds[gene]!="gene" or any(kinds[v]!="pathway" for v in terms):
            raise ValueError("Membership does not join gene to pathway")
        covered = {a for v in terms for a in ancestors(ids[v])}
        for term, weight in zip(terms, weights, strict=True):
            remove = ids[term] in covered
            witnesses = sorted(ids[v] for v in terms if ids[term] in ancestors(ids[v]))
            decisions.append(dict(gene_id=ids[gene], pathway_id=ids[term], node_index=int(gene),
                pathway_index=int(term), original_weight=float(weight), included=not remove,
                reason="ancestor_has_gene_in_descendant" if remove else "most_specific_available_membership",
                descendant_witnesses=witnesses))
            if not remove:
                rows.append(gene); cols.append(term); values.append(weight)
    result = csr_matrix((values, (rows, cols)), shape=membership.shape)
    if not np.array_equal(np.diff(membership.indptr)>0, np.diff(result.indptr)>0):
        raise ValueError("Specificity pruning lost all memberships for a gene")
    graph_ids = set(nodes.loc[nodes.node_type.eq("pathway"), "node_id"].astype(str))
    audit = hierarchy.copy()
    audit["both_nodes_in_graph"] = audit.parent_pathway_id.isin(graph_ids)&audit.child_pathway_id.isin(graph_ids)
    audit["role"] = "ancestry_reference_original_hierarchy_unchanged"
    return result, pd.DataFrame(decisions), audit


def typed_operator(
    relations: dict[str, csr_matrix], budget: dict[str, dict[str, float]], *, block_feedback: bool,
) -> tuple[csr_matrix, dict[str, csr_matrix]]:
    """Compose directional receiving relations without C0 symmetrization.

    At T1+ block hpo_gene receiver rows: a gene state cannot rewrite phenotype
    states. The blocked mass is not redistributed, preserving other entries.
    """
    original = compose_transition_matrix(relations, budget).tocsr()
    original.setdiag(0)
    original.eliminate_zeros()
    parts = {r:original.multiply(a.sign()).tocsr() for r, a in relations.items()}
    support = sum((a.sign() for a in relations.values()), csr_matrix(original.shape))
    if (support.data>1).any():
        raise ValueError("Relation supports overlap")
    if block_feedback:
        parts["hpo_gene"] = csr_matrix(original.shape)
    kernel = sum(parts.values(), csr_matrix(original.shape)).tocsr()
    validate_kernel(kernel)
    return kernel, parts


def validate_kernel(kernel: csr_matrix) -> None:
    """Require a nonnegative contraction-compatible sparse receiving operator."""
    if (kernel.shape[0]!=kernel.shape[1] or not np.isfinite(kernel.data).all()
            or (kernel.data<0).any() or kernel.diagonal().any()
            or (np.asarray(kernel.sum(axis=1)).ravel()>1+1e-12).any()):
        raise ValueError("Invalid substochastic receiving kernel")


@dataclass(frozen=True)
class TypedResult:
    """Converged state, finite iteration support, and auditable residuals."""

    scores: np.ndarray
    trajectory: np.ndarray
    diagnostics: dict[str, Any]


def typed_solve(
    kernel: csr_matrix, seeds: np.ndarray, penalty: np.ndarray, *, continuation: float = .7,
    tolerance: float = 1e-10, max_iterations: int = 500, trajectory_steps: int = 20,
) -> TypedResult:
    """x_H=b, x_F=max(alpha*K*x-tau,0), an infinity-norm contraction.

    Sparsity participates in every update. Directed K has no claimed symmetric
    graph-energy objective. Zero initialization never labels unknowns negative.
    """
    validate_kernel(kernel)
    b = np.asarray(seeds, float)
    single = b.ndim==1
    b = b[:, None] if single else b.copy()
    tau = np.asarray(penalty, float)
    tau = tau[:, None] if tau.ndim==1 else tau
    if (b.ndim!=2 or b.shape[0]!=kernel.shape[0] or not np.isfinite(b).all() or (b<0).any()
            or (b.sum(axis=0)<=0).any() or tau.ndim!=2 or tau.shape[0]!=len(b)
            or tau.shape[1] not in {1, b.shape[1]} or not np.isfinite(tau).all() or (tau<0).any()
            or not 0<continuation<1 or tolerance<=0 or not 1<=trajectory_steps<=max_iterations):
        raise ValueError("Invalid typed solver input")
    b = b/b.sum(axis=0)
    anchors = b>0
    score, trace = b.copy(), np.zeros_like(b)
    previous_support = score>0
    changes = 0
    for iteration in range(1, max_iterations+1):
        incoming = continuation*(kernel@score)
        if iteration<=trajectory_steps:
            trace += incoming
        update = np.maximum(incoming-tau, 0.)
        update[anchors] = b[anchors]
        difference = float(np.max(np.abs(update-score)))
        changes += int(np.sum((update>0)!=previous_support))
        previous_support = update>0
        score = update
        if iteration>=trajectory_steps and difference<=tolerance:
            break
    else:
        raise ValueError("Typed solver did not converge")
    check = np.maximum(continuation*(kernel@score)-tau, 0.)
    check[anchors] = b[anchors]
    info = dict(iterations=iteration, converged=True, fixed_point_max_residual=float(np.max(np.abs(check-score))),
        boundary_error=float(np.max(np.abs(score[anchors]-b[anchors]))), maximum_iteration_difference=difference,
        contraction_bound=continuation*float(np.asarray(kernel.sum(axis=1)).max()), support_changes=changes,
        trajectory_steps=trajectory_steps, trajectory_scope="fixed_numerical_iterations_not_biological_time",
        graph_energy_objective_claimed=False, negative_gene_labels_used=False)
    return TypedResult(score[:, 0] if single else score, trace[:, 0] if single else trace, info)


def delete_kernel_node(kernel: csr_matrix, node: int) -> csr_matrix:
    """Remove a node's incoming/outgoing entries without redistributing mass."""
    if not 0<=node<kernel.shape[0]:
        raise ValueError("Deletion node outside graph")
    keep = np.ones(kernel.shape[0]); keep[node] = 0
    return (diags(keep)@kernel@diags(keep)).tocsr()


def typed_paths(
    kernel: csr_matrix, seeds: np.ndarray, targets: list[int], *, continuation: float, maximum_edges: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find maximum-product support paths of bounded length on real K entries.

    A layered sparse graph enforces the edge bound. Paths include computational
    direction sender->receiver; they do not establish biological causality.
    """
    validate_kernel(kernel)
    if maximum_edges<1 or not 0<continuation<1:
        raise ValueError("Invalid path settings")
    b = np.asarray(seeds, float)
    if b.shape!=(kernel.shape[0],) or (b<0).any() or not np.isfinite(b).all() or b.sum()<=0:
        raise ValueError("Invalid path seeds")
    n = len(b)
    coo = kernel.tocoo()
    # Layered graph is bounded by six layers of the sparse original graph.
    rows, cols, values = [], [], []
    costs = -np.log(continuation*coo.data)
    for level in range(maximum_edges):
        rows.append(coo.col+level*n); cols.append(coo.row+(level+1)*n); values.append(costs)
    anchors = np.flatnonzero(b>0)
    root = (maximum_edges+1)*n
    rows.append(np.full(len(anchors), root)); cols.append(anchors)
    values.append(-np.log((b/b.sum())[anchors])+1e-12)
    graph = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(root+1, root+1))
    distance, predecessor = dijkstra(graph, directed=True, indices=root, return_predecessors=True)
    records, audit = [], []
    for target in targets:
        if not 0<=target<n:
            raise ValueError("Path target outside graph")
        candidates = target+np.arange(maximum_edges+1)*n
        end = int(candidates[np.argmin(distance[candidates])])
        if not np.isfinite(distance[end]):
            audit.append(dict(node_index=target, reason="no_path_within_fixed_edge_bound"))
            continue
        path, cursor = [], end
        while cursor!=root:
            path.append(cursor%n)
            cursor = int(predecessor[cursor])
            if cursor<0:
                raise ValueError("Invalid path predecessor")
        path.reverse()
        weights = [float(kernel[v, u]) for u, v in zip(path, path[1:])]
        if any(w<=0 for w in weights):
            raise ValueError("Explanation uses an absent directed entry")
        records.append(dict(node_index=target, node_indices=path, edge_receiver_weights=weights,
            path_cost=float(distance[end]), edge_count=len(weights),
            scope="computational_support_not_regulatory_direction_or_causality"))
    return (pd.DataFrame(records, columns=["node_index", "node_indices", "edge_receiver_weights", "path_cost", "edge_count", "scope"]),
        pd.DataFrame(audit, columns=["node_index", "reason"]))
