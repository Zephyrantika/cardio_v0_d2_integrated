"""Outcome-free NE, GeneMANIA-inspired weighting, and a PCSF MILP solver.

These are independent development comparators, not replacements of the default.
NE retains original PPI support and approximates its spectrum on large components.
Weight learning uses positive pairs and topology-null pairs, not negative genes.
PCSF uses a dummy-root flow formulation, not OmicsIntegrator's message passing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import Bounds, LinearConstraint, lsq_linear, milp
from scipy.sparse import coo_matrix, csr_matrix, diags, triu
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits


def validate_affinity(matrix: csr_matrix) -> csr_matrix:
    """Require a finite, nonnegative, symmetric, loop-free adjacency."""
    a = csr_matrix(matrix, dtype=float, copy=True)
    a.eliminate_zeros()
    if (a.shape[0] != a.shape[1] or not np.isfinite(a.data).all()
            or (a.data < 0).any() or a.diagonal().any() or (a-a.T).nnz):
        raise ValueError("Expected symmetric nonnegative loop-free affinity")
    return a


def localized_dsm(matrix: csr_matrix, *, neighbors: int) -> csr_matrix:
    """NE local operator T=P diag(1/column_sum(P)) P.T.

    Include self with the row's strongest edge weight; select K entries including
    self. Ties use node index. Isolates get an identity entry during localization.
    """
    a = validate_affinity(matrix)
    if neighbors < 2:
        raise ValueError("NE neighborhood must include self and a neighbor")
    rows, cols, vals = [], [], []
    for i in range(a.shape[0]):
        start, end = a.indptr[i:i+2]
        js, vs = a.indices[start:end], a.data[start:end]
        order = np.lexsort((js, -vs))[:neighbors-1]
        chosen, weights = np.r_[i, js[order]], np.r_[vs.max() if len(vs) else 1., vs[order]]
        rows.extend([i]*len(chosen))
        cols.extend(chosen.tolist())
        vals.extend((weights/weights.sum()).tolist())
    p = csr_matrix((vals, (rows, cols)), shape=a.shape)
    c = np.asarray(p.sum(axis=0)).ravel()
    t = (p @ diags(1/c) @ p.T).tocsr()
    # Roundoff may differ between mirrored products; enforce exact symmetry.
    return ((t+t.T)*.5).tocsr()


def ne_spectral_filter(values: np.ndarray, *, alpha: float) -> np.ndarray:
    """Converged NE eigenvalues f(lambda)=(1-a)lambda/(1-a lambda^2)."""
    x = np.asarray(values, float)
    if not 0 < alpha < 1 or not np.isfinite(x).all() or (np.abs(x)>1+1e-8).any():
        raise ValueError("Invalid NE eigenvalues/alpha")
    x = np.clip(x, 0., 1.)
    return (1-alpha)*x/(1-alpha*x*x)


def supported_ne(
    matrix: csr_matrix, *, ranks: list[int], neighbors: int, alpha: float, seed: int,
) -> tuple[dict[int, csr_matrix], pd.DataFrame, pd.DataFrame]:
    """Reweight existing edges using exact/spectral-truncated NE by component.

    No new biomedical edge is asserted. Clipping and support restriction mean
    the final matrix is not doubly stochastic. The tail bound applies before
    these two steps; do not transfer the paper's full DSM guarantees to it.
    """
    a = validate_affinity(matrix)
    if not ranks or min(ranks)<1 or len(set(ranks)) != len(ranks):
        raise ValueError("Distinct positive spectral ranks required")
    active = np.flatnonzero(np.diff(a.indptr)>0)
    local = a[active][:, active]
    number, labels = connected_components(local, directed=False)
    accum: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {r:[] for r in ranks}
    reports, audits = [], []
    rng = np.random.default_rng(seed)
    for component in range(number):
        ix = np.flatnonzero(labels==component)
        block = local[ix][:, ix]
        t = localized_dsm(block, neighbors=neighbors)
        count = len(ix)
        with threadpool_limits(limits=1):
            if count <= max(ranks)+1:
                eigenvalues, vectors = eigh(t.toarray(), driver="evr")
            else:
                eigenvalues, vectors = eigsh(t, k=max(ranks)+1, which="LA",
                    v0=rng.normal(size=count), tol=1e-8, maxiter=5000)
        order = np.argsort(-eigenvalues)
        eigenvalues, vectors = eigenvalues[order], vectors[:, order]
        pair = triu(block, k=1).tocoo()
        for rank in ranks:
            # Small components are exact rather than sacrificed to the giant
            # component's global rank budget.
            used = count if count <= max(ranks)+1 else min(rank, count)
            eig = ne_spectral_filter(eigenvalues[:used], alpha=alpha)
            value = np.sum(vectors[pair.row, :used]*vectors[pair.col, :used]*eig, axis=1)
            retained = np.maximum(value, 0.)
            retained[retained<1e-14] = 0.
            rr, cc = active[ix[pair.row]], active[ix[pair.col]]
            accum[rank].append((rr, cc, retained))
            tail = (float(ne_spectral_filter(eigenvalues[used:used+1], alpha=alpha)[0])
                if used < len(eigenvalues) else 0.)
            reports.append(dict(component=component, nodes=count, rank=rank, used_eigenvectors=used,
                exact_spectrum=used==count, tail_spectral_norm_bound=tail,
                localized_entries=t.nnz, original_pairs=pair.nnz, retained_pairs=int((retained>0).sum()),
                negative_approximation_pairs=int((value<0).sum()),
                dsm_row_error=float(np.max(np.abs(np.asarray(t.sum(axis=1)).ravel()-1)))))
            audits.append(pd.DataFrame(dict(rank=rank, row=rr, col=cc, original_weight=pair.data,
                ne_weight=retained, included=retained>0,
                reason=np.where(retained>0, "retained_reweighted", "nonpositive_or_below_tolerance"))))
    result = {}
    for rank, chunks in accum.items():
        if not chunks:
            result[rank] = a.copy()
            continue
        rr, cc, vv = (np.concatenate([chunk[i] for chunk in chunks]) for i in range(3))
        upper = csr_matrix((vv, (rr, cc)), shape=a.shape)
        result[rank] = (upper+upper.T).tocsr()
        result[rank].eliminate_zeros()
    return result, pd.DataFrame(reports), pd.concat(audits, ignore_index=True) if audits else pd.DataFrame()


def normalized_gene_network(matrix: csr_matrix) -> csr_matrix:
    """Symmetric degree normalization, shared by training and integration."""
    a = validate_affinity(matrix)
    d = np.asarray(a.sum(axis=1)).ravel()
    v = np.divide(1., np.sqrt(d), out=np.zeros_like(d), where=d>0)
    return (diags(v)@a@diags(v)).tocsr()


def pair_features(
    combined: csr_matrix, experimental: csr_matrix, membership: csr_matrix,
    left: np.ndarray, right: np.ndarray,
) -> np.ndarray:
    """Two normalized PPI kernels and cosine co-pathway membership similarity."""
    left, right = np.asarray(left, int), np.asarray(right, int)
    if (left.shape != right.shape or left.ndim != 1 or (left==right).any()
            or combined.shape != experimental.shape or membership.shape[0] != combined.shape[0]):
        raise ValueError("Invalid aligned gene pair features")
    norms = np.sqrt(np.asarray(membership.multiply(membership).sum(axis=1)).ravel())
    overlap = np.asarray(membership[left].multiply(membership[right]).sum(axis=1)).ravel()
    denom = norms[left]*norms[right]
    return np.column_stack([np.asarray(combined[left, right]).ravel(),
        np.asarray(experimental[left, right]).ravel(),
        np.divide(overlap, denom, out=np.zeros_like(overlap), where=denom>0)])


def learn_network_weights(features: np.ndarray, pair_kind: np.ndarray, *, ridge: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Positive-pair vs topology-null ridge alignment with nonnegative weights.

    This is a GeneMANIA-inspired positive-only adaptation. Null gene pairs are
    not certified negative genes. No functional assay labels enter the API.
    Centering gives an unpenalized intercept; ridge shrinks to equal weights.
    """
    x, kind = np.asarray(features, float), np.asarray(pair_kind)
    if (x.ndim != 2 or len(x)!=len(kind) or x.shape[1]<1 or ridge<=0
            or not np.isfinite(x).all() or (x<0).any()
            or set(kind)!={"positive_pair", "topology_null_pair"}):
        raise ValueError("Positive and topology-null pairs required")
    prior = np.full(x.shape[1], 1/x.shape[1])
    y = (kind=="positive_pair").astype(float)
    # Equal pair-class total weight even if an input source has imbalanced rows.
    weight = np.where(y>0, .5/max(1, y.sum()), .5/max(1, (1-y).sum()))
    mean_x, mean_y = weight@x, float(weight@y)
    scale = np.sqrt(weight@((x-mean_x)**2))
    scale = np.where(scale>1e-12, scale, 1.)
    z = (x-mean_x)/scale
    augmented = np.vstack([z*np.sqrt(weight[:, None]), np.sqrt(ridge)*np.eye(x.shape[1])])
    target = np.r_[(y-mean_y)*np.sqrt(weight), np.sqrt(ridge)*prior]
    fit = lsq_linear(augmented, target, bounds=(0, np.inf), tol=1e-12, lsq_solver="lsmr", lsmr_tol=1e-13)
    if not fit.success:
        raise ValueError("Network ridge alignment failed")
    # Convert standardized regression coefficients back to the actual kernels.
    raw = fit.x/scale
    coefficients = raw/raw.sum() if raw.sum()>1e-12 else prior
    return coefficients, dict(ridge=ridge, pair_rows=len(x), positive_pairs=int(y.sum()),
        topology_null_pairs=int((1-y).sum()), intercept=mean_y-float(mean_x@raw),
        standardized_coefficients=fit.x.tolist(), feature_scale=scale.tolist(),
        network_weights=coefficients.tolist(), official_GeneMANIA_reproduction=False,
        negative_genes_used=False, functional_labels_used=False)


@dataclass(frozen=True)
class ForestResult:
    """A feasible PCSF forest plus solver status and optimization gap."""

    vertices: np.ndarray
    edges: np.ndarray
    diagnostics: dict[str, Any]


def pcsf_forest(
    vertices: int, edges: np.ndarray, costs: np.ndarray, prizes: np.ndarray, *,
    beta: float, omega: float, time_limit: float,
) -> ForestResult:
    """Solve sum(c_e)+omega*trees-beta*collected_prizes using SciPy HiGHS.

    Dummy-root arcs exist only to positive-prize terminals. Binary parent arcs
    and continuous single-commodity flow enforce an acyclic rooted tree.
    Removing dummy arcs gives a forest. The constant total uncollected prize
    does not affect the minimizer. A time-limit incumbent is not an optimum.
    """
    edges, costs, prizes = np.asarray(edges, int), np.asarray(costs, float), np.asarray(prizes, float)
    if (vertices<1 or edges.ndim!=2 or edges.shape[1]!=2 or len(edges)!=len(costs)
            or prizes.shape!=(vertices,) or not np.isfinite(prizes).all() or (prizes<0).any()
            or not np.isfinite(costs).all() or (costs<=0).any() or beta<=0 or omega<=0 or time_limit<=0
            or (edges<0).any() or (edges>=vertices).any() or (edges[:, 0]==edges[:, 1]).any()
            or len(set(map(tuple, np.sort(edges, axis=1))))!=len(edges)):
        raise ValueError("Invalid PCSF graph, prizes or costs")
    terminals = np.flatnonzero(prizes>0)
    source = np.r_[edges[:, 0], edges[:, 1], np.full(len(terminals), vertices)]
    dest = np.r_[edges[:, 1], edges[:, 0], terminals]
    arc_cost = np.r_[costs, costs, np.full(len(terminals), omega)]
    arcs = len(source)
    nvars = vertices+2*arcs
    rr, cc, vv = [], [], []
    # Incoming parent arcs = selected node; incoming flow - outgoing flow = y.
    for i in range(vertices):
        rr.extend([i, vertices+i]); cc.extend([i, i]); vv.extend([-1., -1.])
    for j, (s, d) in enumerate(zip(source, dest, strict=True)):
        z, flow = vertices+j, vertices+arcs+j
        rr.extend([int(d), vertices+int(d), 2*vertices+j, 2*vertices+j])
        cc.extend([z, flow, flow, z]); vv.extend([1., 1., 1., -float(vertices)])
        if s<vertices:
            rr.append(vertices+int(s)); cc.append(flow); vv.append(-1.)
    a = coo_matrix((vv, (rr, cc)), shape=(2*vertices+arcs, nvars)).tocsc()
    lower = np.r_[np.zeros(2*vertices), np.full(arcs, -np.inf)]
    upper = np.zeros(2*vertices+arcs)
    objective = np.r_[-beta*prizes, arc_cost, np.zeros(arcs)]
    fit = milp(objective, integrality=np.r_[np.ones(vertices+arcs), np.zeros(arcs)],
        bounds=Bounds(np.zeros(nvars), np.r_[np.ones(vertices+arcs), np.full(arcs, vertices)]),
        constraints=LinearConstraint(a, lower, upper),
        options=dict(time_limit=time_limit, mip_rel_gap=0.02))
    info = dict(status=int(fit.status), message=str(fit.message), optimal_to_requested_gap=bool(fit.success),
        relative_gap=float(fit.mip_gap) if getattr(fit, "mip_gap", None) is not None else None,
        objective=float(fit.fun) if fit.fun is not None else None, beta=beta, omega=omega,
        time_limit=time_limit, official_OmicsIntegrator_reproduction=False, depth_constraint=False)
    if fit.x is None:
        return ForestResult(np.array([], int), np.empty((0, 2), int), dict(**info, feasible=False))
    chosen = np.flatnonzero(fit.x[:vertices]>.5)
    parent = fit.x[vertices:vertices+arcs]>.5
    selected_edges = np.asarray([(int(s), int(d)) for s, d in zip(source[parent], dest[parent], strict=True)
        if s<vertices], int).reshape(-1, 2)
    roots = int(np.sum(parent & (source==vertices)))
    if len(selected_edges)!=len(chosen)-roots:
        raise ValueError("PCSF solution violates forest edge count")
    return ForestResult(chosen, selected_edges, dict(**info, feasible=True, trees=roots,
        selected_nodes=len(chosen), selected_edges=len(selected_edges), terminals_selected=int((prizes[chosen]>0).sum()),
        collected_prize=float(prizes[chosen].sum())))
