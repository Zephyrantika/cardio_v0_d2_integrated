"""Leakage-aware HPO adaptation of quantum disease-gene prioritization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply


@dataclass(frozen=True)
class QDGPResult:
    """Quantum-walk scores and numerical diagnostics for a time grid."""

    scores: np.ndarray
    times: tuple[float, ...]
    seed_count: int
    maximum_mass_error: float
    minimum_score: float


@dataclass(frozen=True)
class ProxyGeneSeeds:
    """Direct HPO-gene evidence and deterministic binary PPI seeds."""

    evidence_scores: np.ndarray
    seed_matrix: np.ndarray
    seed_indices: tuple[np.ndarray, ...]
    available_gene_counts: tuple[int, ...]


def build_proxy_gene_seeds(
    hpo_gene: csr_matrix,
    query_seeds: np.ndarray,
    gene_indices: np.ndarray,
    candidate_gene_ids: Sequence[str],
    *,
    seed_gene_count: int,
) -> ProxyGeneSeeds:
    """Map HPO query mass to top direct-evidence genes without using labels.

    The returned PPI seeds are uniform and binary, matching the seed semantics
    used by the original QDGP algorithm. Full direct scores are retained as a
    separate no-propagation baseline.
    """
    relation = hpo_gene.astype(float).tocsr()
    queries = np.asarray(query_seeds, dtype=float)
    indices = np.asarray(gene_indices, dtype=np.int64)
    if relation.shape[0] != relation.shape[1] or relation.shape[0] != queries.shape[0]:
        raise ValueError("HPO-gene relation and query seed dimensions do not match")
    if queries.ndim != 2 or not queries.shape[1]:
        raise ValueError("Query seeds must be a nonempty two-dimensional matrix")
    if not np.isfinite(queries).all() or (queries < 0).any():
        raise ValueError("Query seeds must be finite and nonnegative")
    if len(indices) != len(candidate_gene_ids) or len(set(map(str, candidate_gene_ids))) != len(indices):
        raise ValueError("Gene indices and unique candidate identifiers must align")
    if len(indices) and (indices.min() < 0 or indices.max() >= relation.shape[0]):
        raise ValueError("Gene index is outside the relation matrix")
    if isinstance(seed_gene_count, bool) or not isinstance(seed_gene_count, int) or seed_gene_count < 1:
        raise ValueError("seed_gene_count must be a positive integer")

    evidence = np.asarray((relation.transpose().tocsr() @ queries)[indices], dtype=float)
    if not np.isfinite(evidence).all() or (evidence < 0).any():
        raise ValueError("Direct HPO-gene evidence must be finite and nonnegative")
    numeric_ids = np.asarray(candidate_gene_ids, dtype=np.int64)
    ppi_seeds = np.zeros_like(evidence)
    selected: list[np.ndarray] = []
    available: list[int] = []
    for column in range(evidence.shape[1]):
        positive = np.flatnonzero(evidence[:, column] > 0)
        order = positive[np.lexsort((numeric_ids[positive], -evidence[positive, column]))]
        chosen = order[:seed_gene_count].astype(np.int64, copy=False)
        if len(chosen):
            ppi_seeds[chosen, column] = 1.0 / len(chosen)
        selected.append(chosen)
        available.append(len(positive))
    return ProxyGeneSeeds(evidence, ppi_seeds, tuple(selected), tuple(available))


def build_ppi_transition(adjacency: csr_matrix) -> csr_matrix:
    """Create a row-stochastic PPI transition, adding loops only to isolates."""
    matrix = _validated_symmetric_adjacency(adjacency)
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    isolated = row_sums == 0
    inverse = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=~isolated)
    transition = diags(inverse) @ matrix
    if isolated.any():
        transition = transition + diags(isolated.astype(float))
    transition = transition.tocsr()
    if not np.allclose(np.asarray(transition.sum(axis=1)).ravel(), 1.0, atol=1e-12, rtol=1e-12):
        raise RuntimeError("PPI transition is not row-stochastic")
    return transition


def run_qdgp_time_grid(
    adjacency: csr_matrix,
    seed_indices: Sequence[int],
    *,
    times: Sequence[float],
    seed_diagonal: float,
    seed: int = 42,
) -> QDGPResult:
    """Run the QDGP continuous-time quantum walk for equally spaced times.

    This implements the paper's adjacency Hamiltonian with a constant diagonal
    potential on seed genes. Each seed is evolved as an independent basis state
    and probabilities are summed, as in the authors' implementation. Processing
    one state at a time avoids unstable wide complex BLAS calls on Windows.
    """
    matrix = _validated_symmetric_adjacency(adjacency)
    selected = np.asarray(seed_indices, dtype=np.int64)
    if selected.ndim != 1 or not len(selected) or len(np.unique(selected)) != len(selected):
        raise ValueError("QDGP requires at least one unique seed index")
    if selected.min() < 0 or selected.max() >= matrix.shape[0]:
        raise ValueError("QDGP seed index is outside the adjacency matrix")
    values = np.asarray(times, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("QDGP times must be a nonempty finite positive grid")
    if len(values) > 1:
        step = values[0]
        expected = step * np.arange(1, len(values) + 1)
        if not np.allclose(values, expected, atol=1e-15, rtol=1e-12):
            raise ValueError("QDGP times must be increasing multiples of the first time")
    if not np.isfinite(seed_diagonal) or seed_diagonal < 0:
        raise ValueError("QDGP seed diagonal must be finite and nonnegative")

    diagonal = np.zeros(matrix.shape[0], dtype=float)
    diagonal[selected] = float(seed_diagonal)
    hamiltonian = matrix + diags(diagonal)
    operator = -1j * hamiltonian
    trace = -1j * float(hamiltonian.diagonal().sum())
    scores = np.zeros((len(values), matrix.shape[0]), dtype=float)
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        for index in selected:
            basis = np.zeros(matrix.shape[0], dtype=float)
            basis[index] = 1.0
            evolved = expm_multiply(
                operator,
                basis,
                start=0.0,
                stop=float(values[-1]),
                num=len(values) + 1,
                endpoint=True,
                traceA=trace,
            )[1:]
            scores += np.abs(evolved) ** 2
    finally:
        np.random.set_state(state)
    if not np.isfinite(scores).all():
        raise RuntimeError("QDGP produced non-finite scores")
    minimum = float(scores.min())
    if minimum < 0:
        raise RuntimeError("QDGP probabilities cannot be negative")
    mass_error = float(np.max(np.abs(scores.sum(axis=1) - len(selected))))
    if mass_error > 1e-9:
        raise RuntimeError(f"QDGP probability mass error: {mass_error}")
    return QDGPResult(scores, tuple(map(float, values)), len(selected), mass_error, minimum)


def _validated_symmetric_adjacency(adjacency: csr_matrix) -> csr_matrix:
    matrix = adjacency.astype(float).tocsr()
    if matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]:
        raise ValueError("Adjacency matrix must be nonempty and square")
    if matrix.nnz and (not np.isfinite(matrix.data).all() or (matrix.data < 0).any()):
        raise ValueError("Adjacency weights must be finite and nonnegative")
    difference = matrix - matrix.transpose()
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
        raise ValueError("QDGP requires a symmetric Hermitian adjacency matrix")
    return matrix
