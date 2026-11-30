"""Continuous-time Markov diffusion on the existing heterogeneous transition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import expm_multiply


@dataclass(frozen=True)
class HeatKernelResult:
    """Diffused column vectors and explicit numerical-quality diagnostics."""

    scores: np.ndarray
    maximum_mass_error: float
    minimum_unclipped_score: float
    clipped_roundoff_values: int


def run_heat_kernel(
    transition: csr_matrix,
    seeds: np.ndarray,
    *,
    diffusion_time: float,
    batch_size: int = 16,
    seed: int = 42,
) -> HeatKernelResult:
    """Compute exp(t*(P.T-I)) @ seeds without forming a dense graph exponential.

    P is row-stochastic, not necessarily symmetric. This preserves the original
    relation budgets; it is a random-walk heat kernel, not a symmetric-Laplacian
    kernel. Unit-time semigroup steps and at most 16 columns per call avoid
    large-block norm-estimator BLAS calls on Windows. Seed controls any SciPy
    internal norm estimation, not the model.
    Calls temporarily seed and then restore NumPy's legacy RNG; do not invoke
    this function concurrently in threads.
    """
    if not np.isfinite(diffusion_time) or diffusion_time < 0:
        raise ValueError("Diffusion time must be finite and nonnegative")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    matrix = transition.astype(float).tocsr()
    if matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]:
        raise ValueError("Transition matrix must be nonempty and square")
    if matrix.nnz and (not np.isfinite(matrix.data).all() or (matrix.data < 0).any()):
        raise ValueError("Transition weights must be finite and nonnegative")
    if not np.allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1., atol=1e-12, rtol=1e-12):
        raise ValueError("Transition matrix must be row-stochastic")
    columns = np.asarray(seeds, dtype=float)
    if columns.ndim == 1:
        columns = columns[:, None]
    if columns.ndim != 2 or columns.shape[0] != matrix.shape[0] or not columns.shape[1]:
        raise ValueError("Transition and seed dimensions do not match")
    if (not np.isfinite(columns).all() or (columns < 0).any()
            or not np.allclose(columns.sum(axis=0), 1., atol=1e-12, rtol=1e-12)):
        raise ValueError("Each seed vector must be nonnegative, finite and sum to one")
    if diffusion_time == 0:
        return HeatKernelResult(columns.copy(), 0., float(columns.min()), 0)
    steps = int(np.ceil(diffusion_time))
    operator = (diffusion_time / steps) * (
        matrix.transpose().tocsr() - eye(matrix.shape[0], format="csr")
    )
    trace = float(operator.diagonal().sum())
    scores = np.empty_like(columns)
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        block_size = min(batch_size, 16)
        for start in range(0, columns.shape[1], block_size):
            block = columns[:, start:start + block_size].copy()
            for _ in range(steps):
                block = expm_multiply(operator, block, traceA=trace)
            scores[:, start:start + block_size] = block
    finally:
        np.random.set_state(state)
    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite heat-kernel output")
    minimum = float(scores.min())
    if minimum < -1e-14:
        raise RuntimeError(f"Negative heat-kernel probability: {minimum}")
    clipped = int((scores < 0).sum())
    scores[scores < 0] = 0.
    mass_error = float(np.max(np.abs(scores.sum(axis=0) - 1.)))
    if mass_error > 1e-10:
        raise RuntimeError(f"Heat-kernel probability mass error: {mass_error}")
    return HeatKernelResult(scores, mass_error, minimum, clipped)
