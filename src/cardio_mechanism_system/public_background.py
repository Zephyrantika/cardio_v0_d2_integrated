"""Frozen phenotype-background calibration; raw propagation remains unchanged."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cardio_mechanism_system.mechanism import _partition


@dataclass(frozen=True)
class GeneBackground:
    """Gene-specific reference moments fitted exclusively on calibration HPOs."""

    mean: np.ndarray
    sd: np.ndarray
    usable: np.ndarray
    sd_floor: float
    calibration_count: int


def fit_background(values: np.ndarray, *, floor_quantile: float = .05) -> GeneBackground:
    """Exclude low-variance genes instead of dividing by an arbitrary epsilon."""
    x = np.asarray(values, dtype=float)
    if (x.ndim != 2 or x.shape[1] < 3 or not np.isfinite(x).all()
            or (x < 0).any() or not 0 <= floor_quantile < 1):
        raise ValueError('Invalid calibration potentials')
    sd = x.std(axis=1, ddof=1)
    positive = sd[sd > 0]
    floor = float(np.quantile(positive, floor_quantile)) if len(positive) else float('inf')
    usable = (sd > 0) & (sd >= floor)
    return GeneBackground(x.mean(axis=1), sd, usable, floor, x.shape[1])


def relative_support(values: np.ndarray, background: GeneBackground) -> np.ndarray:
    """Preserve uncomputable support as NaN, never as a negative label."""
    x = np.asarray(values, dtype=float)
    if x.shape != background.mean.shape or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Invalid query potentials')
    z = np.full(x.shape, np.nan)
    z[background.usable] = ((x[background.usable] - background.mean[background.usable])
                            / background.sd[background.usable])
    return z


def selected_gene_indices(
    scores: np.ndarray, gene_indices: np.ndarray, relative: np.ndarray,
    *, method: str, maximum_genes: int,
) -> np.ndarray:
    """Deterministic ties use global node indices in both comparison arms."""
    ix = np.asarray(gene_indices, dtype=int)
    if len(ix) != len(relative) or maximum_genes < 1:
        raise ValueError('Candidate dimensions differ')
    if method == 'raw':
        metric = scores[ix]
        valid = np.isfinite(metric) & (metric > 0)
    elif method == 'background':
        metric = np.asarray(relative)
        valid = np.isfinite(metric) & (metric > 0) & (scores[ix] > 0)
    else:
        raise ValueError('Unknown screening method')
    eligible = ix[valid]
    order = np.lexsort((eligible, -metric[valid]))
    return eligible[order[:maximum_genes]]


def calibrated_partition(
    scores: np.ndarray, relative: np.ndarray, relations: dict[str, csr_matrix],
    nodes: pd.DataFrame, config: dict[str, Any], *, method: str, seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Change only gene eligibility; retain raw-normalized weights and pathways.

    Normalization happens BEFORE masking. Re-normalizing after selection would
    also change the Leiden signal weights and confound the screening comparison.
    """
    ix = nodes.loc[nodes.node_type.eq('gene'), 'node_index'].to_numpy(int)
    selected = selected_gene_indices(scores, ix, relative, method=method,
                                     maximum_genes=int(config['top_genes']))
    raw = np.asarray(scores, float)
    if not np.isfinite(raw).all() or (raw < 0).any() or raw.sum() <= 0:
        raise ValueError('Invalid propagation values')
    masked = raw / raw.sum()
    masked = masked.copy()
    masked[np.setdiff1d(ix, selected)] = 0
    found, _ = _partition(masked, relations, nodes, config, seed)
    return found, selected


def module_support(modules: pd.DataFrame, relative: np.ndarray, nodes: pd.DataFrame) -> np.ndarray:
    """Fixed module statistic; correlated genes are calibrated by full null runs."""
    gene_ids = nodes.loc[nodes.node_type.eq('gene'), 'node_id'].astype(str)
    lookup = dict(zip(gene_ids, np.asarray(relative)))
    values = []
    for members in modules.gene_ids:
        z = np.asarray([lookup[str(g)] for g in members], float)
        # Undefined genes cannot acquire a large statistic by being omitted.
        values.append(float(z.sum() / np.sqrt(len(z))) if np.isfinite(z).all() and len(z) else 0.)
    return np.asarray(values)


def maximum_module_support(modules: pd.DataFrame, relative: np.ndarray, nodes: pd.DataFrame) -> float:
    """An empty/negative module search has a predeclared zero statistic."""
    return max(0., float(module_support(modules, relative, nodes).max())) if len(modules) else 0.


def empirical_upper_p(observed: float, null: np.ndarray) -> float:
    """Plus-one Monte Carlo p value; never return zero."""
    x = np.asarray(null, float)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(observed):
        raise ValueError('Invalid null evaluation')
    return float((1 + (x >= observed).sum()) / (1 + len(x)))


def assert_pool_separation(calibration: list[list[str]], evaluation: list[list[str]]) -> None:
    """All HPOs, including those in joint profiles, are disjoint across roles."""
    a = {h for row in calibration for h in row}
    b = {h for row in evaluation for h in row}
    if a & b:
        raise ValueError('Calibration/evaluation HPO overlap')
    for rows in (calibration, evaluation):
        if any(len(set(row)) != len(row) for row in rows):
            raise ValueError('Duplicate HPO within a profile')
        if len({tuple(row) for row in rows}) != len(rows):
            raise ValueError('Duplicate null profile within a role')
