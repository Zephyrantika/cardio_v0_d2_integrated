"""Named projection and source-faithful program normalization; no outcome fitting."""
from __future__ import annotations

import hashlib
import re
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls


def project_fixed_spectra(counts: sparse.csr_matrix, sd: np.ndarray,
                          spectra: np.ndarray, tol: float = 1e-6,
                          max_iter: int = 2000) -> tuple[np.ndarray, int, float]:
    """Solve fixed-H Frobenius NMF, with a normalized KKT diagnostic."""
    if counts.shape[1] != len(sd) or spectra.shape[1] != len(sd):
        raise ValueError('Spectrum/count dimensions differ')
    if np.any(sd <= 0) or not np.isfinite(sd).all():
        raise ValueError('Invalid raw-count sample standard deviation')
    x = counts.astype(np.float64).multiply(1 / sd).tocsr()
    h = np.ascontiguousarray(spectra, dtype=np.float64)
    gram = h @ h.T
    cross = np.asarray(x @ h.T)
    # ||X-WH||^2 has the same W-dependent objective as ||B-WR.T||^2,
    # where R.T R=H H.T and R.T B.T=(X H.T).T. No ridge or changed loss.
    upper = cholesky(gram, lower=False)
    rhs = solve_triangular(upper.T, cross.T, lower=True).T
    w = np.asarray([nnls(upper, row, maxiter=max_iter)[0] for row in rhs])
    gradient = w @ gram - cross
    kkt = np.where(w > 1e-10, np.abs(gradient), np.maximum(-gradient, 0))
    relative_kkt = float(kkt.max() / max(1e-12, np.abs(cross).max()))
    if relative_kkt > max(tol, 1e-10):
        raise ValueError('Fixed-H NNLS failed KKT convergence')
    return w, -1, relative_kkt  # SciPy NNLS does not expose iteration counts.


def source_memberships(cells: pd.DataFrame, reject_duplicate_cells: bool = True) -> pd.DataFrame:
    """Reproduce author's regex multi-target expansion, preserving cell origins."""
    names = cells.cell_id.str.replace('CSNK2B-and-CSNK2B', 'CSNK2B', regex=False)
    multi = names.str.contains('and', regex=False)
    output = []
    def add(i: int, name: str, role: str) -> None:
        output.append((i, name, name.split(':')[0].replace('-TSS2', ''), role))
    for i in np.flatnonzero(~multi):
        add(int(i), names.iloc[i], 'original_single')
    pairs = []
    for i in np.flatnonzero(multi):
        label, rest = names.iloc[i].split(':', 1)
        pieces = label.split('-and-')
        if len(pieces) != 2:
            raise ValueError('Unparseable author multi-target: ' + label)
        pairs.append(pieces)
        for component in pieces:
            add(int(i), component + '_multiTarget:' + rest, 'author_multi_component')
    distinct_pairs = list(dict.fromkeys(tuple(p) for p in pairs))
    for component in dict.fromkeys(x for p in distinct_pairs for x in p):
        combined = list(dict.fromkeys('-and-'.join(p).replace('-TSS2', '')
                                     for p in distinct_pairs if re.search(component, '-and-'.join(p))))
        for label in combined:
            for i in np.flatnonzero(names.str.contains(component, regex=True) & ~multi):
                add(int(i), re.sub(component, label, names.iloc[i]), 'author_single_expanded')
    result = pd.DataFrame(output, columns=['source_cell_index', 'author_cell_id', 'target', 'membership_role'])
    result['target'] = result.target.replace({'safe-targeting': 'negative-control'})
    if reject_duplicate_cells and result.duplicated(['source_cell_index', 'target']).any():
        raise ValueError('Author expansion repeats a physical cell within a target')
    return result


def normalize_author_programs(usages: np.ndarray) -> np.ndarray:
    """Fraction within cell, then program CPM across cells, then log2(1+x)."""
    if np.any(usages < 0) or not np.isfinite(usages).all():
        raise ValueError('Invalid nonnegative usage')
    row_mass = usages.sum(axis=1, keepdims=True)
    if np.any(row_mass <= 0):
        raise ValueError('Zero-mass cell')
    fractions = usages / row_mass
    mass = fractions.sum(axis=0)
    if np.any(mass <= 0):
        raise ValueError('Zero-mass program')
    return np.log2(1 + fractions / mass * 1e6)


def control_half(cell_id: str, seed: int) -> int:
    """Deterministic source-cell split; expanded rows keep the same half."""
    return int(hashlib.sha256(f'{seed}|{cell_id}'.encode()).hexdigest()[:16], 16) % 2
