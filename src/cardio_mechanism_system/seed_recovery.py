"""Label-assisted diagnostic helpers; never a phenotype-model benchmark."""
from __future__ import annotations

from itertools import islice
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags


METHODS = ("HPO_C0", "PPI_neighbor", "PPI_clamped", "C0_neighbor", "C0_clamped")
RECOVERY_METHODS = METHODS[1:]


def receiving_ppi(matrix: csr_matrix) -> csr_matrix:
    """Normalize real PPI receiver rows; isolated rows stay zero."""
    a = csr_matrix(matrix, dtype=float, copy=True)
    a.eliminate_zeros()
    if (a.shape[0] != a.shape[1] or not np.isfinite(a.data).all()
            or (a.data < 0).any() or a.diagonal().any() or (a-a.T).nnz):
        raise ValueError("Expected finite nonnegative symmetric loop-free PPI")
    mass = np.asarray(a.sum(axis=1)).ravel()
    return (diags(np.divide(1., mass, out=np.zeros_like(mass), where=mass > 0))@a).tocsr()


def split_hits(genes: list[str], *, fractions: list[float], repeats: int, seed: int) -> pd.DataFrame:
    """Nested fixed-size seed subsets; repetitions are dependent diagnostics."""
    if (len(set(genes)) != len(genes) or len(genes) < 3 or repeats < 1 or seed < 0
            or not fractions or len(set(fractions)) != len(fractions)
            or any(not 0 < f < 1 for f in fractions)):
        raise ValueError("Invalid diagnostic split")
    ids = np.array(sorted(genes, key=int))
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for repeat in range(repeats):
        shuffled = rng.permutation(ids)
        for fraction in fractions:
            number = min(len(ids)-1, max(1, int(np.floor(len(ids)*fraction))))
            known = set(shuffled[:number])
            rows.extend(dict(repeat=repeat, fraction=fraction, gene_id=g,
                role="diagnostic_seed" if g in known else "hidden_hit") for g in ids)
    return pd.DataFrame(rows)


def matched_seed_sets(
    features: pd.DataFrame, known: list[str], all_hits: set[str], *, draws: int,
    pool_size: int, seed: int,
) -> pd.DataFrame:
    """Match measured not-detected controls; never assert biological negatives.

    Exact eligibility: coding class, zero PPI, all-graph isolation and expression
    availability. Within it, sample from the nearest fixed pool by standardized
    log PPI degree, log molecular degree and HuH7 expression percentile.
    Every distance and imperfect balance remains visible; no stratum fallback.
    """
    required = ["gene_id", "type_of_gene", "PPI_degree", "molecular_degree", "graph_isolated", "expression_percentile_HuH7"]
    if (not set(required) <= set(features) or features.gene_id.duplicated().any()
            or draws < 1 or pool_size < 1 or len(set(known)) != len(known)
            or not known or not set(known) <= all_hits or not all_hits <= set(features.gene_id)):
        raise ValueError("Invalid matched seed inputs")
    f = features.set_index("gene_id").copy()
    if ((f[["PPI_degree", "molecular_degree"]] < 0).any().any()
            or not np.isfinite(f[["PPI_degree", "molecular_degree"]].to_numpy(float)).all()
            or np.isinf(f.expression_percentile_HuH7.to_numpy(float)).any()):
        raise ValueError("Invalid matching covariates")
    expr = f.expression_percentile_HuH7
    if ((expr.dropna() < 0) | (expr.dropna() > 1)).any():
        raise ValueError("Expression percentile outside [0,1]")
    strata = pd.Series(list(zip(f.type_of_gene.eq("protein-coding"), f.PPI_degree.eq(0),
        f.graph_isolated.astype(bool), expr.isna(), strict=True)), index=f.index)
    x = pd.DataFrame(dict(log_ppi=np.log1p(f.PPI_degree), log_molecular=np.log1p(f.molecular_degree),
        expression=expr.fillna(.5)), index=f.index)
    scale = x.std(ddof=0).replace(0., 1.)
    pools: dict[str, pd.Series] = {}
    strata_pools: dict[tuple[bool, ...], list[str]] = {}
    for gene, stratum in strata.items():
        if gene not in all_hits:
            strata_pools.setdefault(stratum, []).append(gene)
    for g in known:
        eligible = strata_pools.get(strata[g], [])
        distance = (((x.loc[eligible]-x.loc[g])/scale)**2).sum(axis=1)
        pools[g] = distance.sort_index(key=lambda z: z.astype(np.int64)).sort_values(kind="stable")
        if pools[g].empty:
            raise ValueError("No exact-stratum control for seed " + g)
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(draws):
        used: set[str] = set()
        for g in known:
            options = list(islice((v for v in pools[g].index if v not in used), pool_size))
            if not options:
                raise ValueError("Unique control pool exhausted for seed " + g)
            control = str(options[int(rng.integers(len(options)))])
            used.add(control)
            delta = abs(float(expr[g]-expr[control])) if pd.notna(expr[g]) else None
            log_ratio = abs(float(np.log2((1+f.loc[g, "PPI_degree"])/(1+f.loc[control, "PPI_degree"]))))
            rows.append(dict(draw=draw, seed_gene=g, control_gene=control,
                distance_squared=float(pools[g][control]), nearest_pool_size=len(options),
                seed_PPI_degree=int(f.loc[g, "PPI_degree"]), control_PPI_degree=int(f.loc[control, "PPI_degree"]),
                seed_expression=float(expr[g]) if pd.notna(expr[g]) else None,
                control_expression=float(expr[control]) if pd.notna(expr[control]) else None,
                absolute_log2_degree_ratio=log_ratio, expression_absolute_difference=delta,
                exact_stratum=True, close_match=bool(log_ratio <= 1 and (delta is None or delta <= .2)),
                control_status="measured_not_detected_not_biological_negative"))
    return pd.DataFrame(rows)


def evaluation_indices(
    genes: np.ndarray, hits: np.ndarray, known: list[str], controls: list[str],
) -> np.ndarray:
    """All arms use the same measured universe minus both seed sets."""
    ids = np.asarray(genes).astype(str)
    y = np.asarray(hits, bool)
    if (ids.shape != y.shape or len(set(ids)) != len(ids) or set(known)&set(controls)
            or not set(known+controls) <= set(ids)
            or not all(y[np.flatnonzero(ids == g)[0]] for g in known)
            or any(y[np.flatnonzero(ids == g)[0]] for g in controls)):
        raise ValueError("Invalid common diagnostic evaluation universe")
    return np.flatnonzero(~np.isin(ids, known+controls))
