"""Audited trait-to-gene and cell-context adapters for a finite public pilot."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


STUDIES = ('Bashore', 'Pauli', 'Alsaigh', 'Fernandez', 'Wirka', 'Emoto',
           'Chowdhury', 'Pan', 'Dib', 'Slysz', 'Jaiswal')


def atlas_study(donor: str) -> str:
    """Identify the author source, never treat different arteries as new studies."""
    matches = [s for s in STUDIES if s in str(donor).split('_')]
    if len(matches) != 1:
        raise ValueError('Unresolved atlas source: ' + str(donor))
    return matches[0]


def sample_reference(obs: pd.DataFrame, *, seed: int, cap: int, heldout: int
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split entire sources, then sample within donor and cell type without outcomes."""
    if not obs.index.is_unique or obs[['donor_id', 'cell_type']].isna().any().any():
        raise ValueError('Unique cell IDs and nonmissing donor/cell type required')
    if cap < 1:
        raise ValueError('Invalid reference sampling cap')
    result = obs.copy()
    result['study'] = result.donor_id.astype(str).map(atlas_study)
    if result.donor_id.astype(str).isin(['8_Chowdhury', '9_Chowdhury']).any():
        raise ValueError('Known duplicated donors remain in atlas version')
    studies = sorted(result.study.unique(), key=lambda s: hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest())
    if not 0 < heldout < len(studies):
        raise ValueError('Both development and heldout studies are required')
    result['reference_role'] = np.where(result.study.isin(studies[:heldout]), 'heldout', 'development')
    result['selected'] = False
    for (donor, celltype), part in result.groupby(['donor_id', 'cell_type'], observed=True, sort=True):
        local_seed = int.from_bytes(hashlib.sha256(f'{seed}:{donor}:{celltype}'.encode()).digest()[:4], 'little')
        chosen = part.sample(n=min(cap, len(part)), random_state=local_seed).index
        result.loc[chosen, 'selected'] = True
    result['selection_reason'] = np.where(result.selected, 'selected', 'fixed_per_donor_celltype_cap')
    audit = result.groupby(['study', 'reference_role', 'donor_id', 'cell_type'], observed=True).agg(
        input_cells=('selected', 'size'), selected_cells=('selected', 'sum')).reset_index()
    audit['excluded_cells'] = audit.input_cells - audit.selected_cells
    return result, audit


def map_gene_table(symbols: list[str], candidates: pd.DataFrame) -> pd.DataFrame:
    """Map exact official symbols only; exclude all ambiguous canonical duplicates."""
    if candidates.gene_id.astype(str).duplicated().any():
        raise ValueError('Duplicate canonical catalogue IDs')
    lookup = candidates.groupby('gene_symbol', observed=True).gene_id.agg(lambda s: sorted(set(map(str, s))))
    rows = []
    for i, symbol in enumerate(symbols):
        ids = lookup.get(str(symbol), [])
        status = 'exact_official_symbol' if len(ids) == 1 else 'ambiguous_symbol' if ids else 'unresolved_symbol'
        rows.append({'source_row': i, 'source_symbol': str(symbol),
                     'gene_id': ids[0] if len(ids) == 1 else None, 'mapping_status': status})
    frame = pd.DataFrame(rows)
    duplicate = frame.gene_id.notna() & frame.gene_id.duplicated(keep=False)
    frame.loc[duplicate, 'mapping_status'] = 'multiple_source_rows_for_canonical_gene'
    frame['included'] = frame.gene_id.notna() & ~duplicate
    return frame


def select_magma(z: np.ndarray, *, top_genes: int) -> np.ndarray:
    """Select positive association evidence before ID mapping; no missing-gene refill."""
    z = np.asarray(z, float)
    if z.ndim != 1 or top_genes < 1 or np.isinf(z).any():
        raise ValueError('Invalid MAGMA scores')
    eligible = np.flatnonzero(np.isfinite(z) & (z > 0))
    order = np.lexsort((eligible, -z[eligible]))
    return eligible[order[:top_genes]]


def trait_relations(relations: dict[str, csr_matrix], nodes: pd.DataFrame,
                    evidence: pd.DataFrame, *, existing_mix: float) -> dict[str, csr_matrix]:
    """Mix target HPO rows with genetic evidence while retaining row mass and reverses."""
    if not 0 <= existing_mix <= 1 or evidence.duplicated(['hpo_id', 'gene_id']).any():
        raise ValueError('Invalid trait association contract')
    if (not np.isfinite(evidence.weight).all() or evidence.weight.le(0).any()):
        raise ValueError('Trait evidence requires finite positive association weights')
    hi = nodes.loc[nodes.node_type.eq('phenotype')].set_index('node_id').node_index.to_dict()
    gi = nodes.loc[nodes.node_type.eq('gene')].set_index('node_id').node_index.to_dict()
    matrix = relations['hpo_gene'].tolil(copy=True)
    for hpo, group in evidence.groupby('hpo_id', sort=True):
        if hpo not in hi or not set(group.gene_id) <= set(gi):
            raise ValueError('Trait evidence identifier outside graph')
        index = hi[hpo]
        mass = float(relations['hpo_gene'].getrow(index).sum())
        if mass <= 0:
            raise ValueError('Cannot preserve mass for disconnected phenotype')
        original = relations['hpo_gene'].getrow(index)
        weights = dict(zip(original.indices.tolist(), (original.data * existing_mix).tolist()))
        total = float(group.weight.sum())
        for row in group.itertuples():
            col = gi[str(row.gene_id)]
            weights[col] = weights.get(col, 0.) + (1 - existing_mix) * mass * row.weight / total
        columns = sorted(weights)
        matrix.rows[index] = columns
        matrix.data[index] = [weights[k] for k in columns]
    matrix = matrix.tocsr()
    matrix.eliminate_zeros()
    return dict(relations, hpo_gene=matrix, gene_hpo=matrix.T.tocsr())


def contextualize(relations: dict[str, csr_matrix], nodes: pd.DataFrame,
                  activity: pd.Series, *, floor: float) -> dict[str, csr_matrix]:
    """Reweight measured existing molecular edges; unknown expression is neutral."""
    if (not 0 < floor <= 1 or not activity.index.is_unique or
            not np.isfinite(activity.to_numpy(float)).all() or not activity.between(0, 1).all()):
        raise ValueError('Invalid context detection probabilities')
    a = np.full(len(nodes), np.nan)
    gene = nodes.node_type.eq('gene')
    a[gene] = nodes.loc[gene, 'node_id'].map(activity).to_numpy(float)
    result = dict(relations)
    gg = relations['gene_gene'].tocoo(copy=True)
    known = np.isfinite(a[gg.row]) & np.isfinite(a[gg.col])
    gg.data[known] *= floor + (1 - floor) * np.sqrt(a[gg.row[known]] * a[gg.col[known]])
    result['gene_gene'] = gg.tocsr()
    gp = relations['gene_pathway'].tocoo(copy=True)
    known = np.isfinite(a[gp.row])
    gp.data[known] *= floor + (1 - floor) * a[gp.row[known]]
    result['gene_pathway'] = gp.tocsr()
    result['pathway_gene'] = gp.T.tocsr()
    return result


def stratified_permutation(values: np.ndarray, bins: np.ndarray,
                           rng: np.random.Generator) -> np.ndarray:
    """Permute only finite evidence among its own fixed matching stratum."""
    values, bins = np.asarray(values, float), np.asarray(bins)
    if values.ndim != 1 or bins.shape != values.shape:
        raise ValueError('Permutation dimensions differ')
    result = values.copy()
    for group in sorted(set(bins)):
        indices = np.flatnonzero((bins == group) & np.isfinite(values))
        result[indices] = values[rng.permutation(indices)]
    return result


def paired_perturbations(arms: dict[str, dict[str, csr_matrix]],
                         rng: np.random.Generator, *, mode: str,
                         drop_fraction: float, noise_sigma: float
                         ) -> dict[str, dict[str, csr_matrix]]:
    """Apply one union-edge disturbance to all arms, including shared reverses."""
    from cardio_mechanism_system.mechanism import perturb_relations

    if not arms:
        raise ValueError('No graph arms')
    names = set(next(iter(arms.values())))
    if any(set(g) != names for g in arms.values()):
        raise ValueError('Graph relation sets differ')
    union = {}
    for name in sorted(names):
        support = None
        for graph in arms.values():
            support = graph[name].sign() if support is None else support.maximum(graph[name].sign())
        union[name] = support.tocsr()
    factors = perturb_relations(union, rng, mode=mode, drop_fraction=drop_fraction,
                                noise_sigma=noise_sigma)
    return {arm: {name: matrix.multiply(factors[name]).tocsr()
                  for name, matrix in graph.items()} for arm, graph in arms.items()}


def module_statistic(modules: pd.DataFrame, scores: np.ndarray, nodes: pd.DataFrame) -> np.ndarray:
    """Use gene-normalized mass; pathway vertices cannot inflate a module statistic."""
    ix = nodes.loc[nodes.node_type.eq('gene')].set_index('node_id').node_index
    total = float(scores[ix.to_numpy(int)].sum())
    if total <= 0:
        return np.zeros(len(modules))
    return np.asarray([sum(scores[int(ix[g])] for g in map(str, members)) / total / np.sqrt(len(members))
                       for members in modules.gene_ids])


def paired_ap_bootstrap(labels: np.ndarray, scores: dict[str, np.ndarray], *,
                         seed: int, draws: int, baseline: str) -> pd.DataFrame:
    """Compare AP on identical measured genes with paired gene-resampling intervals."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(labels)
    if (y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all() or
            not 0 < y.sum() < len(y) or baseline not in scores or draws < 1):
        raise ValueError('Invalid measured-assay endpoint')
    arrays = {k: np.asarray(v, float) for k, v in scores.items()}
    if any(v.shape != y.shape or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Nonfinite or unpaired assay scores')
    point = {k: float(average_precision_score(y, v)) for k, v in arrays.items()}
    deltas = {k: [] for k in arrays if k != baseline}
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        ix = rng.integers(0, len(y), len(y))
        if y[ix].sum() == 0 or y[ix].sum() == len(y):
            continue
        base = average_precision_score(y[ix], arrays[baseline][ix])
        for key in deltas:
            deltas[key].append(average_precision_score(y[ix], arrays[key][ix]) - base)
    rows = []
    for key, values in deltas.items():
        low, high = np.quantile(values, [.025, .975]) if values else [np.nan, np.nan]
        rows.append({'arm': key, 'baseline': baseline, 'AP': point[key], 'baseline_AP': point[baseline],
            'AP_difference': point[key] - point[baseline], 'difference_ci_low': low,
            'difference_ci_high': high, 'bootstrap_draws': draws, 'valid_draws': len(values),
            'interval_scope': 'descriptive_paired_gene_bootstrap_not_independent_patient_or_gene_cluster_CI'})
    return pd.DataFrame(rows)
