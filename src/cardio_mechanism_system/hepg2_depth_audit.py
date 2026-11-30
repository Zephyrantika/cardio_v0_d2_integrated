"""Balance source cells and molecules; keep technical nulls distinct from replication."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy import sparse


def stable_rng(seed: int, target: str, draw: int) -> np.random.Generator:
    """Keep each target/draw deterministic and independent of iteration ordering."""
    digest = hashlib.sha256(f'{seed}|{target}|{draw}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def thin_molecules(vector: np.ndarray, total: int, draw: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Exactly thin mapped genes plus an unmeasured/unmapped complement category."""
    vector = np.asarray(vector, dtype=np.int64)
    if (vector < 0).any() or total < vector.sum() or not 0 <= draw <= total:
        raise ValueError('Invalid molecule counts or thinning depth')
    if draw == total:
        return vector.copy()
    categories = np.append(vector, int(total-vector.sum()))
    return rng.multivariate_hypergeometric(categories, draw)[:-1]


def count_ratio(observed: np.ndarray, expected: np.ndarray, pseudocount: float = .5) -> np.ndarray:
    """Return a descriptive batch-exposure-adjusted compositional count ratio."""
    if pseudocount <= 0 or (observed < 0).any() or (expected < 0).any():
        raise ValueError('Invalid count-ratio inputs')
    return np.log2((np.asarray(observed, float)+pseudocount)/(np.asarray(expected, float)+pseudocount))


def compile_programs(genes: list[str], target_gene_id: str, pathways: pd.DataFrame,
                     membership: pd.DataFrame, *, minimum_members: int = 5,
                     minimum_coverage: float = .5) -> tuple[pd.DataFrame, list[np.ndarray], np.ndarray]:
    """Exclude the target, preserving declared unresolved source-member denominators."""
    location = {gene: i for i, gene in enumerate(genes)}
    rows, arrays = [], []
    for path in pathways.itertuples(index=False):
        all_members = set(membership.loc[membership.pathway_id.eq(path.pathway_id), 'gene_id'].astype(str))
        requested = all_members-{target_gene_id}
        declared = getattr(path, 'source_requested_members', np.nan)
        denominator = int(declared)-int(target_gene_id in all_members) if pd.notna(declared) else len(requested)
        present = sorted(requested & set(location))
        coverage = len(present)/denominator if denominator else 0.
        arrays.append(np.array([location[g] for g in present], dtype=np.int64))
        rows.append({'pathway_id': path.pathway_id, 'pathway_name': path.pathway_name,
            'requested_members': denominator, 'canonical_members': len(requested),
            'mapped_measured_members': len(present), 'unresolved_source_members': denominator-len(requested),
            'coverage': coverage, 'evaluable_gene_coverage': len(present) >= minimum_members and coverage >= minimum_coverage,
            'target_excluded': True})
    union = np.unique(np.concatenate(arrays)) if any(len(a) for a in arrays) else np.array([], dtype=np.int64)
    return pd.DataFrame(rows), arrays, union


def make_batches(counts: sparse.csr_matrix, cells: pd.DataFrame, totals: np.ndarray,
                  target: str, *, minimum_controls: int = 20) -> tuple[list[dict], pd.DataFrame]:
    """Keep same-batch target and non-targeting rows; record every exclusion."""
    if counts.shape[0] != len(cells) or len(totals) != len(cells) or cells.source_cell_index.duplicated().any():
        raise ValueError('Cell identity/count dimensions invalid')
    controls = {int(batch): group.index.to_numpy() for batch, group in cells.loc[cells.target.eq('non-targeting')].groupby('gem_group')}
    records, accepted = [], []
    for batch, group in cells.loc[cells.target.eq(target)].groupby('gem_group', sort=True):
        target_rows = group.index.to_numpy()
        control_rows = controls.get(int(batch), np.array([], dtype=int))
        eligible = len(control_rows) >= minimum_controls and len(control_rows) >= 2*len(target_rows)
        records.append({'target': target, 'gem_group': int(batch), 'target_cells': len(target_rows),
            'control_cells': len(control_rows), 'eligible': eligible,
            'strict_old_gate_pass': len(target_rows) >= 20 and len(control_rows) >= 20,
            'exclusion_reason': '' if eligible else 'fewer20_controls_or_no_disjoint_2n_control_draw',
            'target_total_UMI': int(totals[target_rows].sum()),
            'control_total_UMI': int(totals[control_rows].sum())})
        if eligible:
            accepted.append({'gem_group': int(batch), 'target_rows': target_rows, 'control_rows': control_rows,
                'target_counts': np.asarray(counts[target_rows].sum(axis=0)).ravel().astype(np.int64),
                'control_counts': np.asarray(counts[control_rows].sum(axis=0)).ravel().astype(np.int64),
                'target_total': int(totals[target_rows].sum()), 'control_total': int(totals[control_rows].sum())})
    return accepted, pd.DataFrame(records)


def pooled_effects(batches: list[dict], *, pseudocount: float = .5,
                    minimum_expected: float = 10.) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool counts before logs, with expected gene counts from same-batch controls."""
    if not batches:
        raise ValueError('No eligible batches')
    observed = np.sum([row['target_counts'] for row in batches], axis=0, dtype=float)
    expected = np.sum([row['control_counts']*row['target_total']/row['control_total'] for row in batches], axis=0)
    effect = count_ratio(observed, expected, pseudocount)
    return observed, expected, effect, expected >= minimum_expected


def balanced_draws(counts: sparse.csr_matrix, cells: pd.DataFrame, totals: np.ndarray,
                   batches: list[dict], program_indices: list[np.ndarray], union: np.ndarray,
                   *, target: str, seed: int, draws: int, pooled_gene_mask: np.ndarray,
                   minimum_members: int = 5, minimum_program_coverage: float = .5,
                   requested_members: np.ndarray | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare equal cell/molecule pairs and disjoint non-targeting nulls."""
    if not batches or draws < 1:
        raise ValueError('Need eligible batches and positive draw count')
    selected_counts = counts[:, union].toarray().astype(np.int64)
    union_location = {int(g): i for i, g in enumerate(union)}
    indices = [np.array([union_location[int(g)] for g in members], dtype=int) for members in program_indices]
    count_indices = [np.array([union_location[int(g)] for g in members if pooled_gene_mask[int(g)]], dtype=int) for members in program_indices]
    denominators = requested_members if requested_members is not None else np.array([len(g) for g in program_indices])
    count_valid = [len(g) >= minimum_members and denominators[i] > 0 and len(g)/denominators[i] >= minimum_program_coverage
                   for i, g in enumerate(count_indices)]
    static = []
    for row in batches:
        target_counts = row['target_counts'][union]
        control_counts = row['control_counts'][union]
        static.append((row, target_counts, control_counts))
    results, audit = [], []
    for draw in range(draws):
        rng = stable_rng(seed, target, draw)
        real = np.zeros(len(program_indices))
        null_balanced = np.zeros(len(program_indices))
        null_unbalanced = np.zeros(len(program_indices))
        null_observed = np.zeros(len(union))
        null_expected = np.zeros(len(union))
        for row, target_counts, control_counts in static:
            n = len(row['target_rows'])
            picked = rng.choice(row['control_rows'], size=2*n, replace=False)
            pseudo_rows, matched_rows = picked[:n], picked[n:]
            pseudo_counts = selected_counts[pseudo_rows].sum(axis=0)
            matched_counts = selected_counts[matched_rows].sum(axis=0)
            pseudo_total = int(totals[pseudo_rows].sum())
            matched_total = int(totals[matched_rows].sum())
            real_depth = min(row['target_total'], matched_total)
            null_depth = min(pseudo_total, matched_total)
            t = thin_molecules(target_counts, row['target_total'], real_depth, rng)
            c = thin_molecules(matched_counts, matched_total, real_depth, rng)
            a = thin_molecules(pseudo_counts, pseudo_total, null_depth, rng)
            b = thin_molecules(matched_counts, matched_total, null_depth, rng)
            real_delta = np.log2(1+t/real_depth*1e6)-np.log2(1+c/real_depth*1e6)
            balanced_null = np.log2(1+a/null_depth*1e6)-np.log2(1+b/null_depth*1e6)
            remaining_counts = control_counts-pseudo_counts
            remaining_total = row['control_total']-pseudo_total
            raw_null = np.log2(1+pseudo_counts/pseudo_total*1e6)-np.log2(1+remaining_counts/remaining_total*1e6)
            null_observed += pseudo_counts
            null_expected += remaining_counts*pseudo_total/remaining_total
            for i, members in enumerate(indices):
                if len(members):
                    real[i] += real_delta[members].mean()/len(batches)
                    null_balanced[i] += balanced_null[members].mean()/len(batches)
                    null_unbalanced[i] += raw_null[members].mean()/len(batches)
            # Full source identities support exact control selection review.
            audit.append({'target': target, 'draw': draw, 'gem_group': row['gem_group'],
                'target_cells': n, 'control_source_indices': cells.iloc[matched_rows].source_cell_index.tolist(),
                'pseudo_target_source_indices': cells.iloc[pseudo_rows].source_cell_index.tolist(),
                'target_total_UMI': row['target_total'], 'matched_control_total_UMI': matched_total,
                'pseudo_target_total_UMI': pseudo_total, 'real_equalized_UMI': real_depth,
                'null_equalized_UMI': null_depth, 'control_pseudo_overlap': False})
        null_count_effect = count_ratio(null_observed, null_expected)
        for i, members in enumerate(count_indices):
            results.append({'target': target, 'draw': draw, 'program_index': i,
                'balanced_real_delta': real[i] if len(indices[i]) else np.nan,
                'balanced_null_delta': null_balanced[i] if len(indices[i]) else np.nan,
                'unbalanced_null_delta': null_unbalanced[i] if len(indices[i]) else np.nan,
                'pooled_count_null_delta': float(null_count_effect[members].mean()) if count_valid[i] else np.nan})
    return pd.DataFrame(results), pd.DataFrame(audit)


def summarize_target(target: str, target_gene_id: str, genes: list[str], batches: list[dict],
                      programs: pd.DataFrame, indices: list[np.ndarray], draws: pd.DataFrame,
                      old_responses: pd.DataFrame, *, minimum_expected: float = 10.,
                      minimum_members: int = 5, minimum_coverage: float = .5
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep matched controls, count estimates and stability side by side."""
    observed, expected, effects, expressed = pooled_effects(batches, minimum_expected=minimum_expected)
    gene_table = pd.DataFrame({'target': target, 'gene_id': genes, 'observed_target_UMI': observed,
        'expected_from_same_batch_controls_UMI': expected, 'pooled_log2_count_ratio': effects,
        'control_expected_ge10': expressed})
    variants = {'all': batches, 'no_singleton': [x for x in batches if len(x['target_rows']) >= 2],
        'odd': [x for x in batches if x['gem_group']%2 == 1], 'even': [x for x in batches if x['gem_group']%2 == 0]}
    variant_effect = {key: pooled_effects(value, minimum_expected=minimum_expected)[2]
                      for key, value in variants.items() if value}
    rows, member_rows = [], []
    for i, program in enumerate(programs.itertuples(index=False)):
        selected = indices[i][expressed[indices[i]]]
        coverage = len(selected)/program.requested_members if program.requested_members else 0.
        evaluable = len(selected) >= minimum_members and coverage >= minimum_coverage
        sample = draws.loc[draws.program_index.eq(i)]
        source = old_responses.loc[old_responses.target.eq(target) & old_responses.pathway_id.eq(program.pathway_id)]
        old = source.iloc[0]
        value = float(effects[selected].mean()) if evaluable else np.nan
        values = sample.balanced_real_delta.to_numpy()
        null_values = sample.balanced_null_delta.to_numpy()
        balanced_usable = bool(program.evaluable_gene_coverage)
        median = float(np.median(values)) if balanced_usable else np.nan
        lower, upper = np.quantile(values, [.025, .975]) if balanced_usable else [np.nan, np.nan]
        null_lower, null_upper = np.quantile(null_values, [.025, .975]) if balanced_usable else [np.nan, np.nan]
        pooled_null = sample.pooled_count_null_delta.dropna().to_numpy()
        count_lower, count_upper = np.quantile(pooled_null, [.025, .975]) if len(pooled_null) else [np.nan, np.nan]
        sensitivity = {key: float(array[selected].mean()) if evaluable else np.nan for key, array in variant_effect.items()}
        loocv = []
        if evaluable and len(batches) >= 2:
            for drop in batches:
                obs_minus = observed-drop['target_counts']
                exp_minus = expected-drop['control_counts']*drop['target_total']/drop['control_total']
                loocv.append(float(count_ratio(obs_minus, np.maximum(exp_minus, 0))[selected].mean()))
        regularizations = [float(count_ratio(observed, expected, alpha)[selected].mean()) if evaluable else np.nan for alpha in [.1, 1.]]
        sign_stability = float(np.mean(np.sign(values) == np.sign(median))) if balanced_usable else np.nan
        null_exceeded = bool(balanced_usable and (median < null_lower or median > null_upper))
        count_null_exceeded = bool(evaluable and (value < count_lower or value > count_upper))
        sensitivity_values = [sensitivity.get(key, np.nan) for key in ['no_singleton', 'odd', 'even']]
        stable = bool(evaluable and balanced_usable and median != 0 and np.sign(value) == np.sign(median)
            and null_exceeded and count_null_exceeded and sign_stability >= .95
            and all(np.isfinite(v) and np.sign(v) == np.sign(value) for v in sensitivity_values))
        rows.append(dict(programs.iloc[i].to_dict(), target=target, gene_id=target_gene_id,
            sparse_batches=len(batches), selected_target_cells=sum(len(x['target_rows']) for x in batches),
            old_unbalanced_batch_delta=old.equal_batch_pseudobulk_delta,
            old_cell_average_delta=old.equal_batch_cell_average_delta,
            balanced_median=median, balanced_draw_2p5=float(lower), balanced_draw_97p5=float(upper),
            balanced_null_mean=float(np.mean(null_values)) if balanced_usable else np.nan,
            balanced_null_2p5=float(null_lower), balanced_null_97p5=float(null_upper),
            unbalanced_null_mean=float(sample.unbalanced_null_delta.mean()) if balanced_usable else np.nan,
            pooled_count_delta=value, pooled_count_supported_members=len(selected), pooled_count_member_coverage=coverage,
            pooled_count_evaluable=evaluable,
            pooled_count_null_2p5=float(count_lower), pooled_count_null_97p5=float(count_upper),
            pooled_no_singleton=sensitivity.get('no_singleton', np.nan), pooled_odd=sensitivity.get('odd', np.nan),
            pooled_even=sensitivity.get('even', np.nan),
            pooled_leave_one_batch_min=min(loocv) if loocv else np.nan,
            pooled_leave_one_batch_max=max(loocv) if loocv else np.nan,
            pooled_pseudocount_0p1=regularizations[0], pooled_pseudocount_1=regularizations[1],
            matched_draw_same_direction_fraction=sign_stability,
            beyond_balanced_technical_null=null_exceeded, beyond_count_technical_null=count_null_exceeded,
            technically_consistent_exploratory=stable, strict_external_validation=False,
            original_strict_cell_gate_pass=False, complete_mechanism=False,
            interpretation='technical_exploratory_consistency_only_not_independent_biology'))
        for member in indices[i]:
            member_rows.append({'target': target, 'pathway_id': program.pathway_id, 'gene_id': genes[int(member)],
                'control_expected_UMI': expected[member], 'used_for_count_program': bool(expressed[member]),
                'pooled_log2_count_ratio': effects[member] if expressed[member] else np.nan,
                'exclusion_reason': '' if expressed[member] else 'control_expected_molecules_fewer10'})
    return pd.DataFrame(rows), gene_table, pd.DataFrame(member_rows)
