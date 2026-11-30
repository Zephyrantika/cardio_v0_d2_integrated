"""Match liver perturbations and compare frozen ranks without inventing evidence."""
from __future__ import annotations

from collections import defaultdict
import re

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from cardio_mechanism_system.functional_validation import benjamini_hochberg, normalize_ranking


def resolve_symbols(symbols: pd.Series, catalog: pd.DataFrame) -> pd.DataFrame:
    """Resolve exact symbols before unique aliases; retain every unmapped row."""
    if catalog.gene_id.astype(str).duplicated().any():
        raise ValueError('Duplicate canonical catalogue')
    official: dict[str, set[str]] = defaultdict(set)
    aliases: dict[str, set[str]] = defaultdict(set)
    for row in catalog.itertuples(index=False):
        official[str(row.gene_symbol)].add(str(row.gene_id))
        for token in str(row.Synonyms).split('|'):
            if token not in {'', '-'}:
                aliases[token].add(str(row.gene_id))
    records = []
    for index, value in enumerate(symbols):
        token = '' if pd.isna(value) else str(value).strip()
        direct = official.get(token, set())
        matches = direct or aliases.get(token, set())
        records.append({'source_index': index, 'source_symbol': token,
            'gene_id': next(iter(matches)) if len(matches) == 1 else None,
            'mapping_status': ('official_symbol' if direct else 'unique_alias') if len(matches) == 1 else
                'ambiguous' if matches else 'unresolved'})
    return pd.DataFrame(records)


def rpm_columns(columns: list[str]) -> pd.DataFrame:
    """Distinguish samples, merged repeats, compounds, placeholders and annotations."""
    drugs = {'ATN-224', 'Fatostatin', 'GW3965', 'KX2-391', 'MHY1485', 'NGI-1', 'Rocaglamide'}
    records = []
    for index, name in enumerate(columns):
        row = dict(column=name, column_index=index, batch='', condition='', target='', replicate='',
            column_role='annotation', target_role='none', included_program_column=False)
        a = re.fullmatch(r'RPM_(SER|SS)_sg(.+)_r(1_2|1|2)', name)
        b = re.fullmatch(r'0921HepG2sg(.+)(SER|SS)r([12])', name)
        c = re.fullmatch(r'031221_(.+)_rep_([12])_RPM', name)
        if a:
            row.update(batch='1', condition=a[1], target=a[2], replicate=a[3])
        elif b:
            row.update(batch='2', condition=b[2], target=b[1], replicate=b[3])
        elif c:
            row.update(batch='3', condition='not_encoded', target=c[1], replicate=c[2])
        elif name == 'RPM_SS_sgCSK_NA':
            row.update(batch='1', condition='SS', target='CSK', column_role='missing_condition_placeholder')
        if a or b or c:
            control = row['target'] in {'CTRL', 'uCd8', 'UCD8', 'DMSO'}
            row.update(column_role='expression', target_role='control' if control else
                'compound' if row['target'] in drugs else 'gene',
                included_program_column=bool(a and row['replicate'] in {'1', '2'}))
            if row['target'] == 'RAB10':
                row['column_role'] = 'author_excluded_stress_RNA'
        records.append(row)
    result = pd.DataFrame(records)
    if result.column.duplicated().any():
        raise ValueError('Duplicated expression column')
    return result


def program_responses(
    expression: pd.DataFrame, samples: pd.DataFrame, targets: pd.DataFrame,
    membership: pd.DataFrame, pathways: pd.DataFrame, *, minimum_members: int = 5,
    minimum_coverage: float = .5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report descriptive target-excluded log expression changes, never significance."""
    if expression.index.duplicated().any() or membership.duplicated(['pathway_id', 'gene_id']).any():
        raise ValueError('Nonunique expression or pathway identity')
    used = samples.loc[samples.included_program_column & samples.target_role.isin(['gene', 'control'])]
    target_ids = targets.set_index('source_symbol').gene_id.to_dict()
    records, contributions = [], []
    for (condition, target), group in used.loc[used.target_role.eq('gene')].groupby(['condition', 'target'], sort=True):
        target_id = target_ids.get(target)
        controls = used.loc[used.condition.eq(condition) & used.target.eq('CTRL')].sort_values('replicate')
        group = group.sort_values('replicate')
        valid_design = group.replicate.tolist() == ['1', '2'] and controls.replicate.tolist() == ['1', '2'] and target_id is not None
        for pathway in pathways.itertuples(index=False):
            members = set(membership.loc[membership.pathway_id.eq(pathway.pathway_id), 'gene_id'].astype(str))
            for exclude_target in [True, False]:
                requested = members - {target_id} if exclude_target else members
                present = sorted(requested & set(expression.index))
                complete: list[str] = []
                control_values = target_values = None
                if valid_design and present:
                    cols = controls.column.tolist() + group.column.tolist()
                    values = expression.loc[present, cols].to_numpy(float)
                    valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
                    complete = list(np.asarray(present)[valid])
                    logged = np.log2(1 + values[valid])
                    control_values, target_values = logged[:, :2], logged[:, 2:]
                coverage = len(complete) / len(requested) if requested else 0.
                usable = valid_design and len(complete) >= minimum_members and coverage >= minimum_coverage
                row = {'target': target, 'gene_id': target_id, 'condition': condition, 'batch': '1',
                    'cell_context': 'HepG2', 'perturbation': 'CRISPR_KO',
                    'pathway_id': pathway.pathway_id, 'pathway_name': pathway.pathway_name,
                    'target_excluded': exclude_target, 'requested_members': len(requested),
                    'mapped_expression_members': len(present), 'complete_numeric_members': len(complete),
                    'coverage': coverage, 'target_replicates': len(group), 'control_replicates': len(controls),
                    'evaluable': usable, 'status': 'descriptive_only' if usable else
                        'missing_or_nonseparate_replicates' if not valid_design else 'insufficient_program_coverage',
                    'mean_log2_expression_delta': np.nan, 'replicate_1_delta': np.nan,
                    'replicate_2_delta': np.nan, 'same_sign_two_replicates': False,
                    'p_value_computed': False, 'independent_replication': False, 'mediation_established': False}
                if usable:
                    delta = target_values - control_values.mean(axis=1, keepdims=True)
                    changes = delta.mean(axis=0)
                    row.update(mean_log2_expression_delta=float(changes.mean()),
                        replicate_1_delta=float(changes[0]), replicate_2_delta=float(changes[1]),
                        same_sign_two_replicates=bool(changes[0] * changes[1] > 0))
                    for j, gene in enumerate(complete):
                        contributions.append({'target': target, 'target_gene_id': target_id, 'condition': condition,
                            'pathway_id': pathway.pathway_id, 'target_excluded': exclude_target,
                            'member_gene_id': gene, 'replicate_1_delta': float(delta[j, 0]),
                            'replicate_2_delta': float(delta[j, 1]), 'mean_delta': float(delta[j].mean())})
                records.append(row)
    return pd.DataFrame(records), pd.DataFrame(contributions)


def boundary_expectation(
    scores: np.ndarray, measured: np.ndarray, hit: np.ndarray, k: int,
) -> tuple[float, float, int, int]:
    """Average inclusion at an exact-score tie without labelling missing genes."""
    if len(scores) == 0:
        return 0., 0., 0, 0
    if len(scores) != len(measured) or len(scores) != len(hit) or (hit & ~measured).any():
        raise ValueError('Invalid measured/hit indicators')
    n = min(k, len(scores)); cutoff = scores[n - 1]
    above, tied = scores > cutoff, scores == cutoff
    remaining = n - int(above.sum()); size = int(tied.sum())
    return (float(hit[above].sum() + remaining / size * hit[tied].sum()),
        float(measured[above].sum() + remaining / size * measured[tied].sum()), size, remaining)


def compare_frozen_rankings(
    rankings: dict[str, pd.DataFrame], facts: pd.DataFrame, registry: pd.DataFrame, *, k: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate each assay separately at fixed scopes; no inferred binary outcomes."""
    if facts.duplicated(['assay_id', 'gene_id']).any() or registry.assay_id.duplicated().any():
        raise ValueError('Duplicate endpoint identity')
    frames = {}
    for method, original in rankings.items():
        frame = normalize_ranking(original)
        scored = original.assign(gene_id=original.gene_id.astype(str)).set_index('gene_id').scored
        if not scored.isin([True, False]).all():
            raise ValueError('Explicit scored flags required')
        frame['scored'] = frame.gene_id.map(scored)
        frames[method] = frame
    catalog_ids = [set(x.gene_id) for x in frames.values()]
    if any(x != catalog_ids[0] for x in catalog_ids):
        raise ValueError('Frozen catalogue mismatch')
    common = set.intersection(*(set(x.loc[x.scored, 'gene_id']) for x in frames.values()))
    binary_rows, continuous_rows, selected_rows = [], [], []
    for spec in registry.itertuples(index=False):
        assay = facts.loc[facts.assay_id.eq(spec.assay_id)].copy()
        assay['gene_id'] = assay.gene_id.astype(str)
        if not set(assay.gene_id) <= catalog_ids[0]:
            raise ValueError('Measured genes outside frozen catalogue')
        if assay.binary_defined.nunique() != 1 or bool(assay.binary_defined.iloc[0]) != (spec.binary_kind != 'none'):
            raise ValueError('Inconsistent binary endpoint definition')
        meta = {'assay_id': spec.assay_id, 'study_id': spec.study_id, 'condition': spec.condition,
            'study_role': spec.study_role, 'cell_context': spec.cell_context,
            'perturbation': spec.perturbation, 'effect_scale': spec.effect_scale,
            'k': k, 'new_blind_validation': False, 'disease_accuracy': False}
        measured_ids = set(assay.gene_id)
        effects = assay.set_index('gene_id').effect
        binary = spec.binary_kind != 'none'
        directions = ['any', 'increase', 'decrease'] if binary else []
        hit_ids = {}
        for direction in directions:
            detected = assay.detected_increase.fillna(False) if direction == 'increase' else assay.detected_decrease.fillna(False)
            if direction == 'any':
                detected = assay.detected_increase.fillna(False) | assay.detected_decrease.fillna(False)
            hit_ids[direction] = set(assay.loc[detected, 'gene_id'])
        for method, frame in frames.items():
            for scope in ['common_scored_measured', 'all_measured', 'method_scored_measured', 'catalog_top']:
                universe = measured_ids & common if scope == 'common_scored_measured' else measured_ids & set(
                    frame.loc[frame.scored, 'gene_id']) if scope == 'method_scored_measured' else measured_ids
                ordered = frame if scope == 'catalog_top' else frame.loc[frame.gene_id.isin(universe)]
                top = ordered.head(k)
                top_measured = top.gene_id.isin(measured_ids)
                for row in top.itertuples(index=False):
                    selected_rows.append({**meta, 'method': method, 'scope': scope, 'gene_id': row.gene_id,
                        'frozen_rank': int(row.rank), 'score': float(row.score), 'scored': bool(row.scored),
                        'measurement_available': row.gene_id in measured_ids,
                        'effect': float(effects.get(row.gene_id, np.nan))})
                if not binary:
                    observed = top.loc[top_measured, 'gene_id']
                    continuous_rows.append({**meta, 'method': method, 'scope': scope,
                        'measured_universe': len(universe), 'measured_selected': len(observed),
                        'top_median_effect': float(effects.reindex(observed).median()) if len(observed) else np.nan,
                        'background_median_effect': float(effects.reindex(sorted(universe)).median()) if universe else np.nan,
                        'binary_rule_available': False, 'hit_count_created': False})
                    continue
                for direction in directions:
                    hits = hit_ids[direction]; selected_hits = int(top.gene_id.isin(hits).sum())
                    K, N, n = len(hits & universe), len(universe), int(top_measured.sum())
                    expected_hits, expected_measured, tie_size, tie_selected = boundary_expectation(
                        ordered.score.to_numpy(float), ordered.gene_id.isin(measured_ids).to_numpy(),
                        ordered.gene_id.isin(hits).to_numpy(), k)
                    binary_rows.append({**meta, 'method': method, 'scope': scope, 'direction': direction,
                        'measured_universe': N, 'assay_measured_total': len(assay),
                        'scored_assay_genes': int(frame.loc[frame.gene_id.isin(measured_ids), 'scored'].sum()),
                        'hits_in_scope': K, 'hits_all_measured': len(hits), 'measured_selected': n,
                        'unmeasured_selected': len(top) - n, 'unscored_selected': int((~top.scored).sum()),
                        'hits_selected': selected_hits, 'recall_in_scope': selected_hits / K if K else np.nan,
                        'recall_all_measured': selected_hits / len(hits) if hits else np.nan,
                        'hit_fraction_selected': selected_hits / n if n else np.nan,
                        'random_expected_hits': n * K / N if N else np.nan,
                        'tie_expected_hits': expected_hits, 'tie_expected_measured': expected_measured,
                        'boundary_tie_size': tie_size, 'boundary_tie_selected': tie_selected,
                        'p_nominal': float(hypergeom.sf(selected_hits - 1, N, K, n)) if N and n else np.nan})
    result = pd.DataFrame(binary_rows)
    result['q_all_reported_binary_tests'] = benjamini_hochberg(result.p_nominal.to_numpy(float))
    return result, pd.DataFrame(continuous_rows), pd.DataFrame(selected_rows)
