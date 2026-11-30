"""A typed evidence line retaining people, genes and assay conditions separately."""
from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


def _booleans(values: pd.Series, name: str) -> pd.Series:
    if values.isna().any() or not values.isin([True, False]).all():
        raise ValueError('Explicit boolean values required: '+name)
    return values.astype(bool)


def normalize_assay_rows(
    frame: pd.DataFrame, spec: dict[str, Any], candidates: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preserve every inherited row; normalize schemas without new hit selection.

    Missing binary thresholds remain missing. Directional FDRs are not turned
    into invented continuous effects, and excluded rows never become negatives.
    """
    frame = frame.reset_index(drop=True)
    required = {'gene_id', 'eligible_assay', 'exclusion_reason'}
    if not required.issubset(frame):
        raise ValueError('Missing inherited audit columns')
    eligible = _booleans(frame.eligible_assay, 'eligible_assay')
    genes = frame.gene_id.astype('string')
    if genes.loc[eligible].isna().any() or genes.loc[eligible].duplicated().any():
        raise ValueError('Eligible observations require unique canonical genes')
    if not set(genes.loc[eligible]).issubset(candidates):
        raise ValueError('Eligible gene outside fixed candidate catalogue')
    reason = frame.exclusion_reason.fillna('').astype(str).copy()
    if reason.loc[eligible].ne('').any():
        raise ValueError('Eligible row has exclusion reason')
    reason.loc[~eligible & reason.eq('')] = 'inherited_ineligible_see_parent_audit'
    result = pd.DataFrame({'assay_id': spec['id'], 'study_id': spec['study_id'],
                           'source_ordinal': np.arange(len(frame)), 'gene_id': genes,
                           'eligible': eligible, 'exclusion_reason': reason})
    positions = next((c for c in ['source_excel_row', 'source_row', 'source_rank'] if c in frame), None)
    result['source_position_field'] = positions or 'source_ordinal_not_raw_line'
    result['source_position'] = frame[positions].astype('string') if positions else result.source_ordinal.astype('string')
    symbols = next((c for c in ['published_symbol', 'Gene Symbol', 'id', 'Symbol', 'Gene'] if c in frame), None)
    result['source_symbol'] = frame[symbols].astype('string') if symbols else pd.NA
    result['mapping_status'] = frame['mapping_status'].astype('string') if 'mapping_status' in frame else 'inherited'
    result['source_file'] = frame['source_file'].astype('string') if 'source_file' in frame else pd.NA
    result['source_sheet'] = frame['source_sheet'].astype('string') if 'source_sheet' in frame else pd.NA
    result['assay_hit'] = pd.Series(pd.NA, index=frame.index, dtype='boolean')
    result['hit_decreases_readout'] = pd.Series(pd.NA, index=frame.index, dtype='boolean')
    result['hit_increases_readout'] = pd.Series(pd.NA, index=frame.index, dtype='boolean')
    result['effect_signed'] = np.nan
    result['fdr_decreases'] = np.nan
    result['fdr_increases'] = np.nan
    for column in ['source_page', 'source_version', 'assay_q', 'author_min_fdr',
                   'L2FC', 'delta_beta', 'vehicle_beta', 'lovastatin_beta',
                   'reported_top3_average', 'PUBCHEM_ACTIVITY_OUTCOME']:
        if column in frame:
            result[column] = frame[column]
    for source, dest in [('neg_fdr', 'fdr_decreases'), ('pos_fdr', 'fdr_increases')]:
        if source in frame:
            result[dest] = pd.to_numeric(frame[source], errors='coerce')
    rule = spec['rule']
    if rule == 'directional_fdr':
        for source, dest, hit_dest in [('neg_fdr', 'fdr_decreases', 'hit_decreases_readout'),
                                       ('pos_fdr', 'fdr_increases', 'hit_increases_readout')]:
            values = pd.to_numeric(frame[source], errors='coerce')
            if not values.loc[eligible].between(0, 1).all():
                raise ValueError('Invalid inherited author FDR')
            result[dest] = values
            result.loc[eligible, hit_dest] = values.loc[eligible].lt(.05)
        result.loc[eligible, 'assay_hit'] = (
            result.loc[eligible, 'hit_decreases_readout'] | result.loc[eligible, 'hit_increases_readout'])
    elif rule in {'continuous_only', 'author_hit_signed', 'unsigned_hit'}:
        column = 'effect' if 'effect' in frame else 'assay_effect' if 'assay_effect' in frame else None
        if column:
            result['effect_signed'] = pd.to_numeric(frame[column], errors='coerce')
        if rule in {'continuous_only', 'author_hit_signed'}:
            if not np.isfinite(result.loc[eligible, 'effect_signed'].to_numpy(float)).all():
                raise ValueError('Required continuous outcome is missing')
        if rule != 'continuous_only':
            column = 'author_hit' if rule == 'author_hit_signed' else 'assay_hit'
            hit = _booleans(frame.loc[eligible, column], column)
            result.loc[eligible, 'assay_hit'] = hit
            if rule == 'author_hit_signed':
                result.loc[eligible, 'hit_decreases_readout'] = hit & result.loc[eligible, 'effect_signed'].lt(0)
                result.loc[eligible, 'hit_increases_readout'] = hit & result.loc[eligible, 'effect_signed'].gt(0)
    else:
        raise ValueError('Unrecognized fixed endpoint rule')
    for key in ['cell_context', 'perturbation', 'condition', 'target', 'role', 'effect_scale', 'rule_text']:
        result[key] = spec[key]
    result['source_artifact'] = spec['all_rows_path']
    result['source_sha256'] = spec['all_rows_sha256']
    result['previously_exposed'] = True
    result['is_disease_negative'] = False
    qc = {'assay_id': spec['id'], 'study_id': spec['study_id'], 'input_rows': len(result),
          'usable_rows': int(eligible.sum()), 'excluded_rows': int((~eligible).sum()),
          'unresolved_id_rows': int(genes.isna().sum()),
          'assay_hits': int(result.loc[eligible, 'assay_hit'].sum()),
          'binary_definition_available': rule != 'continuous_only',
          'directional_hit_definition_available': rule in {'directional_fdr', 'author_hit_signed'},
          'decreases_hits': int(result.hit_decreases_readout.sum()) if rule in {'directional_fdr', 'author_hit_signed'} else None,
          'increases_hits': int(result.hit_increases_readout.sum()) if rule in {'directional_fdr', 'author_hit_signed'} else None,
          'row_accounting_passed': len(result) == int(eligible.sum())+int((~eligible).sum()),
          'reason_counts': {str(k): int(v) for k, v in reason.loc[~eligible].value_counts().items()}}
    return result, qc


def build_gene_panel(candidates: pd.DataFrame, observations: pd.DataFrame, assay_ids: list[str]) -> pd.DataFrame:
    """Join by canonical gene only; retain measured flags and nullable outcomes."""
    if candidates.gene_id.duplicated().any():
        raise ValueError('Duplicate candidate gene')
    panel = candidates[['gene_id', 'gene_symbol', 'type_of_gene']].copy()
    for assay in assay_ids:
        part = observations.loc[observations.assay_id.eq(assay) & observations.eligible,
                                 ['gene_id', 'assay_hit', 'hit_decreases_readout', 'hit_increases_readout', 'effect_signed']].copy()
        if part.gene_id.duplicated().any():
            raise ValueError('Duplicate assay observation')
        part['measured'] = True
        part = part.rename(columns={c: assay+'__'+c for c in part if c != 'gene_id'})
        panel = panel.merge(part, on='gene_id', how='left', validate='one_to_one')
        panel[assay+'__measured'] = panel[assay+'__measured'].fillna(False).astype(bool)
    panel['all_core_assays_measured'] = panel[[a+'__measured' for a in assay_ids]].all(axis=1)
    return panel


def assay_overlap(observations: pd.DataFrame, assay_ids: list[str]) -> pd.DataFrame:
    """Describe availability and co-detection, without asserting disease labels."""
    rows = []
    for a, b in combinations(assay_ids, 2):
        left = observations.loc[observations.assay_id.eq(a) & observations.eligible].set_index('gene_id')
        right = observations.loc[observations.assay_id.eq(b) & observations.eligible].set_index('gene_id')
        common = left.index.intersection(right.index)
        row: dict[str, Any] = {'assay_a': a, 'assay_b': b, 'study_a': left.study_id.iloc[0],
              'study_b': right.study_id.iloc[0], 'measured_a': len(left), 'measured_b': len(right),
              'common_measured': len(common), 'same_study': left.study_id.iloc[0] == right.study_id.iloc[0],
              'independence_proven': False, 'comparison': 'descriptive_assay_codetection_not_accuracy'}
        for direction in ['decreases', 'increases']:
            col = 'hit_'+direction+'_readout'
            x, y = left.loc[common, col], right.loc[common, col]
            defined = bool(len(common) and x.notna().all() and y.notna().all())
            row[direction+'_binary_comparable'] = defined
            row[direction+'_a_hits_on_common'] = int(x.sum()) if defined else None
            row[direction+'_b_hits_on_common'] = int(y.sum()) if defined else None
            row[direction+'_both_hits'] = int((x & y).sum()) if defined else None
        rows.append(row)
    return pd.DataFrame(rows)


def validate_data_roles(assays: list[dict[str, Any]], splits: dict[str, list[str]]) -> None:
    """Reject invented pristine holdouts and cross-condition study leakage."""
    lookup = {a['id']: a for a in assays}
    if len(lookup) != len(assays):
        raise ValueError('Duplicate assay identifier')
    used: set[str] = set()
    study_groups = {}
    for role, ids in splits.items():
        if len(set(ids)) != len(ids) or used.intersection(ids):
            raise ValueError('An assay cannot occupy multiple data splits')
        used.update(ids)
        for assay_id in ids:
            if assay_id not in lookup:
                raise ValueError('Unknown assay in split')
            spec = lookup[assay_id]
            if role == 'untouched_final' and spec.get('previously_exposed', True):
                raise ValueError('Previously exposed study cannot be a pristine holdout')
            previous = study_groups.setdefault(spec['study_id'], role)
            if previous != role:
                raise ValueError('Conditions from one study cannot cross split boundaries')


def validate_participant_link(measurements: pd.DataFrame, encoded: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """Verify exact same-person measurement-to-code linkage; no gene sample join."""
    keys = ['participant_id', 'feature']
    if measurements.duplicated(keys).any() or encoded.duplicated(keys).any() or signals.participant_id.duplicated().any():
        raise ValueError('Duplicate participant feature or signal record')
    if set(zip(measurements.participant_id, measurements.feature)) != set(zip(encoded.participant_id, encoded.feature)):
        raise ValueError('Measurement and code records do not match')
    cols = ['value_raw', 'value_2017_scale']
    merged = measurements[keys+cols].merge(encoded[keys+cols], on=keys, validate='one_to_one', suffixes=('_original', '_encoded'))
    for col in cols:
        if not np.array_equal(merged[col+'_original'], merged[col+'_encoded'], equal_nan=True):
            raise ValueError('Encoding changed original measurements')
    if set(encoded.participant_id) != set(signals.participant_id):
        raise ValueError('Participant signal membership differs')
    result = encoded.rename(columns={'used_by_models': 'source_feasibility_stage_used_by_models'}).copy()
    for feature, frame in result.groupby('feature'):
        reference = signals.set_index('participant_id').loc[frame.participant_id, feature].to_numpy(float)
        if not np.allclose(reference, frame.research_signal.to_numpy(float), rtol=0, atol=1e-12):
            raise ValueError('Encoded values differ from participant signal')
    result['analysis_role'] = 'continuous_input_research_not_gene_training_labels'
    result['paired_mechanism_outcome_available'] = False
    result['paired_IVUS_outcome_available'] = False
    return result
