"""Synthetic tests for evidence units, missing outcomes and source separation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.data_line import (
    assay_overlap, build_gene_panel, normalize_assay_rows,
    validate_data_roles, validate_participant_link,
)


def spec(rule: str, assay: str = 'a') -> dict:
    return dict(id=assay, study_id=assay, rule=rule, cell_context='cell',
                perturbation='KO', condition='test', target='uptake', role='development',
                effect_scale='native', rule_text=rule, all_rows_path='synthetic',
                all_rows_sha256='fixture')


def rows() -> pd.DataFrame:
    return pd.DataFrame(dict(gene_id=['1', '2', None], eligible_assay=[True, True, False],
                             exclusion_reason=['', '', 'unmapped'],
                             neg_fdr=[.01, .05, .001], pos_fdr=[.8, .02, .8]),
                        index=[7, 10, 13])


def test_directional_threshold_and_exclusions_preserve_every_row() -> None:
    out, qc = normalize_assay_rows(rows(), spec('directional_fdr'), {'1', '2'})
    assert len(out) == 3 and qc['usable_rows'] == 2 and qc['excluded_rows'] == 1
    assert out.hit_decreases_readout.tolist()[:2] == [True, False]
    assert out.hit_increases_readout.tolist()[:2] == [False, True]
    assert pd.isna(out.loc[2, 'assay_hit'])
    assert out.effect_signed.isna().all()  # FDR is not an effect size.
    assert not out.is_disease_negative.any()
    assert out.source_ordinal.tolist() == [0, 1, 2]


def test_continuous_endpoint_does_not_invent_binary_labels() -> None:
    f = rows().assign(effect=[-2., 1., np.nan])
    out, qc = normalize_assay_rows(f, spec('continuous_only'), {'1', '2'})
    assert out.assay_hit.isna().all() and out.hit_decreases_readout.isna().all()
    assert not qc['binary_definition_available']
    assert out.effect_signed.iloc[:2].tolist() == [-2., 1.]


def test_unmeasured_panel_is_not_filled_as_negative_and_overlap_is_conditional() -> None:
    a, _ = normalize_assay_rows(rows(), spec('directional_fdr'), {'1', '2', '3'})
    b, _ = normalize_assay_rows(rows().iloc[:1].assign(effect=-1.), spec('continuous_only', 'b'), {'1'})
    observations = pd.concat([a, b], ignore_index=True)
    candidates = pd.DataFrame(dict(gene_id=['1', '2', '3'], gene_symbol=['A', 'B', 'C'], type_of_gene=['protein-coding']*3))
    panel = build_gene_panel(candidates, observations, ['a', 'b']).set_index('gene_id')
    assert panel.all_core_assays_measured.to_dict() == {'1': True, '2': False, '3': False}
    assert pd.isna(panel.loc['3', 'a__assay_hit']) and pd.isna(panel.loc['2', 'b__assay_hit'])
    overlap = assay_overlap(observations, ['a', 'b']).iloc[0]
    assert overlap.common_measured == 1 and not overlap.decreases_binary_comparable
    assert pd.isna(overlap.decreases_both_hits)


@pytest.mark.parametrize('change', ['duplicate', 'outside', 'reason', 'bad_fdr'])
def test_invalid_inherited_mapping_or_measurement_is_rejected(change: str) -> None:
    f = rows()
    if change == 'duplicate': f.loc[10, 'gene_id'] = '1'
    if change == 'outside': f.loc[10, 'gene_id'] = '999'
    if change == 'reason': f.loc[10, 'exclusion_reason'] = 'conflicting_id'
    if change == 'bad_fdr': f.loc[10, 'neg_fdr'] = np.nan
    with pytest.raises(ValueError):
        normalize_assay_rows(f, spec('directional_fdr'), {'1', '2'})


def test_signed_hit_uses_author_label_and_native_sign() -> None:
    f = rows().assign(effect=[-1., 2., -5.], author_hit=[True, False, True])
    out, _ = normalize_assay_rows(f, spec('author_hit_signed'), {'1', '2'})
    assert out.hit_decreases_readout.iloc[:2].tolist() == [True, False]
    assert out.hit_increases_readout.iloc[:2].tolist() == [False, False]
    assert pd.isna(out.assay_hit.iloc[2])


def test_roles_reject_study_leakage_and_previously_exposed_holdout() -> None:
    assays = [dict(id='a', study_id='one'), dict(id='b', study_id='one')]
    validate_data_roles(assays, {'development': ['a', 'b']})
    with pytest.raises(ValueError, match='one study'):
        validate_data_roles(assays, {'development': ['a'], 'transfer': ['b']})
    with pytest.raises(ValueError, match='Previously exposed'):
        validate_data_roles(assays, {'untouched_final': ['a', 'b']})


def participant_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = pd.DataFrame(dict(participant_id=['p', 'p'], feature=['ldl_c', 'uric_acid'],
                          value_raw=[100., 5.], value_2017_scale=[100., 5.]))
    e = m.assign(research_signal=[.3, .4], used_by_models=False)
    s = pd.DataFrame(dict(participant_id=['p'], ldl_c=[.3], uric_acid=[.4]))
    return m, e, s


def test_same_person_encoding_link_checks_membership_and_unchanged_values() -> None:
    m, e, s = participant_fixture()
    out = validate_participant_link(m, e, s)
    assert not out.paired_IVUS_outcome_available.any()
    assert 'source_feasibility_stage_used_by_models' in out
    for broken in [e.assign(value_raw=[101., 5.]), e.iloc[:1], e.assign(research_signal=[.9, .4])]:
        with pytest.raises(ValueError): validate_participant_link(m, broken, s)
