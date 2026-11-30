"""Protect evidence identity, technical replicate handling and fair rank scopes."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.bridge_cycle import (
    boundary_expectation, compare_frozen_rankings, program_responses, resolve_symbols, rpm_columns,
)


def test_mapping_keeps_ambiguous_missing_and_official_priority():
    cat = pd.DataFrame({'gene_id': ['1', '2'], 'gene_symbol': ['A', 'B'], 'Synonyms': ['old|shared', 'A|shared']})
    out = resolve_symbols(pd.Series(['A', 'old', 'shared', 'missing']), cat)
    assert out.gene_id.tolist()[:2] == ['1', '1']
    assert out.mapping_status.tolist() == ['official_symbol', 'unique_alias', 'ambiguous', 'unresolved']
    assert len(out) == 4


def test_parser_does_not_make_annotations_pooled_repeats_or_missing_conditions_samples():
    out = rpm_columns(['RPM_SER_sgA_r1', 'RPM_SS_sgA_r1_2', 'RPM_SS_sgCSK_NA',
        '031221_RAB10_rep_1_RPM', '031221_Fatostatin_rep_1_RPM', 'Top sgA genes'])
    assert out.included_program_column.tolist() == [True, False, False, False, False, False]
    assert out.iloc[3].column_role == 'author_excluded_stress_RNA'
    assert out.iloc[4].target_role == 'compound'
    assert out.iloc[5].column_role == 'annotation'


def test_program_primary_removes_target_and_records_missing_repeats():
    columns = ['RPM_SER_sgCTRL_r1', 'RPM_SER_sgCTRL_r2', 'RPM_SER_sgA_r1', 'RPM_SER_sgA_r2', 'RPM_SS_sgA_r1']
    expression = pd.DataFrame([[3, 3, 0, 0, 0], [3, 3, 7, 7, 7]], index=['1', '2'], columns=columns)
    samples = rpm_columns(columns)
    targets = pd.DataFrame({'source_symbol': ['A'], 'gene_id': ['1']})
    membership = pd.DataFrame({'pathway_id': ['P', 'P'], 'gene_id': ['1', '2']})
    pathways = pd.DataFrame({'pathway_id': ['P'], 'pathway_name': ['process']})
    out, genes = program_responses(expression, samples, targets, membership, pathways, minimum_members=1)
    primary = out.loc[out.condition.eq('SER') & out.target_excluded].iloc[0]
    assert primary.mean_log2_expression_delta == 1 and primary.same_sign_two_replicates
    assert genes.loc[genes.target_excluded].member_gene_id.tolist() == ['2']
    assert not out.loc[out.condition.eq('SS'), 'evaluable'].any()
    assert not out.p_value_computed.any() and not out.mediation_established.any()


def test_tied_boundary_preserves_unknown_measurements():
    h, m, size, chosen = boundary_expectation(np.array([2., 1., 1.]),
        np.array([True, False, True]), np.array([False, False, True]), 2)
    assert (h, m, size, chosen) == (.5, 1.5, 2, 1)
    with pytest.raises(ValueError):
        boundary_expectation(np.array([1.]), np.array([False]), np.array([True]), 1)


def _comparison(binary=True):
    a = pd.DataFrame({'gene_id': ['1', '2', '3'], 'score': [3., 2., 0.], 'rank': [1, 2, 3], 'scored': [True, True, False]})
    b = pd.DataFrame({'gene_id': ['3', '1', '2'], 'score': [3., 2., 0.], 'rank': [1, 2, 3], 'scored': [True, True, False]})
    facts = pd.DataFrame({'assay_id': ['x', 'x'], 'gene_id': ['1', '2'], 'effect': [1., -1.],
        'binary_defined': [binary]*2, 'detected_increase': [True, False] if binary else [None, None],
        'detected_decrease': [False, True] if binary else [None, None]})
    registry = pd.DataFrame([dict(assay_id='x', study_id='one', condition='SER', study_role='core_hepatic',
        cell_context='HepG2', perturbation='KO', effect_scale='native', binary_kind='author_hit_signed' if binary else 'none')])
    return {'a': a, 'b': b}, facts, registry


def test_shared_comparison_does_not_use_method_specific_hit_denominators():
    ranks, facts, registry = _comparison()
    out, _, _ = compare_frozen_rankings(ranks, facts, registry, k=1)
    common = out.loc[out.scope.eq('common_scored_measured') & out.direction.eq('any')]
    assert common.measured_universe.tolist() == [1, 1]
    assert common.hits_in_scope.tolist() == [1, 1]
    missing = out.loc[out.method.eq('b') & out.scope.eq('catalog_top') & out.direction.eq('any')].iloc[0]
    assert missing.unmeasured_selected == 1 and pd.isna(missing.hit_fraction_selected)


def test_continuous_assay_never_gets_a_binary_hit_rule():
    ranks, facts, registry = _comparison(False)
    # Include one ordinary binary assay to keep an explicit combined report schema.
    _, binary_facts, binary_registry = _comparison(True)
    binary_facts['assay_id'] = 'other'; binary_registry['assay_id'] = 'other'
    out, continuous, _ = compare_frozen_rankings(ranks, pd.concat([facts, binary_facts]),
        pd.concat([registry, binary_registry]), k=1)
    assert out.assay_id.eq('other').all()
    assert continuous.assay_id.eq('x').all() and not continuous.hit_count_created.any()
