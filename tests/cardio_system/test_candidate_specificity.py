"""Guard false support from ties, missing controls and repeated evidence."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control

from cardio_mechanism_system.candidate_specificity import (
    normalized_gene_support, empirical_candidate_comparison,
    deduplicate_functional_facts, qualify_candidates,
)


def test_support_uses_whole_universe_and_cannot_create_amplitude_gain():
    x = np.array([[2., 4.], [1., 6.], [1., 10.]])
    assert np.allclose(normalized_gene_support(x).sum(axis=0), 1)
    assert np.allclose(normalized_gene_support(x), normalized_gene_support(17*x))
    with pytest.raises(ValueError):
        normalized_gene_support(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        normalized_gene_support(np.array([1., np.nan]))


def test_inclusive_exact_enumeration_and_plus_one_not_zero():
    frame = empirical_candidate_comparison(np.array([.3, .5, 0.]),
        np.array([[.1, .3, .4], [.1, .2, .3], [0., 0., 0.]]), expected_controls=3,
        absolute_tolerance=0, relative_tolerance=0)
    assert frame.empirical_p.tolist() == [.75, .25, 1.]
    assert frame.controls_at_least_observed.tolist() == [2, 0, 3]
    assert frame.positive_network_support.tolist() == [True, True, False]


@pytest.mark.parametrize('controls', [np.array([[.1, .2]]), np.array([[.1, np.nan, .2]])])
def test_incomplete_or_nonfinite_null_fails_closed(controls):
    with pytest.raises(ValueError):
        empirical_candidate_comparison(np.array([.3]), controls, expected_controls=3)


def _links():
    return pd.DataFrame([dict(query='lipid', gene_id='3156', program_id='K1', target='HMGCR',
        module_key='a', method='old', log2FC_all=.8, log2FC_odd=.9, log2FC_even=.7,
        experiment_FDR=.001, within_target_FDR_odd=.01, within_target_FDR_even=.01,
        author_batch_program=False, external_functional_support=True,
        internal_split_support=True, status='ok')])


def test_duplicate_algorithm_versions_do_not_become_independent_functional_facts():
    first = _links()
    other = first.assign(module_key='b', method='new')
    facts, audit = deduplicate_functional_facts(pd.concat([first, other]))
    assert len(facts) == 1
    assert facts.module_keys.iloc[0] == ['a', 'b']
    assert facts.original_module_records.iloc[0] == 2
    assert audit['deduplicated_records'] == 1
    assert facts.independent_studies_added_by_duplicate.sum() == 0
    other.loc[0, 'log2FC_odd'] = -.9
    with pytest.raises(ValueError, match='Inconsistent'):
        deduplicate_functional_facts(pd.concat([first, other]))


def test_claimed_internal_support_with_missing_fit_is_rejected():
    links = _links()
    links.loc[0, 'log2FC_even'] = np.nan
    with pytest.raises(ValueError, match='disagrees'):
        deduplicate_functional_facts(links)
    links.loc[0, 'internal_split_support'] = False
    facts, _ = deduplicate_functional_facts(links)
    assert not facts.internal_split_support.any()


def test_family_includes_uninteresting_genes_and_cannot_override_global_gate():
    links = pd.concat([_links(), _links().assign(gene_id='7', target='OTHER',
        module_key='a', log2FC_even=-.7, internal_split_support=False)])
    facts, _ = deduplicate_functional_facts(links)
    comparisons = pd.DataFrame({'query':['lipid','lipid'], 'gene_id':['3156','7'],
        'empirical_p':[.01,.9], 'positive_network_support':[True,True]})
    modules = pd.DataFrame({'module_key':['a'], 'query':['lipid'], 'passes_phenotype_gate':[False]})
    result = qualify_candidates(comparisons, facts, modules).set_index('gene_id')
    assert result.loc['3156', 'candidate_exploratory_q'] == .02
    assert np.allclose(result.candidate_exploratory_q,
        false_discovery_control(result.empirical_p.to_numpy()))
    assert result.candidate_BH_family_size.eq(2).all()
    assert result.loc['3156','phenotype_and_internal_function_candidate']
    assert not result.original_module_phenotype_gate.any()
    assert not result.validated_mechanism.any()
    assert not result.global_module_gate_overridden.any()
    with pytest.raises(ValueError, match='lacks'):
        qualify_candidates(comparisons.iloc[:1], facts, modules)
    modules['passes_phenotype_gate'] = pd.Series([None], dtype='boolean')
    with pytest.raises(ValueError):
        qualify_candidates(comparisons, facts, modules)
