"""Scientific data-contract and sparse-graph invariants for the new pilot."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.trait_cells import (
    sample_reference, map_gene_table, select_magma, trait_relations, contextualize,
    stratified_permutation, module_statistic, paired_perturbations, paired_ap_bootstrap,
)


def graph_fixture():
    nodes = pd.DataFrame({'node_index': range(4), 'node_id': ['HP:0000001', '1', '2', 'R-HSA-1'],
                          'node_type': ['phenotype', 'gene', 'gene', 'pathway']})
    hg = csr_matrix(([2.], ([0], [1])), shape=(4, 4))
    gg = csr_matrix(([1., 1.], ([1, 2], [2, 1])), shape=(4, 4))
    gp = csr_matrix(([1., 1.], ([1, 2], [3, 3])), shape=(4, 4))
    return nodes, {'hpo_gene': hg, 'gene_hpo': hg.T.tocsr(), 'gene_gene': gg,
                   'gene_pathway': gp, 'pathway_gene': gp.T.tocsr()}


def test_study_split_never_separates_same_donor_and_sampling_is_reproducible():
    obs = pd.DataFrame({'donor_id': np.repeat(['1_Pan', '1_Dib', '2_Dib', '1_Wirka'], 20),
                        'cell_type': ['macrophage'] * 80}, index=[f'c{x}' for x in range(80)])
    a, audit = sample_reference(obs, seed=7, cap=5, heldout=1)
    b, _ = sample_reference(obs.iloc[::-1].sort_index(), seed=7, cap=5, heldout=1)
    assert a.groupby('study').reference_role.nunique().max() == 1
    assert audit.selected_cells.eq(5).all()
    assert audit.input_cells.sum() == audit.selected_cells.sum() + audit.excluded_cells.sum()
    c, _ = sample_reference(obs, seed=7, cap=5, heldout=1)
    assert a.selected.equals(c.selected)
    bad = obs.copy(); bad.iloc[0, 0] = '9_Chowdhury'
    with pytest.raises(ValueError, match='duplicated'):
        sample_reference(bad, seed=7, cap=5, heldout=1)


def test_mapping_rejects_ambiguous_symbols_and_all_duplicate_target_rows():
    candidates = pd.DataFrame({'gene_id': ['1', '2', '3'], 'gene_symbol': ['A', 'B', 'B']})
    result = map_gene_table(['A', 'A', 'B', 'OLD'], candidates)
    assert not result.included.any()
    assert result.mapping_status.tolist() == ['multiple_source_rows_for_canonical_gene'] * 2 + [
        'ambiguous_symbol', 'unresolved_symbol']


def test_top_gene_selection_precedes_mapping_and_does_not_invent_signed_effects():
    z = np.array([9., np.nan, -4., 3., 3.])
    np.testing.assert_array_equal(select_magma(z, top_genes=2), [0, 3])


def test_trait_mix_preserves_mass_original_graph_and_reverse_edges():
    nodes, graph = graph_fixture()
    evidence = pd.DataFrame({'hpo_id': ['HP:0000001'], 'gene_id': ['2'], 'weight': [5.]})
    result = trait_relations(graph, nodes, evidence, existing_mix=.5)
    assert result['hpo_gene'][0, 1] == 1 and result['hpo_gene'][0, 2] == 1
    assert graph['hpo_gene'][0, 1] == 2 and graph['hpo_gene'][0, 2] == 0
    assert (result['hpo_gene'].T != result['gene_hpo']).nnz == 0
    assert result['hpo_gene'].sum() == graph['hpo_gene'].sum()
    with pytest.raises(ValueError):
        trait_relations(graph, nodes, pd.concat([evidence, evidence]), existing_mix=.5)


def test_context_uses_only_existing_edges_and_keeps_unmeasured_edges_neutral():
    nodes, graph = graph_fixture()
    result = contextualize(graph, nodes, pd.Series({'1': 0., '2': 1.}), floor=.2)
    assert result['gene_gene'][1, 2] == .2
    assert result['gene_pathway'][1, 3] == .2
    assert result['gene_pathway'][2, 3] == 1.
    assert (result['gene_gene'] != result['gene_gene'].T).nnz == 0
    assert (result['pathway_gene'] != result['gene_pathway'].T).nnz == 0
    missing = contextualize(graph, nodes, pd.Series({'1': 0.}), floor=.2)
    assert missing['gene_gene'][1, 2] == 1.
    assert result['gene_gene'].nnz == graph['gene_gene'].nnz
    with pytest.raises(ValueError):
        contextualize(graph, nodes, pd.Series({'1': -1.}), floor=.2)


def test_null_permutation_preserves_strata_and_missingness():
    x = np.array([2., 8., np.nan, 3., 6.]); bins = np.array([0, 0, 0, 1, 1])
    p = stratified_permutation(x, bins, np.random.default_rng(1))
    for b in [0, 1]:
        np.testing.assert_array_equal(np.sort(p[bins == b]), np.sort(x[bins == b]))
    assert np.isnan(p[2])


def test_module_statistics_ignore_pathway_mass():
    nodes, _ = graph_fixture()
    modules = pd.DataFrame({'gene_ids': [['1', '2']]})
    a = module_statistic(modules, np.array([1., 2., 2., 1.]), nodes)
    b = module_statistic(modules, np.array([1., 2., 2., 1e6]), nodes)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a, [1 / np.sqrt(2)])


@pytest.mark.parametrize('mode', ['edge_noise', 'network_subsample'])
def test_paired_disturbance_shares_factors_despite_different_phenotype_edges(mode):
    nodes, a = graph_fixture()
    b = trait_relations(a, nodes, pd.DataFrame({'hpo_id': ['HP:0000001'],
        'gene_id': ['2'], 'weight': [5.]}), existing_mix=.5)
    b['gene_gene'] = b['gene_gene'] * 3
    # Add the empty relation types required by the complete graph contract.
    for graph in [a, b]:
        graph['hpo_hpo'] = csr_matrix((4, 4))
        graph['pathway_pathway'] = csr_matrix((4, 4))
    result = paired_perturbations({'a': a, 'b': b}, np.random.default_rng(7),
        mode=mode, drop_fraction=.5, noise_sigma=.2)
    np.testing.assert_allclose(result['b']['gene_gene'].toarray(),
                               result['a']['gene_gene'].toarray() * 3)
    for arm in ['a', 'b']:
        g = result[arm]
        assert (g['hpo_gene'].T != g['gene_hpo']).nnz == 0
        assert (g['gene_gene'].T != g['gene_gene']).nnz == 0
        assert g['gene_gene'].nnz <= a['gene_gene'].nnz


def test_paired_ap_handles_ties_and_identical_scores_have_zero_difference():
    y = np.array([1, 0, 0, 1, 0, 0])
    result = paired_ap_bootstrap(y, {'A': np.ones(6), 'same': np.ones(6),
        'perfect': y.astype(float)}, baseline='A', seed=1, draws=80).set_index('arm')
    assert result.loc['same', 'AP'] == pytest.approx(1 / 3)
    assert result.loc['same', 'AP_difference'] == 0
    assert result.loc['same', 'difference_ci_low'] == result.loc['same', 'difference_ci_high'] == 0
    assert result.loc['perfect', 'AP'] == 1
    assert result.loc['perfect', 'difference_ci_low'] > 0
    with pytest.raises(ValueError, match='endpoint'):
        paired_ap_bootstrap(np.zeros(6), {'A': np.ones(6)}, baseline='A', seed=1, draws=2)
