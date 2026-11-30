"""Synthetic checks for train-only selection and expression edge weighting."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from cardio_mechanism_system.focused_improvement import focused_features, fit_focused, expression_context


def test_evaluation_values_do_not_change_gene_selection_or_train_transform():
    rng = np.random.default_rng(18)
    x = pd.DataFrame(rng.normal(3, .3, (32, 10)), columns=[str(i) for i in range(10)])
    cov = rng.normal(size=(32, 2)); train = np.arange(24); test = np.arange(24, 32)
    a, fit_a, _ = focused_features(x, cov, train, test, seed=9, components=3, gene_count=5)
    changed = x.copy(); changed.iloc[test] += rng.normal(100, 20, (8, 10))
    b, fit_b, _ = focused_features(changed, cov, train, test, seed=9, components=3, gene_count=5)
    assert fit_a['gene_ids'] == fit_b['gene_ids']
    np.testing.assert_allclose(a['genes500'][0], b['genes500'][0])
    np.testing.assert_allclose(a['pca32'][0], b['pca32'][0])


def test_balancing_uses_training_class_counts_and_converges():
    rng = np.random.default_rng(15)
    labels = np.repeat(np.arange(4), [30, 10, 10, 30])
    x = rng.normal(size=(80, 4))
    probability, model, audit = fit_focused(x, labels, x[:5], C=.1, balanced=True, elasticnet=True, seed=15)
    np.testing.assert_allclose(audit['class_weights'], [2/3, 2, 2, 2/3])
    np.testing.assert_allclose(probability.sum(1), 1.)
    assert audit['converged']


def test_context_preserves_topology_and_ignores_heldout_people():
    rng = np.random.default_rng(13)
    x = pd.DataFrame(rng.normal(3, .3, (30, 3)), columns=['1', '2', '3'])
    cov = rng.normal(size=(30, 2)); train = np.arange(24)
    nodes = pd.DataFrame({'node_id': ['1', '2', '3', '4'], 'node_index': range(4), 'node_type': ['gene']*4})
    graph = csr_matrix([[0., 1., 0., 0.], [1., 0., 1., 0.], [0., 1., 0., 1.], [0., 0., 1., 0.]])
    weighted, audit, summary = expression_context(graph, nodes, x, cov, train)
    x.iloc[24:] = 10000
    again, _, _ = expression_context(graph, nodes, x, cov, train)
    np.testing.assert_allclose(weighted.toarray(), again.toarray())
    assert (weighted.astype(bool) != graph.astype(bool)).nnz == 0
    assert summary['unmeasured_edges_preserved'] == 1
    assert audit.factor.between(1, 2).all()
