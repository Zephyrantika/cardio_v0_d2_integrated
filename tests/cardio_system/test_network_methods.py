"""Small synthetic checks for the three independent method comparators."""
from __future__ import annotations

from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import eigh, eigvalsh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from cardio_mechanism_system.network_methods import (
    learn_network_weights, localized_dsm, ne_spectral_filter, normalized_gene_network,
    pair_features, pcsf_forest, supported_ne, validate_affinity,
)
from cardio_mechanism_system.network_methods_cycle import embed_gene_matrix


@pytest.fixture(autouse=True)
def activated_windows_blas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Match normal conda activation without requiring it for the whole suite."""
    library = Path(sys.prefix)/"Library/bin"
    if os.name=="nt" and library.is_dir():
        monkeypatch.setenv("PATH", str(library)+os.pathsep+os.environ.get("PATH", ""))


def graph() -> csr_matrix:
    return csr_matrix(np.array([[0, 1, .4, 0], [1, 0, .7, 0], [.4, .7, 0, 0], [0, 0, 0, 0]]))


def test_ne_localized_dsm_has_required_invariants() -> None:
    t = localized_dsm(graph(), neighbors=3).toarray()
    assert np.allclose(t, t.T)
    assert np.allclose(t.sum(axis=0), 1)
    assert np.allclose(t.sum(axis=1), 1)
    assert eigvalsh(t).min()>=-1e-12
    assert t[3, 3]==1
    assert np.count_nonzero(t[3])==1


def test_ne_spectral_solution_matches_original_fixed_point() -> None:
    t = localized_dsm(graph(), neighbors=3).toarray()
    alpha = .9
    values, vectors = eigh(t, driver="evr")
    closed = (vectors*ne_spectral_filter(values, alpha=alpha))@vectors.T
    current = t.copy()
    for _ in range(500):
        updated = alpha*t@current@t+(1-alpha)*t
        if np.max(np.abs(updated-current))<1e-13:
            break
        current = updated
    assert np.allclose(closed, updated, atol=1e-11)
    assert np.allclose(closed.sum(axis=1), 1)


def test_supported_ne_preserves_support_isolation_and_is_exact_on_tiny_graph() -> None:
    a = graph()
    outputs, diagnostic, audit = supported_ne(a, ranks=[2, 4], neighbors=3, alpha=.9, seed=17)
    assert all(diagnostic.exact_spectrum)
    assert np.allclose(outputs[2].toarray(), outputs[4].toarray())
    t = localized_dsm(a[:3, :3], neighbors=3).toarray()
    values, vectors = eigh(t, driver="evr")
    expected = (vectors*ne_spectral_filter(values, alpha=.9))@vectors.T
    expected *= a[:3, :3].sign().toarray()
    assert np.allclose(outputs[2][:3, :3].toarray(), expected)
    assert outputs[2][3].nnz==0
    assert (outputs[2]-outputs[2].T).nnz==0
    assert len(audit)==6


def test_ne_truncation_error_bound_and_seeded_repeatability() -> None:
    rng = np.random.default_rng(3)
    dense = rng.uniform(.2, 1, (15, 15))
    dense = (dense+dense.T)/2
    np.fill_diagonal(dense, 0)
    a = csr_matrix(dense)
    first, diagnostic, _ = supported_ne(a, ranks=[3], neighbors=5, alpha=.9, seed=8)
    second, _, _ = supported_ne(a, ranks=[3], neighbors=5, alpha=.9, seed=8)
    assert np.array_equal(first[3].toarray(), second[3].toarray())
    t = localized_dsm(a, neighbors=5).toarray()
    eigenvalues, vectors = eigh(t, driver="evr")
    exact = (vectors*ne_spectral_filter(eigenvalues, alpha=.9))@vectors.T
    offdiagonal = ~np.eye(15, dtype=bool)
    error = np.abs(first[3].toarray()-exact)[offdiagonal].max()
    assert error<=diagnostic.tail_spectral_norm_bound.max()+1e-9
    assert not diagnostic.exact_spectrum.any()


@pytest.mark.parametrize("matrix", [np.array([[0, 1], [0, 0]]), np.eye(2), np.array([[0, -1], [-1, 0]]), np.array([[0, np.nan], [np.nan, 0]])])
def test_invalid_affinity_rejected(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError):
        validate_affinity(csr_matrix(matrix))


def test_normalization_and_gene_embedding_keep_dimensions() -> None:
    a = graph()
    normalized = normalized_gene_network(a)
    d = np.asarray(a.sum(axis=1)).ravel()
    assert normalized[0, 1]==pytest.approx(a[0, 1]/np.sqrt(d[0]*d[1]))
    full = embed_gene_matrix(normalized, np.array([2, 4, 6, 7]), 10)
    assert full.shape==(10, 10)
    assert full[2, 4]==normalized[0, 1]
    assert full[7].nnz==0


def test_pair_features_use_aligned_networks_and_cosine_membership() -> None:
    a = normalized_gene_network(graph())
    membership = csr_matrix([[1., 0], [1., 1.], [0., 1.], [0., 0.]])
    f = pair_features(a, a*.5, membership, np.array([0, 0, 1]), np.array([1, 3, 2]))
    assert f.shape==(3, 3)
    assert f[0, 2]==pytest.approx(1/np.sqrt(2))
    assert f[1, 2]==0
    assert np.allclose(f[:, 0]*.5, f[:, 1])


def test_ridge_weight_learning_prefers_informative_network_without_gene_negatives() -> None:
    x = np.array([[1., .2, .1], [.9, .2, .1], [.1, .2, .1], [0., .2, .1]])
    kinds = np.array(["positive_pair"]*2+["topology_null_pair"]*2)
    weights, diagnostics = learn_network_weights(x, kinds, ridge=.1)
    assert np.isfinite(weights).all() and (weights>=0).all()
    assert weights.sum()==pytest.approx(1.)
    assert weights[0]>weights[1] and weights[0]>weights[2]
    assert diagnostics["functional_labels_used"] is False
    assert diagnostics["negative_genes_used"] is False


def test_ridge_shrinks_redundant_networks_equally_and_rejects_outcome_labels() -> None:
    x = np.array([[1., 1.], [.9, .9], [.1, .1], [0., 0.]])
    kinds = np.array(["positive_pair"]*2+["topology_null_pair"]*2)
    weights, _ = learn_network_weights(x, kinds, ridge=.1)
    assert np.allclose(weights, [.5, .5])
    with pytest.raises(ValueError):
        learn_network_weights(x, np.array(["positive", "negative", "positive", "negative"]), ridge=.1)


def test_pcsf_can_select_a_steiner_node_and_reject_remote_terminal() -> None:
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    result = pcsf_forest(4, edges, np.array([.2, .2, 20.]), np.array([2., 0., 2., .1]),
        beta=1., omega=1., time_limit=10.)
    assert result.diagnostics["feasible"] and result.diagnostics["optimal_to_requested_gap"]
    assert set(result.vertices)=={0, 1, 2}
    assert len(result.edges)==2
    assert result.diagnostics["trees"]==1
    assert result.diagnostics["objective"]==pytest.approx(1.4-4.)


def test_pcsf_milp_agrees_with_exhaustive_forest_objective() -> None:
    edges = np.array([[0, 1], [1, 2], [0, 2], [2, 3]])
    costs = np.array([.3, .4, .9, 2.])
    prizes = np.array([1.7, 0, 1.6, 1.])
    omega = .7
    best = 0.
    for n in range(1, 5):
        for chosen in combinations(range(4), n):
            for mask in range(1<<len(edges)):
                ix = [j for j in range(len(edges)) if mask&(1<<j)]
                if any(s not in chosen or d not in chosen for s, d in edges[ix]):
                    continue
                g = csr_matrix((np.ones(len(ix)), (edges[ix, 0], edges[ix, 1])), shape=(4, 4))
                components, labels = connected_components((g+g.T)[list(chosen)][:, list(chosen)], directed=False)
                if len(ix)!=n-components:
                    continue
                if any(not (prizes[list(chosen)][labels==v]>0).any() for v in range(components)):
                    continue
                objective = costs[ix].sum()+omega*components-prizes[list(chosen)].sum()
                best = min(best, objective)
    result = pcsf_forest(4, edges, costs, prizes, beta=1., omega=omega, time_limit=10.)
    assert result.diagnostics["objective"]==pytest.approx(best)


def test_pcsf_rejects_duplicate_edges_and_accepts_empty_solution() -> None:
    with pytest.raises(ValueError):
        pcsf_forest(2, np.array([[0, 1], [1, 0]]), np.ones(2), np.ones(2), beta=1, omega=1, time_limit=10)
    result = pcsf_forest(2, np.array([[0, 1]]), np.ones(1), np.array([.01, .01]), beta=1, omega=1, time_limit=10)
    assert result.diagnostics["feasible"]
    assert len(result.vertices)==0
