import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye

from phenotype_network_v0.models.heat_kernel import run_heat_kernel


def test_heat_matches_hand_computed_directed_walk_and_zero_time():
    # One-way HPO -> gene, then an absorbing gene.
    transition = csr_matrix([[0., 1.], [0., 1.]])
    seed = np.array([1., 0.])
    result = run_heat_kernel(transition, seed, diffusion_time=2.)
    np.testing.assert_allclose(result.scores[:, 0], [np.exp(-2), 1 - np.exp(-2)], atol=1e-14)
    np.testing.assert_array_equal(run_heat_kernel(transition, seed, diffusion_time=0).scores[:, 0], seed)
    assert result.maximum_mass_error < 1e-14
    assert result.minimum_unclipped_score >= 0


def test_heat_sparse_batch_matches_dense_reference_and_preserves_mass():
    transition = csr_matrix([[.1, .9, 0.], [.2, 0., .8], [0., .4, .6]])
    seeds = np.array([[1., 0., .2], [0., 1., .3], [0., 0., .5]])
    # Independent Poisson-series reference. Scalar/elementwise operations avoid
    # optional dense BLAS DLLs in the Windows environment.
    expected = np.exp(-4.) * seeds
    term = seeds.copy()
    dense = transition.toarray().T
    for k in range(1, 100):
        term = np.sum(dense[:, :, None] * term[None, :, :], axis=1) * (4. / k)
        expected += np.exp(-4.) * term
    for batch_size in (1, 2, 16):
        result = run_heat_kernel(transition, seeds, diffusion_time=4., batch_size=batch_size, seed=42)
        np.testing.assert_allclose(result.scores, expected, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(result.scores.sum(axis=0), 1., atol=1e-13)
        assert (result.scores >= 0).all()
    identity = run_heat_kernel(eye(3, format="csr"), seeds, diffusion_time=16.)
    np.testing.assert_allclose(identity.scores, seeds, atol=1e-14)


def test_heat_is_deterministic_and_restores_random_state():
    transition = csr_matrix([[0., 1.], [1., 0.]])
    np.random.seed(71)
    expected_next = np.random.random(5)
    np.random.seed(71)
    first = run_heat_kernel(transition, np.array([1., 0.]), diffusion_time=16., seed=42)
    np.testing.assert_array_equal(np.random.random(5), expected_next)
    second = run_heat_kernel(transition, np.array([1., 0.]), diffusion_time=16., seed=42)
    np.testing.assert_array_equal(first.scores, second.scores)


def test_large_block_and_high_in_degree_use_safe_semigroup_steps():
    size = 64
    # All leaves flow into a hub; transpose infinity norm is large.
    values = np.zeros((size, size))
    values[:, 0] = 1.
    transition = csr_matrix(values)
    seeds = np.zeros((size, 32))
    seeds[1, :] = 1.
    result = run_heat_kernel(transition, seeds, diffusion_time=16., batch_size=64)
    expected = np.zeros_like(seeds)
    expected[0] = 1 - np.exp(-16.)
    expected[1] = np.exp(-16.)
    np.testing.assert_allclose(result.scores, expected, atol=1e-13)


@pytest.mark.parametrize("time", [-1., np.inf, np.nan])
def test_heat_rejects_invalid_time(time):
    with pytest.raises(ValueError, match="time"):
        run_heat_kernel(eye(2, format="csr"), np.array([1., 0.]), diffusion_time=time)


@pytest.mark.parametrize("transition,seeds", [
    (csr_matrix([[1., 1.], [0., 1.]]), np.array([1., 0.])),
    (csr_matrix([[1., -1.], [0., 1.]]), np.array([1., 0.])),
    (csr_matrix([[np.nan, 0.], [0., 1.]]), np.array([1., 0.])),
    (csr_matrix(np.ones((2, 3))), np.array([1., 0.])),
    (eye(2, format="csr"), np.array([.5, .6])),
    (eye(2, format="csr"), np.array([np.nan, 0.])),
    (eye(2, format="csr"), np.array([1., -0.1])),
    (eye(2, format="csr"), np.ones((2, 1, 1))),
    (eye(2, format="csr"), np.ones((3, 1))),
    (eye(2, format="csr"), np.empty((2, 0))),
])
def test_heat_rejects_invalid_matrix_or_seed(transition, seeds):
    with pytest.raises(ValueError):
        run_heat_kernel(transition, seeds, diffusion_time=2.)


def test_heat_refuses_to_hide_numerical_failures(monkeypatch):
    import phenotype_network_v0.models.heat_kernel as module

    for bad in (np.array([[-.01], [1.01]]), np.array([[.1], [.2]]), np.array([[np.nan], [1.]])):
        monkeypatch.setattr(module, "expm_multiply", lambda *args, **kwargs: bad.copy())
        with pytest.raises(RuntimeError):
            module.run_heat_kernel(eye(2, format="csr"), np.array([1., 0.]), diffusion_time=1.)
    monkeypatch.setattr(module, "expm_multiply", lambda *args, **kwargs: np.array([[-1e-16], [1.]]))
    result = module.run_heat_kernel(eye(2, format="csr"), np.array([1., 0.]), diffusion_time=1.)
    assert result.clipped_roundoff_values == 1
    assert result.minimum_unclipped_score == -1e-16
