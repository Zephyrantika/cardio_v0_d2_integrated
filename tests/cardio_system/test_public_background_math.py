"""Independent numerical checks for normalized boundary semantics."""
import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve

from cardio_mechanism_system.source_compare import batched_clamped


def test_clamped_matches_direct_sparse_reference_and_preserves_fixed_anchor_linearity():
    kernel = csr_matrix([[0., .5, .5, 0.], [.2, 0., .3, .5], [.4, .2, 0., .4], [0., .6, .4, 0.]])
    seeds = np.array([[.25, .75, .5], [.75, .25, .5], [0., 0., 0.], [0., 0., 0.]])
    settings = {'continuation': .7, 'tolerance': 1e-12, 'max_iterations': 500}
    scores, diag = batched_clamped(kernel, seeds, **settings)
    free = np.array([2, 3]); anchors = np.array([0, 1])
    direct = spsolve(eye(2, format='csr') - .7 * kernel[free][:, free],
                     .7 * kernel[free][:, anchors] @ seeds[anchors])
    np.testing.assert_allclose(scores[free], direct, atol=1e-11)
    np.testing.assert_allclose(scores[:, 2], scores[:, :2].mean(axis=1), atol=1e-11)
    assert diag['boundary_error'] == 0
    scaled, _ = batched_clamped(kernel, seeds * 100, **settings)
    np.testing.assert_allclose(scaled, scores, atol=1e-12)
