"""The performance change must preserve every component and floating value."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.joint_model import sparse_components
from cardio_mechanism_system.joint_readout_fast import fast_sparse_components


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_array_readout_exactly_matches_original(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 60
    nodes = pd.DataFrame({"node_index": range(n), "node_type": ["phenotype"] * 5 + ["gene"] * 45 + ["pathway"] * 10,
                          "node_id": [f"HP:{i}" for i in range(5)] + [str(i) for i in range(45)] + [f"R-HSA-{i}" for i in range(10)]})
    rows = rng.integers(0, n, 45); cols = rng.integers(0, n, 45)
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n,n))
    graph = graph + graph.T
    scores = rng.random(n); scores[::4] = 0.
    original = sparse_components(scores, graph, nodes, minimum_genes=2, maximum_genes=10)
    replacement = fast_sparse_components(scores, graph, nodes, minimum_genes=2, maximum_genes=10)
    for a, b in zip(original, replacement):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
