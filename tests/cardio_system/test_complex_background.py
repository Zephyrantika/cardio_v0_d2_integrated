"""Sparse complex budget, isolation, and persistent-input checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.complex_background import complex_kernel, select_task_complexes
from cardio_mechanism_system.typed_graph import typed_solve


def fixture() -> tuple[csr_matrix, pd.DataFrame, pd.DataFrame]:
    nodes = pd.DataFrame(dict(node_index=range(6), node_type=["phenotype"]*2+["gene"]*4,
        node_id=["HP:0000001", "HP:0000002", "1", "2", "3", "4"], node_name=["a", "b", "g1", "g2", "g3", "g4"]))
    base = csr_matrix(([1.]*4, ([0, 2, 1, 4], [2, 0, 4, 1])), shape=(6, 6))
    m = pd.DataFrame(dict(complex_id=["CPX-20", "CPX-20", "CPX-3", "CPX-3"], gene_id=["1", "2", "3", "4"]))
    return base, nodes, m


def test_complex_budget_preserves_hpo_rows_and_substochastic_isolates() -> None:
    base, nodes, m = fixture()
    kernel, extended, d = complex_kernel(base, nodes, m, fraction=.1)
    assert kernel.shape == (8, 8) and extended.node_id.tolist()[-2:] == ["CPX-3", "CPX-20"]
    assert extended.node_type.tolist()[-2:] == ["complex", "complex"]
    np.testing.assert_array_equal(kernel[:2, :6].toarray(), base[:2, :].toarray())
    assert kernel[2, 0] == .9 and kernel[2, 7] == .1
    assert kernel[3, 7] == .1 and np.asarray(kernel.sum(axis=1)).ravel()[3] == .1
    assert kernel[7, 2] == .5 and kernel[7, 3] == .5
    assert not kernel.diagonal().any() and np.all(np.asarray(kernel.sum(axis=1)).ravel() <= 1+1e-12)
    assert d["originally_isolated_genes_with_membership"] == 2
    assert d["assay_outcomes_used"] is False


def test_multiple_complexes_share_gene_budget_uniformly() -> None:
    base, nodes, m = fixture()
    m.loc[len(m)] = ["CPX-20", "3"]
    kernel, _, _ = complex_kernel(base, nodes, m, fraction=.2)
    assert kernel[4, 1] == .8 and kernel[4, 6] == .1 and kernel[4, 7] == .1
    np.testing.assert_allclose(kernel[7, [2, 3, 4]].toarray(), [[1/3]*3])


def test_fixed_hpo_input_controls_which_complex_region_is_active() -> None:
    base, nodes, m = fixture()
    kernel, _, _ = complex_kernel(base, nodes, m)
    seeds = np.zeros((8, 2)); seeds[0, 0] = 1; seeds[1, 1] = 1
    result = typed_solve(kernel, seeds, np.zeros(8))
    assert result.diagnostics["converged"] and result.diagnostics["boundary_error"] == 0.
    assert result.scores[3, 0] > 0 and result.scores[3, 1] == 0
    assert result.scores[5, 1] > 0 and result.scores[5, 0] == 0
    np.testing.assert_array_equal(result.scores[:2], np.eye(2))


def test_task_selection_uses_whole_complex_and_audits_removed_memberships() -> None:
    _, _, m = fixture()
    selected, audit = select_task_complexes(m, {"1"})
    assert set(selected.gene_id) == {"1", "2"}
    assert set(selected.complex_id) == {"CPX-20"}
    assert len(audit) == 2 and audit.input_membership_records.sum() == 4
    assert audit.output_membership_records.sum() == 2 and audit.removed_membership_records.sum() == 2
    assert audit.loc[audit.selected, "task_member_genes"].tolist() == [1]
    empty, all_audit = select_task_complexes(m, set())
    assert empty.empty and not all_audit.selected.any()


def test_unmapped_original_gene_rows_and_empty_selection_are_unchanged() -> None:
    base, nodes, m = fixture()
    selected, _ = select_task_complexes(m, {"1"})
    kernel, _, _ = complex_kernel(base, nodes, selected)
    np.testing.assert_array_equal(kernel[4, :6].toarray(), base[4, :].toarray())
    assert kernel[4, 6] == 0
    empty = m.iloc[:0]
    unchanged, same_nodes, _ = complex_kernel(base, nodes, empty)
    assert (unchanged-base).nnz == 0
    pd.testing.assert_frame_equal(nodes, same_nodes)


@pytest.mark.parametrize("case", ["duplicate", "unknown", "singleton", "malformed_gene", "malformed_complex"])
def test_bad_complex_memberships_fail_closed(case: str) -> None:
    base, nodes, m = fixture()
    if case == "duplicate":
        m = pd.concat([m, m.iloc[:1]], ignore_index=True)
    elif case == "unknown":
        m.loc[0, "gene_id"] = "999"
    elif case == "singleton":
        m = m.iloc[1:]
    elif case == "malformed_gene":
        m.loc[0, "gene_id"] = "NCBIGene:1"
    else:
        m.loc[0, "complex_id"] = "R-HSA-1"
    with pytest.raises(ValueError):
        complex_kernel(base, nodes, m)


def test_invalid_base_or_fraction_and_existing_complex_axis_are_rejected() -> None:
    base, nodes, m = fixture()
    for fraction in [-.1, 1.1, float("nan")]:
        with pytest.raises(ValueError):
            complex_kernel(base, nodes, m, fraction=fraction)
    bad = base.tolil(); bad[0, 0] = 1.; bad = bad.tocsr()
    with pytest.raises(ValueError, match="kernel"):
        complex_kernel(bad, nodes, m)
    nodes.loc[0, "node_type"] = "complex"
    with pytest.raises(ValueError, match="complex nodes"):
        complex_kernel(base, nodes, m)


def test_complex_construction_is_deterministic_and_keeps_original_inputs() -> None:
    base, nodes, m = fixture()
    matrix_copy = base.copy(); nodes_copy = nodes.copy(deep=True); members_copy = m.copy(deep=True)
    first, n1, d1 = complex_kernel(base, nodes, m)
    second, n2, d2 = complex_kernel(base, nodes, m.iloc[::-1])
    assert (first-second).nnz == 0 and d1 == d2
    pd.testing.assert_frame_equal(n1, n2)
    pd.testing.assert_frame_equal(nodes, nodes_copy)
    pd.testing.assert_frame_equal(m, members_copy)
    assert (base-matrix_copy).nnz == 0
