from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phenotype_network_v0.models.evidence_channels import (
    fuse_channels, mouse_query_max_scores, score_ranks, tie_diagnostics,
)


def inputs():
    matches = pd.DataFrame([
        ["HP:1", "MP:1", 2.], ["HP:1", "MP:2", 3.], ["HP:2", "MP:2", 1.],
    ], columns=["hpo_id", "mp_id", "resnik_ic"])
    edges = pd.DataFrame([["MP:1", "2"], ["MP:2", "2"], ["MP:2", "10"]],
                         columns=["mp_id", "gene_id"])
    return matches, edges


def test_query_max_not_mp_count_and_missing_query_stays_in_denominator():
    matches, edges = inputs()
    scores = mouse_query_max_scores(matches, edges, ("HP:1", "HP:2", "HP:3"),
                                    np.array([.5, .25, .25]), ("1", "2", "10"))
    np.testing.assert_array_equal(scores, [0., 1.75, 1.75])
    np.testing.assert_array_equal(score_ranks(("1", "2", "10"), scores), [3, 1, 2])
    np.testing.assert_array_equal(
        mouse_query_max_scores(matches.iloc[::-1], edges.iloc[::-1], ("HP:1", "HP:2", "HP:3"),
                               np.array([.5, .25, .25]), ("1", "2", "10")), scores,
    )


def test_empty_mouse_channel_and_l1_fusion_no_pseudocount():
    np.testing.assert_array_equal(fuse_channels(np.array([2., 0., 0.]), np.zeros(3)), [1., 0., 0.])
    np.testing.assert_array_equal(fuse_channels(np.array([2., 0., 0.]), np.array([0., 4., 0.])),
                                  [.5, .5, 0.])
    np.testing.assert_array_equal(fuse_channels(np.zeros(2), np.zeros(2)), [0., 0.])
    with pytest.raises(ValueError):
        fuse_channels(np.array([-1.]), np.zeros(1))


def test_mouse_rejects_duplicate_edges_and_bad_matches():
    matches, edges = inputs()
    with pytest.raises(ValueError):
        mouse_query_max_scores(matches, pd.concat([edges, edges]), ("HP:1",), np.array([1.]), ("1", "2", "10"))
    matches.loc[0, "resnik_ic"] = 0.
    with pytest.raises(ValueError):
        mouse_query_max_scores(matches, edges, ("HP:1",), np.array([1.]), ("1", "2", "10"))


def test_tie_bounds_do_not_treat_ordered_gene_ids_as_evidence():
    result = tie_diagnostics(np.array([2., 1., 1., 1., 0.]), np.array([False, False, True, True, False]))
    assert result["best_positive_tie_start"] == 2
    assert result["best_positive_tie_end"] == 3
    assert result["mrr_tie_optimistic"] == .5
    assert result["mrr_tie_pessimistic"] == 1 / 3
    assert result["zero_score_candidates"] == 1


def test_all_zero_scores_are_kept():
    matches, edges = inputs()
    np.testing.assert_array_equal(
        mouse_query_max_scores(matches, edges, ("HP:missing",), np.array([1.]), ("1", "2", "10")),
        np.zeros(3),
    )
    np.testing.assert_array_equal(score_ranks(("10", "2", "1"), np.zeros(3)), [3, 2, 1])
