"""Small synthetic tests for same-data projections and isolation safeguards."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from phenotype_network_v0.evaluation.public_data_milestone import (
    ARMS, assert_isolation, check_parent_records, destinations, family_bootstrap, one_hop_scores,
    prepare, task_eligibility,
)
from phenotype_network_v0.models.evidence_channels import fuse_channels, score_ranks
from phenotype_network_v0.models.rwr import run_rwr
from phenotype_network_v0.data.background_expansion import source_fingerprint


def test_one_hop_row_normalization_and_unmapped_zero() -> None:
    # HPO0 gives 1/4 and 3/4 to genes 2,3; HPO1 gives all to gene3.
    matrix = csr_matrix(([2., 6., 5.], ([0, 0, 1], [2, 3, 3])), shape=(5, 5))
    seeds = np.array([[.6], [.4], [0.], [0.], [0.]])
    result = one_hop_scores(matrix, seeds, np.array([2, 3, 4]))
    np.testing.assert_allclose(result[:, 0], [.15, .85, 0.])
    np.testing.assert_array_equal(result, one_hop_scores(matrix, seeds, np.array([2, 3, 4])))
    np.testing.assert_array_equal(one_hop_scores(csr_matrix((5, 5)), seeds, np.array([2, 3, 4])), np.zeros((3, 1)))


@pytest.mark.parametrize("bad", ["negative", "nonfinite", "shape", "gene_duplicate", "gene_float"])
def test_invalid_projection_fails(bad: str) -> None:
    matrix = csr_matrix(([1.], ([0], [1])), shape=(3, 3))
    seeds, genes = np.array([[1.], [0.], [0.]]), np.array([1, 2])
    if bad == "negative":
        matrix.data[0] = -1.
    elif bad == "nonfinite":
        seeds[0, 0] = np.nan
    elif bad == "shape":
        seeds = seeds[:2]
    elif bad == "gene_duplicate":
        genes = np.array([1, 1])
    else:
        genes = np.array([1., 2.])
    with pytest.raises(ValueError):
        one_hop_scores(matrix, seeds, genes)


def test_fold_and_case_family_isolation() -> None:
    splits = {"train": {"A"}, "val": {"B"}, "test": {"C"}}
    assert_isolation(splits, {"A", "D"}, {"B", "C"}, {"A"}, {"X"})
    for allowed, blocked, sources, case in [({"A", "B"}, {"B", "C"}, {"A"}, None),
                                             ({"A"}, {"B"}, {"A"}, None),
                                             ({"A"}, {"B", "C"}, {"D"}, None),
                                             ({"A"}, {"B", "C"}, {"A"}, {"A"})]:
        with pytest.raises(ValueError):
            assert_isolation(splits, allowed, blocked, sources, case)


def test_fewshot_requires_distinct_covered_test_positive() -> None:
    counts = pd.DataFrame({"disease_id": ["A", "B", "C", "D"],
                           "reference_positives": [1, 2, 6, 2], "candidate_positives": [1, 2, 6, 1]})
    result = task_eligibility(counts)
    assert result.one_shot_count_eligible.tolist() == [False, True, True, False]
    assert result.five_shot_count_eligible.tolist() == [False, False, True, False]
    assert not result.independence_reviewed.any()


def test_rwr_and_blend_are_deterministic_and_keep_absent_channel_fallback() -> None:
    transition = csr_matrix([[0., 1., 0.], [.5, 0., .5], [0., 1., 0.]])
    seeds = np.array([[1.], [0.], [0.]])
    first = run_rwr(transition, seeds, alpha=.3)
    second = run_rwr(transition, seeds, alpha=.3)
    assert first.converged
    np.testing.assert_array_equal(first.scores, second.scores)
    np.testing.assert_allclose(first.scores.sum(), 1.)
    human = first.scores[1:, 0]
    np.testing.assert_allclose(fuse_channels(np.zeros(2), human), human / human.sum())
    assert score_ranks(("9", "2"), np.zeros(2)).tolist() == [2, 1]


def test_family_bootstrap_preserves_pairs() -> None:
    rows = [{"disease_id": d, "disease_family_id": f, "arm": arm, "mrr": base + delta}
            for d, f, base in [("A", "X", .2), ("B", "X", .3), ("C", "Y", .4)]
            for arm, delta in [("before", 0.), ("after", .1)]]
    a = family_bootstrap(pd.DataFrame(rows), "before", "after", 42, 100)
    b = family_bootstrap(pd.DataFrame(rows), "before", "after", 42, 100)
    assert a == b
    assert a["families"] == 2
    np.testing.assert_allclose(a["ci95"], [.1, .1])


def test_refuse_overwrite_before_reading_inputs(tmp_path: Path) -> None:
    data, output = destinations(tmp_path, "existing")
    data.mkdir(parents=True)
    sentinel = data / "keep.txt"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        prepare(tmp_path, {"arms": list(ARMS)}, "existing", logging.getLogger(__name__))
    assert sentinel.read_text() == "original"
    assert not output.exists()


def test_historical_identity_schemas_and_content_drift(tmp_path: Path) -> None:
    path = tmp_path / "source.txt"
    path.write_text("frozen")
    full = source_fingerprint(path)
    short = {key: value for key, value in full.items() if key != "name"}
    check_parent_records(tmp_path, {"source.txt": full})
    check_parent_records(tmp_path, {"source.txt": short})
    path.write_text("edited")
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        check_parent_records(tmp_path, {"source.txt": short})


@pytest.mark.parametrize("name", ["../escape", "x/y", "x\\y", "", "/absolute"])
def test_reject_path_escape(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        destinations(tmp_path, name)
