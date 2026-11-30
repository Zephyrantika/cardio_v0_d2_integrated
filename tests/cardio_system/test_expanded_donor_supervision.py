"""Fixed reference comparisons prevent confounding a donor-only experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.expanded_donor_supervision import recompute_fixed_comparisons
from cardio_mechanism_system.shared_supervision import FEATURES


def _comparisons() -> pd.DataFrame:
    records = []
    for gene, kind in (("2", "semantic_top1000_unlabelled"), ("3", "uniform_unlabelled_after_hard")):
        records.append(dict(disease_id="MONDO:0000002", positive_gene_id="1", comparison_gene_id=gene,
            seed=17, sample_kind=kind, sampling_probability=.01,
            comparison_role="unlabelled_not_confirmed_negative",
            **{"delta_"+feature: 0. for feature in FEATURES}))
    return pd.DataFrame(records)


def test_fixed_comparison_ids_and_metadata_survive_changed_feature_scores() -> None:
    old = _comparisons()
    features = np.arange(24, dtype=float).reshape(3, 8)/24
    actual = recompute_fixed_comparisons(old, features, np.asarray(["1", "2", "3"]), {"1"}, {"1", "9"}, seed=17)
    metadata = [column for column in old if not column.startswith("delta_")]
    pd.testing.assert_frame_equal(actual[metadata], old[metadata])
    assert np.allclose(actual[["delta_"+f for f in FEATURES]], features[[0, 0]]-features[[1, 2]])


@pytest.mark.parametrize("change", ["seed", "positive", "known", "duplicate"])
def test_fixed_comparison_contract_rejects_sampling_or_label_changes(change: str) -> None:
    old = _comparisons()
    positives, known, seed = {"1"}, {"1"}, 17
    if change == "seed":
        seed = 18
    elif change == "positive":
        positives = {"1", "3"}
    elif change == "known":
        known = {"1", "2"}
    else:
        old = pd.concat([old, old.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Reference|Duplicate"):
        recompute_fixed_comparisons(old, np.zeros((3, 8)), np.asarray(["1", "2", "3"]), positives, known, seed=seed)
