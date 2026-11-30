"""Historical candidate IDs stay evaluated even without graph support."""
from __future__ import annotations

import numpy as np
import pytest

from cardio_mechanism_system.shared_supervision import query_metrics
from cardio_mechanism_system.shared_supervision_transfer import preserve_historical_scores


def test_missing_historical_ids_are_retained_with_zero_support() -> None:
    ids = np.asarray(["1", "2", "9220", "10"])
    values, audit = preserve_historical_scores(ids, np.asarray(["1", "2", "3"]), np.asarray([.4, .2, .8]))
    assert np.array_equal(values, [.4, .2, 0., 0.])
    assert len(audit) == 4 and audit.in_current_graph.sum() == 2
    metrics = query_metrics(ids, values, {"9220", "99"})
    assert metrics["candidate_genes"] == 4 and metrics["outside_candidate_positives"] == 1
    assert metrics["recall_at_500"] == .5
    assert metrics["first_positive_rank"] == 4


def test_ambiguous_duplicate_candidate_universe_is_rejected() -> None:
    with pytest.raises(ValueError, match="ranking universe"):
        preserve_historical_scores(np.asarray(["1", "1"]), np.asarray(["1"]), np.asarray([.4]))
