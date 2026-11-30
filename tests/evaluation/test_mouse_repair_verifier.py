from pathlib import Path
import runpy

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/verify_mouse_data_repair.py"


def test_independent_metric_formulas_include_missing_candidate_positives() -> None:
    api = runpy.run_path(str(SCRIPT))
    ranking = pd.DataFrame({
        "disease_id": ["d1", "d1", "d2", "d2"],
        "gene_id": ["1", "2", "1", "2"], "rank": [1, 2, 1, 2],
    })
    result = api["recompute_metrics"](
        ranking, {"d1", "d2"}, {"1", "2"}, {"d1": {"2", "999"}, "d2": {"999"}},
    ).set_index("disease_id")
    assert result.loc["d1", "mrr"] == .5
    assert result.loc["d1", "recall_at_500"] == .5
    assert result.loc["d2", "mrr"] == 0
    assert pd.isna(result.loc["d2", "best_positive_rank"])
    ranking.loc[1, "rank"] = 1
    with pytest.raises(ValueError, match="permutation"):
        api["recompute_metrics"](
            ranking, {"d1", "d2"}, {"1", "2"}, {"d1": {"2"}, "d2": {"1"}},
        )
