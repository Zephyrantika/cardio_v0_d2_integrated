import runpy
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "expand_disease_background.py"


def test_complete_rankings_keep_uncovered_reference_genes(tmp_path: Path) -> None:
    functions = runpy.run_path(str(SCRIPT))
    path = tmp_path / "ranking.parquet"
    pd.DataFrame({
        "disease_id": ["D", "D", "E", "E"], "gene_id": ["1", "2", "1", "2"],
        "rank": [1, 2, 1, 2],
    }).to_parquet(path, index=False)
    metrics = functions["_ranking_metrics"](path, {"D", "E"}, {"1", "2"},
                                            {"D": {"2", "99"}, "E": {"99"}})
    d = metrics.set_index("disease_id").loc["D"]
    assert d.mrr == .5
    assert d.recall_at_10 == .5
    assert d.hit_at_10 == 1.
    summary = functions["_aggregate"](metrics)
    assert summary["mrr"] == .25
    assert summary["recall_at_10"] == .25
    assert summary["queries_with_candidate_positive"] == 1
    assert summary["reference_positive_relations"] == 3
    assert summary["median_first_positive_rank"] == 2
    with pytest.raises(ValueError, match="Query set mismatch"):
        functions["_ranking_metrics"](path, {"D"}, {"1", "2"}, {"D": {"1"}})
    bad = pd.read_parquet(path)
    bad.loc[0, "gene_id"] = "2"
    bad.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        functions["_ranking_metrics"](path, {"D", "E"}, {"1", "2"}, {"D": {"1"}})


def test_cluster_bootstrap_is_paired_and_seeded() -> None:
    functions = runpy.run_path(str(SCRIPT))
    rows = []
    for arm in ("strict_control", "expanded"):
        for i in range(6):
            delta = .1 if arm == "expanded" else 0.
            rows.append({
                "arm": arm, "disease_id": str(i), "disease_family_id": str(i // 2),
                "mrr": .2 + delta, "hit_at_10": .3 + delta, "hit_at_20": .3 + delta,
                "recall_at_10": .1 + delta, "recall_at_20": .2 + delta,
            })
    first = functions["_paired_intervals"](pd.DataFrame(rows), seed=42, iterations=50)
    second = functions["_paired_intervals"](pd.DataFrame(rows), seed=42, iterations=50)
    assert first == second
    ci = first["delta_95_percentile_ci"]["mrr"]
    assert ci["delta"] == pytest.approx(.1)
    assert ci["low"] == pytest.approx(.1)
    assert ci["high"] == pytest.approx(.1)


def test_destination_guard_protects_raw_and_baseline() -> None:
    functions = runpy.run_path(str(SCRIPT))
    config = functions["load_config"](SCRIPT.parents[1] / "configs" / "background_expansion.yaml")
    functions["_check_destinations"](config)
    config["background_expansion"]["data_dir"] = config["paths"]["raw"] / "accident"
    with pytest.raises(ValueError, match="Unsafe expansion destination"):
        functions["_check_destinations"](config)
