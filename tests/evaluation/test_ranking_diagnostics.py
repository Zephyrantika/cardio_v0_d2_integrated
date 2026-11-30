import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_ranking_diagnostics.py"


def test_recall500_keeps_missing_positives_and_separates_hit_from_recall():
    functions = runpy.run_path(str(SCRIPT))
    candidates = tuple(str(i) for i in range(1, 1002))
    rank = functions["rank_scores"]("D", -np.arange(len(candidates)), candidates)
    rows, positives = functions["evaluate_rankings"](
        rank, {"D"}, set(candidates), {"D": {"20", "400", "1001", "9999"}}, {"20"},
    )
    assert rows.iloc[0].recall_at_500 == .5
    assert rows.iloc[0].hit_at_500 == 1.
    assert rows.iloc[0].recall_at_20 == .25
    assert rows.iloc[0].mrr == .05
    assert set(positives.rank_bucket) == {"1-20", "101-500", ">1000", "outside_candidates"}
    assert len(positives.loc[positives.reason.eq("outside_fixed_candidate_universe")]) == 1
    with pytest.raises(ValueError, match="Incomplete"):
        functions["evaluate_rankings"](rank.iloc[1:], {"D"}, set(candidates), {"D": {"20"}}, set())


def test_zero_ties_are_visible_and_unrankable_diseases_are_retained():
    functions = runpy.run_path(str(SCRIPT))
    candidates = tuple(str(i) for i in range(1, 602))
    rank = pd.concat([
        functions["rank_scores"](disease, np.zeros(len(candidates)), candidates)
        for disease in ("D", "E")
    ], ignore_index=True)
    rows, _ = functions["evaluate_rankings"](
        rank, {"D", "E"}, set(candidates), {"D": {"1"}, "E": {"9999"}}, set(),
    )
    summary = functions["aggregate"](rows)
    assert summary["mrr"] == .5
    assert summary["recall_at_500"] == .5
    assert summary["optimistic_tie_hit_at_500"] == .5
    assert summary["conservative_tie_hit_at_500"] == 0.
    assert summary["candidate_positive_diseases"] == 1


def test_destination_guards_and_frozen_result_checks(tmp_path):
    functions = runpy.run_path(str(SCRIPT))
    config = functions["load_config"](SCRIPT.parents[1] / "configs/ranking_diagnostics.yaml")
    functions["validate_destination"](config["ranking_diagnostics"]["outputs_dir"] / "safe", config)
    for destination in (config["paths"]["raw"] / "oops", config["paths"]["processed"],
                        config["project_root"] / "src" / "oops"):
        with pytest.raises(ValueError, match="Unsafe"):
            functions["validate_destination"](destination, config)
    path = tmp_path / "rankings.parquet"
    assert not functions["verified_result"](path, "hash")
    pd.DataFrame({"rank": [1]}).to_parquet(path)
    with pytest.raises(ValueError, match="without completion"):
        functions["verified_result"](path, "hash")
    functions["write_json"](path.parent / "qc.json", {
        "contract_hash": "hash", "ranking": functions["source_fingerprint"](path),
    })
    assert functions["verified_result"](path, "hash")
    with pytest.raises(ValueError, match="Stale"):
        functions["verified_result"](path, "other")


def test_paired_family_bootstrap_is_seeded_and_preserves_query_pairs():
    functions = runpy.run_path(str(SCRIPT))
    rows = []
    for method in ("expanded_rwr", "semantic_bma"):
        for i in range(6):
            row = {
                "method": method, "disease_id": str(i), "disease_family_id": str(i // 2),
                **{metric: .2 + (.1 if method == "semantic_bma" else 0.)
                   for metric in functions["METRICS"]},
            }
            rows.append(row)
    frame = pd.DataFrame(rows)
    first = functions["paired_bootstrap"](frame, "semantic_bma", seed=42, iterations=50)
    second = functions["paired_bootstrap"](frame.sample(frac=1., random_state=4),
                                           "semantic_bma", seed=42, iterations=50)
    assert first == second
    for metric in first.values():
        assert metric["delta"] == pytest.approx(.1)
        assert metric["low"] == pytest.approx(.1)
        assert metric["high"] == pytest.approx(.1)


def test_query_audit_accounts_for_zero_frequency_and_every_duplicate():
    functions = runpy.run_path(str(SCRIPT))
    source = pd.DataFrame({
        "disease_id": ["D", "D", "D", "D", "E"], "hpo_id": ["A", "A", "B", "B", "C"],
        "frequency_weight": [.3, .8, 0., 1., 1.],
    })
    kept, removed = functions["prepare_semantic_queries"](source, {"D"})
    assert len(kept) == 2 and len(removed) == 2
    assert dict(zip(kept.hpo_id, kept.frequency_weight)) == {"A": .8, "B": 1.}
    assert set(removed.source_processed_row) == {0, 2}
    assert set(removed.reason) == {
        "nonpositive_frequency_not_semantic_annotation", "duplicate_query_hpo_keep_max_frequency",
    }
    assert set(kept.disease_id) == {"D"}


def test_prediction_rejects_embargoed_annotation_contributors(tmp_path):
    import logging

    functions = runpy.run_path(str(SCRIPT))
    folder = tmp_path / "expansion/fold_0"
    (folder / "expanded").mkdir(parents=True)
    pd.DataFrame({"disease_id": ["held"]}).to_parquet(folder / "embargo.parquet")
    pd.DataFrame({"disease_id": ["train"]}).to_parquet(folder / "expanded/allowed_diseases.parquet")
    pd.DataFrame({
        "hpo_id": ["A"], "gene_id": ["1"], "weight": [1.],
        "contributing_disease_ids": [["held"]],
    }).to_parquet(folder / "expanded/phenotype_gene_edges.parquet")
    inputs = {}
    tables = {
        "queries": pd.DataFrame({"disease_id": ["held"], "hpo_id": ["A"], "frequency_weight": [1.]}),
        "hpo_edges": pd.DataFrame({"child_hpo_id": ["A"], "parent_hpo_id": ["R"]}),
        "candidates": pd.DataFrame({"gene_id": ["1"]}),
    }
    for name, table in tables.items():
        inputs[name] = tmp_path / f"{name}.parquet"
        table.to_parquet(inputs[name])
    for kind, disease in (("train", "train"), ("val", "val"), ("test", "held")):
        key = f"fold_0_{kind}_diseases.txt"
        inputs[key] = tmp_path / key
        inputs[key].write_text(disease + "\n")
    config = {
        "number_of_folds": 1,
        "background_expansion": {"data_dir": tmp_path / "expansion", "graphs_dir": tmp_path / "graphs"},
    }
    with pytest.raises(ValueError, match="Forbidden disease"):
        functions["predict"](config, tmp_path / "out", inputs, "hash", logging.getLogger(__name__))


def test_independent_verifier_rejects_partial_run(tmp_path):
    import json

    functions = runpy.run_path(str(SCRIPT.with_name("verify_ranking_diagnostics.py")))
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(ValueError, match="Only complete"):
        functions["verify"]({}, tmp_path)
