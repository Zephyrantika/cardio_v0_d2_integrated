import logging
import hashlib
import io
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_human_knowledge_audit.py"


def test_source_selection_cannot_import_heldout_benchmark_from_other_table():
    functions = runpy.run_path(str(SCRIPT))
    base = pd.DataFrame({"disease_id": ["TRAIN", "TEST"], "value": [1, 2]})
    source = pd.DataFrame({"disease_id": ["TRAIN", "TEST", "EXTRA"], "value": [3, 4, 5]})
    p, g = functions["select_profile_sources"](
        base, base, source, source, {"TRAIN", "TEST"}, {"TRAIN", "EXTRA"}, {"TEST"},
    )
    assert dict(zip(p.disease_id, p.value)) == {"TRAIN": 1, "EXTRA": 5}
    pd.testing.assert_frame_equal(p, g)
    with pytest.raises(ValueError, match="embargo"):
        functions["select_profile_sources"](base, base, source, source, set(), {"TEST"}, {"TEST"})


def test_increment_audit_excludes_embargo_unknown_source_candidates_and_zero_ic():
    functions = runpy.run_path(str(SCRIPT))
    derived = pd.DataFrame({
        "disease_id": ["D", "D", "TEST", "OTHER", "D", "D"],
        "gene_id": ["2", "10", "10", "10", "99", "10"],
        "hpo_id": ["A", "B", "B", "B", "B", "R"],
        "already_in_canonical_cross_product": [True, False, False, False, False, False],
        "evidence_decision": ["eligible_positive_parent"] * 6,
    })
    decisions, qc = functions["audit_fold_increment"](
        derived, {"D"}, {"TEST"}, ("2", "10"),
        pd.DataFrame({"hpo_id": ["A", "B", "R"], "ic": [1., 2., 0.]}),
        pd.DataFrame({"hpo_id": ["A"], "gene_id": ["2"], "weight": [1.]}),
        pd.DataFrame({"disease_id": ["Q"], "hpo_id": ["B"], "frequency_weight": [1.]}),
    )
    assert qc["new_permitted_source_triples"] == 1
    assert qc["new_positive_hpo_gene_pairs"] == 1
    assert qc["newly_annotated_candidates"] == 1
    assert qc["candidate_query_pairs_touched"] == 1
    assert qc["forbidden_permitted_rows"] == 0
    assert len(decisions) == qc["input_records"] == qc["output_permitted_records"] + qc["removed_records"]
    assert set(decisions.decision) == {
        "permitted", "embargoed_disease", "not_in_frozen_allowed_sources",
        "outside_fixed_candidates", "nonpositive_training_ic",
    }
    derived["evidence_decision"] = "negative_or_zero_parent_assertion"
    _, rejected = functions["audit_fold_increment"](
        derived, {"D"}, {"TEST"}, ("2", "10"),
        pd.DataFrame({"hpo_id": ["A", "B", "R"], "ic": [1., 2., 0.]}),
        pd.DataFrame({"hpo_id": ["A"], "gene_id": ["2"], "weight": [1.]}),
        pd.DataFrame({"disease_id": ["Q"], "hpo_id": ["B"], "frequency_weight": [1.]}),
    )
    assert rejected["new_positive_hpo_gene_pairs"] == 0
    assert rejected["output_permitted_records"] == 0


def test_fetch_and_run_reject_existing_paths_before_mutation(tmp_path):
    functions = runpy.run_path(str(SCRIPT))
    raw = tmp_path / "raw"
    raw.mkdir()
    sentinel = raw / "existing"
    sentinel.write_text("untouched", encoding="utf-8")
    config = {"human_knowledge_audit": {"release_tag": "v2026-06-23", "raw_dir": raw}}
    with pytest.raises(FileExistsError, match="refusing overwrite"):
        functions["fetch"](config, logging.getLogger(__name__))
    assert sentinel.read_text() == "untouched"
    with pytest.raises(ValueError, match="single directory"):
        functions["run"]({}, "../unsafe", logging.getLogger(__name__))


def test_independent_verifier_checks_complete_ranks_ties_and_missing_positives():
    functions = runpy.run_path(str(SCRIPT.with_name("verify_human_knowledge_audit.py")))
    ranking = pd.DataFrame({
        "disease_id": ["Q"] * 3, "gene_id": ["2", "10", "30"],
        "score": [1., 1., 0.], "rank": [1, 2, 3],
    })
    rows = functions["check_ranking"](
        ranking, {"Q"}, {"2", "10", "30"}, {"Q": {"10", "999"}},
    )
    assert rows.iloc[0].mrr == .5
    assert rows.iloc[0].recall_at_10 == .5
    assert rows.iloc[0].hit_at_10 == 1.
    assert rows.iloc[0].positive_score_candidates == 2
    for altered, message in (
        (ranking.iloc[:2], "universe"),
        (ranking.assign(rank=[1, 3, 2]), "order"),
        (ranking.assign(gene_id=["10", "2", "30"]), "tie order"),
        (ranking.assign(score=[1., np.nan, 0.]), "order"),
    ):
        with pytest.raises(ValueError, match=message):
            functions["check_ranking"](altered, {"Q"}, {"2", "10", "30"}, {"Q": {"10"}})


def test_download_resumes_only_in_interim_and_verifies_before_publishing(tmp_path):
    functions = runpy.run_path(str(SCRIPT))
    payload = b"synthetic complete resource\n"
    seed = tmp_path / "old_raw_partial"
    seed.write_bytes(payload[:5])
    target = tmp_path / "new_raw" / "resource.tsv"
    identity = hashlib.sha256(payload).hexdigest()

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": f"bytes 5-{len(payload)-1}/{len(payload)}"}

    with patch("urllib.request.urlopen", return_value=Response(payload[5:])) as request:
        functions["download_verified"](
            "https://example.invalid/test", target, len(payload), identity,
            temporary_root=tmp_path / "interim", partial=seed,
        )
        assert request.call_args.args[0].get_header("Range") == "bytes=5-"
    assert target.read_bytes() == payload and seed.read_bytes() == payload[:5]
    invalid_target = tmp_path / "bad_raw" / "resource.tsv"
    with patch("urllib.request.urlopen", return_value=Response(payload[5:])):
        with pytest.raises(ValueError, match="SHA256"):
            functions["download_verified"](
                "https://example.invalid/test", invalid_target, len(payload), "0" * 64,
                temporary_root=tmp_path / "interim", partial=seed,
            )
    assert not invalid_target.exists()
