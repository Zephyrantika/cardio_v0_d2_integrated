"""Synthetic end-to-end coverage, ranks, freezing and tamper checks."""

import json
import logging
from pathlib import Path
import runpy

import pandas as pd
import pytest

from phenotype_network_v0.data.background_expansion import build_background_edges

ROOT = Path(__file__).resolve().parents[2]
HELPERS = runpy.run_path(str(ROOT / "scripts/run_background_scope_comparison.py"))


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    settings = HELPERS["configuration"](tmp_path, "synthetic", "synthetic")
    settings["fold_count"] = 1
    settings["bootstrap_iterations"] = 20
    paths = {}
    p = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:4"], "original_disease_id": ["OMIM:1", "OMIM:4"],
        "hpo_id": ["HP:1", "HP:2"], "frequency_weight": [1., 1.],
        "evidence_decision": ["eligible_positive_parent"] * 2,
    })
    g = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:4"], "original_disease_id": ["OMIM:1", "OMIM:4"],
        "gene_id": ["10", "20"],
    })
    ic = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 1.]})
    edges, _, _ = build_background_edges(p, g, {"MONDO:1", "MONDO:4"}, ic, {"10", "20", "30"}, .99)
    tables = {
        "fold_0_p": p, "fold_0_g": g, "fold_0_ic": ic, "fold_0_parent_edges": edges,
        "fold_0_blocked": pd.DataFrame({"disease_id": ["MONDO:2", "MONDO:3"]}),
        "fold_0_allowed": pd.DataFrame({"disease_id": ["MONDO:1", "MONDO:4"]}),
        "candidates": pd.DataFrame({"gene_id": ["10", "20", "30"]}),
        "queries": pd.DataFrame({
            "disease_id": ["MONDO:3"], "hpo_id": ["HP:2"], "frequency_weight": [1.],
        }),
        "assignments": pd.DataFrame({
            "disease_id": ["MONDO:1", "MONDO:2", "MONDO:3"],
            "disease_family_id": ["F1", "F2", "F3"],
        }),
        "labels_evaluation_only": pd.DataFrame({
            "disease_id": ["MONDO:3"], "gene_id": ["20"],
        }),
        "review": pd.DataFrame({
            "gene_id": ["20"], "disease_id": ["MONDO:4"],
            "original_disease_id": ["OMIM:4"], "match_hpo_id": ["HP:2"],
        }),
        "trace_coverage": pd.DataFrame({
            "gene_id": ["20", "10", "30"], "gene_symbol": ["B", "A", "C"], "rank": [1, 2, 3],
        }),
        "case_ranking": pd.DataFrame({"gene_id": ["10", "30", "20"], "rank": [1, 2, 3]}),
        "hpo_nodes": pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "hpo_name": ["a", "b"]}),
        "hpo_edges": pd.DataFrame({"child_hpo_id": ["HP:2"], "parent_hpo_id": ["HP:1"]}),
        "string_edges": pd.DataFrame({"gene_a": ["10"], "gene_b": ["30"], "weight": [1.]}),
        "reactome_gene_pathway": pd.DataFrame({
            "gene_id": ["10"], "pathway_id": ["R-HSA-1"], "weight": [1.],
        }),
        "pathways": pd.DataFrame({
            "pathway_id": ["R-HSA-1"], "pathway_name": ["path"], "included_in_primary_graph": [True],
        }),
        "pathway_hierarchy": pd.DataFrame(columns=["parent_pathway_id", "child_pathway_id"]),
    }
    for name, table in tables.items():
        path = tmp_path / "fixture" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        paths[name] = path
    texts = {
        "fold_0_train": "MONDO:1\n", "fold_0_val": "MONDO:2\n", "fold_0_test": "MONDO:3\n",
        "fold_0_alpha": '{"selected_alpha": 0.2}',
        "case_contract": json.dumps({
            "graph": {"fold": 0}, "disease_id": "MONDO:3", "hpo_ids": ["HP:2"],
            "effective_parameters": {"propagation": {"alpha": .30}},
        }),
    }
    for name, text in texts.items():
        path = tmp_path / "fixture" / f"{name}.txt"
        path.write_text(text, encoding="utf-8")
        paths[name] = path
    monkeypatch.setitem(HELPERS["prepare"].__globals__, "inputs", lambda _: paths)
    # Parent manifests have their own real-data and integration checks; this
    # fixture only supplies synthetic already-qualified parent source tables.
    monkeypatch.setitem(HELPERS["prepare"].__globals__, "check_parent", lambda *args: None)
    return settings


def test_tiny_full_experiment_and_no_label_read_until_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = fixture(tmp_path, monkeypatch)
    logger = logging.getLogger(__name__)
    HELPERS["prepare"](settings, "tiny", logger)
    with pytest.raises(FileExistsError):
        HELPERS["prepare"](settings, "tiny", logger)
    original = pd.read_parquet

    def guarded_read(path, *args, **kwargs):
        if Path(path).name == "labels_evaluation_only.parquet":
            raise AssertionError("labels read before verification")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded_read)
    HELPERS["predict"](settings, "tiny", logger)
    HELPERS["predict"](settings, "tiny", logger)
    assert HELPERS["verify_predictions"](settings, "tiny")["status"] == "passed"
    monkeypatch.setattr(pd, "read_parquet", original)
    HELPERS["report"](settings, "tiny", logger)
    output = HELPERS["roots"](settings, "tiny")[2]
    result = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert result["case"]["coverage"][0]["direct_query_genes"] == 0
    assert result["case"]["coverage"][1]["direct_query_genes"] == 1
    assert result["case"]["coverage"][1]["recovered_reviewed_genes"] == 1
    assert result["absolute_metrics"]["all_disease"]["diseases"] == 1
    assert result["policy"]["default_graph_modified"] is False
    assert HELPERS["verify_predictions"](settings, "tiny")["status"] == "passed"
    with pytest.raises(FileExistsError):
        HELPERS["report"](settings, "tiny", logger)
    artifact = output / "fold_0/all_disease/case_rankings.parquet"
    artifact.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="Artifact mismatch"):
        HELPERS["verify_predictions"](settings, "tiny")


def test_rejects_changed_input_and_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="run ID"):
        HELPERS["roots"](settings, "../raw")
    HELPERS["prepare"](settings, "tiny", logging.getLogger(__name__))
    path = tmp_path / "fixture/fold_0_p.parquet"
    path.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed"):
        HELPERS["predict"](settings, "tiny", logging.getLogger(__name__))


def test_independent_case_recomputation_rejects_rehashed_score_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = fixture(tmp_path, monkeypatch)
    logger = logging.getLogger(__name__)
    HELPERS["prepare"](settings, "tiny", logger)
    HELPERS["predict"](settings, "tiny", logger)
    output = HELPERS["roots"](settings, "tiny")[2]
    artifact = output / "fold_0/all_disease/case_rankings.parquet"
    ranking = pd.read_parquet(artifact)
    # Keeps candidate identities, score ordering and finite nonnegative values,
    # and updates the local digest. Provenance-only checking is insufficient.
    ranking["raw_rwr_score"] *= .5
    ranking.to_parquet(artifact, index=False)
    qc_path = artifact.parent / "prediction_qc.json"
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    qc["artifacts"][artifact.name] = HELPERS["source_fingerprint"](artifact)
    qc_path.write_text(json.dumps(qc), encoding="utf-8")
    with pytest.raises(ValueError, match="independently recomputed"):
        HELPERS["verify_predictions"](settings, "tiny")


def test_independent_graph_reconstruction_rejects_rehashed_transition_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scipy.sparse import eye, save_npz

    settings = fixture(tmp_path, monkeypatch)
    logger = logging.getLogger(__name__)
    HELPERS["prepare"](settings, "tiny", logger)
    HELPERS["predict"](settings, "tiny", logger)
    _, graphs, output = HELPERS["roots"](settings, "tiny")
    folder = graphs / "fold_0/all_disease"
    transition = eye(6, format="csr")
    artifact = folder / "transition_matrix.npz"
    save_npz(artifact, transition)
    graph_qc_path = folder / "graph_qc.json"
    graph_qc = json.loads(graph_qc_path.read_text(encoding="utf-8"))
    graph_qc["transition_sha256"] = HELPERS["_sparse_hash"](transition)
    graph_qc_path.write_text(json.dumps(graph_qc), encoding="utf-8")
    qc_path = output / "fold_0/all_disease/prediction_qc.json"
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    for path in (artifact, graph_qc_path):
        qc["graph_artifacts"][path.name] = HELPERS["source_fingerprint"](path)
    qc_path.write_text(json.dumps(qc), encoding="utf-8")
    with pytest.raises(ValueError, match="independently rebuilt"):
        HELPERS["verify_predictions"](settings, "tiny")


def test_parquet_null_roundtrip_in_mixed_source_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = fixture(tmp_path, monkeypatch)
    source = tmp_path / "fixture/fold_0_p.parquet"
    p = pd.read_parquet(source)
    p["parent_positive"] = True  # Genes do not have this phenotype-only field.
    p["nested_lineage"] = [["assertion:a"], ["assertion:b"]]
    p.to_parquet(source, index=False)
    logger = logging.getLogger(__name__)
    HELPERS["prepare"](settings, "tiny", logger)
    HELPERS["predict"](settings, "tiny", logger)
    assert HELPERS["verify_predictions"](settings, "tiny")["status"] == "passed"
