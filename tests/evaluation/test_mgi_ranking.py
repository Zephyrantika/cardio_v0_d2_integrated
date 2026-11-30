"""End-to-end synthetic source-only comparison and reconstruction checks."""

import json
import logging
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phenotype_network_v0.evaluation import mgi_ranking as M
from phenotype_network_v0.models.evidence_channels import mouse_query_max_scores, fuse_channels
from phenotype_network_v0.models.rwr import build_seed_matrix

LOGGER = logging.getLogger(__name__)


def project(root: Path, monkeypatch) -> tuple[dict, dict]:
    root.mkdir(parents=True, exist_ok=True)
    paths = {}

    def table(key, frame):
        path = root / f"inputs/{key}.parquet"
        path.parent.mkdir(exist_ok=True)
        frame.to_parquet(path, index=False)
        paths[key] = path

    def text(key, value):
        path = root / f"inputs/{key}.txt"
        path.write_text(value, encoding="utf-8")
        paths[key] = path

    table("candidates", pd.DataFrame({
        "gene_id": ["1", "2", "3"], "type_of_gene": ["protein-coding", "ncRNA", "protein-coding"],
        "in_matched_legacy_scope": [True, True, False],
    }))
    table("catalogue", pd.DataFrame({"gene_id": ["1", "2", "3"]}))
    table("id_mapping", pd.DataFrame({"original_gene_id": ["10"], "gene_id": ["1"], "retained": [True]}))
    table("queries", pd.DataFrame({
        "disease_id": ["D1", "D1", "D2", "D3"], "hpo_id": ["HP:1", "HP:2", "HP:3", "HP:2"],
        "frequency_weight": [.3, 1., 1., 1.],
    }))
    table("assignments", pd.DataFrame({
        "disease_id": ["D1", "D2", "D3"], "disease_family_id": ["F1", "F2", "F2"],
    }))
    terms = ["HP:1", "HP:2", "HP:3", "HP:4", "MP:1", "MP:2", "MP:missing", "UPHENO:1"]
    table("upheno_nodes", pd.DataFrame({"term_id": terms}))
    table("upheno_edges", pd.DataFrame({
        "child_id": ["HP:1", "HP:2", "MP:1", "MP:2"], "parent_id": ["UPHENO:1"] * 4,
        "relation": ["is_a"] * 4, "source_row": [1, 2, 3, 4],
    }))
    table("upheno_replacements", pd.DataFrame(columns=["original_id", "replacement_id"]))
    baseline = pd.DataFrame({"mp_id": ["MP:1"], "gene_id": ["2"], "weight": [1.]})
    table("baseline_edges", baseline)
    table("mouse_edges", baseline)
    union = pd.DataFrame({
        "mp_id": ["MP:1", "MP:2", "MP:missing", "MP:unknown"], "gene_id": ["2", "1", "3", "3"],
        "weight": [1., 1., 1., 1.],
    })
    table("union_edges", union)
    text("fold_0_train", "T1")
    text("fold_0_val", "V1")
    text("fold_0_test", "D1\nD2\nD3")
    table("fold_0_allowed", pd.DataFrame({"disease_id": ["A", "B", "C", "D"]}))
    table("fold_0_blocked", pd.DataFrame({"disease_id": ["D1", "D2", "D3", "V1"]}))
    profiles = pd.DataFrame({
        "disease_id": ["A", "B", "C", "D"], "hpo_id": ["HP:1", "HP:1", "HP:4", "HP:4"],
        "evidence_decision": ["eligible_positive_parent"] * 4,
    })
    table("fold_0_p", profiles)
    table("fold_0_train_profiles", profiles[["disease_id", "hpo_id"]])
    index = M._index(paths)
    ic = index.information_content(profiles, minimum_diseases=2, maximum_prevalence=.5)
    table("fold_0_neutral_ic", ic)
    matches = index.match(["HP:1", "HP:2", "HP:3"], ["MP:1"], ic)
    table("fold_0_matches", matches)
    nodes = pd.DataFrame({
        "node_id": ["HP:1", "HP:2", "HP:3", "1", "2", "3"],
        "node_type": ["phenotype"] * 3 + ["gene"] * 3, "node_index": np.arange(6),
    })
    table("fold_0_nodes", nodes)
    hpo_ic = pd.DataFrame({"hpo_id": ["HP:1", "HP:2", "HP:3"], "ic": [1., 2., 0.]})
    table("fold_0_ic", hpo_ic)
    parent = root / "inputs/parent_scores.parquet"
    writer = None
    queries = pd.read_parquet(paths["queries"])
    try:
        for disease in ("D1", "D2", "D3"):
            seeds, _ = build_seed_matrix((disease,), queries, hpo_ic, nodes)
            active = nodes.loc[nodes.node_type.eq("phenotype") & (seeds[:, 0] > 0)]
            mouse = mouse_query_max_scores(
                matches, baseline, tuple(active.node_id), seeds[active.node_index.to_numpy(), 0], ("1", "2", "3"),
            )
            human = np.array([.5, .1, 0.])
            frame = pa.Table.from_pydict({
                "disease_id": [disease] * 3, "gene_id": ["1", "2", "3"],
                "human_complete": human, "mouse_only": mouse, "dual_channel": fuse_channels(human, mouse),
            })
            if writer is None:
                writer = pq.ParquetWriter(parent, frame.schema)
            writer.write_table(frame)
    finally:
        if writer:
            writer.close()
    paths["fold_0_parent_scores"] = parent
    # A frozen labels fingerprint is permitted; opening label rows is report-only.
    labels = root / "data/processed/cardiovascular_disease_genes.parquet"
    labels.parent.mkdir(parents=True)
    pd.DataFrame({"disease_id": ["D1", "D2", "D3", "D3"], "gene_id": ["10", "2", "3", "999"]}).to_parquet(
        labels, index=False,
    )
    contract = root / "inputs/scope.json"
    contract.write_text(json.dumps({
        "inputs": {"labels_evaluation_only": M.source_fingerprint(labels)},
    }), encoding="utf-8")
    paths["scope_contract"] = contract
    relative = {k: p.relative_to(root) for k, p in paths.items()}
    monkeypatch.setattr(M, "source_paths", lambda r, s: {k: r / p for k, p in relative.items()})
    return {"parent_run": "parent", "mgi_run": "mgi",
            "parent_policy": {"fold_count": 1, "seed": 42, "bootstrap_iterations": 20}}, paths


def test_all_scores_verify_and_report_retains_unknown_positives(tmp_path, monkeypatch):
    s, paths = project(tmp_path, monkeypatch)
    original = pd.read_parquet

    def guard(path, *args, **kwargs):
        if str(path).endswith("cardiovascular_disease_genes.parquet"):
            raise AssertionError("Labels opened during prediction")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guard)
    M.prepare(tmp_path, s, "small", LOGGER)
    M.predict(tmp_path, s, "small", LOGGER)
    assert M.verify(tmp_path, s, "small", LOGGER)["recomputed_queries"] == 3
    scores = original(M.folders(tmp_path, "small")[1] / "fold_0/scores.parquet")
    assert scores.loc[scores.disease_id.eq("D2"), "mouse_union"].eq(0).all()
    assert scores.loc[scores.gene_id.eq("3"), "mouse_union"].eq(0).all()
    assert (scores.mouse_union >= scores.mouse_impc).all()
    with pytest.raises(FileExistsError):
        M.prepare(tmp_path, s, "small", LOGGER)
    monkeypatch.setattr(pd, "read_parquet", original)
    M.report(tmp_path, s, "small", LOGGER)
    assert M.verify(tmp_path, s, "small", LOGGER, completed=True)["status"] == "passed"
    output = M.folders(tmp_path, "small")[1]
    result = M.read(output / "comparison.json")
    assert result["absolute_metrics"]["all_human"]["mouse_union"]["reference_positive_relations"] == 4
    assert result["label_identity_counts"]["unresolved_not_dropped"] == 1
    assert result["candidate_counts"] == {"all_human": 3, "matched_legacy": 2, "protein_coding": 2}
    audit = original(M.folders(tmp_path, "small")[0] / "fold_0/unresolved_terms.parquet")
    assert "MP:unknown" in set(audit.term_id)


def test_portable_resume_and_input_tamper(tmp_path, monkeypatch):
    local, server = tmp_path / "local", tmp_path / "server"
    s, paths = project(local, monkeypatch)
    M.prepare(local, s, "portable", LOGGER)
    M.predict(local, s, "portable", LOGGER)
    shutil.copytree(local, server)
    M.predict(server, s, "portable", LOGGER)
    assert M.verify(server, s, "portable", LOGGER)["status"] == "passed"
    query = server / paths["queries"].relative_to(local)
    frame = pd.read_parquet(query)
    frame.loc[0, "frequency_weight"] = .9
    frame.to_parquet(query, index=False)
    with pytest.raises(ValueError, match="changed"):
        M.verify(server, s, "portable", LOGGER)


def test_heldout_profiles_rejected(tmp_path, monkeypatch):
    s, paths = project(tmp_path, monkeypatch)
    M.prepare(tmp_path, s, "heldout", LOGGER)
    frame = pd.read_parquet(paths["fold_0_p"])
    frame.loc[0, "disease_id"] = "D1"
    frame.to_parquet(paths["fold_0_p"], index=False)
    with pytest.raises(ValueError, match="allowed"):
        M.rebuild_semantics(paths, 0, M._index(paths), pd.read_parquet(paths["queries"]),
                            pd.read_parquet(paths["union_edges"]), pd.read_parquet(paths["baseline_edges"]))
    with pytest.raises(ValueError, match="changed"):
        M.predict(tmp_path, s, "heldout", LOGGER)


def test_rehashed_wrong_scores_do_not_pass_reconstruction(tmp_path, monkeypatch):
    s, paths = project(tmp_path, monkeypatch)
    M.prepare(tmp_path, s, "tamper", LOGGER)
    M.predict(tmp_path, s, "tamper", LOGGER)
    output = M.folders(tmp_path, "tamper")[1] / "fold_0"
    score = output / "scores.parquet"
    parquet = pq.ParquetFile(score)
    groups = [parquet.read_row_group(i).to_pandas() for i in range(parquet.num_row_groups)]
    del parquet
    groups[0].loc[0, "mouse_union"] += 1.
    with pq.ParquetWriter(score, pa.Table.from_pandas(groups[0], preserve_index=False).schema) as writer:
        for group in groups:
            writer.write_table(pa.Table.from_pandas(group, preserve_index=False))
    qc = M.read(output / "prediction_qc.json")
    qc["artifacts"][score.relative_to(tmp_path).as_posix()] = M.source_fingerprint(score)
    (output / "prediction_qc.json").write_text(json.dumps(qc), encoding="utf-8")
    with pytest.raises(ValueError, match="reconstruction"):
        M.verify(tmp_path, s, "tamper", LOGGER)


def test_report_reconstruction_rejects_rehashed_metrics(tmp_path, monkeypatch):
    s, _ = project(tmp_path, monkeypatch)
    M.prepare(tmp_path, s, "metrics", LOGGER)
    M.predict(tmp_path, s, "metrics", LOGGER)
    M.report(tmp_path, s, "metrics", LOGGER)
    data, output = M.folders(tmp_path, "metrics")
    result = M.read(output / "comparison.json")
    result["absolute_metrics"]["all_human"]["dual_union"]["mrr"] = .999
    (output / "comparison.json").write_text(json.dumps(result), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "status": "complete", "artifacts": M.MGI._files(tmp_path, data, output),
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="report differs"):
        M.verify(tmp_path, s, "metrics", LOGGER, completed=True)


def test_partial_fold_is_preserved_not_overwritten(tmp_path, monkeypatch):
    s, _ = project(tmp_path, monkeypatch)
    M.prepare(tmp_path, s, "partial", LOGGER)
    partial = M.folders(tmp_path, "partial")[1] / "fold_0"
    partial.mkdir()
    sentinel = partial / "interrupted.txt"
    sentinel.write_text("original partial data", encoding="utf-8")
    with pytest.raises(ValueError, match="Partial fold"):
        M.predict(tmp_path, s, "partial", LOGGER)
    assert sentinel.read_text(encoding="utf-8") == "original partial data"


def test_predictions_work_when_label_file_is_absent(tmp_path, monkeypatch):
    s, _ = project(tmp_path, monkeypatch)
    (tmp_path / "data/processed/cardiovascular_disease_genes.parquet").unlink()
    M.prepare(tmp_path, s, "no_labels", LOGGER)
    M.predict(tmp_path, s, "no_labels", LOGGER)
    assert M.verify(tmp_path, s, "no_labels", LOGGER)["labels_read"] is False


def test_rehashed_wrong_semantics_fail_independent_rebuild(tmp_path, monkeypatch):
    s, _ = project(tmp_path, monkeypatch)
    M.prepare(tmp_path, s, "semantics", LOGGER)
    M.predict(tmp_path, s, "semantics", LOGGER)
    data, output = M.folders(tmp_path, "semantics")
    path = data / "fold_0/matches.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "resnik_ic"] += 1.
    frame.to_parquet(path, index=False)
    qc_path = output / "fold_0/prediction_qc.json"
    qc = M.read(qc_path)
    qc["artifacts"][path.relative_to(tmp_path).as_posix()] = M.source_fingerprint(path)
    qc_path.write_text(json.dumps(qc), encoding="utf-8")
    with pytest.raises(ValueError, match="Recomputed table"):
        M.verify(tmp_path, s, "semantics", LOGGER)


def test_baseline_and_uniform_fallback_are_required(tmp_path, monkeypatch):
    s, paths = project(tmp_path, monkeypatch)
    queries = pd.read_parquet(paths["queries"])
    nodes = pd.read_parquet(paths["fold_0_nodes"])
    ic = pd.read_parquet(paths["fold_0_ic"])
    seeds, qc = build_seed_matrix(("D2",), queries, ic, nodes)
    assert qc["uniform_seed_fallback_diseases"] == ["D2"]
    assert seeds[2, 0] == 1.
    matches = pd.read_parquet(paths["fold_0_matches"])
    before = M.CompiledMouseScores(matches, pd.read_parquet(paths["baseline_edges"]), ("1", "2", "3"))
    after = M.CompiledMouseScores(matches, pd.read_parquet(paths["union_edges"]), ("1", "2", "3"))
    frame = pq.ParquetFile(paths["fold_0_parent_scores"]).read_row_group(0).to_pandas()
    frame.loc[0, "mouse_only"] += .01
    with pytest.raises(ValueError, match="not reproduced"):
        M._query_scores("D1", frame, nodes, queries, ic, before, after)


def test_prepare_rejects_lost_original_edges(tmp_path, monkeypatch):
    s, paths = project(tmp_path, monkeypatch)
    frame = pd.read_parquet(paths["union_edges"])
    frame.loc[~frame.mp_id.eq("MP:1")].to_parquet(paths["union_edges"], index=False)
    with pytest.raises(ValueError, match="superset"):
        M.prepare(tmp_path, s, "lost_edge", LOGGER)
    assert not M.folders(tmp_path, "lost_edge")[1].exists()
