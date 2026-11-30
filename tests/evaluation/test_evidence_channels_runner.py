from __future__ import annotations

import json
import logging
from pathlib import Path
import runpy
import shutil

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = runpy.run_path(str(ROOT / "scripts/run_evidence_channels.py"))
GLOBALS = RUNNER["prepare"].__globals__
LOGGER = logging.getLogger(__name__)


def project(root: Path) -> tuple[dict, dict]:
    root.mkdir(parents=True, exist_ok=True)
    paths = {}

    def table(key, frame):
        path = root / f"inputs/{key}.parquet"
        path.parent.mkdir(exist_ok=True)
        frame.to_parquet(path, index=False)
        paths[key] = path

    table("candidates", pd.DataFrame({"gene_id": ["1", "2", "3"],
                                     "type_of_gene": ["protein-coding", "ncRNA", "protein-coding"],
                                     "in_matched_legacy_scope": [True, True, False]}))
    table("catalogue", pd.DataFrame({"gene_id": ["1", "2", "3"]}))
    table("id_mapping", pd.DataFrame({"original_gene_id": ["10"], "gene_id": ["1"], "retained": [True]}))
    table("mouse_edges", pd.DataFrame({"mp_id": ["MP:1"], "gene_id": ["2"]}))
    table("hpo_nodes", pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "hpo_name": ["one", "two"]}))
    table("hpo_edges", pd.DataFrame({"child_hpo_id": ["HP:2"], "parent_hpo_id": ["HP:1"]}))
    table("queries", pd.DataFrame({"disease_id": ["D1", "D2", "D3"],
                                   "hpo_id": ["HP:1", "HP:2", "HP:1"], "frequency_weight": [1., 1., 1.]}))
    table("assignments", pd.DataFrame({"disease_id": ["D1", "D2", "D3"],
                                       "disease_family_id": ["F1", "F2", "F3"]}))
    table("string_edges", pd.DataFrame({"gene_a": ["1"], "gene_b": ["2"], "weight": [1.]}))
    for arm in ("human_legacy", "human_complete"):
        table(f"{arm}_gene_pathway", pd.DataFrame({"gene_id": ["1", "2"], "pathway_id": ["P1", "P1"],
                                                  "weight": [.5, .5]}))
        table(f"{arm}_pathways", pd.DataFrame({"pathway_id": ["P1"], "pathway_name": ["one"],
                                              "included_in_primary_graph": [True]}))
        table(f"{arm}_hierarchy", pd.DataFrame(columns=["parent_pathway_id", "child_pathway_id"]))
    for fold in range(3):
        key = f"fold_{fold}"
        for part, disease in (("train", f"D{(fold + 1) % 3 + 1}"),
                              ("val", f"D{(fold + 2) % 3 + 1}"), ("test", f"D{fold + 1}")):
            path = root / f"inputs/{key}_{part}.txt"
            path.write_text(disease, encoding="utf-8")
            paths[f"{key}_{part}"] = path
        allowed = paths[f"{key}_train"].read_text()
        table(f"{key}_allowed", pd.DataFrame({"disease_id": [allowed]}))
        table(f"{key}_blocked", pd.DataFrame({"disease_id": [
            paths[f"{key}_test"].read_text(), paths[f"{key}_val"].read_text(),
        ]}))
        table(f"{key}_p", pd.DataFrame({"disease_id": [allowed], "hpo_id": ["HP:1"], "frequency_weight": [1.]}))
        table(f"{key}_g", pd.DataFrame({"disease_id": [allowed], "gene_id": ["10"]}))
        table(f"{key}_ic", pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 2.]}))
        table(f"{key}_matches", pd.DataFrame({"hpo_id": ["HP:1", "HP:2"],
                                             "mp_id": ["MP:1", "MP:1"], "resnik_ic": [2., 1.]}))
        path = root / f"inputs/{key}_alpha.json"
        path.write_text('{"selected_alpha":0.3}', encoding="utf-8")
        paths[f"{key}_alpha"] = path
    s = {
        "fold_count": 3, "batch_size": 2, "seed": 42, "bootstrap_iterations": 20, "clip_quantile": .99,
        "rwr": {"alpha_grid": [.3], "tolerance": 1e-10, "max_iterations": 500},
        "relation_budget": {
            "phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
            "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6,
                     "gene_participates_in_pathway": .25},
            "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3},
        },
    }
    return s, paths


def use_paths(monkeypatch, paths):
    monkeypatch.setitem(GLOBALS, "source_paths", lambda root, s: {
        k: root / p.relative_to(next(iter(paths.values())).parents[1]) for k, p in paths.items()
    })


def test_predictions_recomputed_without_any_labels_and_no_overwrite(tmp_path, monkeypatch):
    s, paths = project(tmp_path)
    use_paths(monkeypatch, paths)
    RUNNER["prepare"](tmp_path, s, "small", LOGGER)
    RUNNER["predict"](tmp_path, s, "small", LOGGER)
    assert RUNNER["verify"](tmp_path, s, "small", LOGGER)["recomputed_queries"] == 3
    assert not (tmp_path / "data/processed/cardiovascular_disease_genes.parquet").exists()
    with pytest.raises(FileExistsError):
        RUNNER["prepare"](tmp_path, s, "small", LOGGER)
    scores = pd.read_parquet(tmp_path / "outputs/evidence_channels/small/fold_0/scores.parquet")
    assert set(scores.gene_id) == {"1", "2", "3"}
    assert scores.loc[scores.gene_id.eq("3"), "dual_channel"].iloc[0] == 0.


def test_portable_resume_and_input_tamper(tmp_path, monkeypatch):
    old, new = tmp_path / "local", tmp_path / "server"
    s, paths = project(old)
    use_paths(monkeypatch, paths)
    RUNNER["prepare"](old, s, "portable", LOGGER)
    RUNNER["predict"](old, s, "portable", LOGGER)
    shutil.copytree(old, new)
    assert RUNNER["verify"](new, s, "portable", LOGGER)["status"] == "passed"
    changed = new / paths["queries"].relative_to(old)
    frame = pd.read_parquet(changed)
    frame.loc[0, "frequency_weight"] = .5
    frame.to_parquet(changed, index=False)
    with pytest.raises(ValueError, match="changed"):
        RUNNER["verify"](new, s, "portable", LOGGER)


def test_prepare_rejects_embargoed_contributor(tmp_path, monkeypatch):
    s, paths = project(tmp_path)
    use_paths(monkeypatch, paths)
    pd.DataFrame({"disease_id": ["D1"], "gene_id": ["1"]}).to_parquet(paths["fold_0_g"], index=False)
    with pytest.raises(ValueError, match="scope"):
        RUNNER["prepare"](tmp_path, s, "leak", LOGGER)


def test_report_keeps_unknown_positives_and_outputs_all_scopes(tmp_path, monkeypatch):
    s, paths = project(tmp_path)
    labels = tmp_path / "data/processed/cardiovascular_disease_genes.parquet"
    labels.parent.mkdir(parents=True)
    pd.DataFrame({"disease_id": ["D1", "D2", "D3", "D3"], "gene_id": ["10", "2", "3", "999"]}).to_parquet(
        labels, index=False,
    )
    parent = tmp_path / "inputs/scope.json"
    parent.write_text(json.dumps({"inputs": {"labels_evaluation_only": GLOBALS["source_fingerprint"](labels)}}),
                      encoding="utf-8")
    paths["scope_contract"] = parent
    use_paths(monkeypatch, paths)
    RUNNER["prepare"](tmp_path, s, "report", LOGGER)
    RUNNER["predict"](tmp_path, s, "report", LOGGER)
    RUNNER["report"](tmp_path, s, "report", LOGGER)
    output = tmp_path / "outputs/evidence_channels/report"
    result = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert result["candidate_counts"] == {"all_human": 3, "matched_legacy": 2, "protein_coding": 2}
    assert result["absolute_metrics"]["all_human"]["human_complete"]["reference_positive_relations"] == 4
    assert result["label_identity_counts"]["unresolved_not_dropped"] == 1
    assert result["absolute_metrics"]["matched_legacy"]["mouse_only"]["diseases_without_candidate_positive"] == 1


def test_full_recomputation_rejects_coherently_rehashed_wrong_scores(tmp_path, monkeypatch):
    s, paths = project(tmp_path)
    use_paths(monkeypatch, paths)
    RUNNER["prepare"](tmp_path, s, "tamper", LOGGER)
    RUNNER["predict"](tmp_path, s, "tamper", LOGGER)
    folder = tmp_path / "outputs/evidence_channels/tamper/fold_0"
    path = folder / "scores.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "human_complete"] += .01
    frame.to_parquet(path, index=False, row_group_size=len(frame))
    qc_path = folder / "prediction_qc.json"
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    qc["artifacts"][path.relative_to(tmp_path).as_posix()] = GLOBALS["source_fingerprint"](path)
    qc_path.write_text(json.dumps(qc), encoding="utf-8")
    with pytest.raises(ValueError, match="Score differs"):
        RUNNER["verify"](tmp_path, s, "tamper", LOGGER)


def test_multiquery_batches_use_each_querys_own_seed_weights(tmp_path, monkeypatch):
    s, paths = project(tmp_path)
    use_paths(monkeypatch, paths)
    RUNNER["prepare"](tmp_path, s, "batch", LOGGER)
    data = RUNNER["folders"](tmp_path, "batch")[0]
    graphs = {arm: RUNNER["_graph"](tmp_path, s, data, paths, 0, arm)
              for arm in ("human_legacy", "human_complete")}
    scores, qc = RUNNER["_batch_scores"](
        graphs, ("D1", "D2"), pd.read_parquet(paths["queries"]), pd.read_parquet(paths["fold_0_ic"]),
        pd.read_parquet(paths["fold_0_matches"]), pd.read_parquet(paths["mouse_edges"]),
        ("1", "2", "3"), .3, s,
    )
    np.testing.assert_array_equal(scores["mouse_only"], [[0., 0.], [2., 1.], [0., 0.]])
    assert scores["human_complete"].shape == (3, 2)
    assert qc["human_complete"]["seed_qc"]["queries"] == 2
    np.testing.assert_array_equal(scores["dual_channel"][2], [0., 0.])


def test_policy_drift_is_rejected_before_resume(tmp_path, monkeypatch):
    s, paths = project(tmp_path)
    use_paths(monkeypatch, paths)
    RUNNER["prepare"](tmp_path, s, "frozen", LOGGER)
    s["batch_size"] = 1
    with pytest.raises(ValueError, match="policy changed"):
        RUNNER["predict"](tmp_path, s, "frozen", LOGGER)
