"""Label-free miniature integration and replay of the expanded mechanism case."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cardio_mechanism_system.io import file_hash, load_settings, write_json
from cardio_mechanism_system.ranking import rank_scores

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("mechanism_background_runner", ROOT / "scripts/run_mechanism_background.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


@pytest.fixture
def miniature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    root = tmp_path
    inputs = root / "inputs"
    inputs.mkdir()
    paths = {}

    def table(key: str, value: pd.DataFrame) -> Path:
        path = inputs / f"{key}.parquet"
        value.to_parquet(path, index=False)
        paths[key] = path
        return path

    config_path = root / "settings.yaml"
    config_path.write_text("synthetic: true\n", encoding="utf-8")
    settings = {"fold": 0, "seed": 42, "clip_quantile": .99, "system_config": "settings.yaml"}
    config = load_settings(ROOT / "configs/cardio_system_v0_2.yaml", data_root=root)
    config["config_path"] = config_path
    config["stability"].update(runs_per_mode=1, leiden_seed_runs=1)
    config["statistics"].update(degree_null_runs=2, annotation_minimum_genes=1)
    config["modules"].update(top_genes=4, top_pathways=2, minimum_genes=2, maximum_genes=10)
    config["explanations"].update(top_nodes=2, top_edges=2, top_ranked_genes=2, beam_width=10)
    table("candidates", pd.DataFrame({"gene_id": ["1", "2", "3", "4"]}))
    table("hpo_nodes", pd.DataFrame({"hpo_id": ["HP:0000001"], "hpo_name": ["synthetic"]}))
    table("hpo_edges", pd.DataFrame(columns=["child_hpo_id", "parent_hpo_id"]))
    table("assignments", pd.DataFrame({
        "disease_id": ["MONDO:0000002", "MONDO:0000003", "MONDO:0000004"],
        "disease_family_id": ["family2", "family3", "family4"],
    }))
    for part, disease in (("train", "MONDO:0000002"), ("val", "MONDO:0000003"), ("test", "MONDO:0000004")):
        paths[f"fold_0_{part}"] = inputs / f"{part}.txt"
        paths[f"fold_0_{part}"].write_text(disease + "\n", encoding="utf-8")
    table("fold_0_ic", pd.DataFrame({"hpo_id": ["HP:0000001"], "ic": [1.]}))
    table("fold_0_blocked", pd.DataFrame({
        "disease_id": ["MONDO:0000003", "MONDO:0000004"], "exclusion_reasons": [["heldout"], ["heldout"]],
    }))
    diseases = ["MONDO:0000001", "MONDO:0000002", "MONDO:0000005"]
    table("allowed", pd.DataFrame({"disease_id": diseases}))
    table("phenotypes", pd.DataFrame({
        "disease_id": diseases, "hpo_id": ["HP:0000001"] * 3, "frequency_weight": [1.] * 3,
        "evidence_decision": ["eligible_positive_parent"] * 3,
    }))
    table("genes", pd.DataFrame({"disease_id": diseases, "gene_id": ["1", "2", "3"]}))
    table("string", pd.DataFrame({"gene_a": ["2", "3"], "gene_b": ["3", "4"], "weight": [1., 1.]}))
    for prefix in ("legacy", "complete"):
        table(f"{prefix}_pathways", pd.DataFrame({
            "pathway_id": ["R-HSA-1"], "pathway_name": ["synthetic pathway"], "included_in_primary_graph": [True],
        }))
        genes = ["2"] if prefix == "legacy" else ["2", "3"]
        table(f"{prefix}_gene_pathway", pd.DataFrame({
            "gene_id": genes, "pathway_id": ["R-HSA-1"] * len(genes), "weight": [1.] * len(genes),
        }))
        table(f"{prefix}_hierarchy", pd.DataFrame(columns=["parent_pathway_id", "child_pathway_id"]))
    table("mouse", pd.DataFrame({"gene_id": ["3"], "mp_id": ["MP:0000001"], "weight": [1.]}))
    table("matches", pd.DataFrame({
        "hpo_id": ["HP:0000001"], "mp_id": ["MP:0000001"], "resnik_ic": [1.],
    }))
    table("case_hpo", pd.DataFrame({
        "hpo_id": ["HP:0000001"], "role": ["defining"], "active_in_minimal_query": [True],
        "review_status": ["ontology_defining_research_only"], "patient_observed": [False],
    }))
    paths["case_manifest"] = inputs / "case_manifest.json"
    write_json(paths["case_manifest"], {
        "disease_id": "MONDO:0000001", "fold": 0, "patient_data_used": False,
        "clinical_profile_approved": False, "gene_recovery_evaluation_enabled": False,
        "independent_validation_approved_count": 0,
    })
    paths["query"] = inputs / "query.yaml"
    paths["query"].write_text(yaml.safe_dump({
        "query_id": "synthetic", "disease_id": "MONDO:0000001", "fold": 0,
        "phenotypes": [{"id": "HP:0000001", "weight": 1., "source": "frozen ontology"}],
        "clinical_measurements": [],
    }), encoding="utf-8")
    paths["mondo"] = inputs / "synthetic.obo"
    paths["mondo"].write_text("synthetic ontology supplied by mocked parser\n", encoding="utf-8")
    monkeypatch.setattr(RUNNER.pronto, "Ontology", lambda *a, **kw: None)
    monkeypatch.setattr(RUNNER, "assign_mondo_family_anchors", lambda *a: pd.DataFrame({
        "disease_id": ["MONDO:0000001"], "disease_family_id": ["MONDO:0000001"],
    }))
    monkeypatch.setattr(RUNNER, "build_disease_embargo", lambda *a: pd.DataFrame({
        "disease_id": ["MONDO:0000001"], "exclusion_reasons": [["case_family"]],
    }))
    store = root / "store"
    store.mkdir()
    pd.DataFrame({
        "disease_id": ["MONDO:0000001"], "hpo_ids": [["HP:0000001"]],
        "hiphive_scores": [[.8, .6, .2, 0.]], "scored": [[True, True, True, False]],
    }).to_parquet(store / "scores.parquet", index=False)
    write_json(store / "manifest.json", {
        "schema_version": 1, "protocol": "knowledge_assisted", "labels_used": False,
        "strict_discovery_allowed": False, "gene_ids": ["1", "2", "3", "4"],
        "scores_sha256": file_hash(store / "scores.parquet"), "provenance": {"prioritiserParams": ""},
    })
    paths["hiphive_manifest.json"] = store / "manifest.json"
    paths["hiphive_scores.parquet"] = store / "scores.parquet"
    table("reference_ranking", rank_scores(
        ["1", "2", "3", "4"], np.array([.8, .6, .2, 0.]), np.array([True, True, True, False]),
    ))
    config["resolved_paths"]["hiphive_store"] = store
    monkeypatch.setattr(RUNNER, "source_paths", lambda *a: paths.copy())
    monkeypatch.setattr(RUNNER, "system_config", lambda *a: __import__("copy").deepcopy(config))
    original_read = pd.read_parquet

    def guarded_read(path: Path, *a: object, **kw: object) -> pd.DataFrame:
        assert "cardiovascular_disease_genes" not in str(path)
        assert "gwas" not in str(path)
        return original_read(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", guarded_read)
    return root, settings, config_path


def test_small_label_free_full_run_and_exact_replay(miniature: tuple) -> None:
    root, settings, config = miniature
    RUNNER.prepare(root, settings, config, "small")
    RUNNER.run(root, settings, "small")
    verified = RUNNER.verify(root, settings, "small")
    assert verified["primary_ranking_exactly_unchanged"]
    assert verified["recomputed_sources_matrices_scores_modules_stability"]
    data, graphs, output = RUNNER.folders(root, "small")
    summary = RUNNER.read_json(output / "summary.json")
    assert summary["arms"]["cohort_legacy"]["direct_query_genes"] == 1
    assert summary["arms"]["expanded_legacy"]["direct_query_genes"] == 2
    assert summary["arms"]["expanded_complete"]["gene_pathway_edges"] == 2
    assert summary["case_family_removed_allowed_diseases"] == 1
    assert not (data / "expanded_complete/cardiovascular_disease_genes.parquet").exists()
    assert not summary["evaluation_labels_read"]
    with pytest.raises(FileExistsError):
        RUNNER.prepare(root, settings, config, "small")
    with pytest.raises(ValueError, match="freshly prepared"):
        RUNNER.run(root, settings, "small")
    (graphs / "expanded_complete/transition_matrix.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        RUNNER.verify(root, settings, "small")


@pytest.mark.parametrize("run_id", ["..", "../escape", "a/b", r"a\b"])
def test_unsafe_destinations_are_rejected(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(ValueError):
        RUNNER.folders(tmp_path, run_id)
