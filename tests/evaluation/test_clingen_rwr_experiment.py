"""Tiny end-to-end fixed-RWR run, isolation, immutability and resume tests."""

import json
import logging
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config

ROOT = Path(__file__).resolve().parents[2]
HELPERS = runpy.run_path(str(ROOT / "scripts/run_clingen_rwr_experiment.py"))


def fixture_config(tmp_path: Path) -> dict:
    config = load_config(ROOT / "configs/clingen_rwr_experiment.yaml")
    config["number_of_folds"] = 1
    for name in config["paths"]:
        config["paths"][name] = tmp_path / name
    for section, names in (
        ("background_expansion", ("data_dir", "graphs_dir", "outputs_dir")),
        ("gene_validity_audit", ("processed_dir", "outputs_dir")),
        ("clingen_rwr_experiment", ("data_dir", "graphs_dir", "outputs_dir")),
    ):
        for name in names:
            config[section][name] = tmp_path / section / name
    config["clingen_rwr_experiment"]["bootstrap_iterations"] = 20
    paths = HELPERS["input_paths"](config)
    tables = {
        "source_p": pd.DataFrame({
            "disease_id": ["MONDO:4", "MONDO:5", "MONDO:3"],
            "hpo_id": ["HP:1", "HP:2", "HP:1"], "frequency_weight": [1., 1., 1.],
            "evidence_decision": ["eligible_positive_parent"] * 3,
        }),
        "base_p": pd.DataFrame({
            "disease_id": ["MONDO:1", "MONDO:3"], "hpo_id": ["HP:1", "HP:2"],
            "frequency_weight": [1., 1.], "evidence_decision": ["eligible_positive_parent"] * 2,
        }),
        "source_g": pd.DataFrame({"disease_id": ["MONDO:4"], "gene_id": ["10"]}),
        "base_g_train_filtered": pd.DataFrame({
            "disease_id": ["MONDO:1", "MONDO:3"], "gene_id": ["10", "20"],
        }),
        "queries": pd.DataFrame({
            "disease_id": ["MONDO:1", "MONDO:2", "MONDO:3"],
            "hpo_id": ["HP:1", "HP:2", "HP:2"], "frequency_weight": [1., 1., 1.],
        }),
        "assignments": pd.DataFrame({
            "disease_id": ["MONDO:1", "MONDO:2", "MONDO:3"],
            "disease_family_id": ["MONDO:1", "MONDO:2", "MONDO:3"],
        }),
        "candidates": pd.DataFrame({"gene_id": ["10", "20", "30"]}),
        "hpo_nodes": pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "hpo_name": ["root", "child"]}),
        "hpo_edges": pd.DataFrame({"child_hpo_id": ["HP:2"], "parent_hpo_id": ["HP:1"]}),
        "string_edges": pd.DataFrame({"gene_a": ["10"], "gene_b": ["30"], "weight": [1.]}),
        "reactome_gene_pathway": pd.DataFrame({
            "gene_id": ["10"], "pathway_id": ["R-HSA-1"], "weight": [1.],
        }),
        "pathways": pd.DataFrame({
            "pathway_id": ["R-HSA-1"], "pathway_name": ["path"], "included_in_primary_graph": [True],
        }),
        "pathway_hierarchy": pd.DataFrame(columns=["parent_pathway_id", "child_pathway_id"]),
        "fold_0_decisions": pd.DataFrame({
            "disease_id": ["MONDO:5", "MONDO:3"], "gene_id": ["20", "20"],
            "existing_disease_gene_pair": [False, False], "decision": ["permitted", "held_out"],
            "assertion_keys": [["clingen:1"], ["clingen:2"]],
        }),
        "fold_0_ic": pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 1.]}),
        "fold_0_blocked": pd.DataFrame({"disease_id": ["MONDO:2", "MONDO:3"]}),
        "fold_0_allowed": pd.DataFrame({"disease_id": ["MONDO:1", "MONDO:4"]}),
        "fold_0_historical_edges": pd.DataFrame({"hpo_id": ["HP:1"], "gene_id": ["10"], "weight": [1.]}),
    }
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if name in tables:
            tables[name].to_parquet(path, index=False)
        elif name == "fold_0_historical_alpha":
            path.write_text('{"selected_alpha": 0.2}\n')
        elif name.startswith("fold_0_"):
            disease = {"train": 1, "val": 2, "test": 3}[name.removeprefix("fold_0_")]
            path.write_text(f"MONDO:{disease}\n")
        else:
            path.write_text("{}\n")
    return config


def test_full_synthetic_experiment_and_tamper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = fixture_config(tmp_path)
    # Parent audit itself has separate full integration tests. This fixture
    # isolates the experiment, with a synthetic verified upstream contract.
    monkeypatch.setitem(HELPERS["prepare"].__globals__, "runpy", SimpleNamespace(
        run_path=lambda _: {"verify": lambda *args: {"status": "passed"}},
    ))
    logger = logging.getLogger(__name__)
    HELPERS["prepare"](config, "tiny", logger)
    with pytest.raises(FileExistsError):
        HELPERS["prepare"](config, "tiny", logger)
    data, graphs, output = HELPERS["roots"](config, "tiny")
    plus = pd.read_parquet(data / "fold_0/plus_clingen/gene_sources.parquet")
    assert set(plus.disease_id) == {"MONDO:1", "MONDO:4", "MONDO:5"}
    assert "MONDO:3" not in set(plus.disease_id)
    HELPERS["predict"](config, "tiny", [0], logger)
    HELPERS["predict"](config, "tiny", [0], logger)  # verified resume
    for arm in ("matched_control", "plus_clingen"):
        matrix = load_npz(graphs / f"fold_0/{arm}/transition_matrix.npz")
        assert matrix.shape == (6, 6)
        assert np.allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.)
    assert HELPERS["verify_predictions"](config, "tiny")["status"] == "passed"
    HELPERS["report"](config, "tiny", logger)
    result = json.loads((output / "comparison.json").read_text())
    assert result["absolute_metrics"]["plus_clingen"]["diseases"] == 1
    assert result["absolute_metrics"]["plus_clingen"]["recall_at_500"] == 1
    assert result["policy"]["test_labels_used_for_inclusion_or_tuning"] is False
    assert HELPERS["verify_predictions"](config, "tiny")["status"] == "passed"
    with pytest.raises(FileExistsError):
        HELPERS["report"](config, "tiny", logger)
    artifact = output / "fold_0/plus_clingen/rankings.parquet"
    artifact.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="digest mismatch"):
        HELPERS["verify_predictions"](config, "tiny")


def test_paths_and_input_fingerprint_are_protected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = fixture_config(tmp_path)
    with pytest.raises(ValueError, match="run ID"):
        HELPERS["roots"](config, "../raw")
    old = config["clingen_rwr_experiment"]["data_dir"]
    config["clingen_rwr_experiment"]["data_dir"] = config["paths"]["raw"]
    with pytest.raises(ValueError, match="destination"):
        HELPERS["roots"](config, "tiny")
    config["clingen_rwr_experiment"]["data_dir"] = old
    monkeypatch.setitem(HELPERS["prepare"].__globals__, "runpy", SimpleNamespace(
        run_path=lambda _: {"verify": lambda *args: {"status": "passed"}},
    ))
    HELPERS["prepare"](config, "tiny", logging.getLogger(__name__))
    path = HELPERS["input_paths"](config)["source_g"]
    path.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="inputs changed"):
        HELPERS["predict"](config, "tiny", [0], logging.getLogger(__name__))
