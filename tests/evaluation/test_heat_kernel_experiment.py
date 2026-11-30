import json
import logging
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_heat_kernel_experiment.py"


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    return runpy.run_path(str(SCRIPT))


def test_validation_selection_uses_mrr_and_deterministic_ties(api):
    rows = pd.DataFrame([
        {"method": "heat_kernel", "parameter": p, "disease_id": d, "mrr": score}
        for p, score in ((1., .1), (2., .3), (4., .3)) for d in ("V1", "V2")
    ])
    assert api["select_parameter"](rows, "heat_kernel") == 2.
    assert api["select_parameter"](rows.sample(frac=1, random_state=2), "heat_kernel") == 2.
    with pytest.raises(ValueError, match="same validation"):
        api["select_parameter"](rows.iloc[1:], "heat_kernel")
    candidates = ("1", "2")
    validation = api["validation_rows"](
        np.array([[1., 1.], [0., 0.]]), ("V1", "V2"), candidates,
        {"V1": {"1", "999"}, "V2": {"998"}},
    )
    assert validation.mrr.mean() == .5
    assert validation.recall_at_500.mean() == .25
    with pytest.raises(ValueError, match="validation labels only"):
        api["validation_rows"](np.zeros((2, 1)), ("V1",), candidates, {"TEST": {"1"}})


def test_labels_are_read_with_validation_only_filter(api, tmp_path, monkeypatch):
    table = pd.DataFrame({"disease_id": ["V", "TEST"], "gene_id": ["1", "2"]})
    path = tmp_path / "labels.parquet"
    table.to_parquet(path)
    real_read = pd.read_parquet
    reads = []

    def filtered(*args, **kwargs):
        reads.append(kwargs.get("filters"))
        return real_read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", filtered)
    assert api["validation_reference"](path, {"V"}, {"TEST"}) == {"V": {"1"}}
    assert reads == [[("disease_id", "in", ["V"])]]
    with pytest.raises(ValueError, match="overlap"):
        api["validation_reference"](path, {"V"}, {"V"})


def test_annotation_provenance_and_split_isolation(api):
    valid = pd.DataFrame({"contributing_disease_ids": [["T", "EXTRA"]]})
    check = api["check_isolation"]
    assert check({"T"}, {"V"}, {"Q"}, {"V", "Q"}, {"T", "EXTRA"}, valid) == 2
    with pytest.raises(ValueError, match="overlap"):
        check({"T", "V"}, {"V"}, {"Q"}, {"V", "Q"}, {"T", "EXTRA"}, valid)
    with pytest.raises(ValueError, match="embargo"):
        check({"T"}, {"V"}, {"Q"}, {"V"}, {"T", "EXTRA"}, valid)
    bad = pd.DataFrame({"contributing_disease_ids": [["T", "Q"]]})
    with pytest.raises(ValueError, match="Forbidden"):
        check({"T"}, {"V"}, {"Q"}, {"V", "Q"}, {"T", "EXTRA"}, bad)


def test_query_dedup_audit_preserves_frozen_seed_policy(api):
    source = pd.DataFrame({
        "disease_id": ["V", "V", "V", "TEST"], "hpo_id": ["A", "A", "B", "C"],
        "frequency_weight": [.5, 1., 0., 1.],
    })
    kept, removed = api["prepare_queries"](source, {"V"})
    assert len(kept) == 2 and len(removed) == 1
    assert removed.source_processed_row.tolist() == [0]
    assert dict(zip(kept.hpo_id, kept.frequency_weight)) == {"A": 1., "B": 0.}
    for value in (-.1, np.nan, 1.2):
        bad = source.copy()
        bad.loc[0, "frequency_weight"] = value
        with pytest.raises(ValueError, match="Malformed"):
            api["prepare_queries"](bad, {"V"})


def test_settings_and_old_result_protection(api):
    config = api["load_config"](SCRIPT.parents[1] / "configs/heat_kernel_experiment.yaml")
    settings = config["heat_kernel_experiment"]
    api["validate_settings"](settings)
    api["validate_output"](settings["outputs_dir"] / "safe", config)
    for name in ("raw", "processed", "graphs"):
        with pytest.raises(ValueError, match="Unsafe"):
            api["validate_output"](config["paths"][name] / "bad", config)
    for name in ("ranking_diagnostics", "background_expansion", "rankings", "cardio_system"):
        with pytest.raises(ValueError, match="Unsafe"):
            api["validate_output"](config["paths"]["outputs"] / name / "bad", config)
    for update in ({"diffusion_times": [1, 1]}, {"rwr_alphas": [1.2]},
                   {"selection_metric": "test_mrr"}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            api["validate_settings"]({**settings, **update})


def test_tiny_real_prediction_freezes_selection_and_is_test_label_invariant(api, tmp_path):
    config = api["load_config"](SCRIPT.parents[1] / "configs/heat_kernel_experiment.yaml")
    config["number_of_folds"] = 1
    config["heat_kernel_experiment"].update({
        "diffusion_times": [1., 2.], "rwr_alphas": [.3, .7], "bootstrap_iterations": 10,
    })
    data, graphs = tmp_path / "data", tmp_path / "graphs"
    config["background_expansion"].update({"data_dir": data, "graphs_dir": graphs})
    fold, graph = data / "fold_0", graphs / "fold_0/expanded"
    (fold / "expanded").mkdir(parents=True)
    graph.mkdir(parents=True)
    tables = {
        fold / "embargo.parquet": pd.DataFrame({"disease_id": ["V", "Q"]}),
        fold / "expanded/allowed_diseases.parquet": pd.DataFrame({"disease_id": ["T"]}),
        fold / "expanded/phenotype_gene_edges.parquet": pd.DataFrame({
            "gene_id": ["1"], "weight": [1.], "contributing_disease_ids": [["T"]],
        }),
        fold / "train_hpo_ic.parquet": pd.DataFrame({"hpo_id": ["HP:1"], "ic": [1.]}),
        graph / "node_map.parquet": pd.DataFrame({
            "node_index": [0, 1, 2], "node_id": ["HP:1", "1", "2"],
            "node_type": ["phenotype", "gene", "gene"],
        }),
    }
    for path, table in tables.items():
        table.to_parquet(path)
    inputs = {"fold_0_historical_nodes": graph / "node_map.parquet"}
    for name, table in {
        "queries": pd.DataFrame({"disease_id": ["V", "Q"], "hpo_id": ["HP:1", "HP:1"],
                                "frequency_weight": [1., 1.]}),
        "candidates": pd.DataFrame({"gene_id": ["1", "2"]}),
        "labels_for_report_only": pd.DataFrame({"disease_id": ["V", "Q"], "gene_id": ["2", "1"]}),
    }.items():
        inputs[name] = tmp_path / f"{name}.parquet"
        table.to_parquet(inputs[name])
    for kind, disease in (("train", "T"), ("val", "V"), ("test", "Q")):
        inputs[f"fold_0_{kind}_diseases.txt"] = tmp_path / f"{kind}.txt"
        inputs[f"fold_0_{kind}_diseases.txt"].write_text(disease)
    transition = csr_matrix([[0., 1., 0.], [.2, 0., .8], [0., 1., 0.]])
    save_npz(graph / "transition_matrix.npz", transition)
    hash_ = api["_sparse_hash"](transition)
    api["write_json"](graph / "graph_qc.json", {"transition_sha256": hash_})
    qc_path = tmp_path / "baseline_qc.json"
    api["write_json"](qc_path, {
        "transition_sha256": hash_, "relation_budget": config["relation_budget"],
        "seed_qc": {"queries": 1, "uniform_seed_fallback_diseases": [],
                    "use_frequency": True, "use_ic": True},
    })
    inputs["fold_0_expanded_rwr_qc"] = qc_path
    logger = logging.getLogger(__name__)
    api["predict"](config, tmp_path / "a", inputs, "contract", logger)
    # Test labels can change without affecting predictions or parameter selection.
    pd.DataFrame({"disease_id": ["V", "Q"], "gene_id": ["2", "9999"]}).to_parquet(
        inputs["labels_for_report_only"],
    )
    api["predict"](config, tmp_path / "b", inputs, "contract", logger)
    for method in ("heat_kernel", "validation_rwr"):
        name = f"fold_0/{method}/rankings.parquet"
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a" / name),
                                      pd.read_parquet(tmp_path / "b" / name))
    a = json.loads((tmp_path / "a/fold_0/selection.json").read_text())
    b = json.loads((tmp_path / "b/fold_0/selection.json").read_text())
    assert a["selected"] == b["selected"] and not a["test_labels_used"]
    api["predict"](config, tmp_path / "a", inputs, "contract", logger)
    with pytest.raises(ValueError, match="Stale"):
        api["predict"](config, tmp_path / "a", inputs, "other", logger)
    # Exercise report generation with synthetic complete and incomplete folds.
    with pytest.raises(ValueError, match="All predictions"):
        api["report"](config, tmp_path / "not_ready", inputs, "contract")
    pd.DataFrame({"disease_id": ["V", "Q"], "gene_id": ["2", "1"]}).to_parquet(
        inputs["labels_for_report_only"],
    )
    inputs["assignments"] = tmp_path / "assignments.parquet"
    pd.DataFrame({"disease_id": ["Q"], "disease_family_id": ["F"]}).to_parquet(inputs["assignments"])
    inputs["fold_0_expanded_rwr_rankings"] = tmp_path / "baseline/rankings.parquet"
    api["write_rankings"](
        inputs["fold_0_expanded_rwr_rankings"], ("Q",), np.array([[1.], [0.]]), ("1", "2"),
    )
    api["report"](config, tmp_path / "a", inputs, "contract")
    result = json.loads((tmp_path / "a/comparison.json").read_text())
    assert set(result["absolute_metrics"]) == {"expanded_rwr", "validation_rwr", "heat_kernel"}
    assert not result["policy"]["test_driven_selection"]
    assert not result["policy"]["default_algorithm_replaced"]
    assert len(pd.read_parquet(tmp_path / "a/per_disease_metrics.parquet")) == 3


def test_independent_poisson_verifier_and_partial_run_rejection(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    functions = runpy.run_path(str(SCRIPT.with_name("verify_heat_kernel_experiment.py")))
    transition = csr_matrix([[0., 1.], [0., 1.]])
    actual = functions["poisson_reference"](transition, np.array([1., 0.]), 4.)
    np.testing.assert_allclose(actual, [np.exp(-4), 1 - np.exp(-4)], atol=1e-14)
    metrics = functions["independent_metrics"]([2, 40], 4)
    assert metrics["mrr"] == .5
    assert metrics["recall_at_20"] == .25
    assert metrics["hit_at_20"] == 1.
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(ValueError, match="Only complete"):
        functions["verify"]({}, tmp_path)
