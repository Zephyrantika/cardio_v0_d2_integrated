"""Offline integration of calibration, full-null reselection and immutable seal."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.node_calibrated_modules import NodeCalibratedCycle
from cardio_mechanism_system.task_evidence import task_boundary
from cardio_mechanism_system.typed_graph import typed_solve


def test_offline_node_calibrated_full_cycle_and_tamper_rejection(tmp_path: Path) -> None:
    specification = importlib.util.spec_from_file_location("node_synthetic_fixture", Path(__file__).with_name("test_seed_recovery.py"))
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    original = module.synthetic_cycle(tmp_path)
    nodes, relations, settings = original.graph()
    settings["modules"] = dict(top_genes=10, top_pathways=2, minimum_genes=1, maximum_genes=12, resolution=1.)
    write_json(tmp_path/"baseline.yaml", settings)

    def parquet(name: str, frame: pd.DataFrame) -> None:
        p = tmp_path/name
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)

    queries = [dict(name="lipid", hpo_ids=["HP:0003141"], weights=[1.]),
        dict(name="lipid_inflammation", hpo_ids=["HP:0003141", "HP:0011227"], weights=[.5, .5])]
    task = json.loads((tmp_path/"task.json").read_text(encoding="utf-8"))
    task["queries"] = queries
    write_json(tmp_path/"task.json", task)
    for query in queries:
        value = typed_solve(original.kernel_c0, task_boundary(nodes, query["hpo_ids"], query["weights"]), np.zeros(len(nodes)))
        parquet("task/node_scores/"+query["name"]+".parquet", pd.DataFrame(dict(B_C0_score=value.scores)))
    facts = pd.read_parquet(tmp_path/"recovery/repaired_facts.parquet")
    facts["effect"] = np.arange(len(facts), dtype=float)
    additional = facts.loc[facts.assay_id.eq("LDL_rich")].copy()
    additional["assay_id"], additional["study_id"], additional["binary_defined"] = "rna", "Hamilton2023", False
    facts = pd.concat([facts, additional], ignore_index=True)
    parquet("recovery/repaired_facts.parquet", facts)
    parquet("recovery/assay_registry.parquet", pd.DataFrame([
        dict(assay_id=a, study_id=s, binary_kind=b) for a, s, b in
        [("LDL_rich", "LDL_rich", "author"), ("goedeke2021", "goedeke2021", "author"), ("rna", "Hamilton2023", "none")]]))
    config = dict(run_id="offline_node", processed="node_proc", output="node_out", task_config="task.json", seed=10,
        queries=queries, pool_counts=dict(calibration=3, development=2, evaluation=3), batch_size=2,
        penalty=dict(quantile=.95, factor=.1),
        solver=dict(continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20),
        modules=dict(minimum_genes=1, maximum_genes=12),
        stability=dict(runs_per_mode=2, drop_fraction=.15, edge_noise_sigma=.1, minimum_mean_jaccard=.6, core_frequency=.8),
        explanations=dict(nodes_per_method=1, maximum_edges=3), evaluation=dict(top_k=[10,20,100,500], bootstrap_draws=5))
    write_json(tmp_path/"node.json", config)
    cycle = NodeCalibratedCycle(tmp_path, tmp_path/"node.json")
    cycle.complete("freeze", [], synthetic_only=True)
    rows = []
    for q in queries:
        for role, count in config["pool_counts"].items():
            for draw in range(count):
                # The semantic source-pool qualification is unit-tested separately;
                # this graph fixture tests all downstream stages without downloads.
                rows.append(dict(query=q["name"], role=role, draw=draw,
                    hpo_ids=["HP:0002149"], weights=[1.], semantic_families=[role]))
    profiles = cycle.save("matched_profiles", pd.DataFrame(rows))
    qualification = cycle.save("matching_qualification", pd.DataFrame([
        dict(query=q["name"], role=role, passes_matching=True) for q in queries for role in config["pool_counts"]]))
    cycle.complete("prepare", [profiles, qualification], synthetic_prequalified_roles=True)
    cycle.calibrate(); cycle.budget(); cycle.predict()
    assert (cycle.out/"predictions_frozen.json").exists()
    assert not (cycle.proc/"functional_metrics.parquet").exists()
    cycle.nulls(); cycle.stability(); cycle.explain(); cycle.evaluate(); cycle.report(); cycle.seal(); cycle.verify()
    nulls = pd.read_parquet(cycle.proc/"matched_nulls.parquet")
    assert nulls.loc[nulls.role.eq("evaluation")].shape[0] == 2*2*3
    assert nulls.groupby(["query", "method", "role"]).draw.nunique().min() == 2
    diagnostics = pd.read_parquet(cycle.proc/"solver_diagnostics.parquet")
    assert diagnostics.converged.all() and diagnostics.boundary_error.eq(0).all()
    assert diagnostics.fixed_point_max_residual.le(1e-10).all()
    assert len(pd.read_parquet(cycle.proc/"functional_metrics.parquet")) == 2*2*2*2*3
    assert len(pd.read_parquet(cycle.proc/"continuous_metrics.parquet")) == 2*2*2
    manifest = json.loads((cycle.out/"completion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and not manifest["default_changed"]
    (cycle.proc/"gene_scores.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        cycle.verify()
