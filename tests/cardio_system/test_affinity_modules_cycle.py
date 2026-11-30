"""Offline end-to-end module test, complete null reselection and immutable seal."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.affinity_modules import AffinityModulesCycle, METHODS
from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.joint_cycle import relative_hashes
from cardio_mechanism_system.task_evidence import task_boundary
from cardio_mechanism_system.typed_graph import typed_solve


def synthetic_affinity_cycle(tmp_path: Path) -> AffinityModulesCycle:
    specification = importlib.util.spec_from_file_location("affinity_fixture", Path(__file__).with_name("test_seed_recovery.py"))
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification); specification.loader.exec_module(module)
    original = module.synthetic_cycle(tmp_path)
    nodes, _, settings = original.graph()
    settings["modules"] = dict(top_genes=10, top_pathways=2, minimum_genes=1, maximum_genes=12, resolution=1.)
    write_json(tmp_path/"baseline.yaml", settings)
    queries = [dict(name="lipid", hpo_ids=["HP:0003141"], weights=[1.]),
        dict(name="lipid_inflammation", hpo_ids=["HP:0003141", "HP:0011227"], weights=[.5,.5])]
    counts = dict(calibration=3, development=2, evaluation=3)
    config = dict(run_id="offline_affinity", processed="affinity_proc", output="affinity_out", task_config="task.json", seed=10,
        pool_processed="donor", pool_config="pool.json", reference_output="reference", queries=queries, pool_counts=counts, batch_size=2,
        solver=dict(continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20),
        stability=dict(runs_per_mode=2, drop_fraction=.15, edge_noise_sigma=.1, minimum_mean_jaccard=.6, core_frequency=.8),
        explanations=dict(nodes_per_method=1, maximum_edges=6))
    write_json(tmp_path/"affinity.json", config); write_json(tmp_path/"pool.json", dict(queries=queries, pool_counts=counts))
    def parquet(name: str, frame: pd.DataFrame) -> None:
        path = tmp_path/name; path.parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(path, index=False)
    for query in queries:
        value = typed_solve(original.kernel_c0, task_boundary(nodes, query["hpo_ids"], query["weights"]), np.zeros(len(nodes)))
        parquet("donor/potentials/"+query["name"]+"/C0.parquet", pd.DataFrame(dict(score=value.scores, trajectory=value.trajectory)))
    rows = [dict(query=q["name"], role=role, draw=draw, hpo_ids=["HP:0002149"], weights=[1.], semantic_families=[role])
        for q in queries for role, n in counts.items() for draw in range(n)]
    parquet("donor/matched_profiles.parquet", pd.DataFrame(rows))
    parquet("donor/matching_qualification.parquet", pd.DataFrame([dict(query=q["name"], role=role,
        passes_matching=q["name"] != "lipid_inflammation") for q in queries for role in counts]))
    for name in ("semantic_family_audit", "matching_candidates"):
        parquet("donor/"+name+".parquet", pd.DataFrame(dict(provenance=["synthetic_prequalified_roles"])))
    (tmp_path/"reference").mkdir()
    parquet("reference/metrics.parquet", pd.DataFrame(dict(method=["C0"], AP=[.1])))
    write_json(tmp_path/"reference/evaluate_complete.json", dict(outputs=relative_hashes(tmp_path, [tmp_path/"reference/metrics.parquet"])))
    cycle = AffinityModulesCycle(tmp_path, tmp_path/"affinity.json")
    cycle.complete("freeze", [], synthetic_only=True)
    return cycle


def test_offline_affinity_full_cycle_and_resume_with_matching_failure(tmp_path: Path) -> None:
    cycle = synthetic_affinity_cycle(tmp_path)
    cycle.prepare(); cycle.budget(); cycle.predict()
    assert not (cycle.proc/"functional_metrics.parquet").exists()
    cycle.nulls(); cycle.stability(); cycle.explain(); cycle.report(); cycle.seal(); cycle.verify()
    assert pd.read_parquet(cycle.proc/"prediction_equality.parquet").scores_exact.all()
    nulls = pd.read_parquet(cycle.proc/"matched_nulls.parquet")
    assert nulls.loc[nulls.role.eq("evaluation")].shape[0] == 2*2*3
    assert nulls.prediction_shared.all() and nulls.boundary_error.eq(0).all()
    assert set(nulls.method) == set(METHODS)
    tests = pd.read_parquet(cycle.proc/"phenotype_tests.parquet")
    assert len(tests) == 4 and not tests.loc[tests["query"].eq("lipid_inflammation"), "matching_qualified"].any()
    registry = pd.read_parquet(cycle.proc/"module_registry.parquet")
    assert not registry.loc[registry["query"].eq("lipid_inflammation"), "passes_phenotype_gate"].any()
    assert (cycle.out/"unchanged_functional_result_references.json").exists()
    manifest = json.loads((cycle.out/"completion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and not manifest["default_changed"]
    before = (cycle.out/"completion_manifest.json").read_bytes(); cycle.run("all")
    assert before == (cycle.out/"completion_manifest.json").read_bytes()
    (cycle.proc/"modules.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        cycle.verify()
