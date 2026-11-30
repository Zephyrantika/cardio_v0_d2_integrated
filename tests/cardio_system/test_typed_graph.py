"""Synthetic invariants and full-stage smoke tests for typed graph changes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.joint_cycle import RELATIONS
from cardio_mechanism_system.joint_model import JointOperator, sparse_components, sparse_graph_solve
from cardio_mechanism_system.typed_graph import (
    delete_kernel_node, specific_memberships, typed_operator, typed_paths, typed_solve, validate_kernel,
)
from cardio_mechanism_system.typed_graph_cycle import TypedGraphCycle


BUDGET = {
    "phenotype":{"phenotype_is_a_phenotype":.4, "phenotype_associated_with_gene":.6},
    "gene":{"gene_associated_with_phenotype":.15, "gene_interacts_with_gene":.6, "gene_participates_in_pathway":.25},
    "pathway":{"pathway_contains_gene":.7, "pathway_part_of_pathway":.3},
}


def small_graph() -> tuple[pd.DataFrame, dict[str, csr_matrix], pd.DataFrame]:
    nodes = pd.DataFrame(dict(node_index=np.arange(8), node_type=["phenotype"]*2+["gene"]*3+["pathway"]*3,
        node_id=["HP:0000001", "HP:0000002", "10", "20", "30", "R-HSA-1", "R-HSA-2", "R-HSA-3"], node_name=[""]*8))
    def matrix(rows: list[tuple[int, int, float]]) -> csr_matrix:
        return csr_matrix(([v[2] for v in rows], ([v[0] for v in rows], [v[1] for v in rows])), shape=(8, 8))
    hg = matrix([(0, 2, 1.), (1, 3, .5)])
    gp = matrix([(2, 5, .5), (2, 6, .7), (2, 7, .9), (3, 5, .5)])
    graph = dict(hpo_hpo=matrix([(0, 1, 1.), (1, 0, 1.)]), hpo_gene=hg, gene_hpo=hg.T.tocsr(),
        gene_gene=matrix([(2, 3, 1.), (3, 2, 1.)]), gene_pathway=gp, pathway_gene=gp.T.tocsr(),
        pathway_pathway=matrix([(5, 6, 1.), (6, 5, 1.), (6, 7, 1.), (7, 6, 1.)]))
    hierarchy = pd.DataFrame(dict(parent_pathway_id=["R-HSA-1", "R-HSA-2"], child_pathway_id=["R-HSA-2", "R-HSA-3"]))
    return nodes, graph, hierarchy


def test_specific_memberships_remove_transitive_ancestor_and_record_witness() -> None:
    nodes, graph, hierarchy = small_graph()
    result, audit, _ = specific_memberships(nodes, graph["gene_pathway"], hierarchy)
    assert result.nnz==2
    assert result[2, 7]==.9 and result[3, 5]==.5
    assert not result[2, 5] and not result[2, 6]
    removed = audit.loc[~audit.included]
    assert len(removed)==2 and removed.descendant_witnesses.map(len).gt(0).all()
    assert np.array_equal(np.diff(result.indptr)>0, np.diff(graph["gene_pathway"].indptr)>0)


def test_specific_memberships_do_not_remove_unrelated_overlapping_pathways() -> None:
    nodes, graph, _ = small_graph()
    hierarchy = pd.DataFrame(columns=["parent_pathway_id", "child_pathway_id"])
    result, audit, _ = specific_memberships(nodes, graph["gene_pathway"], hierarchy)
    assert (result!=graph["gene_pathway"]).nnz==0
    assert audit.included.all()


def test_specific_memberships_reject_cycles_and_duplicate_hierarchy() -> None:
    nodes, graph, hierarchy = small_graph()
    cycle = pd.concat([hierarchy, pd.DataFrame(dict(parent_pathway_id=["R-HSA-3"], child_pathway_id=["R-HSA-1"]))])
    with pytest.raises(ValueError, match="cycle"):
        specific_memberships(nodes, graph["gene_pathway"], cycle)
    with pytest.raises(ValueError, match="duplicate"):
        specific_memberships(nodes, graph["gene_pathway"], pd.concat([hierarchy, hierarchy.iloc[:1]]))


def test_typed_direction_and_blocked_mass_are_explicit() -> None:
    _, graph, _ = small_graph()
    original, parts = typed_operator(graph, BUDGET, block_feedback=False)
    blocked, blocked_parts = typed_operator(graph, BUDGET, block_feedback=True)
    assert original[2, 0]>0  # HPO state is read by the gene receiver.
    assert original[0, 2]>0 and blocked[0, 2]==0
    assert blocked[2, 0]==original[2, 0]
    assert (original-blocked-parts["hpo_gene"]).nnz==0
    assert not blocked_parts["hpo_gene"].nnz
    assert blocked[4].nnz==0  # Isolates do not get artificial self loops.
    assert np.asarray(blocked.sum(axis=1)).max()<=1+1e-12


def test_typed_solver_matches_hand_solution_and_preserves_all_boundaries() -> None:
    k = csr_matrix([[0., 0, 0], [.5, 0, 0], [0, 1., 0]])
    seeds = np.array([1., 0, 0])
    r = typed_solve(k, seeds, np.zeros(3), continuation=.7)
    assert np.allclose(r.scores, [1., .35, .245])
    assert r.diagnostics["boundary_error"]==0
    assert r.diagnostics["fixed_point_max_residual"]<1e-10
    assert r.diagnostics["graph_energy_objective_claimed"] is False
    batch = typed_solve(k, np.column_stack([seeds, np.array([1., 1., 0.])]), np.zeros(3))
    assert np.allclose(batch.scores[:, 0], r.scores)
    assert np.allclose(batch.scores[:, 1], [.5, .5, .35])


def test_sparse_support_is_computed_during_propagation_not_a_final_cutoff() -> None:
    k = csr_matrix([[0., 0, 0], [.1, 0, 0], [0, 1., 0]])
    r = typed_solve(k, np.array([1., 0, 0]), np.array([0., .08, .001]))
    assert np.array_equal(r.scores, [1., 0, 0])
    assert r.trajectory[2]==0  # No signal passes the inactive intermediate.


def test_typed_solver_is_deterministic_and_agrees_with_C0_at_zero_penalty() -> None:
    _, graph, _ = small_graph()
    op = JointOperator.from_relations(graph, BUDGET)
    seeds = np.r_[1., np.zeros(7)]
    first = typed_solve(op.kernel, seeds, np.zeros(8))
    second = typed_solve(op.kernel, seeds, np.zeros(8))
    original = sparse_graph_solve(op, seeds, np.zeros(8))
    assert np.array_equal(first.scores, second.scores)
    assert np.array_equal(first.scores, original.scores)


@pytest.mark.parametrize("array", [np.eye(2), [[0., 1.1], [0, 0]], [[0., -1.], [0, 0]], [[0., np.nan], [0, 0]]])
def test_invalid_contraction_kernels_are_rejected(array: list[list[float]]) -> None:
    with pytest.raises(ValueError):
        validate_kernel(csr_matrix(array))


def test_deletion_preserves_other_entries_and_cannot_increase_fixed_penalty_state() -> None:
    _, graph, _ = small_graph()
    k, _ = typed_operator(graph, BUDGET, block_feedback=True)
    seeds = np.r_[1., np.zeros(7)]
    original = typed_solve(k, seeds, np.zeros(8))
    changed_k = delete_kernel_node(k, 2)
    changed = typed_solve(changed_k, seeds, np.zeros(8))
    assert changed_k[2].nnz==0 and changed_k[:, 2].nnz==0
    ix = [v for v in range(8) if v!=2]
    assert (changed_k[ix][:, ix]!=k[ix][:, ix]).nnz==0
    assert np.all(changed.scores<=original.scores+1e-10)


def test_paths_obey_receiver_direction_and_edge_limit() -> None:
    k = csr_matrix([[0., 0, 0, 0], [.5, 0, 0, 0], [0, .8, 0, 0], [0, 0, .7, 0]])
    found, audit = typed_paths(k, np.array([1., 0, 0, 0]), [2, 3], continuation=.7, maximum_edges=2)
    assert len(found)==1 and found.iloc[0].node_indices==[0, 1, 2]
    assert found.iloc[0].edge_receiver_weights==[.5, .8]
    assert audit.node_index.tolist()==[3]
    reverse, _ = typed_paths(k.T.tocsr(), np.array([1., 0, 0, 0]), [2], continuation=.7, maximum_edges=3)
    assert reverse.empty


def test_active_components_retain_rejected_sizes_in_audit() -> None:
    nodes, graph, _ = small_graph()
    scores = np.array([1., 0, .5, .4, 0, .2, .1, .1])
    molecular = graph["gene_gene"]+graph["gene_pathway"]+graph["pathway_gene"]+graph["pathway_pathway"]
    accepted, audit = sparse_components(scores, molecular, nodes, minimum_genes=3, maximum_genes=5)
    assert accepted.empty and len(audit)==1 and audit.iloc[0].gene_count==2
    assert audit.iloc[0].reason=="below_minimum_genes"


def synthetic_cycle(tmp_path: Path) -> TypedGraphCycle:
    """Build a tiny local dataset to exercise all production stage interfaces."""
    nh, ng, npw = 24, 8, 3
    size = nh+ng+npw
    ids = [f"HP:{i+1:07d}" for i in range(nh)]+[str(i+10) for i in range(ng)]+[f"R-HSA-{i+1}" for i in range(npw)]
    nodes = pd.DataFrame(dict(node_index=np.arange(size), node_type=["phenotype"]*nh+["gene"]*ng+["pathway"]*npw,
        node_id=ids, node_name=[""]*size))
    def matrix(rows: list[tuple[int, int, float]]) -> csr_matrix:
        return csr_matrix(([r[2] for r in rows], ([r[0] for r in rows], [r[1] for r in rows])), shape=(size, size))
    hg = matrix([(i, nh+i%ng, .5) for i in range(nh)]+[(i, nh+(i+1)%ng, .2) for i in range(nh)])
    gg = matrix([(nh+i, nh+(i+1)%ng, .9) for i in range(ng)])
    gp = matrix([(nh+i, nh+ng+j, .5) for i in range(ng) for j in [0, 1+(i%2)]])
    hh = matrix([(i, (i+1)%nh, 1.) for i in range(nh)])
    pp = matrix([(nh+ng, nh+ng+1, 1.), (nh+ng, nh+ng+2, 1.)])
    relations = dict(hpo_gene=hg, gene_hpo=hg.T.tocsr(), gene_gene=gg+gg.T, gene_pathway=gp,
        pathway_gene=gp.T.tocsr(), hpo_hpo=hh+hh.T, pathway_pathway=pp+pp.T)
    def parquet(name: str, frame: pd.DataFrame) -> None:
        p=tmp_path/name; p.parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(p, index=False)
    parquet("graph/node_map.parquet", nodes)
    for r in RELATIONS:
        save_npz(tmp_path/"graph"/("A_"+r+".npz"), relations[r])
    baseline = dict(relation_budget=BUDGET, modules=dict(top_genes=8, top_pathways=3, minimum_genes=2, maximum_genes=8, resolution=1.))
    # YAML accepts JSON; avoid requiring a separate authoring library here.
    write_json(tmp_path/"baseline.yaml", baseline)
    queries = [dict(name="lipid", hpo_ids=[ids[0]], weights=[1.]), dict(name="lipid_inflammation", hpo_ids=ids[:2], weights=[.5, .5])]
    task = dict(graph="graph", baseline_config="baseline.yaml", reactome="reactome", processed="reference", recovery="recovery", queries=queries)
    write_json(tmp_path/"task.json", task)
    h = pd.DataFrame(dict(parent_pathway_id=[ids[-3]]*2, child_pathway_id=ids[-2:]))
    parquet("reactome/hierarchy.parquet", h)
    source = hg.tocoo()
    lineage = pd.DataFrame(dict(hpo_id=[ids[i] for i in source.row], gene_id=[ids[i] for i in source.col],
        weight=source.data, contributing_disease_ids=[["MONDO:1"] for _ in source.data]))
    parquet("lineage.parquet", lineage)
    for name, diseases in [("allowed", ["MONDO:1"]), ("blocked", ["MONDO:2"]), ("case_blocked", ["MONDO:3"])]:
        parquet(name+".parquet", pd.DataFrame(dict(disease_id=diseases)))
    for qi, q in enumerate(queries):
        groups = ([[ids[2]], [ids[3]], [ids[4]], [ids[5]], [ids[6]], [ids[7]]]
            if qi==0 else [[ids[8],ids[9]],[ids[10],ids[11]],[ids[12],ids[13]],[ids[14],ids[15]],[ids[16],ids[17]],[ids[18],ids[19]]])
        pool = pd.DataFrame(dict(role=["calibration"]*2+["evaluation"]*4, draw=[0,1,0,1,2,3], hpo_ids=groups,
            weights=[[1/len(g)]*len(g) for g in groups]))
        parquet("pools/"+q["name"]+".parquet", pool)
        b = np.zeros(size)
        for hid, w in zip(q["hpo_ids"], q["weights"], strict=True):
            b[ids.index(hid)] = w
        result = sparse_graph_solve(JointOperator.from_relations(relations, BUDGET), b, np.zeros(size))
        parquet("reference/node_scores/"+q["name"]+".parquet", pd.DataFrame(dict(B_C0_score=result.scores)))
    facts = []
    for assay, study in [("LDL_rich", "Emmer2021"), ("goedeke2021", "Goedeke2021")]:
        for j in range(ng):
            facts.append(dict(assay_id=assay, study_id=study, gene_id=str(j+10), effect=float(j),
                binary_defined=True, detected_increase=False, detected_decrease=j in {0,3}))
    parquet("recovery/repaired_facts.parquet", pd.DataFrame(facts))
    parquet("recovery/assay_registry.parquet", pd.DataFrame(dict(assay_id=["LDL_rich", "goedeke2021"],
        study_id=["Emmer2021", "Goedeke2021"], binary_kind=["author", "author"])))
    config = dict(run_id="synthetic", processed="processed", output="output", task_config="task.json", pool_dir="pools",
        lineage="lineage.parquet", allowed="allowed.parquet", blocked="blocked.parquet", case_blocked="case_blocked.parquet",
        seed=18, queries=queries, solver=dict(continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20),
        sparse=dict(calibration_draws=2, positive_gene_quantile=.95, factor=.1), modules=dict(minimum_genes=2, maximum_genes=8),
        nulls=dict(draws=4, batch_size=2), stability=dict(runs_per_mode=2, drop_fraction=.15, edge_noise_sigma=.1, minimum_mean_jaccard=.6, core_frequency=.8),
        explanations=dict(nodes_per_method=2, maximum_edges=6), evaluation=dict(top_k=[10,20,100,500], bootstrap_draws=10))
    write_json(tmp_path/"config.json", config)
    return TypedGraphCycle(tmp_path, tmp_path/"config.json")


def test_complete_small_cycle_through_evaluation_report_and_seal(tmp_path: Path) -> None:
    cycle = synthetic_cycle(tmp_path)
    cycle.complete("freeze", [], synthetic_only=True)
    for action in [cycle.prepare, cycle.calibrate, cycle.predict, cycle.nulls, cycle.stability, cycle.explain, cycle.evaluate]:
        action()
    write_json(cycle.out/"pytest_receipt.json", dict(summary="synthetic stage smoke test; full pytest runs separately"))
    cycle.complete("test", [cycle.out/"pytest_receipt.json"])
    cycle.report()
    cycle.seal()
    cycle.verify()
    decisions = json.loads((cycle.out/"decision.json").read_text(encoding="utf-8"))
    assert decisions["default_changed"] is False and decisions["draft_complete"] is False
    metrics = pd.read_parquet(cycle.proc/"primary_metrics.parquet")
    assert len(metrics)==10 and metrics.measured_genes.eq(8).all()
    predictions = pd.read_parquet(cycle.proc/"gene_scores.parquet")
    assert len(predictions)==2*5*8
    paths = pd.read_parquet(cycle.proc/"explanation_paths.parquet")
    assert len(paths)>0


def test_projected_source_leakage_is_rejected_with_audit(tmp_path: Path) -> None:
    cycle = synthetic_cycle(tmp_path)
    p = tmp_path/"lineage.parquet"
    lineage = pd.read_parquet(p)
    lineage["contributing_disease_ids"] = [
        ["MONDO:2"] if i == 0 else list(value)
        for i, value in enumerate(lineage["contributing_disease_ids"])
    ]
    lineage.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="disease isolation"):
        cycle.prepare()
    audit = pd.read_parquet(cycle.proc/"HPO_gene_evidence_audit.parquet")
    assert audit.embargo_violation.any()
