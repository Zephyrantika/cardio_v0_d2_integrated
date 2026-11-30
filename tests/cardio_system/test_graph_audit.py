"""Synthetic tests for fixed-mass graph masks and evidence-gap classification."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.graph_audit import (
    coverage_ledger, effective_relation_mass, gene_inflows, mask_operator,
    ppi_support_audit, relation_support,
)
from cardio_mechanism_system.graph_audit_cycle import GraphAuditCycle
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve


def nodes():
    return pd.DataFrame(dict(node_index=range(6), node_id=["HP:0000001", "1", "2", "3", "R-HSA-1", "R-HSA-2"],
        node_type=["phenotype", "gene", "gene", "gene", "pathway", "pathway"]))


def operator():
    matrix = np.zeros((6, 6))
    for a, b, weight in [(0, 1, .8), (1, 2, .6), (2, 3, .9), (2, 4, .2), (3, 5, .4), (4, 5, .3)]:
        matrix[a, b] = matrix[b, a] = weight
    return JointOperator.from_affinity(csr_matrix(matrix))


def test_disjoint_supports_reconstruct_every_original_kernel_entry():
    op = operator()
    supports = relation_support(nodes(), op.kernel)
    total = sum(supports.values())
    assert total.nnz == op.kernel.nnz
    assert np.all(total.data==1)
    assert (op.kernel-op.kernel.multiply(total)).nnz == 0


def test_mask_does_not_redistribute_lost_mass_to_other_edges():
    op = operator()
    support = relation_support(nodes(), op.kernel)["PPI"]
    masked = mask_operator(op, support)
    assert masked.kernel[1, 2] == 0
    assert masked.kernel[1, 0] == op.kernel[1, 0]
    assert masked.kernel[2, 4] == op.kernel[2, 4]
    assert np.asarray(masked.kernel.sum(axis=1)).max()<=1+1e-12
    np.testing.assert_array_equal(masked.degrees, op.degrees)
    assert (masked.affinity-masked.affinity.T).nnz == 0


def test_masked_solver_converges_deterministically_on_substochastic_kernel():
    op = operator()
    masked = mask_operator(op, relation_support(nodes(), op.kernel)["PPI"])
    boundary = np.array([.5, 0, 0, 0, .5, 0])
    first = sparse_graph_solve(masked, boundary, np.zeros(6))
    second = sparse_graph_solve(masked, boundary, np.zeros(6))
    np.testing.assert_array_equal(first.scores, second.scores)
    assert first.diagnostics["boundary_error"]==0
    assert first.diagnostics["fixed_point_max_residual"]<1e-10


def test_nonbinary_or_asymmetric_masks_are_rejected():
    bad = csr_matrix(([1.], ([1], [2])), shape=(6, 6))
    with pytest.raises(ValueError, match="binary symmetric"):
        mask_operator(operator(), bad)
    with pytest.raises(ValueError, match="binary symmetric"):
        mask_operator(operator(), (bad+bad.T)*.5)


def test_actual_mass_and_inflow_reconstruction_use_same_current_operator():
    op = operator()
    mass = effective_relation_mass(op, nodes())
    np.testing.assert_allclose(mass.total_mass, 1.)
    assert mass.loc[1, "PPI_mass"] == pytest.approx(.6/1.4)
    b = np.array([.5, 0, 0, 0, .5, 0])
    result = sparse_graph_solve(op, b, np.zeros(6))
    inflow = gene_inflows(op, nodes(), result.scores, continuation=.7)
    assert inflow.reconstruction_error.abs().max()<1e-10
    assert inflow.loc[inflow.gene_id.eq("2"), "pathway_inflow"].item()>0


def test_gap_ledger_distinguishes_curation_exclusion_and_unrelated_membership():
    n = nodes()
    features = pd.DataFrame(dict(gene_id=["1", "2", "3"], expression_percentile_HuH7=[.5, np.nan, .2]))
    relations = {"gene_hpo":csr_matrix(([1.], ([1], [0])), shape=(6, 6)),
        "gene_pathway":csr_matrix(([1.], ([1], [4])), shape=(6, 6))}
    raw = pd.DataFrame(dict(gene_id=["1", "2", None], pathway_id=["R-HSA-1", "excluded", "R-HSA-2"],
        species=["Homo sapiens"]*3, decision=["included", "excluded_pathway_size", "unknown_id"]))
    task = pd.DataFrame(dict(pathway_id=["R-HSA-2"], gene_id=["3"], used=[False]))
    ledger, audit = coverage_ledger(features, n, relations, raw, task)
    assert len(ledger)==3 and len(audit)==3
    assert ledger.curation_gap.tolist()==["retained_other_process_only", "raw_annotations_without_retained_pathway", "no_resolved_human_Reactome_annotation"]
    assert ledger.expression_unknown.tolist()==[False, True, False]
    assert not audit.iloc[2].classification_use


def test_PPI_audit_keeps_channel_absence_distinct_from_false_edge_labels():
    ppi = csr_matrix(([.8, .8, .9, .9], ([1, 2, 2, 3], [2, 1, 3, 2])), shape=(6, 6))
    edges = pd.DataFrame(dict(gene_a=["1", "2", "1"], gene_b=["2", "3", "3"],
        weight=[.8, .9, .5], experiments=[0, 800, 0], experiments_transferred=[700, 0, 0]))
    audit, support, summary = ppi_support_audit(edges, nodes(), ppi)
    assert len(audit)==3 and audit.in_default_graph.sum()==2
    assert summary["without_nontransferred_experiments"]==1
    assert support.nnz==2 and support[1, 2]==1
    assert not audit.noise_label_assigned.any()
    assert not summary["false_edge_fraction_identified"]


def test_PPI_source_mismatch_fails_instead_of_silently_masking_unmapped_edges():
    edges = pd.DataFrame(dict(gene_a=["1"], gene_b=["2"], weight=[.8], experiments=[0], experiments_transferred=[0]))
    ppi = csr_matrix(([.9, .9], ([1, 2], [2, 1])), shape=(6, 6))
    with pytest.raises(ValueError, match="reproduce"):
        ppi_support_audit(edges, nodes(), ppi)


def test_stage_integrity_rejects_changed_inputs_and_raw_outputs(tmp_path):
    task = tmp_path/"task.json"
    task.write_text("{}", encoding="utf-8")
    config = tmp_path/"config.json"
    config.write_text(json.dumps(dict(task_config="task.json", processed="data/processed/run", output="outputs/run")), encoding="utf-8")
    cycle = GraphAuditCycle(tmp_path, config)
    cycle.input(task)
    output = cycle.save("test", pd.DataFrame(dict(gene_id=["1"])))
    cycle.count("mapping", 2, 1, 1)
    cycle.complete("prepare", [output])
    assert cycle.done("prepare")
    task.write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        cycle.done("prepare")
    config.write_text(json.dumps(dict(task_config="task.json", processed="data/raw/forbidden", output="outputs/run")), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe"):
        GraphAuditCycle(tmp_path, config)
