"""Synthetic evidence-channel, sparse-graph and outcome-isolation tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz
import yaml

from cardio_mechanism_system.integrated import fit_integrated
from cardio_mechanism_system.joint_cycle import RELATIONS
from cardio_mechanism_system.network_evidence import (
    METHODS, canonical_evidence, evidence_variants, graph_coverage, molecular_matrix,
)
from cardio_mechanism_system.network_evidence_cycle import NetworkEvidenceCycle


def catalog():
    return pd.DataFrame(dict(gene_id=["1", "2", "3", "4"], gene_symbol=list("ABCD"), type_of_gene=["protein-coding"]*4))


def mapping():
    return pd.DataFrame(dict(original_gene_id=["9"], gene_id=["2"], retained=[True]))


def source():
    return pd.DataFrame(dict(gene_a=["1", "9", "2", "3", "4", "99"], gene_b=["2", "1", "3", "4", "4", "1"],
        experiments=[900, 800, 500, 0, 999, 999], experiments_transferred=[0, 0, 0, 999, 0, 0],
        combined_score=[800, 800, 600, 900, 999, 999], weight=[.8, .8, .6, .9, .999, .999]))


def nodes():
    return pd.DataFrame(dict(node_index=np.arange(6), node_id=["HP:0000001", "1", "2", "3", "4", "R-HSA-1"],
        node_type=["phenotype", "gene", "gene", "gene", "gene", "pathway"]))


def test_canonical_channels_keep_every_row_history_and_max_not_sum():
    edges, audit = canonical_evidence(source(), catalog(), mapping())
    assert len(audit) == 6 and audit.processed_source_row.tolist() == list(range(6))
    assert len(edges) == 3
    assert audit.reason.tolist()[-2:] == ["canonical_self_edge", "unresolved_or_outside_catalog"]
    edge = edges.loc[edges.gene_a.eq("1")&edges.gene_b.eq("2")].iloc[0]
    assert edge.experiments == 900 and edge.weight == .8 and edge.source_records == 2
    assert audit.collapsed_duplicate.sum() == 1


def test_transferred_experiment_cannot_qualify_and_novel_edges_do_not_boost_old_edges():
    n = nodes()
    edges, _ = canonical_evidence(source(), catalog(), mapping())
    baseline = molecular_matrix(edges.loc[edges.combined_score.ge(700)], n, weight_column="weight")
    variants, audit = evidence_variants(edges, n, baseline, high=700, medium=400)
    assert variants[METHODS[1]].nnz == 2
    assert variants[METHODS[1]][1, 2] == .9
    assert variants[METHODS[1]][3, 4] == 0
    assert variants[METHODS[2]][1, 2] == .8
    assert variants[METHODS[2]][2, 3] == .5
    assert variants[METHODS[2]][3, 4] == .9
    assert audit.G2_new_pair.sum() == 1
    for matrix in variants.values():
        assert matrix.shape == (6, 6) and not (matrix-matrix.T).nnz and not matrix.diagonal().any()


@pytest.mark.parametrize("column,value", [("experiments", -1), ("weight", np.inf), ("combined_score", "bad")])
def test_bad_channel_records_are_quarantined(column, value):
    s = source().astype({column:object})
    s.loc[0, column] = value
    _, audit = canonical_evidence(s, catalog(), mapping())
    assert len(audit) == len(s) and audit.loc[0, "reason"] == "invalid_channel_value"


def test_graph_coverage_retains_isolates_and_uses_all_relations():
    n = nodes()
    graph = {r:csr_matrix((6, 6)) for r in RELATIONS}
    graph["gene_pathway"] = csr_matrix(([1.], ([1], [5])), shape=(6, 6))
    graph["pathway_gene"] = graph["gene_pathway"].T.tocsr()
    frame, qc = graph_coverage(graph, n, catalog())
    assert len(frame) == 4 and qc["isolated_protein_coding"] == 3
    assert not frame.loc[frame.gene_id.eq("1"), "isolated"].item()
    assert qc["PPI_genes"] == 0


def test_missing_or_duplicate_sparse_endpoints_fail_closed():
    edges, _ = canonical_evidence(source(), catalog(), mapping())
    with pytest.raises(ValueError, match="Unique"):
        molecular_matrix(pd.concat([edges, edges.iloc[:1]]), nodes(), weight_column="weight")
    edges.loc[0, "gene_a"] = "999"
    with pytest.raises(ValueError, match="Missing"):
        molecular_matrix(edges, nodes(), weight_column="weight")


def test_prepare_predict_never_reads_functional_data_and_reproduces_baseline(tmp_path: Path):
    n = nodes()
    edge, _ = canonical_evidence(source(), catalog(), mapping())
    # Only retain source pairs without self/unknown records; the original
    # background uses the exact combined>=700 rule.
    graph = {r:csr_matrix((6, 6)) for r in RELATIONS}
    graph["gene_gene"] = molecular_matrix(edge.loc[edge.combined_score.ge(700)], n, weight_column="weight")
    graph["hpo_gene"] = csr_matrix(([1.], ([0], [1])), shape=(6, 6))
    graph["gene_hpo"] = graph["hpo_gene"].T.tocsr()
    for folder in ["graph", "old/potentials/lipid"]:
        (tmp_path/folder).mkdir(parents=True)
    n.to_parquet(tmp_path/"graph/node_map.parquet", index=False)
    for relation, matrix in graph.items():
        save_npz(tmp_path/"graph"/("A_"+relation+".npz"), matrix)
    catalog().to_parquet(tmp_path/"catalog.parquet", index=False)
    mapping().to_parquet(tmp_path/"mapping.parquet", index=False)
    source().to_parquet(tmp_path/"source.parquet", index=False)
    budget = {"phenotype":{"phenotype_is_a_phenotype":.4, "phenotype_associated_with_gene":.6},
        "gene":{"gene_associated_with_phenotype":.15, "gene_interacts_with_gene":.6, "gene_participates_in_pathway":.25},
        "pathway":{"pathway_contains_gene":.7, "pathway_part_of_pathway":.3}}
    modules = dict(top_genes=4, top_pathways=1, minimum_genes=1, maximum_genes=5, resolution=1.)
    solver = dict(continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20)
    seeds = np.array([1., 0, 0, 0, 0, 0])
    reference = fit_integrated(graph, n, seeds, budget, modules, solver, seed=4)
    pd.DataFrame(dict(node_index=n.node_index, score=reference.result.scores,
        trajectory_support=reference.result.trajectory_support)).to_parquet(tmp_path/"old/potentials/lipid/C0_clamped_Leiden.parquet", index=False)
    reference.modules.assign(query="lipid", method="C0_clamped_Leiden").to_parquet(tmp_path/"old/base_modules.parquet", index=False)
    (tmp_path/"baseline.yaml").write_text(yaml.safe_dump(dict(relation_budget=budget, modules=modules)), encoding="utf-8")
    integrated = dict(baseline_config="baseline.yaml", processed="old", seed=4, solver=solver,
        queries=[dict(name="lipid", hpo_ids=["HP:0000001"], weights=[1.])])
    (tmp_path/"integrated.json").write_text(json.dumps(integrated), encoding="utf-8")
    config = dict(processed="proc", output="out", graph_output="new_graph", graph="graph", catalog="catalog.parquet",
        mapping="mapping.parquet", string400="source.parquet", experimental_high=700, experimental_medium=400,
        integrated_config="integrated.json")
    (tmp_path/"config.json").write_text(json.dumps(config), encoding="utf-8")
    cycle = NetworkEvidenceCycle(tmp_path, tmp_path/"config.json")
    original_read = cycle.read
    def guarded(name):
        assert not any(word in str(name) for word in ["functional", "assay", "historical_facts", "repaired_facts"])
        return original_read(name)
    cycle.read = guarded
    cycle.prepare()
    cycle.predict()
    ranks = pd.read_parquet(cycle.proc/"gene_rankings.parquet")
    assert len(ranks) == 12 and ranks.groupby("method").gene_id.nunique().eq(4).all()
    check = pd.read_parquet(cycle.proc/"baseline_reproduction.parquet")
    assert check.scores_exact.all() and check.module_order_and_members_exact.all()
    assert (cycle.out/"predictions_frozen.json").is_file()


def test_single_endpoint_gain_or_coverage_alone_cannot_pass_gate(tmp_path: Path):
    path = tmp_path/"config.json"
    path.write_text(json.dumps(dict(processed="proc", output="out", graph_output="graphs")), encoding="utf-8")
    cycle = NetworkEvidenceCycle(tmp_path, path)
    records = []
    for assay, direction in [("LDL_rich", "any"), ("goedeke2021", "decrease")]:
        for method in METHODS:
            records.append(dict(query="lipid", universe="historical_full", assay=assay, direction=direction,
                method=method, AP=.1 if method == METHODS[0] else .2 if assay == "LDL_rich" else .09,
                top500_hits=9))
    cycle.save("functional_metrics", pd.DataFrame(records))
    cycle.save("paired_bootstrap", pd.DataFrame([dict(assay="LDL_rich", arm=m, difference_ci_low=.01) for m in METHODS[1:]]))
    cycle.decide()
    result = json.loads((cycle.out/"decision.json").read_text(encoding="utf-8"))
    assert not result["qualification_passed"] and not result["default_changed"]
