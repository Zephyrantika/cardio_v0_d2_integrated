"""Small synthetic isolation, matching and diagnostic-cycle checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.context_effect import complete_metrics
from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.joint_cycle import RELATIONS
from cardio_mechanism_system.joint_model import JointOperator
from cardio_mechanism_system.seed_recovery import evaluation_indices, matched_seed_sets, receiving_ppi, split_hits
from cardio_mechanism_system.seed_recovery_cycle import SeedRecoveryCycle
from cardio_mechanism_system.typed_graph import typed_solve


def matching_features() -> pd.DataFrame:
    return pd.DataFrame(dict(gene_id=[str(i) for i in range(1, 13)], type_of_gene=["protein-coding"]*12,
        PPI_degree=[2]*12, molecular_degree=[3]*12, graph_isolated=[False]*12,
        expression_percentile_HuH7=np.linspace(.3, .7, 12)))


def test_nested_split_retains_every_hit_without_overlap_and_is_deterministic() -> None:
    args = dict(fractions=[.2, .5], repeats=3, seed=17)
    genes = [str(i) for i in range(1, 21)]
    a, b = split_hits(genes, **args), split_hits(list(reversed(genes)), **args)
    pd.testing.assert_frame_equal(a, b)
    for repeat in range(3):
        p = a.loc[a.repeat.eq(repeat)]
        little = set(p.loc[p.fraction.eq(.2)&p.role.eq("diagnostic_seed"), "gene_id"])
        big = set(p.loc[p.fraction.eq(.5)&p.role.eq("diagnostic_seed"), "gene_id"])
        assert len(little) == 4 and len(big) == 10 and little <= big
        for _, group in p.groupby("fraction"):
            assert set(group.gene_id) == set(genes) and not group.gene_id.duplicated().any()


@pytest.mark.parametrize("genes,fractions", [(["1", "1", "2"], [.2]), (["1", "2", "3"], [1.]), (["1", "2"], [.2])])
def test_invalid_splits_are_rejected(genes: list[str], fractions: list[float]) -> None:
    with pytest.raises(ValueError):
        split_hits(genes, fractions=fractions, repeats=2, seed=1)


def test_controls_never_include_hidden_hits_or_duplicate_seeds() -> None:
    f = matching_features()
    result = matched_seed_sets(f, ["1", "2"], {"1", "2", "3", "4"}, draws=5, pool_size=4, seed=5)
    repeat = matched_seed_sets(f, ["1", "2"], {"1", "2", "3", "4"}, draws=5, pool_size=4, seed=5)
    pd.testing.assert_frame_equal(result, repeat)
    assert not set(result.control_gene)&{"1", "2", "3", "4"}
    assert result.groupby("draw").control_gene.nunique().eq(2).all()
    assert result.exact_stratum.all()


def test_missing_expression_and_isolation_cannot_be_silently_relaxed() -> None:
    f = matching_features()
    f.loc[f.gene_id.eq("1"), "expression_percentile_HuH7"] = np.nan
    with pytest.raises(ValueError, match="No exact-stratum"):
        matched_seed_sets(f, ["1"], {"1", "2", "3"}, draws=2, pool_size=3, seed=0)
    f.loc[f.gene_id.eq("5"), "expression_percentile_HuH7"] = np.nan
    result = matched_seed_sets(f, ["1"], {"1", "2", "3"}, draws=2, pool_size=3, seed=0)
    assert set(result.control_gene) == {"5"}
    f.loc[f.gene_id.eq("1"), "graph_isolated"] = True
    with pytest.raises(ValueError, match="No exact-stratum"):
        matched_seed_sets(f, ["1"], {"1", "2", "3"}, draws=2, pool_size=3, seed=0)


def test_common_evaluation_excludes_both_inputs_and_keeps_hidden_hits() -> None:
    genes = np.array(["1", "2", "3", "4", "5"])
    y = np.array([True, True, False, False, False])
    ix = evaluation_indices(genes, y, ["1"], ["3"])
    assert genes[ix].tolist() == ["2", "4", "5"]
    with pytest.raises(ValueError):
        evaluation_indices(genes, y, ["1"], ["2"])


def test_no_selfloop_or_signal_is_invented_for_isolates() -> None:
    p = receiving_ppi(csr_matrix([[0., .8, 0], [.8, 0, 0], [0, 0, 0]]))
    assert np.allclose(np.asarray(p.sum(axis=1)).ravel(), [1, 1, 0])
    result = typed_solve(p, np.array([1., 0, 0]), np.zeros(3))
    assert np.allclose(result.scores, [1, .7, 0])
    with pytest.raises(ValueError):
        receiving_ppi(csr_matrix([[0, 1.], [0, 0]]))


def test_zero_scores_keep_full_universe_and_tie_expectation() -> None:
    result = complete_metrics(np.array(["1", "2", "3", "4"]), np.array([1, 0, 0, 1]),
        np.zeros(4), top_k=[1, 2, 500])
    assert result["measured_genes"] == 4 and result["AP"] == .5
    assert result["top2_tie_expected_hits"] == 1.


def synthetic_cycle(tmp_path: Path) -> SeedRecoveryCycle:
    nh, ng, npw = 4, 12, 2
    size = nh+ng+npw
    hpos = ["HP:0003141", "HP:0002149", "HP:0011227", "HP:0000001"]
    genes = [str(i) for i in range(1, ng+1)]
    nodes = pd.DataFrame(dict(node_index=range(size), node_type=["phenotype"]*nh+["gene"]*ng+["pathway"]*npw,
        node_id=hpos+genes+["R-HSA-1", "R-HSA-2"], node_name=[""]*size))
    def matrix(rows: list[tuple[int, int]]) -> csr_matrix:
        return csr_matrix((np.ones(len(rows)), ([r[0] for r in rows], [r[1] for r in rows])), shape=(size, size))
    hg = matrix([(i, nh+i) for i in range(nh)])
    gg = matrix([(nh+i, nh+(i+1)%ng) for i in range(ng)])
    gp = matrix([(nh+i, nh+ng+i%2) for i in range(ng)])
    hh = matrix([(0, 1), (1, 2), (2, 3)])
    pp = matrix([(nh+ng, nh+ng+1)])
    relations = dict(hpo_gene=hg, gene_hpo=hg.T.tocsr(), gene_gene=(gg+gg.T).tocsr(),
        gene_pathway=gp, pathway_gene=gp.T.tocsr(), hpo_hpo=(hh+hh.T).tocsr(), pathway_pathway=(pp+pp.T).tocsr())
    def parquet(path: str, frame: pd.DataFrame) -> None:
        p = tmp_path/path; p.parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(p, index=False)
    parquet("graph/node_map.parquet", nodes)
    for relation in RELATIONS:
        save_npz(tmp_path/"graph"/("A_"+relation+".npz"), relations[relation])
    budget = dict(phenotype=dict(phenotype_is_a_phenotype=.4, phenotype_associated_with_gene=.6),
        gene=dict(gene_associated_with_phenotype=.15, gene_interacts_with_gene=.6, gene_participates_in_pathway=.25),
        pathway=dict(pathway_contains_gene=.7, pathway_part_of_pathway=.3))
    write_json(tmp_path/"baseline.yaml", dict(relation_budget=budget))
    task = dict(graph="graph", baseline_config="baseline.yaml", features="features.parquet", processed="task", recovery="recovery")
    write_json(tmp_path/"task.json", task)
    f = matching_features(); f["gene_symbol"] = ["G"+g for g in genes]; f["expression_percentile_HepG2"] = f.expression_percentile_HuH7
    parquet("features.parquet", f)
    b = np.r_[1., np.zeros(size-1)]
    k = JointOperator.from_relations(relations, budget).kernel
    reference = typed_solve(k, b, np.zeros(size)).scores
    parquet("typed/potentials/lipid/C0.parquet", pd.DataFrame(dict(node_index=range(size), score=reference)))
    lineage = pd.DataFrame(dict(hpo_id=hpos, gene_id=genes[:nh], contributing_disease_ids=[["MONDO:1"]]*nh))
    parquet("lineage.parquet", lineage)
    parquet("historical.parquet", pd.DataFrame(dict(gene_id=genes, eligible_L2G_source_lipid=[False]*ng,
        direct_RNA_target_GSE229650=[False]*ng)))
    parquet("programs.parquet", pd.DataFrame(dict(gene_id=["1", "2"], evaluable=[True, True], culture_condition_verified=[True, False])))
    parquet("task/task_evidence.parquet", pd.DataFrame(dict(gene_id=["1", "2"], used=[True, True])))
    facts = []
    for assay in ["LDL_rich", "goedeke2021"]:
        for i, gene in enumerate(genes):
            facts.append(dict(gene_id=gene, assay_id=assay, study_id=assay, detected_increase=False,
                detected_decrease=i < 4, binary_defined=True))
    parquet("recovery/repaired_facts.parquet", pd.DataFrame(facts))
    config = dict(run_id="synthetic", processed="proc", output="out", task_config="task.json", typed_processed="typed",
        lineage="lineage.parquet", programs="programs.parquet", historical_ledger="historical.parquet", seed=1,
        endpoints=[dict(assay="LDL_rich", direction="any"), dict(assay="goedeke2021", direction="decrease")],
        split=dict(fractions=[.2, .5], repeats=2), matching=dict(draws=3, pool_size=4, batch_size=2),
        solver=dict(continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20),
        evaluation=dict(top_k=[10, 20, 100, 500]))
    write_json(tmp_path/"config.json", config)
    return SeedRecoveryCycle(tmp_path, tmp_path/"config.json")


def test_complete_offline_diagnostic_cycle_and_tamper_rejection(tmp_path: Path) -> None:
    cycle = synthetic_cycle(tmp_path)
    cycle.complete("freeze", [], synthetic_only=True)
    cycle.ledger(); cycle.trials(); cycle.summarize()
    write_json(cycle.out/"pytest_receipt.json", dict(summary="smoke; full pytest runs separately"))
    cycle.complete("test", [cycle.out/"pytest_receipt.json"])
    cycle.report(); cycle.seal(); cycle.verify()
    a = pd.read_parquet(cycle.proc/"absolute_metrics.parquet")
    assert len(a) == 2*2*2*5
    assert a.assay_hits.isin([2, 3]).all()
    assert a.measured_genes.isin([10, 11]).all()
    p = pd.read_parquet(cycle.proc/"paired_control_metrics.parquet")
    h = p.loc[p.method.eq("HPO_C0")].pivot(index=["assay", "fraction", "repeat", "draw"], columns="source", values="AP")
    assert np.array_equal(h.known, h.matched_control)
    l = pd.read_parquet(cycle.proc/"gene_evidence_ledger.parquet")
    assert len(l) == 12 and not l.unlabelled_is_negative.any()
    assert not l.HPO_association_direct_experiment_resolved.any()
    d = json.loads((cycle.out/"diagnostic_decision.json").read_text(encoding="utf-8"))
    assert d["default_changed"] is False and d["formal_phenotype_model_performance"] is False
    (cycle.out/"report_zh.md").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        cycle.verify()


def test_seed_solver_preserves_inputs_and_does_not_use_hidden_labels(tmp_path: Path) -> None:
    cycle = synthetic_cycle(tmp_path)
    b = cycle.seed_boundary(["1"])
    scores, _ = cycle.predict_seeds(b[:, None])
    assert b[cycle.lookup["1"]] == 1 and b[cycle.lookup["2"]] == 0
    assert scores["C0_clamped"][cycle.lookup["1"], 0] == 1.
    assert scores["PPI_neighbor"][cycle.lookup["2"], 0] > 0
    assert np.array_equal(scores["HPO_C0"][:, 0], cycle.hpo_scores)
    with pytest.raises(ValueError):
        cycle.seed_boundary(["missing"])
