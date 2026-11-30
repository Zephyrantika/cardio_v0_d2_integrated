"""Finite graph trials keep exact baselines, candidate sets, and frozen inputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.next_delivery import relative_files
from cardio_mechanism_system.shared_supervision import query_metrics
from cardio_mechanism_system.shared_supervision_transfer import preserve_historical_scores
from cardio_mechanism_system.typed_graph import typed_operator, typed_solve
from cardio_mechanism_system.typed_graph_trial import (
    TypedGraphTrial, candidate_identity, matrix_identity, normalized_gene_scores, paired_family_interval,
)


BUDGET = dict(phenotype={"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
    gene={"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6, "gene_participates_in_pathway": .25},
    pathway={"pathway_contains_gene": .7, "pathway_part_of_pathway": .3})


def tiny_relations(extra: bool = False) -> dict[str, csr_matrix]:
    result = {key: csr_matrix((4, 4)) for key in
        ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")}
    result["hpo_gene"] = csr_matrix(([1., .2] if extra else [1.], ([0, 0] if extra else [0], [1, 2] if extra else [1])), shape=(4, 4))
    result["gene_hpo"] = result["hpo_gene"].T.tocsr()
    result["gene_gene"] = csr_matrix(([1., 1.], ([1, 2], [2, 1])), shape=(4, 4))
    return result


def test_receiving_solver_keeps_boundary_and_isolated_zero() -> None:
    relations = tiny_relations()
    operator = JointOperator.from_relations(relations, BUDGET)
    kernel, _ = typed_operator(relations, BUDGET, block_feedback=False)
    assert matrix_identity(kernel) != matrix_identity(operator.kernel)
    seeds = np.asarray([[1., 1.], [0., 0.], [0., 0.], [0., 0.]])
    result = typed_solve(kernel, seeds, np.zeros(4))
    np.testing.assert_array_equal(result.scores[0], [1., 1.])
    np.testing.assert_array_equal(result.scores[3], [0., 0.])
    assert result.diagnostics["boundary_error"] == 0
    assert result.diagnostics["fixed_point_max_residual"] <= 1e-10
    np.testing.assert_array_equal(result.scores, typed_solve(kernel, seeds, np.zeros(4)).scores)


def test_exact_normalization_and_identity_bind_candidate_order() -> None:
    values = np.asarray([[0., 2.], [0., 4.]])
    np.testing.assert_array_equal(normalized_gene_scores(values), [[0., .5], [0., 1.]])
    assert candidate_identity(np.asarray(["1", "2"])) != candidate_identity(np.asarray(["2", "1"]))
    with pytest.raises(ValueError):
        normalized_gene_scores(np.asarray([[-1.]]))


def test_family_bootstrap_is_deterministic_and_paired() -> None:
    effects = pd.DataFrame(dict(disease_id=["d1", "d2", "d3"], family_id=["f1", "f1", "f2"], delta=[.1, .1, .1]))
    first = paired_family_interval(effects, seed=11, draws=30)
    assert first == paired_family_interval(effects, seed=11, draws=30)
    assert first["family_groups"] == 2 and first["ci_low"] > 0
    assert first["descriptive_only"] and not first["multiplicity_corrected"]
    with pytest.raises(ValueError):
        paired_family_interval(pd.concat([effects, effects.iloc[:1]]), seed=11, draws=30)


def _tiny_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TypedGraphTrial:
    nodes = pd.DataFrame(dict(node_index=range(4), node_id=["HP:0000001", "1", "2", "3"], node_type=["phenotype", "gene", "gene", "gene"]))
    families = pd.DataFrame(dict(disease_id=["d0", "d1", "d2"], family_id=["f0", "f1", "f2"], outer_fold=[0, 1, 2], eligible=True))
    genes = np.asarray(["1", "2", "3"]); old = np.asarray(["1", "3", "4"])
    benchmark = pd.DataFrame(dict(disease_id=["b0", "b1"], disease_family_id=["bf0", "bf1"], fold=[0, 1]))
    config = dict(run_id="tiny_typed", processed="data/processed/tiny", output="outputs/tiny", graph_output="data/graphs/tiny",
        protocol="protocol.md", seed=7, bootstrap_draws=30, batch_size=8, graph_config="graph.json", d0_root="d0",
        d1_root="d1", score_reference_root="old_scores", benchmark_assignments="assignments.parquet", solver=dict(
            continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20))
    (tmp_path/"protocol.md").write_text("fixed protocol", encoding="utf-8")
    write_json(tmp_path/"graph.json", dict(relation_budget=BUDGET)); write_json(tmp_path/"config.json", config)
    benchmark.to_parquet(tmp_path/"assignments.parquet", index=False)
    class TinyAssets:
        def __init__(self, root: Path, c: dict) -> None:
            self.nodes, self.candidates, self.gene_indices = nodes, genes, np.asarray([1, 2, 3])
            self.families, self.benchmark_candidates = families, old
            self.positives = {"d0": {"1"}, "d1": {"2"}, "d2": {"2"}}
            self.benchmark_positives = {"b0": {"1"}, "b1": {"9"}}
            self.strata = pd.DataFrame(dict(disease_id=["d0", "d1", "d2"], stratum=["previously_supported_288", "newly_supported_396", "unsupported_1649"]))

        def input_paths(self) -> list[Path]:
            return [p for folder in (tmp_path/"d0", tmp_path/"d1", tmp_path/"old_scores") for p in folder.rglob("*") if p.is_file()]

        def queries(self, context: str) -> list[str]:
            return ["b0", "b1"] if context == "final" else ["d"+context[-1]]

        def seeds(self, queries: list[str], context: str) -> np.ndarray:
            result = np.zeros((4, len(queries))); result[0] = 1.; return result

        def build(self, background: str, context: str) -> SimpleNamespace:
            folder = tmp_path/"data/graphs/tiny"/background/context; folder.mkdir(parents=True, exist_ok=True)
            path = folder/"graph.json"
            write_json(path, dict(background=background, context=context))
            return SimpleNamespace(input_paths=[tmp_path/"protocol.md"], paths=[path], relations=tiny_relations(background == "D1"))
    from cardio_mechanism_system.typed_graph_trial_assets import receiving_mass_summary
    monkeypatch.setitem(sys.modules, "cardio_mechanism_system.typed_graph_trial_assets", SimpleNamespace(TrialAssets=TinyAssets, receiving_mass_summary=receiving_mass_summary))
    asset = TinyAssets(tmp_path, config); semantic_rows = []
    for context in ("outer_0", "outer_1", "outer_2", "final"):
        queries = asset.queries(context)
        result = sparse_graph_solve(JointOperator.from_relations(tiny_relations(), BUDGET), asset.seeds(queries, context), np.zeros(4))
        scores = normalized_gene_scores(result.scores[asset.gene_indices])
        name = "final_shared_background" if context == "final" else context+"/validation_background"
        folder = tmp_path/"old_scores"/name; folder.mkdir(parents=True, exist_ok=True)
        data = folder/"0.npz"; np.savez_compressed(data, c0=scores)
        write_json(folder/"0.json", dict(diseases=queries, genes=3, outputs=relative_files(tmp_path, [data])))
        rows = []
        for j, disease in enumerate(queries):
            values = scores[:, j]
            scopes = [("expanded_65692", genes, values)]
            if context == "final":
                mapped, _ = preserve_historical_scores(old, genes, values)
                scopes.insert(0, ("original_16606", old, mapped))
            positives = asset.benchmark_positives[disease] if context == "final" else asset.positives[disease]
            for scope, candidates, score in scopes:
                metric = query_metrics(candidates, score, positives)
                row = dict(disease_id=disease, candidate_scope=scope, method="C0", **metric)
                rows.append(row)
                for version in ("frozen_expanded", "qualified_source_increment"):
                    semantic_rows.append(dict(row, version=version, stage="development" if context != "final" else "retrospective_exposed_benchmark",
                        method="semantic_max", family_id="s"+disease, outer_fold=0))
        target = tmp_path/"d0"/("retrospective_metrics.parquet" if context == "final" else context+"/validation_metrics.parquet")
        target.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_parquet(target, index=False)
    folder = tmp_path/"d1/source_evaluation"; folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(semantic_rows).to_parquet(folder/"per_disease_metrics.parquet", index=False)
    monkeypatch.setattr(TypedGraphTrial, "input_paths", lambda self: [tmp_path/"config.json", tmp_path/"graph.json", tmp_path/"protocol.md", tmp_path/"assignments.parquet"]+self.assets.input_paths())
    return TypedGraphTrial(tmp_path, tmp_path/"config.json")


def test_full_tiny_trial_freeze_resume_missing_rank_and_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = _tiny_trial(tmp_path, monkeypatch)
    cycle.run("freeze")
    assert not (cycle.proc/"scores").exists()
    cycle.run(); cycle.verify()
    table = pd.read_parquet(cycle.proc/"per_disease_metrics.parquet")
    assert set(table.arm) == {"D0A", "D0B", "D1A", "D1B"}
    assert len(table) == 28
    outside = table.loc[table.disease_id.eq("b1")]
    assert outside.first_positive_rank.isna().all() and outside.mrr.eq(0).all()
    assert outside.positive_genes.eq(1).all() and outside.outside_candidate_positives.eq(1).all()
    interval = pd.read_parquet(cycle.proc/"paired_family_intervals.parquet")
    assert set(interval.comparison) == {"D0_operator_B_minus_A", "D1_operator_B_minus_A", "A_data_D1_minus_D0", "B_data_D1_minus_D0", "interaction"}
    decision = json.loads((cycle.out/"decision.json").read_text(encoding="utf-8"))
    assert not decision["default_changed"] and not decision["method_selection_from_outer_labels"]
    record = json.loads((cycle.out/"completion_manifest.json").read_text(encoding="utf-8"))
    assert all(not Path(path).is_absolute() for group in ("inputs", "outputs") for path in record[group])
    cycle.run("verify")
    path = next((cycle.proc/"scores").rglob("*.npz")); path.write_bytes(path.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="changed"):
        cycle.verify()


def test_frozen_source_tamper_rejected_before_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = _tiny_trial(tmp_path, monkeypatch); cycle.freeze()
    (tmp_path/"protocol.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        cycle.run("score")


def test_graph_resume_rejects_tamper_before_helper_can_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = _tiny_trial(tmp_path, monkeypatch); cycle.freeze()
    before = list(cycle.score_batches("D0", "outer_0"))
    after = list(cycle.score_batches("D0", "outer_0"))
    np.testing.assert_array_equal(before[0][1], after[0][1])
    pilot = before[0][3]["A"]["independent_first_batch_pilot"]
    assert pilot["max_absolute_error"] == 0 and pilot["rank_position_changes"] == [0]
    graph = tmp_path/"data/graphs/tiny/D0/outer_0/graph.json"
    graph.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        list(cycle.score_batches("D0", "outer_0"))
    assert graph.read_text(encoding="utf-8") == "changed"


def test_verify_never_constructs_assets_or_writes_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = _tiny_trial(tmp_path, monkeypatch); cycle.run()
    before = {p.relative_to(tmp_path).as_posix(): p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Read-only verify constructed assets")
    import cardio_mechanism_system.typed_graph_trial_assets as assets_module
    monkeypatch.setattr(assets_module, "TrialAssets", forbidden)
    TypedGraphTrial.verify_run(tmp_path, tmp_path/"config.json")
    TypedGraphTrial(tmp_path, tmp_path/"config.json").run("verify")
    after = {p.relative_to(tmp_path).as_posix(): p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after
