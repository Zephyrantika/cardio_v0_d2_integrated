"""Independent equations and small end-to-end fixtures for the simplified entry."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, diags, save_npz
from scipy.sparse.linalg import spsolve
import yaml

from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.simplified import (
    assess_stability, clamped_diffusion, current_paths, partition_potentials, describe_pathways,
)
from phenotype_network_v0.data.background_expansion import source_fingerprint

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("cardio_simplified_runner", ROOT / "scripts/run_cardio_simplified.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
BUDGET = yaml.safe_load((ROOT / "configs/cardio_simplified.yaml").read_text("utf-8"))["relation_budget"]


@pytest.fixture
def graph() -> tuple:
    nodes = pd.DataFrame({"node_index": range(7),
        "node_type": ["phenotype", "phenotype", "gene", "gene", "gene", "pathway", "gene"],
        "node_id": ["HP:0000001", "HP:0000002", "1", "2", "3", "R-HSA-1", "4"],
        "node_name": ["a", "b", "one", "two", "three", "path", "isolated"]})
    relations = {key: csr_matrix((7, 7), dtype=float) for key in runner.RELATIONS}
    def matrix(pairs: list[tuple[int, int]]) -> csr_matrix:
        return csr_matrix(([1.] * len(pairs), tuple(zip(*pairs))), shape=(7, 7))
    relations["hpo_gene"] = matrix([(0, 2), (1, 4)])
    relations["gene_hpo"] = relations["hpo_gene"].T.tocsr()
    relations["hpo_hpo"] = matrix([(0, 1), (1, 0)])
    relations["gene_gene"] = matrix([(2, 3), (3, 2)])
    relations["gene_pathway"] = matrix([(3, 5), (4, 5)])
    relations["pathway_gene"] = relations["gene_pathway"].T.tocsr()
    return nodes, relations, np.array([1., 0., 0., 0., 0., 0., 0.])


def test_boundary_solution_matches_independent_sparse_linear_system(graph: tuple) -> None:
    _, relations, seeds = graph
    result = clamped_diffusion(relations, seeds, BUDGET, tolerance=1e-13)
    # Solve the Dirichlet equations in conductance coordinates independently.
    weights = result.affinity
    degree = np.asarray(weights.sum(axis=1)).ravel()
    free = np.arange(1, 7)
    system = diags(np.where(degree > 0, degree / .7, 1.)) - weights
    expected = spsolve(system[free][:, free].tocsc(), np.asarray(weights[free, 0].toarray()).ravel())
    assert np.allclose(result.scores[free], expected, atol=1e-12)
    assert result.scores[0] == 1.
    assert result.scores[1] > 0  # unobserved HPO is free, not clamped as a negative
    assert result.scores[6] == 0.  # isolated genes receive no manufactured evidence
    assert result.diagnostics["maximum_boundary_error_all_iterations"] == 0.
    assert result.diagnostics["free_equation_max_residual"] < 1e-12
    again = clamped_diffusion(relations, seeds, BUDGET, tolerance=1e-13)
    assert np.array_equal(result.scores, again.scores)


def test_weighted_multiple_anchors_remain_fixed(graph: tuple) -> None:
    _, relations, seeds = graph
    seeds[1] = 3.
    result = clamped_diffusion(relations, seeds, BUDGET)
    assert np.array_equal(result.scores[:2], [.25, .75])


@pytest.mark.parametrize("options", [{"continuation": 1.}, {"tolerance": 0.}, {"max_iterations": 0}])
def test_invalid_solver_controls_rejected(graph: tuple, options: dict) -> None:
    _, relations, seeds = graph
    with pytest.raises(ValueError):
        clamped_diffusion(relations, seeds, BUDGET, **options)


def test_failed_convergence_is_not_reported_as_success(graph: tuple) -> None:
    _, relations, seeds = graph
    with pytest.raises(ValueError, match="converge"):
        clamped_diffusion(relations, seeds, BUDGET, max_iterations=1)


def test_paths_follow_actual_positive_currents(graph: tuple) -> None:
    nodes, relations, seeds = graph
    result = clamped_diffusion(relations, seeds, BUDGET)
    paths, audit = current_paths(result, nodes, seeds, ["1", "2", "3", "4"])
    assert "4" in set(audit.gene_id)
    assert len(paths) >= 2
    for row in paths.itertuples(index=False):
        assert row.node_ids[0] == "HP:0000001"
        assert row.node_ids[-1] == row.gene_id
        assert min(row.edge_currents) > 0
        assert "not_hiphive" in row.scope
        for a, b in zip(row.node_indices, row.node_indices[1:]):
            assert result.affinity[a, b] > 0
            assert result.scores[a] > result.scores[b]


def test_single_hpo_cannot_inflate_effective_stability(graph: tuple) -> None:
    nodes, relations, seeds = graph
    modules = {"top_genes": 4, "top_pathways": 1, "minimum_genes": 2, "maximum_genes": 10, "resolution": 1.}
    settings = {"runs_per_mode": 2, "leiden_seed_runs": 2, "drop_fraction": .15,
                "edge_noise_sigma": .1, "core_frequency": .8, "minimum_mode_jaccard": .6}
    solve = lambda graph, vector: clamped_diffusion(graph, vector, BUDGET).scores
    base = partition_potentials(solve(relations, seeds), relations, nodes, modules, seed=42)
    result, runs, _, attempts = assess_stability(base, relations, nodes, seeds, modules, settings, solve, seed=42)
    assert not attempts.loc[attempts["mode"].eq("hpo_dropout"), "effective_perturbation"].any()
    assert not result.hpo_dropout_evaluable.any()
    assert (result.effective_stability_runs <= 6).all()
    assert not runs.loc[runs["mode"].eq("hpo_dropout"), "effective_perturbation"].any()


@pytest.fixture
def miniature(tmp_path: Path, graph: tuple) -> dict:
    nodes, relations, _ = graph
    config = yaml.safe_load((ROOT / "configs/cardio_simplified.yaml").read_text("utf-8"))
    config.update({"project_root": str(tmp_path), "output_root": "output", "hiphive_store": "store",
        "query_file": "query.yaml", "hpo_nodes": "hpo.parquet", "candidate_file": "genes.parquet",
        "graph_dir": "graph", "ic_file": "ic.parquet", "case_embargo": "blocked.parquet",
        "allowed_sources": "allowed.parquet", "lineage_edges": "lineage.parquet",
        "draft_file": "draft.docx", "ledgers": ["ledger.json"], "annotations_enabled": False})
    config["modules"].update({"top_genes": 4, "top_pathways": 1, "minimum_genes": 2, "maximum_genes": 10})
    config["stability"].update({"runs_per_mode": 2, "leiden_seed_runs": 2})
    (tmp_path / "query.yaml").write_text(yaml.safe_dump({"query_id": "synthetic", "disease_id": "MONDO:0000001",
        "fold": 0, "phenotypes": [{"id": "HP:0000001", "weight": 1., "source": "synthetic"}]}), "utf-8")
    pd.DataFrame({"gene_id": ["1", "2", "3", "4"], "tax_id": ["9606"] * 4}).to_parquet(tmp_path / "genes.parquet")
    pd.DataFrame({"hpo_id": ["HP:0000001", "HP:0000002"], "is_obsolete": [False, False]}).to_parquet(tmp_path / "hpo.parquet")
    pd.DataFrame({"hpo_id": ["HP:0000001", "HP:0000002"], "ic": [1., 1.]}).to_parquet(tmp_path / "ic.parquet")
    pd.DataFrame({"disease_id": ["MONDO:0000001"]}).to_parquet(tmp_path / "blocked.parquet")
    pd.DataFrame({"disease_id": ["MONDO:0000002"]}).to_parquet(tmp_path / "allowed.parquet")
    pd.DataFrame({"contributing_disease_ids": [["MONDO:0000002"]]}).to_parquet(tmp_path / "lineage.parquet")
    (tmp_path / "graph").mkdir()
    nodes.to_parquet(tmp_path / "graph/node_map.parquet")
    for name, matrix in relations.items():
        save_npz(tmp_path / f"graph/A_{name}.npz", matrix)
    write_json(tmp_path / "graph/graph_qc.json", {"relation_sha256": {k: matrix_hash(v) for k, v in relations.items()}})
    (tmp_path / "draft.docx").write_bytes(b"synthetic requirement fingerprint only")
    store = tmp_path / "store"
    store.mkdir()
    pd.DataFrame([{"disease_id": "MONDO:0000001", "hpo_ids": ["HP:0000001"],
        "hiphive_scores": [.1, .9, .4, 0.], "scored": [True, True, True, False]}]).to_parquet(store / "scores.parquet")
    write_json(store / "manifest.json", {"schema_version": 1, "protocol": "knowledge_assisted", "labels_used": False,
        "strict_discovery_allowed": False, "gene_ids": ["1", "2", "3", "4"], "provenance": {"prioritiserParams": ""},
        "scores_sha256": file_hash(store / "scores.parquet")})
    paths = [p for p in tmp_path.rglob("*") if p.is_file()]
    write_json(tmp_path / "ledger.json", {"status": "complete", "artifacts": {
        p.relative_to(tmp_path).as_posix(): source_fingerprint(p) for p in paths}})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), "utf-8")
    return runner.load_config(tmp_path / "config.yaml")


def test_default_rank_entry_never_loads_graph_or_calls_rwr(miniature: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected graph/RWR call")
    monkeypatch.setattr(runner, "load_graph", fail)
    monkeypatch.setattr("cardio_mechanism_system.mechanism.run_rwr", fail)
    output = runner.run(miniature, "rank_only", mode="rank", compare_rwr=False)
    rank = pd.read_parquet(output / "primary_ranking.parquet")
    assert rank.gene_id.tolist() == ["2", "3", "1", "4"]
    assert not rank.iloc[-1].scored
    assert not (output / "optional_rwr_ranking.parquet").exists()
    with pytest.raises(FileExistsError):
        runner.run(miniature, "rank_only", mode="rank", compare_rwr=False)


def test_full_default_uses_no_rwr_and_preserves_ranking(miniature: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("RWR must be opt-in")
    monkeypatch.setattr("cardio_mechanism_system.mechanism.run_rwr", fail)
    rank = runner.run(miniature, "rank", mode="rank", compare_rwr=False)
    full = runner.run(miniature, "full", mode="full", compare_rwr=False)
    pd.testing.assert_frame_equal(pd.read_parquet(rank / "primary_ranking.parquet"), pd.read_parquet(full / "primary_ranking.parquet"))
    summary = json.loads((full / "summary.json").read_text("utf-8"))
    assert not summary["accuracy_improvement_established"]
    assert not summary["rwr_enabled"]
    assert not summary["clamped"]["hpo_dropout_evaluable"]


def test_changed_historical_input_fails_closed(miniature: dict) -> None:
    pd.DataFrame({"gene_id": ["1"], "tax_id": ["10090"]}).to_parquet(miniature["candidate_file"])
    with pytest.raises(ValueError, match="identity"):
        runner.ranking_inputs(miniature)


def test_test_disease_embargo_cannot_enter_training(miniature: dict) -> None:
    # Re-freeze the synthetic ledger to test the biological guard separately.
    pd.DataFrame({"contributing_disease_ids": [["MONDO:0000001"]]}).to_parquet(miniature["lineage_edges"])
    ledger = json.loads(miniature["ledgers"][0].read_text("utf-8"))
    ledger["artifacts"]["lineage.parquet"] = source_fingerprint(miniature["lineage_edges"])
    write_json(miniature["ledgers"][0], ledger)
    query, candidates, _, _ = runner.ranking_inputs(miniature)
    with pytest.raises(ValueError, match="contributor"):
        runner.load_graph(miniature, query, candidates)


def test_enrichment_uses_whole_hypothesis_family_and_audits_outside_genes() -> None:
    modules = pd.DataFrame({"module_id": ["M1", "M2"], "gene_ids": [["1"], ["3"]],
                            "passes_stability_gate": [True, False]})
    annotations = pd.DataFrame({"gene_id": ["1", "2", "3", "4", "999"],
                                "pathway_id": ["a", "a", "b", "b", "a"]})
    names = pd.DataFrame({"pathway_id": ["a", "b"], "pathway_name": ["A", "B"]})
    registry = pd.DataFrame({"pathway_id": ["a"], "category": ["synthetic"]})
    result, audit, qc = describe_pathways(modules, ["1", "2", "3", "4"], annotations,
                                         names, registry, minimum_genes=2)
    assert len(result) == 4  # includes the two zero-overlap hypotheses
    assert result.q_value.le(1).all() and result.q_value.ge(result.p_value).all()
    assert audit.gene_id.tolist() == ["999"]
    assert qc["removed_annotations"] == 1
    assert set(result.scope) == {"reused_graph_annotation_descriptive_not_independent_validation"}
