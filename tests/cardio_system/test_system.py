"""Small synthetic fixtures only: no downloads, Java service, GPU or clinical data."""

from __future__ import annotations

from copy import deepcopy
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cardio_mechanism_system.evidence import external_evidence
from cardio_mechanism_system.display import display_labels
from cardio_mechanism_system.graph import load_fold_graph
from cardio_mechanism_system.io import file_hash, load_settings, write_json
from cardio_mechanism_system.mechanism import (
    delete_node, learn_mechanism, module_stability, node_contributions, perturb_relations, traced_propagation,
)
from cardio_mechanism_system.paths import evidence_paths
from cardio_mechanism_system.pipeline import disease_payload, run_system
from cardio_mechanism_system.query import normalize_query, seed_vector
from cardio_mechanism_system.ranking import live_hiphive, load_frozen_hiphive, rank_scores
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from phenotype_network_v0.models.rwr import run_rwr

D1, D2, D3 = "MONDO:0000001", "MONDO:0000002", "MONDO:0000003"
H1, H2, H3 = "HP:0000001", "HP:0000002", "HP:0000003"


@pytest.fixture
def project(tmp_path: Path) -> dict:
    processed = tmp_path / "data/processed"
    folds = tmp_path / "data/folds"
    processed.mkdir(parents=True)
    (folds / "fold_0").mkdir(parents=True)
    nodes = pd.DataFrame({
        "hpo_id": [H1, H2, H3], "hpo_name": ["one", "two", "obsolete"],
        "is_obsolete": [False, False, True], "replaced_by": [None, None, H1],
    })
    tables = {
        "hpo_nodes": nodes,
        "hpo_edges": pd.DataFrame({"child_hpo_id": [H2], "parent_hpo_id": [H1]}),
        "string_gene_edges_700": pd.DataFrame({
            "gene_a": ["1", "2", "1", "4", "5", "4", "2", "1"],
            "gene_b": ["2", "3", "3", "5", "6", "6", "5", "2"],
            "weight": [1, 1, 1, 1, 1, 1, .01, .2],
        }),
        "reactome_gene_pathway": pd.DataFrame({
            "gene_id": ["2", "3", "5", "6"], "pathway_id": ["R-HSA-1", "R-HSA-1", "R-HSA-2", "R-HSA-2"],
            "weight": [1.0] * 4,
        }),
        "reactome_pathways": pd.DataFrame({
            "pathway_id": ["R-HSA-1", "R-HSA-2"], "pathway_name": ["immune", "metabolic"],
            "included_in_primary_graph": [True, True],
        }),
        "reactome_pathway_hierarchy": pd.DataFrame({
            "parent_pathway_id": pd.Series(dtype=str), "child_pathway_id": pd.Series(dtype=str),
        }),
        "immunometabolic_pathway_registry": pd.DataFrame({
            "pathway_id": ["R-HSA-1", "R-HSA-2"], "pathway_name": ["immune", "metabolic"],
            "category": ["immune", "metabolic"],
        }),
        "cardiovascular_disease_phenotypes": pd.DataFrame({
            "disease_id": [D3, D3], "hpo_id": [H1, H2], "frequency_weight": [1., .5],
            "source_database": ["synthetic"] * 2,
        }),
        "cardiovascular_disease_genes": pd.DataFrame({
            "disease_id": [D3, D3], "gene_id": ["2", "9999"],
        }),
        "gtex_cardiovascular_expression": pd.DataFrame({
            "gene_id": ["2", "999"], "tissue": ["Heart", "Heart"], "median_tpm": [8., 0.],
            "original_ensembl_gene_id": ["ENSG1", "ENSG2"],
        }),
        "external_gene_symbol_mapping": pd.DataFrame({
            "gene_id": ["1", "1", "2", "2", "999"],
            "gene_symbol": ["ONE", "ONE", "TWO", "OTHER_TWO", "OUTSIDE"],
            "ambiguous_symbol": [False] * 5,
        }),
    }
    for name, table in tables.items():
        table.to_parquet(processed / f"{name}.parquet", index=False)
    pd.DataFrame({
        "disease_id": [D1, D2, D3], "disease_family_id": ["family1", "family2", "family3"],
        "fold": [2, 1, 0],
    }).to_parquet(folds / "disease_fold_assignments.parquet", index=False)
    folder = folds / "fold_0"
    for name, disease in (("train", D1), ("val", D2), ("test", D3)):
        (folder / f"{name}_diseases.txt").write_text(disease + "\n", encoding="utf-8")
    pd.DataFrame({"gene_id": [str(i) for i in range(1, 7)]}).to_parquet(
        folder / "candidate_gene_universe.parquet", index=False,
    )
    pd.DataFrame({
        "hpo_id": [H1, H2, H1], "gene_id": ["1", "4", "999"],
        "weight": [1., 1., 1.], "contributing_disease_ids": [[D1], [D1], [D1]],
    }).to_parquet(folder / "phenotype_gene_edges.parquet", index=False)
    pd.DataFrame({"hpo_id": [H1, H2, H3], "ic": [1., 2., 1.]}).to_parquet(
        folder / "train_hpo_ic.parquet", index=False,
    )
    write_json(folder / "leakage_report.json", {"checks": {name: True for name in (
        "disease_sets_disjoint", "family_sets_disjoint", "hpo_gene_edges_train_only",
        "no_test_contributors", "no_validation_contributors", "no_direct_answer_edges",
    )}})
    settings = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs/cardio_system.yaml").read_text(encoding="utf-8")
    )
    settings["project_root"] = str(tmp_path)
    settings["modules"].update({"minimum_genes": 2, "maximum_genes": 10, "top_genes": 6, "top_pathways": 2})
    settings["stability"]["runs_per_mode"] = 1
    settings["explanations"].update({"top_nodes": 2, "top_edges": 2, "top_ranked_genes": 3})
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    config = load_settings(config_path)
    store = config["resolved_paths"]["hiphive_store"]
    store.mkdir(parents=True)
    pd.DataFrame({
        "disease_id": [D3], "hpo_ids": [[H1, H2]], "hiphive_scores": [[.1, .9, .4, .2, .1, 0]],
        "scored": [[True] * 5 + [False]],
    }).to_parquet(store / "scores.parquet", index=False)
    write_json(store / "manifest.json", {
        "schema_version": 1, "protocol": "knowledge_assisted", "labels_used": False,
        "strict_discovery_allowed": False, "gene_ids": [str(i) for i in range(1, 7)],
        "provenance": {"version": "synthetic"}, "scores_sha256": file_hash(store / "scores.parquet"),
    })
    return config


@pytest.fixture
def resources(project: dict) -> tuple:
    graph = load_fold_graph(project["resolved_paths"], 0, project["relation_budget"], D3)
    payload = disease_payload(D3, project["resolved_paths"])
    hpo = pd.read_parquet(project["resolved_paths"]["processed"] / "hpo_nodes.parquet")
    query, _, _ = normalize_query(payload, hpo, graph.node_map)
    seeds = seed_vector(query, graph.node_map, graph.hpo_ic)
    return graph, query, seeds, payload, hpo


def test_portable_configuration_and_environment(project: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CARDIO_OUTPUT_ROOT", str(tmp_path / "elsewhere"))
    loaded = load_settings(project["config_path"])
    assert loaded["resolved_paths"]["output_root"] == tmp_path / "elsewhere"
    assert loaded["resolved_paths"]["processed"].is_absolute()


def test_obsolete_duplicate_and_unknown_audit(resources: tuple) -> None:
    graph, _, _, payload, hpo = resources
    payload["phenotypes"] = [{"id": H3, "weight": .5}, {"id": H1, "weight": 1.},
                             {"id": "bad"}, {"id": "HP:9999999"}]
    query, audit, counts = normalize_query(payload, hpo, graph.node_map)
    assert query.hpo_ids == (H1,)
    assert query.phenotypes.iloc[0].weight == 1.
    assert set(audit.reason) == {"obsolete_replaced", "duplicate_max_weight", "malformed", "unknown_hpo"}
    assert counts["input_count"] == 4 and counts["output_count"] == 1 and counts["removed_count"] == 3
    assert counts["unresolved_count"] == 2


def test_obsolete_without_unique_replacement(resources: tuple) -> None:
    graph, _, _, payload, hpo = resources
    hpo.loc[hpo.hpo_id.eq(H3), "replaced_by"] = None
    payload["phenotypes"].append({"id": H3})
    _, audit, _ = normalize_query(payload, hpo, graph.node_map)
    assert "obsolete_without_unique_replacement" in set(audit.reason)


def test_clinical_schema_does_not_change_seeds(resources: tuple) -> None:
    graph, query, original, payload, hpo = resources
    payload["clinical_measurements"] = [{"feature": "ldl_c", "value": 3.2, "unit": "mmol/L"}]
    changed, audit, counts = normalize_query(payload, hpo, graph.node_map)
    assert np.array_equal(seed_vector(changed, graph.node_map, graph.hpo_ic), original)
    assert not changed.measurements.used_by_models.any()
    assert counts["clinical_used_by_models"] is False
    assert "reserved_not_used_by_models" in set(audit.reason)


@pytest.mark.parametrize("field,value", [("query_id", "../escape"), ("disease_id", "OMIM:1"), ("patient_name", "name")])
def test_reject_unsafe_or_noncanonical_query(resources: tuple, field: str, value: str) -> None:
    graph, _, _, payload, hpo = resources
    payload[field] = value
    with pytest.raises(ValueError):
        normalize_query(payload, hpo, graph.node_map)


def test_wrong_clinical_units_rejected(resources: tuple) -> None:
    graph, _, _, payload, hpo = resources
    payload["clinical_measurements"] = [{"feature": "hs_crp", "value": 1, "unit": "mmol/L"}]
    with pytest.raises(ValueError):
        normalize_query(payload, hpo, graph.node_map)


def test_graph_dimensions_duplicates_and_train_only_lineage(resources: tuple) -> None:
    graph, _, _, _, _ = resources
    assert len(graph.node_map) == 11
    transition = compose_transition_matrix(graph.relations, {
        "phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6, "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3},
    })
    assert transition.shape == (11, 11)
    assert np.allclose(np.asarray(transition.sum(axis=1)).ravel(), 1)
    assert {"outside_graph_universe", "duplicate_edge_max_weight"} <= set(graph.audit.reason)
    assert graph.manifest["external_evidence_used_in_graph"] is False


def test_held_out_contributor_is_rejected(project: dict) -> None:
    path = project["resolved_paths"]["folds"] / "fold_0/phenotype_gene_edges.parquet"
    edges = pd.read_parquet(path)
    edges.at[0, "contributing_disease_ids"] = [D3]
    edges.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Label leakage"):
        load_fold_graph(project["resolved_paths"], 0, project["relation_budget"], D3)


def test_train_disease_cannot_query_own_graph(project: dict) -> None:
    with pytest.raises(ValueError, match="training split"):
        load_fold_graph(project["resolved_paths"], 0, project["relation_budget"], D1)


def test_split_family_overlap_rejected(project: dict) -> None:
    path = project["resolved_paths"]["folds"] / "disease_fold_assignments.parquet"
    table = pd.read_parquet(path)
    table.at[1, "disease_family_id"] = "family1"
    table.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="families cross"):
        load_fold_graph(project["resolved_paths"], 0, project["relation_budget"], D3)


def test_joint_mechanism_deterministic_and_feedback_active(project: dict, resources: tuple) -> None:
    graph, _, seeds, _, _ = resources
    first = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    second = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    assert np.array_equal(first.scores, second.scores)
    assert np.isclose(first.scores.sum(), 1)
    assert len(first.modules) >= 1
    assert first.diagnostics["phenotype_restart_persistent"]
    assert any((first.relations[name] - graph.relations[name]).nnz for name in graph.relations)
    assert first.modules.gene_ids.tolist() == second.modules.gene_ids.tolist()


def test_trace_matches_baseline_and_converges(project: dict, resources: tuple) -> None:
    graph, _, seeds, _, _ = resources
    transition = compose_transition_matrix(graph.relations, project["relation_budget"])
    scores, flow, iterations = traced_propagation(transition, seeds, project["propagation"])
    original = run_rwr(transition, seeds, alpha=.3, max_iterations=500)
    assert np.allclose(scores, original.scores[:, 0])
    assert iterations > 1 and (flow >= 0).all()
    assert np.isclose(flow.sum(), (1 - .3) * iterations)


def test_nonconvergence_fails_closed(project: dict, resources: tuple) -> None:
    graph, _, seeds, _, _ = resources
    project["propagation"]["max_iterations"] = 1
    with pytest.raises(ValueError, match="did not converge"):
        learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)


@pytest.mark.parametrize("mode", ["edge_noise", "network_subsample"])
def test_seeded_perturbations_preserve_reverse_edges(resources: tuple, mode: str) -> None:
    graph, _, _, _, _ = resources
    first = perturb_relations(graph.relations, np.random.default_rng(42), mode=mode, drop_fraction=.2, noise_sigma=.1)
    second = perturb_relations(graph.relations, np.random.default_rng(42), mode=mode, drop_fraction=.2, noise_sigma=.1)
    for name in first:
        assert (first[name] - second[name]).nnz == 0
    assert (first["hpo_gene"] - first["gene_hpo"].T).nnz == 0
    assert (first["gene_gene"] - first["gene_gene"].T).nnz == 0


def test_node_deletion_renormalizes_and_excludes_own_score(project: dict, resources: tuple) -> None:
    graph, _, seeds, _, _ = resources
    result = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    contributions = node_contributions(result, graph.relations, graph.node_map, seeds, project, seed=42)
    assert len(contributions) == 2
    for row in contributions.itertuples(index=False):
        deleted = delete_node(graph.relations, row.node_index)
        transition = compose_transition_matrix(deleted, project["relation_budget"])
        assert np.allclose(np.asarray(transition.sum(axis=1)).ravel(), 1)
        for matrix in deleted.values():
            assert matrix.getrow(row.node_index).nnz == 0
            assert matrix.getcol(row.node_index).nnz == 0
        targets = {i for group in result.modules.node_indices for i in group if graph.node_map.iloc[i].node_type == "gene"}
        assert row.other_module_gene_mass_before == pytest.approx(result.scores[sorted(targets - {row.node_index})].sum())
        assert row.explanation_scope == "refitted_mechanism_not_hiphive"


def test_one_hpo_dropout_not_counted_as_effective(project: dict, resources: tuple) -> None:
    graph, _, seeds, _, _ = resources
    seeds[:] = 0
    seeds[0] = 1
    result = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    modules, logs = module_stability(result, graph.relations, graph.node_map, seeds, project, seed=42)
    assert not logs.loc[logs["mode"].eq("hpo_dropout")].effective_perturbation.any()
    assert modules.effective_stability_runs.le(2).all()


def test_paths_include_direct_links_and_use_transition_probabilities(project: dict, resources: tuple) -> None:
    graph, _, seeds, _, _ = resources
    result = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    paths = evidence_paths(result, graph.node_map, seeds, ["1", "2"])
    assert any(list(v) == ["hpo_gene"] for v in paths.relations)
    for row in paths.itertuples(index=False):
        assert len(row.node_indices) == len(set(row.node_indices))
        assert all(0 < value <= 1 for value in row.transition_probabilities)
        assert row.path_score <= 1
        assert row.scope.endswith("not_hiphive_internal_explanation")


def test_frozen_scores_mapping_ties_and_input_identity(project: dict, resources: tuple) -> None:
    _, query, _, _, _ = resources
    candidates = [str(i) for i in range(1, 7)]
    ranking, audit, provenance = load_frozen_hiphive(project["resolved_paths"]["hiphive_store"], query, candidates)
    assert ranking.iloc[0].gene_id == "2"
    assert ranking.iloc[-1].gene_id == "6" and not ranking.iloc[-1].scored
    assert audit.original_id.tolist() == ["6"]
    assert not provenance["query_weights_used"]
    with pytest.raises(ValueError, match="candidates/order"):
        load_frozen_hiphive(project["resolved_paths"]["hiphive_store"], query, candidates[::-1])


def test_frozen_scores_reject_changed_hpo_and_checksum(project: dict, resources: tuple) -> None:
    graph, query, _, payload, hpo = resources
    folder = project["resolved_paths"]["hiphive_store"]
    payload["phenotypes"] = [{"id": H1}]
    changed, _, _ = normalize_query(payload, hpo, graph.node_map)
    with pytest.raises(ValueError, match="phenotype input differs"):
        load_frozen_hiphive(folder, changed, [str(i) for i in range(1, 7)])
    table = pd.read_parquet(folder / "scores.parquet")
    table.at[0, "hiphive_scores"] = [0.] * 6
    table.to_parquet(folder / "scores.parquet", index=False)
    with pytest.raises(ValueError, match="checksum"):
        load_frozen_hiphive(folder, query, [str(i) for i in range(1, 7)])


def test_live_adapter_only_sends_phenotypes_and_candidates(project: dict, resources: tuple) -> None:
    _, query, _, _, _ = resources
    captured = {}

    def opener(request: object, timeout: float) -> io.BytesIO:
        captured.update(json.loads(request.data))
        return io.BytesIO(json.dumps({"results": [
            {"geneId": 2, "geneSymbol": "TWO", "score": .9, "queryPhenotypeTerms": [{"id": H1}]},
            {"geneId": -1, "geneSymbol": "GENE:1", "score": 1},
        ]}).encode())

    ranking, audit, metadata = live_hiphive(query, ["1", "2"], project["ranking"], opener=opener)
    assert set(captured) == {"phenotypes", "genes", "prioritiser", "prioritiserParams", "limit"}
    assert ranking.iloc[0].gene_id == "2"
    assert not ranking.loc[ranking.gene_id.eq("1"), "scored"].iloc[0]
    assert "unmapped_by_exomiser" in set(audit.reason)
    assert metadata["strict_discovery_allowed"] is False


def test_ranking_numeric_ties_and_no_negative_claim() -> None:
    ranked = rank_scores(["10", "2", "1"], np.array([0., 0., 0.]), np.array([True, True, False]))
    assert ranked.gene_id.tolist() == ["2", "10", "1"]
    with pytest.raises(ValueError):
        rank_scores(["1", "1"], np.zeros(2))


def test_external_graph_source_is_not_independent(project: dict, tmp_path: Path) -> None:
    path = tmp_path / "evidence.parquet"
    pd.DataFrame({
        "disease_id": [D3], "gene_id": ["2"], "source_database": ["Reactome"],
        "source_version": ["test"], "evidence_id": ["R-HSA-1"], "used_in_graph": [False],
        "used_in_ranking": [False],
    }).to_parquet(path, index=False)
    project["evidence"]["independent_table"] = path
    with pytest.raises(ValueError, match="Graph source reused"):
        external_evidence(project["resolved_paths"]["processed"], D3, ["2"], project["evidence"], ["Reactome"])


def test_external_context_and_missing_mapping_explicit(project: dict) -> None:
    evidence, audit, metadata = external_evidence(
        project["resolved_paths"]["processed"], D3, ["2"], project["evidence"], ["HPO", "STRING", "Reactome"],
    )
    assert set(evidence.kind) == {"tissue_context"}
    assert metadata["gwas_status"].startswith("not_evaluable")
    assert metadata["gtex_removed_count"] == 1
    assert audit.record_count.sum() == 1


def test_display_labels_are_unambiguous_and_not_model_inputs(project: dict, resources: tuple) -> None:
    graph, _, _, _, _ = resources
    labels, _, audit, metadata = display_labels(graph.node_map, project["resolved_paths"]["processed"], D3)
    genes = labels.loc[labels.node_type.eq("gene")].set_index("node_id").node_name
    assert genes["1"] == "ONE" and genes["2"] == ""
    assert metadata["used_by_models"] is False
    assert metadata["gene_symbol_counts"]["input_count"] == 5
    assert metadata["gene_symbol_counts"]["output_count"] == 1
    assert metadata["gene_symbol_counts"]["removed_count"] == 4
    assert metadata["gene_symbol_counts"]["unresolved_count"] == 3
    assert "duplicate_display_record" in set(audit.reason)
    assert graph.node_map.loc[graph.node_map.node_type.eq("gene"), "node_name"].eq("").all()


def test_curated_gwas_exact_mapping_and_independent_evidence(project: dict, tmp_path: Path) -> None:
    processed = project["resolved_paths"]["processed"]
    pd.DataFrame({
        "gene_id": ["2", "2", "2"], "trait": ["exact disease", "exact disease", "different disease"],
        "p_value": [1e-9, .001, 1e-10], "pubmed_id": ["123", "456", "789"], "snps": ["rs1", "rs2", "rs3"],
    }).to_parquet(processed / "gwas_gene_support.parquet", index=False)
    mapping = tmp_path / "mapping.parquet"
    pd.DataFrame({
        "disease_id": [D3], "trait": ["exact disease"], "mapping_method": ["synthetic_curated"],
    }).to_parquet(mapping, index=False)
    independent = tmp_path / "independent.parquet"
    table = pd.DataFrame({
        "disease_id": [D3], "gene_id": ["2"], "source_database": ["held_out_experiment"],
        "source_version": ["synthetic"], "evidence_id": ["e1"],
        "used_in_graph": [False], "used_in_ranking": [False],
    })
    table.to_parquet(independent, index=False)
    settings = {**project["evidence"], "gwas_disease_map": mapping, "independent_table": independent}
    evidence, audit, metadata = external_evidence(processed, D3, ["2"], settings, ["HPO", "STRING", "Reactome"])
    assert set(evidence.kind) == {"mapped_gwas_support", "independent_disease_support", "tissue_context"}
    assert metadata["gwas_output_count"] == 1 and metadata["gwas_removed_count"] == 2
    assert metadata["independent_table_output_count"] == 1
    assert audit.loc[audit.source.eq("gwas"), "record_count"].sum() == 2
    table["used_in_ranking"] = True
    table.to_parquet(independent, index=False)
    with pytest.raises(ValueError, match="used in ranking"):
        external_evidence(processed, D3, ["2"], settings, ["HPO", "STRING", "Reactome"])


def test_end_to_end_report_freeze_reproducibility_and_no_overwrite(project: dict, resources: tuple) -> None:
    _, _, _, payload, _ = resources
    first = run_system(project, payload, evaluate=True, run_id="first")
    second = run_system(project, payload, evaluate=True, run_id="second")
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["known_labels_read_after_prediction_freeze"]
    assert "没有患者" in (first / "REPORT.md").read_text(encoding="utf-8")
    assert manifest["ranking"]["protocol"] == "knowledge_assisted"
    assert manifest["graph"]["leakage_checks_passed"]
    assert manifest["runtime"]["python"].startswith("3.11.")
    assert "mechanism_transition_matrix.npz" in manifest["graph_output_sha256"]
    assert manifest["display_labels"]["used_by_models"] is False
    assert (first / "report.html").exists()
    pd.testing.assert_frame_equal(pd.read_parquet(first / "ranking.parquet"), pd.read_parquet(second / "ranking.parquet"))
    metrics = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["primary"]["mrr"] == 1.
    assert metrics["primary"]["candidate_coverage"] == .5
    assert "9999" in metrics["primary"]["unevaluable_gene_ids"]
    with pytest.raises(FileExistsError):
        run_system(project, payload, run_id="first")


def test_empty_modules_are_reported_without_inventing_mechanism(project: dict, resources: tuple) -> None:
    _, _, _, payload, _ = resources
    project["modules"]["minimum_genes"] = 7
    folder = run_system(project, payload, run_id="no_modules")
    assert pd.read_parquet(folder / "modules.parquet").empty
    assert pd.read_parquet(folder / "node_contributions.parquet").empty
    assert "共发现 0 个" in (folder / "REPORT.md").read_text(encoding="utf-8")


def test_external_evidence_loaded_after_prediction_freeze(project: dict, resources: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, _, payload, _ = resources
    from cardio_mechanism_system import pipeline
    original = pipeline.external_evidence

    def checked(*args: object, **kwargs: object) -> tuple:
        folder = project["resolved_paths"]["output_root"] / "freeze" / payload["query_id"]
        assert (folder / "primary_ranking.parquet").exists()
        assert (folder / "mechanism_ranking.parquet").exists()
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "external_evidence", checked)
    run_system(project, payload, run_id="freeze")


def test_failure_manifest_retains_audit_and_raw_not_written(project: dict, resources: tuple) -> None:
    _, _, _, payload, _ = resources
    payload["phenotypes"] = [{"id": "bad"}]
    with pytest.raises(ValueError, match="No valid HPO"):
        run_system(project, payload, run_id="invalid")
    folder = project["resolved_paths"]["output_root"] / "invalid" / payload["query_id"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert pd.read_parquet(folder / "query_audit.parquet").reason.tolist() == ["malformed"]
    project["resolved_paths"]["output_root"] = project["resolved_paths"]["data_root"] / "data/raw"
    with pytest.raises(ValueError, match="raw"):
        run_system(project, payload)


def test_graph_report_and_source_destinations_stay_separate(project: dict, resources: tuple) -> None:
    _, _, _, payload, _ = resources
    project["resolved_paths"]["system_graphs"] = project["resolved_paths"]["output_root"]
    with pytest.raises(ValueError, match="disjoint"):
        run_system(project, payload)
    project["resolved_paths"]["system_graphs"] = project["resolved_paths"]["data_root"] / "new_graphs"
    project["resolved_paths"]["output_root"] = project["resolved_paths"]["processed"]
    with pytest.raises(ValueError, match="read-only"):
        run_system(project, payload)


def test_v02_bh_full_hypothesis_family() -> None:
    from cardio_mechanism_system.statistics import benjamini_hochberg
    assert np.allclose(benjamini_hochberg([.01, .04, .03, 1.]), [.04, .053333333, .053333333, 1.])
    assert len(benjamini_hochberg([])) == 0
    with pytest.raises(ValueError):
        benjamini_hochberg([float("nan")])


def test_v02_enrichment_background_audits_and_zero_overlaps(project: dict) -> None:
    from cardio_mechanism_system.statistics import module_enrichment
    modules = pd.DataFrame({"module_id": ["M1"], "gene_ids": [["2", "3"]]})
    table, audit, metadata = module_enrichment(
        modules, ["1", "2", "3", "5", "6"], project["resolved_paths"]["processed"], minimum_genes=2,
    )
    assert len(table) == 2
    assert set(table.overlap_gene_count) == {0, 2}
    assert table.background_gene_count.eq(4).all()
    assert table.module_eligible_gene_count.eq(2).all()
    assert table.loc[table.overlap_gene_count.eq(2), "p_value"].iloc[0] == pytest.approx(1 / 6)
    assert table.loc[table.overlap_gene_count.eq(2), "q_value"].iloc[0] == pytest.approx(1 / 3)
    assert metadata["independent_validation"] is False
    assert metadata["resources"]["GO"]["status"] == "missing"
    assert audit.empty


def test_v02_enrichment_unknown_and_duplicate_retained_in_audit(project: dict) -> None:
    from cardio_mechanism_system.statistics import module_enrichment
    path = project["resolved_paths"]["processed"] / "reactome_gene_pathway.parquet"
    original = pd.read_parquet(path)
    table = pd.concat([original, original.iloc[:1], original.iloc[:1].assign(gene_id="999")], ignore_index=True)
    table.to_parquet(path, index=False)
    _, audit, metadata = module_enrichment(
        pd.DataFrame({"module_id": ["M1"], "gene_ids": [["2", "3"]]}),
        ["1", "2", "3", "5", "6"], project["resolved_paths"]["processed"], minimum_genes=2,
    )
    assert {"outside_candidate_universe", "duplicate_annotation"} == set(audit.reason)
    assert metadata["resources"]["Reactome"]["counts"]["removed_count"] == 2


def test_v02_zero_feedback_identical_to_baseline(project: dict, resources: tuple) -> None:
    graph, _, seeds, _, _ = resources
    project["modules"]["feedback_strength"] = 0.
    result = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    baseline = run_rwr(compose_transition_matrix(graph.relations, project["relation_budget"]), seeds,
                       tolerance=1e-10, max_iterations=500)
    assert np.array_equal(result.scores, baseline.scores[:, 0])


def test_v02_degree_controls_deterministic_and_descriptive(project: dict, resources: tuple) -> None:
    from cardio_mechanism_system.statistics import degree_controls
    graph, _, seeds, _, _ = resources
    mechanism = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    first, nulls, metadata = degree_controls(
        mechanism.modules, graph.node_map, graph.relations["gene_gene"], mechanism.scores, runs=20, seed=8,
    )
    second, repeat, _ = degree_controls(
        mechanism.modules, graph.node_map, graph.relations["gene_gene"], mechanism.scores, runs=20, seed=8,
    )
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(nulls, repeat)
    assert not metadata["post_selection_adjusted"]
    assert first.matched_null_tail_fraction.between(1 / 21, 1).all()


def test_v02_seed_stability_and_membership_consensus(project: dict, resources: tuple) -> None:
    from cardio_mechanism_system.mechanism import membership_consensus
    graph, _, seeds, _, _ = resources
    project["stability"]["leiden_seed_runs"] = 3
    base = learn_mechanism(graph.relations, graph.node_map, seeds, project, seed=42)
    modules, runs = module_stability(base, graph.relations, graph.node_map, seeds, project, seed=42)
    assert runs.loc[runs["mode"].eq("leiden_seed")].groupby("module_id").size().eq(3).all()
    consensus = membership_consensus(modules, runs)
    assert consensus.membership_frequency.between(0, 1).all()
    assert modules.stability_jaccard_q05.le(modules.stability_jaccard_q95).all()


def test_v02_selection_rejects_test_and_prefers_no_feedback() -> None:
    from cardio_mechanism_system.benchmark import select_feedback
    table = pd.DataFrame({
        "disease_id": [D1, D1], "split": ["validation"] * 2, "strength": [0., .5],
        "reference_positive_count": [1, 1], "recall_at_20": [1., 1.],
    })
    assert select_feedback(table, "recall_at_20")[0] == 0.
    with pytest.raises(ValueError, match="validation-only"):
        select_feedback(table.assign(split="test"), "recall_at_20")
    with pytest.raises(ValueError, match="identical"):
        select_feedback(table.assign(disease_id=[D1, D2]), "recall_at_20")


def test_v02_macro_includes_uncovered_and_bootstrap_seed() -> None:
    from cardio_mechanism_system.benchmark import aggregate_metrics
    from phenotype_network_v0.evaluation.ranking_metrics import evaluate_ordered_ranking
    rows = []
    for disease, positives, family in ((D1, {"1"}, "F1"), (D2, {"999"}, "F2"), (D3, set(), "F3")):
        values = evaluate_ordered_ranking(["1", "2"], positives)
        rows.append({"fold": 0, "disease_id": disease, "disease_family_id": family, "method": "rwr", **values})
    table = pd.DataFrame(rows)
    a, _ = aggregate_metrics(table, runs=50, seed=7)
    b, _ = aggregate_metrics(table, runs=50, seed=7)
    pd.testing.assert_frame_equal(a, b)
    overall = a.loc[a.scope.eq("overall")].set_index("metric")
    assert overall.loc["mrr", "estimate"] == .5
    assert overall.loc["mrr", "labelled_disease_count"] == 2
    assert overall.loc["best_positive_rank", "metric_disease_count"] == 1
    assert overall.loc["best_positive_rank", "missing_metric_count"] == 2


def test_v02_strict_evidence_requires_overlap_and_tuning_review(project: dict, tmp_path: Path) -> None:
    path = tmp_path / "strict.parquet"
    table = pd.DataFrame({
        "disease_id": [D3], "gene_id": ["2"], "source_database": ["held_out_experiment"],
        "source_version": ["v1"], "evidence_id": ["e1"], "used_in_graph": [False],
        "used_in_ranking": [False], "used_in_tuning": [False],
        "overlap_review_status": ["no_overlap_verified"], "review_reference": ["synthetic_review"],
    })
    table.to_parquet(path, index=False)
    settings = {**project["evidence"], "independent_table": path, "strict_independence": True, "ranker_sources": ["OMIM"]}
    evidence, _, _ = external_evidence(project["resolved_paths"]["processed"], D3, ["2"], settings, [])
    assert "independent_disease_support" in set(evidence.kind)
    table["used_in_tuning"] = True
    table.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="tuning"):
        external_evidence(project["resolved_paths"]["processed"], D3, ["2"], settings, [])
    table["used_in_tuning"] = False
    table["source_database"] = "OMIM"
    table.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="source reused"):
        external_evidence(project["resolved_paths"]["processed"], D3, ["2"], settings, [])


def test_v02_frozen_sources_must_match(project: dict, resources: tuple) -> None:
    from cardio_mechanism_system.ranking import FrozenHiPhiveStore
    _, query, _, _, _ = resources
    store = FrozenHiPhiveStore(project["resolved_paths"]["hiphive_store"])
    assert store.rank(query, [str(i) for i in range(1, 7)]).iloc[0].gene_id == "2"
    with pytest.raises(ValueError, match="source parameters"):
        FrozenHiPhiveStore(project["resolved_paths"]["hiphive_store"], expected_params="mouse,fish,ppi")


def test_v02_end_to_end_statistics_report(project: dict, resources: tuple) -> None:
    _, _, _, payload, _ = resources
    project["statistics"] = {"enabled": True, "degree_null_runs": 10, "annotation_minimum_genes": 2}
    folder = run_system(project, payload, run_id="statistics")
    assert (folder / "module_enrichment.parquet").exists()
    assert (folder / "degree_controls.parquet").exists()
    assert (folder / "membership_consensus.parquet").exists()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert not manifest["module_statistics"]["post_selection_calibrated"]
    assert "选择后校准" in (folder / "REPORT.md").read_text(encoding="utf-8")


def test_v02_core_input_missing_data_audited(project: dict) -> None:
    from cardio_mechanism_system.readiness import prepare_core_inputs
    folder = prepare_core_inputs(project, run_id="core")
    assert len(pd.read_parquet(folder / "input_audit.parquet")) == 3
    table = pd.read_parquet(folder / "gwas_mapping_proposals.parquet")
    assert table.review_status.eq("pending").all()
    assert not table.usable_as_independent_evidence.any()


def _complete_benchmark_fixture(project: dict) -> None:
    """Give the tiny validation disease a matching, label-free score query."""
    processed, store = project["resolved_paths"]["processed"], project["resolved_paths"]["hiphive_store"]
    phenotypes = pd.read_parquet(processed / "cardiovascular_disease_phenotypes.parquet")
    pd.concat([phenotypes, phenotypes.assign(disease_id=D2)]).to_parquet(
        processed / "cardiovascular_disease_phenotypes.parquet", index=False,
    )
    scores = pd.read_parquet(store / "scores.parquet")
    pd.concat([scores, scores.assign(disease_id=D2)]).to_parquet(store / "scores.parquet", index=False)
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    manifest["scores_sha256"] = file_hash(store / "scores.parquet")
    write_json(store / "manifest.json", manifest)
    labels = pd.read_parquet(processed / "cardiovascular_disease_genes.parquet")
    pd.concat([labels, labels.assign(disease_id=D2)]).to_parquet(processed / "cardiovascular_disease_genes.parquet", index=False)
    project["benchmark"] = {"feedback_strengths": [0., .5], "bootstrap_runs": 10}


def test_v02_benchmark_freeze_selection_resume_and_source_protection(project: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from cardio_mechanism_system import benchmark
    _complete_benchmark_fixture(project)
    processed = project["resolved_paths"]["processed"]
    original_evaluate = benchmark._evaluate_frozen

    def checked(predictions: pd.DataFrame, disease: str, folder: Path, *args: object) -> list:
        assert (folder / disease.replace(":", "_") / "freeze.json").exists()
        if folder.name == "test":
            assert (folder.parent / "selection.json").exists()
        return original_evaluate(predictions, disease, folder, *args)

    monkeypatch.setattr(benchmark, "_evaluate_frozen", checked)
    before = file_hash(processed / "cardiovascular_disease_genes.parquet")
    folder = benchmark.run_benchmark(project, run_id="bench", folds=[0])
    summary = pd.read_parquet(folder / "summary.parquet")
    assert set(summary.method) == {"rwr", "hiphive", "feedback_0", "feedback_0.5", "feedback_selected"}
    assert json.loads((folder / "manifest.json").read_text())["completed_test_diseases"] == 1
    assert before == file_hash(processed / "cardiovascular_disease_genes.parquet")
    repeated = benchmark.run_benchmark(project, run_id="bench", folds=[0], resume=True)
    pd.testing.assert_frame_equal(summary, pd.read_parquet(repeated / "summary.parquet"))
    with pytest.raises(FileExistsError):
        benchmark.run_benchmark(project, run_id="bench", folds=[0])
    project["propagation"]["alpha"] = .4
    with pytest.raises(ValueError, match="contract differs"):
        benchmark.run_benchmark(project, run_id="bench", folds=[0], resume=True)


def test_v02_benchmark_resume_checks_graph_outputs(project: dict) -> None:
    from cardio_mechanism_system.benchmark import run_benchmark
    _complete_benchmark_fixture(project)
    folder = run_benchmark(project, run_id="graph_guard", folds=[0])
    (folder / "fold_0/graph/graph_qc.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Shared graph artifact checksum"):
        run_benchmark(project, run_id="graph_guard", folds=[0], resume=True)


def test_v02_pending_gwas_proposals_rejected(project: dict, tmp_path: Path) -> None:
    processed = project["resolved_paths"]["processed"]
    pd.DataFrame({"gene_id": ["2"], "trait": ["disease"], "mapping_method": ["symbol_only"]}).to_parquet(
        processed / "gwas_gene_support.parquet", index=False,
    )
    mapping = tmp_path / "proposals.parquet"
    pd.DataFrame({
        "disease_id": [D3], "trait": ["disease"], "mapping_method": ["candidate"], "review_status": ["pending"],
    }).to_parquet(mapping, index=False)
    with pytest.raises(ValueError, match="Unreviewed GWAS"):
        external_evidence(processed, D3, ["2"], {**project["evidence"], "gwas_disease_map": mapping}, [])


def test_v02_enabled_statistics_handles_empty_modules(project: dict, resources: tuple) -> None:
    _, _, _, payload, _ = resources
    project["modules"]["minimum_genes"] = 7
    project["statistics"] = {"enabled": True, "degree_null_runs": 3, "annotation_minimum_genes": 2}
    folder = run_system(project, payload, run_id="empty_stats")
    assert pd.read_parquet(folder / "module_enrichment.parquet").empty
    assert pd.read_parquet(folder / "degree_controls.parquet").empty
    assert pd.read_parquet(folder / "membership_consensus.parquet").empty


def test_v02_source_ablation_missing_stores_not_fabricated(project: dict, tmp_path: Path) -> None:
    from cardio_mechanism_system.ablation import run_source_ablation
    specification = tmp_path / "sources.yaml"
    specification.write_text(yaml.safe_dump({
        "schema_version": 1, "sources": {
            "all": {"store": str(project["resolved_paths"]["hiphive_store"]), "prioritiser_params": ""},
            "no_human": {"store": str(tmp_path / "missing"), "prioritiser_params": "mouse,fish,ppi"},
        },
    }), encoding="utf-8")
    folder = run_source_ablation(project, specification=specification, benchmark_dir=tmp_path / "none", run_id="missing")
    assert json.loads((folder / "manifest.json").read_text())["status"] == "not_ready"
    assert not (folder / "summary.parquet").exists()


def test_v02_source_ablation_freezes_identical_inputs_and_checks_resources(
    project: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    from cardio_mechanism_system import ablation
    from cardio_mechanism_system.benchmark import run_benchmark
    _complete_benchmark_fixture(project)
    reference = run_benchmark(project, run_id="source_reference", folds=[0])
    original = project["resolved_paths"]["hiphive_store"]
    variant = tmp_path / "no_human"
    shutil.copytree(original, variant)
    manifest = json.loads((variant / "manifest.json").read_text())
    manifest["provenance"]["prioritiserParams"] = "mouse,fish,ppi"
    write_json(variant / "manifest.json", manifest)
    specification = tmp_path / "sources.yaml"
    specification.write_text(yaml.safe_dump({
        "schema_version": 1, "sources": {
            "all": {"store": str(original), "prioritiser_params": ""},
            "no_human": {"store": str(variant), "prioritiser_params": "mouse,fish,ppi"},
        },
    }), encoding="utf-8")
    original_evaluate = ablation._evaluate_frozen

    def checked(predictions: pd.DataFrame, disease: str, folder: Path, *args: object) -> list:
        assert (folder / disease.replace(":", "_") / "freeze.json").exists()
        return original_evaluate(predictions, disease, folder, *args)

    monkeypatch.setattr(ablation, "_evaluate_frozen", checked)
    folder = ablation.run_source_ablation(project, specification=specification, benchmark_dir=reference, run_id="source_ok")
    assert json.loads((folder / "manifest.json").read_text())["status"] == "complete"
    metrics = pd.read_parquet(folder / "disease_metrics.parquet")
    assert set(metrics.method) == {"rwr", "hiphive_source_all", "hiphive_source_no_human"}
    summary = pd.read_parquet(folder / "summary.parquet")
    assert {"hit_at_1", "recall_at_500"} <= set(summary.metric)
    deltas = pd.read_parquet(folder / "paired_deltas.parquet")
    assert {"rwr", "hiphive_source_all"} == set(deltas.reference)
    assert set(deltas.loc[deltas.reference.eq("hiphive_source_all"), "metric"]) >= {"mrr", "recall_at_500"}
    manifest["provenance"]["version"] = "different"
    write_json(variant / "manifest.json", manifest)
    with pytest.raises(ValueError, match="same official program"):
        ablation.run_source_ablation(project, specification=specification, benchmark_dir=reference, run_id="bad_resources")


def test_v02_zero_frequency_is_excluded_not_malformed(resources: tuple) -> None:
    graph, _, _, payload, hpo = resources
    payload["phenotypes"] = [{"id": H1, "weight": 0}, {"id": H2, "weight": 1}]
    query, audit, qc = normalize_query(payload, hpo, graph.node_map)
    assert query.hpo_ids == (H2,)
    assert audit.reason.tolist() == ["zero_weight_excluded"]
    assert qc["removed_count"] == 1 and qc["unresolved_count"] == 0
    payload["phenotypes"] = [{"id": H1, "weight": 0}]
    query, _, _ = normalize_query(payload, hpo, graph.node_map)
    with pytest.raises(ValueError, match="No valid HPO"):
        seed_vector(query, graph.node_map, graph.hpo_ic)


def test_v02_recompute_stale_hpo_without_labels_and_preserve_old_store(
    project: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from cardio_mechanism_system import preparation
    from cardio_mechanism_system.ranking import FrozenHiPhiveStore
    original = project["resolved_paths"]["hiphive_store"]
    before = file_hash(original / "scores.parquet")
    path = project["resolved_paths"]["processed"] / "cardiovascular_disease_phenotypes.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame.hpo_id.eq(H1), "frequency_weight"] = 0
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="explicit live recomputation"):
        preparation.prepare_hiphive_inputs(project, run_id="offline_stale")
    provenance = tmp_path / "service.json"
    write_json(provenance, {"version": "synthetic"})
    requests = []

    def fake(query: object, candidates: list, config: dict) -> tuple:
        requests.append(query.hpo_ids)
        assert query.hpo_ids == (H2,)
        assert not hasattr(query, "positive_gene_ids")
        return rank_scores(candidates, np.arange(6, dtype=float)), pd.DataFrame(), {}

    monkeypatch.setattr(preparation, "live_hiphive", fake)
    folder = preparation.prepare_hiphive_inputs(
        project, run_id="repaired", allow_service=True, service_provenance=provenance,
    )
    assert requests == [(H2,)]
    assert file_hash(original / "scores.parquet") == before
    store = FrozenHiPhiveStore(folder)
    assert tuple(store.table.loc[D3].hpo_ids) == (H2,)
    counts = json.loads((folder / "preparation_counts.json").read_text())
    assert counts["recomputed_queries"] == 1 and counts["removed_hpo_records"] == 1
    preparation.prepare_hiphive_inputs(
        project, run_id="repaired", allow_service=True, service_provenance=provenance, resume=True,
    )
    assert len(requests) == 1
    with pytest.raises(ValueError, match="provenance"):
        preparation.prepare_hiphive_inputs(project, run_id="no_declaration", allow_service=True)


def test_v02_prepare_matching_store_reuses_offline(project: dict) -> None:
    from cardio_mechanism_system.preparation import prepare_hiphive_inputs
    folder = prepare_hiphive_inputs(project, run_id="matching")
    counts = json.loads((folder / "preparation_counts.json").read_text())
    assert counts["old_store_reused_queries"] == 1 and counts["recomputed_queries"] == 0


@pytest.mark.parametrize("params", ["human", "mouse,fish,ppi", "human,mouse,fish"])
def test_source_change_recomputes_every_query_without_old_score_reuse(
    project: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: str,
) -> None:
    from cardio_mechanism_system import preparation
    from cardio_mechanism_system.ranking import FrozenHiPhiveStore
    _complete_benchmark_fixture(project)
    original = project["resolved_paths"]["hiphive_store"]
    before = file_hash(original / "scores.parquet")
    with pytest.raises(ValueError, match="explicit live"):
        preparation.prepare_hiphive_inputs(project, run_id="forbidden", prioritiser_params=params)
    assert not (project["resolved_paths"]["output_root"] / "forbidden").exists()
    declaration = tmp_path / "service.json"
    write_json(declaration, {"version": "synthetic", "prioritiserParams": params})
    calls = []

    def fake(query: object, candidates: list, config: dict) -> tuple:
        calls.append(query.disease_id)
        assert config["prioritiser_params"] == params
        assert query.hpo_ids == (H1, H2)
        return rank_scores(candidates, np.arange(6, dtype=float)), pd.DataFrame(), {}

    monkeypatch.setattr(preparation, "live_hiphive", fake)
    folder = preparation.prepare_hiphive_inputs(
        project, run_id="new_source", allow_service=True, service_provenance=declaration,
        prioritiser_params=params,
    )
    assert calls == [D2, D3]
    counts = json.loads((folder / "preparation_counts.json").read_text())
    assert counts["recomputed_queries"] == 2 and counts["old_store_reused_queries"] == 0
    assert counts["source_mode_changed"] and counts["prioritiser_params"] == params
    store = FrozenHiPhiveStore(folder, expected_params=params)
    assert store.table.loc[D3].hiphive_scores.tolist() == list(range(6))
    assert file_hash(original / "scores.parquet") == before
    preparation.prepare_hiphive_inputs(
        project, run_id="new_source", allow_service=True, service_provenance=declaration,
        prioritiser_params=params, resume=True,
    )
    assert calls == [D2, D3]
    checkpoint = folder / "queries" / D3.replace(":", "_") / "ranking.parquet"
    pd.DataFrame({"tampered": [1]}).to_parquet(checkpoint)
    with pytest.raises(ValueError, match="checksum"):
        preparation.prepare_hiphive_inputs(
            project, run_id="new_source", allow_service=True, service_provenance=declaration,
            prioritiser_params=params, resume=True,
        )


@pytest.mark.parametrize("declaration", [
    {"version": "different", "prioritiserParams": "human"},
    {"version": "synthetic", "prioritiserParams": ""},
])
def test_source_generation_requires_matching_resources_and_mode(project: dict, tmp_path: Path, declaration: dict) -> None:
    from cardio_mechanism_system.preparation import prepare_hiphive_inputs
    path = tmp_path / "service.json"
    write_json(path, declaration)
    with pytest.raises(ValueError, match="identical official resources"):
        prepare_hiphive_inputs(
            project, run_id="bad_source", allow_service=True, service_provenance=path,
            prioritiser_params="human",
        )


@pytest.mark.parametrize("params", ["human,human", "human,unknown", " human", "ppi,"])
def test_source_generation_rejects_invalid_modes(project: dict, params: str) -> None:
    from cardio_mechanism_system.preparation import prepare_hiphive_inputs
    with pytest.raises(ValueError, match="Invalid HiPhive source"):
        prepare_hiphive_inputs(project, run_id="invalid", prioritiser_params=params)


def test_completed_source_ablation_independent_verifier(project: dict, tmp_path: Path) -> None:
    import runpy
    from cardio_mechanism_system.ablation import run_source_ablation
    from cardio_mechanism_system.benchmark import run_benchmark

    _complete_benchmark_fixture(project)
    reference = run_benchmark(project, run_id="verify_reference", folds=[0])
    original = project["resolved_paths"]["hiphive_store"]
    sources = {"all": {"store": str(original), "prioritiser_params": ""}}
    # Deliberately different synthetic source scores; no official resources.
    for offset, (name, params) in enumerate((
        ("human_only", "human"), ("no_human", "mouse,fish,ppi"), ("no_ppi", "human,mouse,fish"),
    ), 1):
        folder = tmp_path / name
        folder.mkdir()
        table = pd.read_parquet(original / "scores.parquet")
        table["hiphive_scores"] = [np.roll(np.arange(6, dtype=float) / 6, offset).tolist()] * len(table)
        table.to_parquet(folder / "scores.parquet", index=False)
        manifest = json.loads((original / "manifest.json").read_text())
        manifest["provenance"]["prioritiserParams"] = params
        manifest["scores_sha256"] = file_hash(folder / "scores.parquet")
        write_json(folder / "manifest.json", manifest)
        write_json(folder / "preparation_counts.json", {
            "labels_used": False, "old_store_reused_queries": 0, "recomputed_queries": 1,
        })
        sources[name] = {"store": str(folder), "prioritiser_params": params}
    root = project["resolved_paths"]["output_root"] / "verify_sources"
    root.mkdir()
    spec = root / "source_specification.yaml"
    spec.write_text(yaml.safe_dump({"schema_version": 1, "sources": sources}), encoding="utf-8")
    output = run_source_ablation(project, specification=spec, benchmark_dir=reference, run_id="verify_sources")
    script = Path(__file__).resolve().parents[2] / "scripts/verify_hiphive_source_ablation.py"
    api = runpy.run_path(str(script))
    result, diagnostics = api["verify"](output, reference)
    assert result["status"] == "complete" and result["disease_count"] == 1
    assert len(diagnostics) == 5 and result["independent_metric_value_checks"] == 90
    assert result["strict_discovery_allowed"] is False
    path = output / "summary.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "estimate"] = 99.
    table.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="checksum"):
        api["verify"](output, reference)


def test_unlabelled_case_comparison_keeps_labels_quarantined(
    project: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cardio_mechanism_system.case_comparison import run_case_comparison

    packet = tmp_path / "packet"
    packet.mkdir()
    payload = disease_payload(D3, project["resolved_paths"])
    (packet / "minimal_query.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    write_json(packet / "manifest.json", {
        "status": "prepared_pending_expert_review", "disease_id": D3, "fold": 0,
        "patient_data_used": False, "gene_recovery_evaluation_enabled": False,
        "independent_validation_approved_count": 0, "phenotype_curation": {"active_query_count": 2},
        "output_sha256": {"packet/minimal_query.yaml": file_hash(packet / "minimal_query.yaml")},
    })
    project["modules"]["feedback_strength"] = 0
    project["statistics"] = {
        "enabled": True, "degree_null_runs": 2, "annotation_minimum_genes": 2, "fdr_threshold": .05,
    }
    store = project["resolved_paths"]["hiphive_store"]
    store_manifest = json.loads((store / "manifest.json").read_text())
    store_manifest["provenance"] = {
        "version": project["ranking"]["resource_versions"]["exomiser"],
        "knowledge_base": {"url": (
            "https://example.org/"
            f"{project['ranking']['resource_versions']['phenotype_database']}_phenotype.zip"
        )},
    }
    write_json(store / "manifest.json", store_manifest)
    original_read = pd.read_parquet

    def guarded(path: Path, *args: object, **kwargs: object) -> pd.DataFrame:
        assert Path(path).name not in {"cardiovascular_disease_genes.parquet", "gwas_gene_support.parquet"}
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    output = run_case_comparison(project, packet, run_id="synthetic_case_comparison", top_k=3)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["labels_used"] is False
    diagnostics = manifest["diagnostics"]
    assert diagnostics["primary_ranking_changed"] is False
    assert diagnostics["network_ranking_equals_zero_feedback_rwr"] is True
    summary = pd.read_parquet(output / "method_summary.parquet")
    assert len(summary) == 3 and summary.same_hiphive_primary_ranking.all()
    assert set(summary.candidate_count) == {6}
    assert not (output.parent / payload["query_id"] / "metrics.json").exists()
    import runpy
    verifier = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/verify_coronary_case_comparison.py"))
    checked = verifier["verify"](output)
    assert checked["status"] == "complete" and checked["candidate_count"] == 6
    assert checked["independent_ordinary_enrichment_checks"] == 2
    assert checked["frozen_score_candidate_checks"] == 6
    assert checked["raw_response_candidate_checks"] == 0
    report_manifest = json.loads((output.parent / payload["query_id"] / "manifest.json").read_text())
    assert Path(report_manifest["effective_ranking"]["store"]) == store
    with pytest.raises(FileExistsError):
        run_case_comparison(project, packet, run_id="synthetic_case_comparison")
    store_manifest["provenance"]["version"] = "different"
    write_json(store / "manifest.json", store_manifest)
    with pytest.raises(ValueError, match="resources differ"):
        run_case_comparison(project, packet, run_id="wrong_resources")
    assert not (project["resolved_paths"]["output_root"] / "wrong_resources").exists()
    with pytest.raises(ValueError, match="score store checksum"):
        verifier["verify"](output)
    store_manifest["provenance"]["version"] = project["ranking"]["resource_versions"]["exomiser"]
    write_json(store / "manifest.json", store_manifest)
    (packet / "minimal_query.yaml").write_text(yaml.safe_dump({**payload, "fold": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        run_case_comparison(project, packet, run_id="changed_query")
    summary.loc[0, "candidate_count"] = 999
    summary.to_parquet(output / "method_summary.parquet", index=False)
    with pytest.raises(ValueError, match="checksum"):
        verifier["verify"](output)


@pytest.mark.parametrize("change", ["feedback", "evidence", "engine", "statistics"])
def test_case_comparison_rejects_changed_protocol(project: dict, tmp_path: Path, change: str) -> None:
    from cardio_mechanism_system.case_comparison import run_case_comparison

    project["modules"]["feedback_strength"] = 0
    project["statistics"] = {"enabled": True}
    if change == "feedback":
        project["modules"]["feedback_strength"] = .5
    elif change == "evidence":
        project["evidence"]["gwas_disease_map"] = tmp_path / "unreviewed.parquet"
    elif change == "engine":
        project["ranking"]["engine"] = "rwr"
    else:
        project["statistics"]["enabled"] = False
    with pytest.raises(ValueError, match="requires HiPhive"):
        run_case_comparison(project, tmp_path / "not_read", run_id="bad_protocol")
