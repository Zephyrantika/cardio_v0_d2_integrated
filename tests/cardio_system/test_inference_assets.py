"""Synthetic portability and safety checks for research-independent inference."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.inference_assets import InferenceAssets, RELATIONS, asset_path, write_query_result, write_rejected_input
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve


@pytest.fixture
def assets(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "assets"
    root.mkdir()
    nodes = pd.DataFrame({"node_index": range(4), "node_id": ["HP:0000001", "1", "2", "R-HSA-1"],
        "node_type": ["phenotype", "gene", "gene", "pathway"]})
    nodes.to_parquet(root / "nodes.parquet", index=False)
    pd.DataFrame(columns=["child_hpo_id", "parent_hpo_id"]).to_parquet(root / "ontology.parquet", index=False)
    def matrix(edges: list[tuple[int, int]]) -> csr_matrix:
        return csr_matrix((np.ones(len(edges)), ([i for i, _ in edges], [j for _, j in edges])), shape=(4, 4))
    graph = {"hpo_gene": matrix([(0, 1)]), "gene_hpo": matrix([(1, 0)]),
        "gene_gene": matrix([(1, 2), (2, 1)]), "gene_pathway": matrix([(1, 3)]), "pathway_gene": matrix([(3, 1)])}
    for key in RELATIONS:
        save_npz(root / f"{key}.npz", graph.get(key, matrix([])))
    budget = {"phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6, "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3}}
    config = {"schema_version": 1, "default_method": "C0_clamped_Leiden", "seed": 42,
        "assets": {"nodes": "nodes.parquet", "ontology": "ontology.parquet", **{r: f"{r}.npz" for r in RELATIONS}},
        "relation_budget": budget, "solver": dict(continuation=.7, tolerance=1e-12, max_iterations=500, trajectory_steps=20),
        "modules": dict(top_genes=2, top_pathways=1, minimum_genes=1, maximum_genes=3, resolution=1.), "maximum_path_edges": 6}
    path = root / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return root, path


def test_minimal_load_creates_no_research_outputs_and_preserves_c0(assets: tuple[Path, Path]) -> None:
    root, path = assets
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    value = InferenceAssets.load(root, path)
    actual, _, counts = value.infer([dict(hpo_id="HP:0000001", weight=1., source="synthetic")])
    expected = sparse_graph_solve(JointOperator.from_relations(value.relations, value.config["relation_budget"]),
        np.array([1., 0., 0., 0.]), np.zeros(4), **value.config["solver"])
    np.testing.assert_array_equal(actual.result.scores, expected.scores)
    assert before == sorted(p.relative_to(root) for p in root.rglob("*"))
    assert counts["unresolved_count"] == 0
    assert not (root / "outputs").exists()


def test_assets_relocate_and_new_query_keeps_full_universe(assets: tuple[Path, Path], tmp_path: Path) -> None:
    root, _ = assets
    moved = tmp_path / "another_server"
    shutil.copytree(root, moved)
    value = InferenceAssets.load(moved, Path("config.json"))
    records = [dict(hpo_id="HP:0000001", weight=1., source="synthetic", value=4.2, unit="synthetic")]
    source = tmp_path / "query.json"
    source.write_text(json.dumps(records), encoding="utf-8")
    result = write_query_result(value, records, source, tmp_path / "result")
    assert result["genes"] == 2
    assert not result["independent_validation"]
    assert not result["module_significance_tested"]
    assert result["HiPhive"] == "optional_legacy_component_not_called"
    audit = pd.read_parquet(tmp_path / "result/input_audit.parquet")
    assert "4.2" in audit.original_record.iloc[0]
    with pytest.raises(FileExistsError):
        write_query_result(value, records, source, tmp_path / "result")
    with pytest.raises(ValueError, match="data/raw"):
        write_query_result(value, records, source, moved / "data/raw/result")


@pytest.mark.parametrize("name", ["../escape", "missing.npz"])
def test_missing_or_escaping_assets_fail_closed(assets: tuple[Path, Path], name: str) -> None:
    root, _ = assets
    with pytest.raises((ValueError, FileNotFoundError)):
        asset_path(root, name)


def test_tampered_dimensions_are_rejected(assets: tuple[Path, Path]) -> None:
    root, path = assets
    save_npz(root / "gene_gene.npz", csr_matrix((3, 3)))
    with pytest.raises(ValueError, match="dimensions"):
        InferenceAssets.load(root, path)


def test_expected_hash_mismatch_rejected(assets: tuple[Path, Path]) -> None:
    root, path = assets
    config = json.loads(path.read_text(encoding="utf-8"))
    config["asset_hashes"] = {name: "wrong" for name in config["assets"].values()}
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="hashes"):
        InferenceAssets.load(root, path)


def test_malformed_document_is_retained_and_raw_protected(assets: tuple[Path, Path], tmp_path: Path) -> None:
    root, _ = assets
    source = tmp_path / "broken.json"
    source.write_text("{broken", encoding="utf-8")
    output = tmp_path / "rejected"
    write_rejected_input(root, source, output, "{broken", "malformed_JSON")
    table = pd.read_parquet(output / "input_audit.parquet")
    assert table.original_record.tolist() == ["{broken"]
    assert not table.included.any()
    assert json.loads((output / "input_counts.json").read_text())["unresolved_count"] == 1
    with pytest.raises(ValueError, match="data/raw"):
        write_rejected_input(root, source, root / "data/raw/rejected", "{broken", "malformed_JSON")
