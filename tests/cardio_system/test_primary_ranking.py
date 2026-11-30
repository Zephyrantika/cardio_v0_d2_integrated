"""Small contracts for official primary ranks and independent network output."""
from __future__ import annotations

import io
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.inference_assets import InferenceAssets, RELATIONS, write_query_result
from cardio_mechanism_system.primary_ranking import OfficialService, managed_hiphive, primary_query, score_primary, write_primary_query


@pytest.fixture
def tiny(tmp_path: Path) -> InferenceAssets:
    root = tmp_path / "portable"
    root.mkdir()
    pd.DataFrame(dict(node_index=range(4), node_id=["HP:0000001", "HP:0000002", "2", "10"],
        node_type=["phenotype", "phenotype", "gene", "gene"])).to_parquet(root / "nodes.parquet", index=False)
    pd.DataFrame(dict(child_hpo_id=["HP:0000002"], parent_hpo_id=["HP:0000001"])).to_parquet(root / "ontology.parquet", index=False)
    edges = {"hpo_hpo": [(0, 1), (1, 0)], "hpo_gene": [(1, 2)], "gene_hpo": [(2, 1)], "gene_gene": [(2, 3), (3, 2)]}
    for r in RELATIONS:
        pairs = edges.get(r, [])
        save_npz(root / (r + ".npz"), csr_matrix((np.ones(len(pairs)), ([i for i, _ in pairs], [j for _, j in pairs])), shape=(4, 4)))
    config = dict(schema_version=1, default_method="C0_clamped_Leiden", seed=42,
        assets={"nodes": "nodes.parquet", "ontology": "ontology.parquet", **{r: r + ".npz" for r in RELATIONS}},
        relation_budget={"phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
            "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6, "gene_participates_in_pathway": .25},
            "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3}},
        modules=dict(top_genes=2, top_pathways=0, minimum_genes=1, maximum_genes=3, resolution=1.),
        solver=dict(continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20), maximum_path_edges=6)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return InferenceAssets.load(root, Path("config.json"))


def service() -> OfficialService:
    return OfficialService(dict(engine="official_hiphive", protocol="knowledge_assisted", prioritiser_params="",
        endpoint="http://localhost/unused", resource_versions={"exomiser": "synthetic"}), {})


def response(request: object, timeout: float) -> io.BytesIO:
    payload = json.loads(request.data)
    assert set(payload) == {"phenotypes", "genes", "prioritiser", "prioritiserParams", "limit"}
    assert payload["prioritiserParams"] == ""
    assert "weight" not in payload
    terms = [dict(id=h) for h in payload["phenotypes"]]
    return io.BytesIO(json.dumps({"results": [dict(geneId=10, score=.9, queryPhenotypeTerms=terms),
        dict(geneId=2, score=.1, queryPhenotypeTerms=terms)]}).encode())


def test_primary_is_official_order_and_c0_is_exactly_preserved(tiny: InferenceAssets, tmp_path: Path) -> None:
    records = [dict(hpo_id="HP:0000002", weight=1., source="fixture")]
    source = tmp_path / "query.json"
    source.write_text(json.dumps(records), encoding="utf-8")
    output = tmp_path / "primary"
    m = write_primary_query(tiny, records, source, output, service(), opener=response)
    actual = pd.read_parquet(output / "gene_rankings.parquet")
    assert actual.gene_id.tolist() == ["10", "2"]
    assert actual.score.tolist() == [.9, .1]
    write_query_result(tiny, records, source, tmp_path / "baseline")
    for name in ["gene_rankings", "modules", "explanation_paths", "feedback_rounds", "input_audit"]:
        pd.testing.assert_frame_equal(pd.read_parquet(output / f"mechanism/{name}.parquet"),
            pd.read_parquet(tmp_path / f"baseline/{name}.parquet"))
    assert not m["primary_scores_blended"] and not m["local_paths_explain_HiPhive"]
    assert not m["strict_discovery_allowed"] and not m["labels_used"]
    assert not m["module_significance_tested"]
    with pytest.raises(FileExistsError):
        write_primary_query(tiny, records, source, output, service(), opener=response)


def test_identical_boundary_terms_weights_only_affect_c0(tiny: InferenceAssets) -> None:
    records = [dict(hpo_id="HP:0000001", weight=1, source="fixture"),
        dict(hpo_id="HP:0000002", weight=2, source="fixture"),
        dict(hpo_id="HP:0000002", weight=3, source="duplicate")]
    query, audit, counts = primary_query(records, tiny)
    assert query.hpo_ids == ("HP:0000002",)
    assert query.phenotypes.weight.tolist() == [3]
    assert counts == dict(input_count=3, output_count=1, removed_count=2, unresolved_count=0)
    assert set(audit.reason) == {"accepted", "redundant_explicit_ancestor", "duplicate_max_weight"}


def test_missing_hpo_confirmation_fails_instead_of_fallback(tiny: InferenceAssets, tmp_path: Path) -> None:
    records = [dict(hpo_id="HP:0000002", weight=1, source="fixture")]
    source = tmp_path / "q.json"
    source.write_text(json.dumps(records), encoding="utf-8")
    def bad(request: object, timeout: float) -> io.BytesIO:
        return io.BytesIO(b'{"results":[{"geneId":2,"score":1}]}')
    with pytest.raises(ValueError, match="HPO set"):
        write_primary_query(tiny, records, source, tmp_path / "failed", service(), opener=bad)
    assert not (tmp_path / "failed/gene_rankings.parquet").exists()
    assert (tmp_path / "failed/official_response.json").exists()
    assert json.loads((tmp_path / "failed/failure.json").read_text())["status"] == "failed_no_primary_fallback"


def test_unmapped_candidates_retained_and_numeric_ties(tiny: InferenceAssets) -> None:
    query, _, _ = primary_query([dict(hpo_id="HP:0000002", source="fixture")], tiny)
    def tied(request: object, timeout: float) -> io.BytesIO:
        return io.BytesIO(b'{"results":[{"geneId":10,"score":0,"queryPhenotypeTerms":[{"id":"HP:0000002"}]},{"geneId":2,"score":0}]}')
    ranks, audit, _ = score_primary(query, ["10", "2", "99"], service().ranking, opener=tied)
    assert ranks.gene_id.tolist() == ["2", "10", "99"]
    assert ranks.scored.tolist() == [True, True, False]
    assert "99" in audit.original_id.tolist()


@pytest.mark.parametrize("term,weight,source", [("HP:9999999", 1, "fixture"), ("HP:0000002", -1, "fixture"), ("HP:0000002", 1, "")])
def test_bad_records_are_audited_before_any_service_call(tiny: InferenceAssets, tmp_path: Path, term: str, weight: int, source: str) -> None:
    src = tmp_path / "q.json"
    src.write_text("[]", encoding="utf-8")
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        write_primary_query(tiny, [dict(hpo_id=term, weight=weight, source=source)], src, out, service(), opener=response)
    assert pd.read_parquet(out / "input_audit.parquet").shape[0] == 1
    assert not (out / "official_request.json").exists()


def test_primary_output_respects_raw_immutability_and_relocation(tiny: InferenceAssets, tmp_path: Path) -> None:
    moved = tmp_path / "server"
    shutil.copytree(tiny.root, moved)
    assets = InferenceAssets.load(moved, Path("config.json"))
    with pytest.raises(ValueError, match="data/raw"):
        write_primary_query(assets, [], tmp_path / "missing", moved / "data/raw/bad", service())
    assert not (moved / "data/raw").exists()


def test_source_mode_cannot_silently_change(tiny: InferenceAssets) -> None:
    query, _, _ = primary_query([dict(hpo_id="HP:0000002", source="fixture")], tiny)
    with pytest.raises(ValueError, match="all-source"):
        score_primary(query, ["2", "10"], {**service().ranking, "prioritiser_params": "human"}, opener=response)


def test_resource_tampering_stops_before_starting_java(tmp_path: Path) -> None:
    (tmp_path / "official.jar").write_bytes(b"tampered")
    config = dict(service=dict(port=18891, resource_hashes={"official.jar": "wrong"}))
    with pytest.raises(ValueError, match="hash mismatch"):
        with managed_hiphive(config, tmp_path, tmp_path / "logs"):
            pytest.fail("must not start a service")
