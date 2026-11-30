"""Synthetic list enrichment and official-response freezing contracts."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.case_comparison import _freeze_live_query, ordinary_pathway_analysis
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.query import PhenotypeQuery
from cardio_mechanism_system.ranking import load_frozen_hiphive, rank_scores


@pytest.fixture
def annotation_data(tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    pd.DataFrame({
        "gene_id": ["1", "2", "3", "4", "999", "1"],
        "pathway_id": ["R-HSA-1", "R-HSA-1", "R-HSA-2", "R-HSA-2", "R-HSA-3", "R-HSA-1"],
    }).to_parquet(tmp_path / "reactome_gene_pathway.parquet", index=False)
    pd.DataFrame({
        "pathway_id": ["R-HSA-1", "R-HSA-2", "R-HSA-3"],
        "pathway_name": ["synthetic one", "synthetic two", "outside"],
    }).to_parquet(tmp_path / "reactome_pathways.parquet", index=False)
    ranking = rank_scores(["1", "2", "3", "4", "5", "6"], np.array([1., .5, .5, .5, 0., 0.]),
                          np.array([True] * 5 + [False]))
    return ranking, tmp_path


def test_fixed_top_k_ties_and_complete_bh_family(annotation_data: tuple) -> None:
    ranking, processed = annotation_data
    result, audit, meta, excluded = ordinary_pathway_analysis(
        ranking, ranking.gene_id, processed, top_k=2, minimum_genes=2,
    )
    assert len(result) == 2  # Include the zero-overlap term in the correction.
    assert result.loc[result.term_id.eq("R-HSA-2"), "p_value"].item() == 1
    assert meta["cutoff_tied_gene_count"] == 3 and meta["cutoff_ties_selected"] == 1
    assert meta["resources"]["Reactome"]["annotated_candidate_background"] == 4
    assert meta["selected_gene_count"] == 2 and meta["removed_from_selected_count"] == 4
    assert set(audit.reason) == {"outside_candidate_universe", "duplicate_annotation"}
    assert set(excluded.selection_reason) == {"below_fixed_top_k", "nonpositive_score", "unmapped_by_exomiser"}
    assert meta["independent_validation"] is False


def test_zero_scores_never_padded_into_gene_set(annotation_data: tuple) -> None:
    ranking, processed = annotation_data
    result, _, meta, excluded = ordinary_pathway_analysis(
        ranking, ranking.gene_id, processed, top_k=300, minimum_genes=2,
    )
    assert meta["selected_gene_count"] == 4 and len(excluded) == 2
    assert set(result.module_eligible_gene_count) == {4}


@pytest.mark.parametrize("change", ["duplicate", "missing", "order", "ties", "nonfinite"])
def test_invalid_candidate_ranking_rejected(annotation_data: tuple, change: str) -> None:
    ranking, processed = annotation_data
    candidates = ranking.gene_id.tolist()
    if change == "duplicate":
        ranking.loc[1, "gene_id"] = "1"
    elif change == "missing":
        ranking = ranking.iloc[:-1]
    elif change == "order":
        ranking = ranking.iloc[::-1]
    elif change == "ties":
        ranking.loc[[1, 2], "gene_id"] = ["3", "2"]
    else:
        ranking.loc[0, "score"] = np.nan
    with pytest.raises(ValueError):
        ordinary_pathway_analysis(ranking, candidates, processed, top_k=2, minimum_genes=2)


def test_exact_live_response_frozen_without_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cardio_mechanism_system import case_comparison

    query = PhenotypeQuery("case", "MONDO:0000001", 0, pd.DataFrame({"hpo_id": ["HP:0000001"]}), pd.DataFrame())
    provenance = {
        "version": "15.1.0", "phenotype_only": True, "prioritiser": "hiphive", "prioritiserParams": "",
        "jar": {"bytes": 1, "sha256": "synthetic_jar"},
        "knowledge_base": {"bytes": 2, "sha256": "synthetic_db", "url": "https://example.org/2512_phenotype.zip"},
    }
    settings = {
        "endpoint": "http://127.0.0.1/synthetic", "resource_versions": {
            "exomiser": "15.1.0", "phenotype_database": "2512",
        },
    }
    declaration, verification = tmp_path / "service.json", tmp_path / "assets.json"
    write_json(declaration, provenance)
    write_json(verification, {
        "assets": {k: provenance[k] for k in ("jar", "knowledge_base")},
        "extracted_resources": [{"file": "synthetic"}],
    })
    response = json.dumps({"results": [{
        "geneId": 1, "score": .8, "queryPhenotypeTerms": [{"id": "HP:0000001"}],
    }]}).encode()

    def fake(request: object, *, timeout: float) -> io.BytesIO:
        payload = json.loads(request.data)
        assert payload["phenotypes"] == ["HP:0000001"] and payload["genes"] == [1, 2]
        assert "disease_id" not in payload and "labels" not in payload
        return io.BytesIO(response)

    monkeypatch.setattr(case_comparison, "urlopen", fake)
    store = tmp_path / "store"
    _freeze_live_query(store, query, ["1", "2"], settings, declaration, verification)
    ranking, audit, metadata = load_frozen_hiphive(store, query, ["1", "2"], expected_params="")
    assert ranking.gene_id.tolist() == ["1", "2"] and ranking.scored.tolist() == [True, False]
    assert len(audit) == 1 and metadata["labels_used"] is False
    manifest = json.loads((store / "manifest.json").read_text())
    assert manifest["official_response_sha256"] == file_hash(store / "official_response.json")
    assert (store / "official_response.json").read_bytes() == response
    assert manifest["strict_discovery_allowed"] is False
    with pytest.raises(FileExistsError):
        _freeze_live_query(store, query, ["1", "2"], settings, declaration, verification)
    with pytest.raises(ValueError, match="candidates/order"):
        load_frozen_hiphive(store, query, ["2", "1"], expected_params="")
    settings["resource_versions"]["phenotype_database"] = "other"
    with pytest.raises(ValueError, match="provenance"):
        _freeze_live_query(tmp_path / "wrong", query, ["1", "2"], settings, declaration, verification)
