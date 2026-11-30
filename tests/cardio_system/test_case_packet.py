"""Small synthetic case curation fixtures; no external downloads or rankings."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from cardio_mechanism_system.case_packet import (
    curate_phenotypes, fetch_source_metadata, prepare_coronary_case_packet,
)
from cardio_mechanism_system.io import file_hash
from cardio_mechanism_system.query import normalize_query

H1, H2, H3 = "HP:0000001", "HP:0000002", "HP:0000003"
D1 = "MONDO:0000001"


def candidate(term: str, role: str = "defining") -> dict:
    return {
        "id": term, "role": role, "references": ["hpo"], "location": "synthetic definition",
        "note": "synthetic, not an observed patient", "label_zh": "测试",
    }


@pytest.fixture
def case_project(tmp_path: Path) -> tuple[Path, dict]:
    for name in ("configs", "data/processed", "data/interim", "data/raw/mondo", "data/folds/fold_0"):
        (tmp_path / name).mkdir(parents=True)
    processed = tmp_path / "data/processed"
    pd.DataFrame({
        "hpo_id": [H1, H2], "hpo_name": ["defining", "conditional"],
        "definition": ["synthetic one", "synthetic two"],
        "is_obsolete": [False, False], "replaced_by": [None, None],
    }).to_parquet(processed / "hpo_nodes.parquet", index=False)
    pd.DataFrame({
        "original_hpo_id": [H3], "replacement_hpo_id": [H1],
    }).to_parquet(tmp_path / "data/interim/obsolete_hpo_mapping.parquet", index=False)
    pd.DataFrame({"disease_id": ["MONDO:0000002"], "hpo_id": [H1]}).to_parquet(
        processed / "cardiovascular_disease_phenotypes.parquet", index=False,
    )
    pd.DataFrame({"disease_id": ["MONDO:0000002"], "gene_id": ["1"]}).to_parquet(
        processed / "cardiovascular_disease_genes.parquet", index=False,
    )
    pd.DataFrame({
        "trait": ["Exact synthetic", "Broader synthetic", "unselected"],
        "pubmed_id": ["123", "234", "345"], "gene_id": ["1", "2", "3"],
        "mapping_method": ["symbol_only"] * 3, "p_value": [1e-10] * 3,
    }).to_parquet(processed / "gwas_gene_support.parquet", index=False)
    (tmp_path / "data/raw/mondo/synthetic.obo").write_text(
        f"format-version: 1.2\n\n[Term]\nid: {D1}\nname: coronary synthetic\n"
        'def: "Synthetic definition." [TEST:1]\nis_a: MONDO:0000002 ! broad\n'
        '\nxref: TEST:1\n\n[Term]\nid: MONDO:0000002\nname: broader\n',
        encoding="utf-8",
    )
    (tmp_path / "data/folds/fold_0/train_diseases.txt").write_text("MONDO:0000002\n", encoding="utf-8")
    config = {
        "schema_version": 1, "project_root": "..", "curated_on": "2026-10-22",
        "case_id": "synthetic",
        "disease": {
            "id": D1, "name": "coronary synthetic", "name_zh": "测试",
            "defining_hpo": H1, "scope": "synthetic only",
            "broader_disease_id": "MONDO:0000002", "broader_disease_name": "broader",
        },
        "paths": {
            "hpo_nodes": "data/processed/hpo_nodes.parquet",
            "obsolete_mapping": "data/interim/obsolete_hpo_mapping.parquet",
            "mondo_obo": "data/raw/mondo/synthetic.obo",
            "disease_phenotypes": "data/processed/cardiovascular_disease_phenotypes.parquet",
            "disease_genes": "data/processed/cardiovascular_disease_genes.parquet",
            "gwas": "data/processed/gwas_gene_support.parquet", "folds": "data/folds",
            "processed_root": "data/processed/packets", "source_root": "data/interim/sources",
            "output_root": "outputs/cases",
        },
        "sources": [
            {"id": "hpo", "kind": "local_ontology", "path_key": "hpo_nodes", "version": "synthetic"},
            {"id": "paper", "kind": "gwas", "doi": "10.1234/test", "pmid": "123",
             "title": "synthetic", "location": "abstract", "claim": "synthetic"},
        ],
        "phenotypes": [candidate(H1), candidate(H2, "conditional_imaging")],
        "scenarios": [{"id": "hypothetical", "hpo_ids": [H1, H2], "required_observation": "review first"}],
        "unmapped_features": [{
            "original_label": "non-HPO measure", "source_id": "paper", "location": "Methods",
            "reason": "no reliable equivalent", "used_in_models": False,
        }],
        "gwas_traits": [
            {"trait": "Exact synthetic", "scope": "pending", "source_id": "paper"},
            {"trait": "Broader synthetic", "scope": "broader_not_equivalent", "source_id": "paper"},
        ],
        "review_questions": ["Review scope before ranking."],
    }
    path = tmp_path / "configs/case.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, config


def test_packet_keeps_evidence_inactive_and_query_compatible(case_project: tuple[Path, dict]) -> None:
    path, _ = case_project
    root = path.parent.parent
    raw = root / "data/raw/mondo/synthetic.obo"
    original_hash = file_hash(raw)
    output = prepare_coronary_case_packet(path, run_id="first")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["clinical_profile_approved"] is False
    assert manifest["model_ranking_run"] is False
    assert manifest["independent_validation_approved_count"] == 0
    assert manifest["existing_exact_disease_known_gene_count"] == 0
    assert manifest["phenotype_curation"]["active_query_count"] == 1
    assert manifest["phenotype_curation"]["quarantined_count"] == 1
    assert manifest["gwas_selection"]["input_count"] == 3
    assert manifest["gwas_selection"]["output_count"] == 2
    assert manifest["gwas_selection"]["removed_count"] == 1
    assert manifest["source_verification"]["unresolved_count"] == 1
    assert manifest["source_verification"]["local_gwas_overlapping_publication_count"] == 1
    assert manifest["unmapped_features"]["unresolved_count"] == 1
    processed = root / "data/processed/packets/first"
    proposals = pd.read_parquet(processed / "gwas_mapping_proposals.parquet")
    assert proposals.review_status.eq("pending").all()
    assert not proposals.usable_as_independent_evidence.any()
    scenarios = pd.read_parquet(processed / "review_scenarios.parquet")
    assert not scenarios.used_in_models.any()
    assert not list(output.glob("*evidence*.parquet"))
    query = yaml.safe_load((output / "minimal_query.yaml").read_text(encoding="utf-8"))
    nodes = pd.read_parquet(root / "data/processed/hpo_nodes.parquet")
    graph = pd.DataFrame({"node_id": [H1, H2], "node_type": ["phenotype"] * 2})
    normalized, audit, _ = normalize_query(query, nodes, graph)
    assert normalized.hpo_ids == (H1,)
    assert audit.empty
    for relative, checksum in manifest["output_sha256"].items():
        assert file_hash(root / relative) == checksum
    assert file_hash(raw) == original_hash
    before = file_hash(output / "manifest.json")
    with pytest.raises(FileExistsError):
        prepare_coronary_case_packet(path, run_id="first")
    assert file_hash(output / "manifest.json") == before


def test_obsolete_duplicates_and_malformed_are_audited(case_project: tuple[Path, dict]) -> None:
    path, _ = case_project
    root = path.parent.parent
    nodes = pd.read_parquet(root / "data/processed/hpo_nodes.parquet")
    obsolete = pd.read_parquet(root / "data/interim/obsolete_hpo_mapping.parquet")
    candidates = [
        candidate(H3), candidate(H1), candidate("HP:9999999"), candidate(H2, "risk_factor"),
        "not a record", {**candidate(H2), "references": ["missing_source"]},
    ]
    frame, audit, qc = curate_phenotypes(candidates, nodes, obsolete, {"hpo"})
    assert list(frame.hpo_id) == [H1, H2]
    assert list(frame.original_hpo_id) == [H3, H2]
    assert frame.loc[frame.hpo_id.eq(H2), "active_in_minimal_query"].tolist() == [False]
    assert set(audit.reason) == {
        "obsolete_replaced", "duplicate_hpo_excluded", "unknown_or_unresolved_obsolete_hpo",
        "quarantined_not_observed_or_approved", "malformed_or_missing_provenance",
    }
    assert qc == {
        "input_count": 6, "output_count": 2, "removed_count": 4,
        "unresolved_count": 3, "active_query_count": 1, "quarantined_count": 1,
    }


@pytest.mark.parametrize("role", ["risk_factor", "complication", "subtype", "nonspecific", "alternative_mechanism"])
def test_nondefining_roles_never_become_inputs(role: str) -> None:
    nodes = pd.DataFrame({
        "hpo_id": [H1], "hpo_name": ["one"], "is_obsolete": [False], "definition": ["synthetic"],
    })
    frame, _, _ = curate_phenotypes([candidate(H1, role)], nodes, pd.DataFrame(), {"hpo"})
    assert not frame.active_in_minimal_query.any()


@pytest.mark.parametrize("run_id", ["..", ".", "../escape", "bad/name", ""])
def test_unsafe_run_id_rejected(case_project: tuple[Path, dict], run_id: str) -> None:
    path, _ = case_project
    with pytest.raises(ValueError, match="Unsafe"):
        prepare_coronary_case_packet(path, run_id=run_id)


def test_raw_output_and_training_disease_rejected(case_project: tuple[Path, dict]) -> None:
    path, config = case_project
    unsafe = deepcopy(config)
    unsafe["paths"]["output_root"] = "data/raw/new"
    path.write_text(yaml.safe_dump(unsafe), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe output"):
        prepare_coronary_case_packet(path, run_id="bad")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (path.parent.parent / "data/folds/fold_0/train_diseases.txt").write_text(D1 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="training split"):
        prepare_coronary_case_packet(path, run_id="training")


def test_source_snapshots_are_verified_without_network(
    case_project: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, config = case_project
    cache = path.parent.parent / "data/interim/frozen_sources"
    calls = []

    def fake_api(url: str) -> dict:
        calls.append(url)
        if "crossref.org" in url:
            return {"message": {"DOI": "10.1234/TEST", "container-title": ["Synthetic Journal"]}}
        return {"resultList": {"result": [{
            "doi": "10.1234/test", "id": "123", "source": "MED",
            "title": "Synthetic source", "pubYear": "2020",
        }]}}

    monkeypatch.setattr("cardio_mechanism_system.case_packet._json_api", fake_api)
    fetch_source_metadata(config["sources"], cache)
    assert len(calls) == 2
    with pytest.raises(FileExistsError):
        fetch_source_metadata(config["sources"], cache)
    monkeypatch.setattr(
        "cardio_mechanism_system.case_packet._json_api",
        lambda url: pytest.fail("Offline cache build must not use network"),
    )
    output = prepare_coronary_case_packet(path, run_id="verified", source_cache=cache)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_verification"]["cross_verified_article_count"] == 1
    assert manifest["source_verification"]["unresolved_count"] == 0
    registry = pd.read_parquet(path.parent.parent / "data/processed/packets/verified/source_registry.parquet")
    assert not registry.independent_validation_approved.any()


def test_synthetic_outputs_deterministic_and_portable(
    case_project: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _ = case_project
    root = path.parent.parent
    monkeypatch.chdir(root / "data/raw")
    first = prepare_coronary_case_packet(path, run_id="a", data_root=root)
    second = prepare_coronary_case_packet(path, run_id="b", data_root=root)
    assert (first / "minimal_query.yaml").read_bytes() == (second / "minimal_query.yaml").read_bytes()
    for name in ("phenotypes", "source_registry", "quarantined_gwas_records", "input_audit", "review_scenarios"):
        pd.testing.assert_frame_equal(
            pd.read_parquet(root / f"data/processed/packets/a/{name}.parquet"),
            pd.read_parquet(root / f"data/processed/packets/b/{name}.parquet"),
        )


def test_outcome_scenario_and_duplicate_source_rejected(case_project: tuple[Path, dict]) -> None:
    path, config = case_project
    config["phenotypes"][1]["role"] = "complication"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="risks and outcomes"):
        prepare_coronary_case_packet(path, run_id="outcome")
    config["sources"].append({**config["sources"][1], "id": "same_doi"})
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate source DOI"):
        prepare_coronary_case_packet(path, run_id="duplicate")


def test_https_fallback_keeps_certificate_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    from cardio_mechanism_system.case_packet import _json_api

    def failed_open(*args: object, **kwargs: object) -> None:
        raise OSError("synthetic TLS reset")

    def fake_run(args: list[str], **kwargs: object) -> SimpleNamespace:
        assert "--insecure" not in args and "-k" not in args
        assert args[-2:] == ["=https", "https://example.org/api"]
        assert kwargs.get("shell", False) is False
        return SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr("cardio_mechanism_system.case_packet.urlopen", failed_open)
    monkeypatch.setattr("cardio_mechanism_system.case_packet.shutil.which", lambda name: "curl")
    monkeypatch.setattr("cardio_mechanism_system.case_packet.subprocess.run", fake_run)
    assert _json_api("https://example.org/api") == {"ok": True}


def test_failed_source_fetch_is_retained(
    case_project: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, config = case_project

    def fail(url: str) -> dict:
        raise OSError("synthetic unavailability")

    monkeypatch.setattr("cardio_mechanism_system.case_packet._json_api", fail)
    cache = path.parent.parent / "data/interim/failed_sources"
    fetch_source_metadata(config["sources"], cache)
    for provider in ("crossref", "europepmc"):
        record = json.loads((cache / f"paper.{provider}.json").read_text(encoding="utf-8"))
        assert record["status"] == "failed"
        assert record["error"] == "synthetic unavailability"


@pytest.mark.parametrize("patch", [{"role": []}, {"references": [[]]}, {"references": "hpo"}])
def test_nested_malformed_records_are_audited(patch: dict) -> None:
    nodes = pd.DataFrame({"hpo_id": [H1], "hpo_name": ["one"], "is_obsolete": [False]})
    frame, audit, qc = curate_phenotypes(
        [{**candidate(H1), **patch}], nodes, pd.DataFrame(), {"hpo"},
    )
    assert frame.empty
    assert audit.reason.tolist() == ["malformed_or_missing_provenance"]
    assert qc["unresolved_count"] == 1


def test_mismatched_pmid_cannot_pass_cross_verification(
    case_project: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, config = case_project
    cache = path.parent.parent / "data/interim/mismatched"

    def wrong_metadata(url: str) -> dict:
        if "crossref.org" in url:
            return {"message": {"DOI": "10.1234/test"}}
        return {"resultList": {"result": [{
            "doi": "10.1234/test", "id": "999", "source": "MED",
            "title": "Wrong PMID", "pubYear": "2020",
        }]}}

    monkeypatch.setattr("cardio_mechanism_system.case_packet._json_api", wrong_metadata)
    fetch_source_metadata(config["sources"], cache)
    output = prepare_coronary_case_packet(path, run_id="mismatch", source_cache=cache)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_verification"]["cross_verified_article_count"] == 0
    assert manifest["source_verification"]["unresolved_count"] == 1
