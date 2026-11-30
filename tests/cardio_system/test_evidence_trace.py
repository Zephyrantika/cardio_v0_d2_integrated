"""Synthetic-only evidence lineage and read-only execution contracts."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.evidence_trace import (
    candidate_coverage, check_hashes, extract_matches, run_trace,
    trace_destinations, trace_matches, trace_summary,
)
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.ranking import rank_scores

H1, H2, OLD = "HP:0000001", "HP:0000002", "HP:9999999"
D1, D2, D3, D4, D5 = [f"MONDO:{n:07d}" for n in range(1, 6)]


def evidence(gene: str = "1", disease: str = "OMIM:1", hpo: str = H1) -> dict:
    return {
        "score": .8, "model": {
            "modelId": f"{disease}_{gene}", "organism": "HUMAN",
            "disease": {
                "diseaseId": disease, "diseaseName": "synthetic", "associatedGeneId": int(gene),
                "diseaseType": "DISEASE", "inheritanceMode": "AD", "phenotypeIds": [hpo],
            },
        },
        "bestPhenotypeMatches": [{
            "query": {"id": H1}, "match": {"id": hpo}, "lcs": {"id": H1}, "score": .8, "simj": 1.,
        }],
    }


def response_fixture() -> tuple[dict, pd.DataFrame]:
    ranking = rank_scores(["1", "2", "3", "4", "5", "6", "7", "8"],
                          np.array([.8] * 7 + [0.]), np.array([True] * 7 + [False]))
    results = [{
        "geneId": n, "geneSymbol": f"SYN{n}", "score": .8, "queryPhenotypeTerms": [{"id": H1}],
        "phenotypeEvidence": [], "diseaseMatches": [], "ppiEvidence": [],
    } for n in range(1, 8)]
    results[0]["phenotypeEvidence"] = [evidence(hpo=OLD)]
    results[0]["diseaseMatches"] = [evidence(hpo=OLD)]  # Exact duplicate presentation.
    results[1]["phenotypeEvidence"] = [evidence("2", "ORPHANET:2")]
    results[2]["phenotypeEvidence"] = [evidence("3", "OMIM:3")]
    results[3]["phenotypeEvidence"] = [evidence("4", "OMIM:4")]
    results[4]["phenotypeEvidence"] = [evidence("5", "OMIM:5")]
    results[5]["phenotypeEvidence"] = [evidence("6", "OMIM:3", H2)]
    animal = {
        "score": .3, "model": {"modelId": "MGI:1", "organism": "MOUSE", "entrezGeneId": 7},
        "bestPhenotypeMatches": [{"query": {"id": H1}, "match": {"id": "MP:0000001"}}],
    }
    results[6]["phenotypeEvidence"] = [animal]
    results[6]["ppiEvidence"] = [evidence("1")]
    results.append({
        "geneId": -1, "geneSymbol": "GENE:8", "score": 0.,
        "queryPhenotypeTerms": [{"id": H1}],
        "phenotypeEvidence": [], "diseaseMatches": [], "ppiEvidence": [],
    })
    return {"results": results, "params": {"phenotypes": [H1]}}, ranking


def source_tables() -> dict:
    diseases = ["OMIM:1", "ORPHA:2", "OMIM:3", "OMIM:4", "OMIM:5", "OMIM:3"]
    canonical = [D1, D2, D3, D4, D5, D3]
    genes = pd.DataFrame({
        "original_disease_id": diseases, "disease_id": canonical,
        "gene_id": ["1", "2", "3", "4", "5", "6"],
        "decision": ["eligible"] * 6, "existing_old_dg": [True] * 6,
        "source_row": list(range(2, 8)),
    })
    phenotypes = pd.DataFrame({
        "original_disease_id": diseases, "hpo_id": [H1] * 5 + [H2],
        "decision": ["eligible"] * 4 + ["negative_or_zero_original_parent", "eligible"],
        "parent_positive": [True] * 4 + [False, True],
        "parent_negative": [False] * 4 + [True, False], "canonical_parent_veto": [False] * 6,
        "source_row": list(range(2, 8)), "corroborating_parent_keys": [[f"synthetic:{n}"] for n in range(6)],
        "existing_old_disease_hpo": [True] * 6,
    })
    return {
        "genes": genes, "phenotypes": phenotypes,
        "mapping": pd.DataFrame({"original_disease_id": diseases[:5], "disease_id": canonical[:5]}),
        "obsolete": pd.DataFrame({"original_hpo_id": [OLD], "replacement_hpo_id": [H1]}),
        "hpo_nodes": pd.DataFrame({"hpo_id": [H1, H2]}),
        "edges": pd.DataFrame({"hpo_id": [H1], "gene_id": ["2"], "weight": [.4],
                               "contributing_disease_ids": [[D2]]}),
        "ic": pd.DataFrame({"hpo_id": [H1, H2], "ic": [2., 0.]}),
        "splits": {"train": {D2, D3, D5}, "val": {D4}, "test": set()},
        "embargo": pd.DataFrame({"disease_id": [D4], "exclusion_reasons": [["heldout_family"]]}),
        "prior_projection": pd.DataFrame(columns=["original_disease_id", "gene_id", "hpo_id", "projection_decision"]),
        "candidates": set(str(n) for n in range(1, 9)),
    }


def test_exact_identity_obsolete_duplicates_scope_and_polarity() -> None:
    response, ranking = response_fixture()
    matches, audit = extract_matches(response, ranking, [H1])
    traced = trace_matches(matches, **source_tables())
    assert audit.empty and len(traced) == 9 and traced.duplicate_of.ne("").sum() == 1
    one = traced.loc[traced.gene_id.eq("1")].iloc[0]
    assert one.match_hpo_id == H1 and one.hpo_mapping == "unique_obsolete_replacement"
    assert one.trace_reason == "outside_current_training_cohort" and one.reviewable_absent_support
    two = traced.loc[traced.gene_id.eq("2")].iloc[0]
    assert two.original_disease_id == "ORPHA:2" and two.trace_reason == "present_same_source"
    assert traced.loc[traced.gene_id.eq("3"), "trace_reason"].item() == "permitted_training_assertion_missing_edge"
    heldout = traced.loc[traced.gene_id.eq("4")].iloc[0]
    assert heldout.source_qualified and heldout.trace_reason == "heldout_disease_or_family"
    assert not heldout.reviewable_absent_support
    negative = traced.loc[traced.gene_id.eq("5")].iloc[0]
    assert negative.parent_negative and not negative.source_qualified and not negative.reviewable_absent_support
    assert traced.loc[traced.gene_id.eq("6"), "trace_reason"].item() == "nonpositive_or_missing_current_ic"
    ppi = traced.loc[traced.role.eq("ppi_neighbour")].iloc[0]
    assert ppi.gene_id == "7" and ppi.source_gene_id == "1"
    assert traced.loc[traced.organism.eq("MOUSE"), "trace_reason"].item() == "cross_species_not_direct_hpo_edge"
    coverage = candidate_coverage(ranking, response, traced, source_tables()["edges"])
    seven = coverage.loc[coverage.gene_id.eq("7")].iloc[0]
    assert seven.has_ppi_neighbour_model and not seven.has_own_human_model
    assert not coverage.loc[coverage.gene_id.eq("8"), "scored"].item()
    summary = trace_summary(coverage, traced, audit)
    assert summary["all_candidates"]["candidate_count"] == 8
    assert summary["all_candidates"]["has_own_reviewable_absent_exact_support"] == 2


def test_no_canonical_subtype_or_ppi_transfer() -> None:
    response, ranking = response_fixture()
    matches, _ = extract_matches(response, ranking, [H1])
    tables = source_tables()
    tables["phenotypes"].loc[0, "original_disease_id"] = "OMIM:999"
    # A same-canonical alias is not enough: original assertion identity must match.
    tables["mapping"] = pd.concat([tables["mapping"], pd.DataFrame({
        "original_disease_id": ["OMIM:999"], "disease_id": [D1],
    })], ignore_index=True)
    traced = trace_matches(matches, **tables)
    assert not traced.loc[traced.source_gene_id.eq("1"), "source_qualified"].any()


@pytest.mark.parametrize("change", ["duplicate", "missing", "score", "query", "status"])
def test_stale_or_incomplete_frozen_response_rejected(change: str) -> None:
    response, ranking = response_fixture()
    if change == "duplicate":
        response["results"].append(deepcopy(response["results"][0]))
    elif change == "missing":
        response["results"].pop()
    elif change == "score":
        response["results"][0]["score"] = .9
    elif change == "query":
        response["results"][0]["queryPhenotypeTerms"] = [{"id": H2}]
    else:
        response["results"][-1]["geneId"] = 8
    with pytest.raises(ValueError):
        extract_matches(response, ranking, [H1])


def test_malformed_evidence_is_retained_and_audited() -> None:
    response, ranking = response_fixture()
    response["results"][0]["phenotypeEvidence"] = [None, {"model": "broken"}]
    response["results"][1]["ppiEvidence"] = "broken"
    matches, audit = extract_matches(response, ranking, [H1])
    assert len(audit) == 3
    assert matches.structural_decision.eq("malformed").sum() == 2
    traced = trace_matches(matches, **source_tables())
    assert traced.loc[traced.structural_decision.eq("malformed"), "trace_reason"].eq("malformed_evidence").all()


def test_empty_evidence_preserves_candidates() -> None:
    response, ranking = response_fixture()
    for row in response["results"]:
        for name in ("phenotypeEvidence", "diseaseMatches", "ppiEvidence"):
            row[name] = []
    matches, audit = extract_matches(response, ranking, [H1])
    traced = trace_matches(matches, **source_tables())
    coverage = candidate_coverage(ranking, response, traced, source_tables()["edges"])
    assert len(coverage) == 8 and not coverage.has_own_human_model.any()
    assert trace_summary(coverage, traced, audit)["evidence_occurrences"] == 0


def test_leakage_duplicate_mapping_edges_and_determinism() -> None:
    response, ranking = response_fixture()
    matches, _ = extract_matches(response, ranking, [H1])
    tables = source_tables()
    first = trace_matches(matches, **tables)
    pd.testing.assert_frame_equal(first, trace_matches(matches, **tables))
    tables["edges"].loc[0, "contributing_disease_ids"] = [D4]
    with pytest.raises(ValueError, match="Non-training"):
        trace_matches(matches, **tables)
    tables = source_tables()
    tables["mapping"] = pd.concat([tables["mapping"], tables["mapping"].head(1)])
    with pytest.raises(ValueError, match="Ambiguous"):
        trace_matches(matches, **tables)
    tables = source_tables()
    tables["edges"] = pd.concat([tables["edges"], tables["edges"]])
    with pytest.raises(ValueError, match="Duplicate training"):
        trace_matches(matches, **tables)


def test_new_destinations_and_checksum_tampering(tmp_path: Path) -> None:
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    source = raw / "immutable.txt"
    source.write_text("synthetic", encoding="utf-8")
    expected = file_hash(source)
    check_hashes(raw, {"immutable.txt": expected})
    with pytest.raises(ValueError, match="checksum"):
        check_hashes(raw, {"../raw/immutable.txt": "wrong"})
    source.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        check_hashes(raw, {"immutable.txt": expected})
    with pytest.raises(ValueError, match="Unsafe"):
        trace_destinations(tmp_path, raw, "test", [raw])
    with pytest.raises(ValueError, match="Unsafe run"):
        trace_destinations(tmp_path, tmp_path / "outputs", "../bad", [raw])
    data, output = trace_destinations(tmp_path, tmp_path / "outputs", "test", [raw])
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        trace_destinations(tmp_path, tmp_path / "outputs", "test", [raw])
    assert not data.exists()


def frozen_case(tmp_path: Path) -> tuple[Path, Path, str]:
    """Build a complete tiny local case and previously qualified source audit."""
    response, ranking = response_fixture()
    tables = source_tables()
    fold = tmp_path / "data/folds/fold_0"
    processed = tmp_path / "data/processed"
    run_id = "synthetic_knowledge"
    knowledge = processed / "hiphive_knowledge" / run_id
    kout = tmp_path / "outputs/hiphive_knowledge" / run_id
    export = tmp_path / "data/interim/hiphive_knowledge" / run_id
    comparison = tmp_path / "outputs/cases/synthetic/comparison"
    report = comparison.parent / "synthetic_report"
    store = tmp_path / "outputs/store"
    for p in (fold, knowledge / "fold_0", kout, export, comparison, report, store,
              processed / "background_expansion/fold_0"):
        p.mkdir(parents=True)
    tables["edges"].to_parquet(fold / "phenotype_gene_edges.parquet", index=False)
    tables["ic"].to_parquet(fold / "train_hpo_ic.parquet", index=False)
    pd.DataFrame({"gene_id": sorted(tables["candidates"], key=int)}).to_parquet(
        fold / "candidate_gene_universe.parquet", index=False)
    for part in ("train", "val", "test"):
        (fold / f"{part}_diseases.txt").write_text("\n".join(sorted(tables["splits"][part])), encoding="utf-8")
    tables["hpo_nodes"].to_parquet(processed / "hpo_nodes.parquet", index=False)
    tables["obsolete"].to_parquet(tmp_path / "data/interim/obsolete_hpo_mapping.parquet", index=False)
    tables["embargo"].to_parquet(processed / "background_expansion/fold_0/embargo.parquet", index=False)
    for key, name in (("genes", "gene_decisions"), ("phenotypes", "phenotype_decisions"), ("mapping", "disease_mapping")):
        tables[key].to_parquet(knowledge / f"{name}.parquet", index=False)
    tables["prior_projection"].to_parquet(knowledge / "fold_0/projection_decisions.parquet", index=False)
    pd.DataFrame({
        "source_record_key": ["synthetic:0"], "parent_status": ["positive"],
    }).to_parquet(knowledge / "corroborating_parent_assertions.parquet", index=False)
    write_json(kout / "contract.json", {
        "default_graph_modified": False, "heldout_dg_labels": "never_read",
        "inputs": {
            "obsolete": {"sha256": file_hash(tmp_path / "data/interim/obsolete_hpo_mapping.parquet")},
            "fold_0_blocked": {"sha256": file_hash(processed / "background_expansion/fold_0/embargo.parquet")},
        },
    })
    write_json(kout / "manifest.json", {
        "status": "complete", "processed": {
            p.relative_to(knowledge).as_posix(): file_hash(p) for p in knowledge.rglob("*.parquet")
        }, "outputs": {"contract.json": file_hash(kout / "contract.json")},
    })
    write_json(export / "contract.json", {"official_jar": {"sha256": "synthetic"}, "phenotype_package_label": "test"})
    write_json(export / "manifest.json", {"artifacts": {"contract.json": file_hash(export / "contract.json")}})
    write_json(store / "official_response.json", response)
    pd.DataFrame({"synthetic": [True]}).to_parquet(store / "scores.parquet", index=False)
    write_json(store / "manifest.json", {
        "labels_used": False, "strict_discovery_allowed": False, "gene_ids": ranking.gene_id.tolist(),
        "provenance": {"jar": {"sha256": "synthetic"}},
        "scores_sha256": file_hash(store / "scores.parquet"),
        "official_response_sha256": file_hash(store / "official_response.json"),
    })
    ranking.to_parquet(report / "primary_ranking.parquet", index=False)
    write_json(report / "manifest.json", {
        "output_sha256": {"primary_ranking.parquet": file_hash(report / "primary_ranking.parquet")},
    })
    write_json(comparison / "contract.json", {
        "disease_id": "MONDO:9999999", "hpo_ids": [H1],
        "graph": {"fold": 0, "input_sha256": {
            "data/folds/fold_0/phenotype_gene_edges.parquet": file_hash(fold / "phenotype_gene_edges.parquet"),
        }},
        "effective_parameters": {"ranking": {"resource_versions": {"phenotype_database": "test"}}},
    })
    write_json(comparison / "manifest.json", {
        "status": "complete", "labels_used": False, "report_directory": str(report),
        "report_manifest_sha256": file_hash(report / "manifest.json"),
        "output_sha256": {"contract.json": file_hash(comparison / "contract.json")},
    })
    return comparison, store, run_id


def test_synthetic_end_to_end_read_only_independent_verification(tmp_path: Path) -> None:
    comparison, store, knowledge_id = frozen_case(tmp_path)
    existing = {p: file_hash(p) for p in tmp_path.rglob("*") if p.is_file()}
    output = run_trace(tmp_path, comparison, store, knowledge_id, tmp_path / "outputs/traces", "synthetic")
    verifier = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/verify_coronary_evidence_trace.py"))
    result = verifier["verify"](output)
    assert result["status"] == "passed" and result["candidate_checks"] == 8
    assert all(file_hash(p) == expected for p, expected in existing.items())
    with pytest.raises(FileExistsError):
        run_trace(tmp_path, comparison, store, knowledge_id, tmp_path / "outputs/traces", "synthetic")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    data = Path(manifest["processed_directory"])
    (data / "candidate_coverage.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Changed artifact"):
        verifier["verify"](output)


@pytest.mark.parametrize("change", ["coverage", "scope", "raw_identity"])
def test_independent_verifier_rejects_semantic_tampering(tmp_path: Path, change: str) -> None:
    """Even re-signed generated artifacts must match their frozen source inputs."""
    comparison, store, knowledge_id = frozen_case(tmp_path)
    output = run_trace(tmp_path, comparison, store, knowledge_id, tmp_path / "outputs/traces", "synthetic")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    data = Path(manifest["processed_directory"])
    if change == "coverage":
        coverage = pd.read_parquet(data / "candidate_coverage.parquet")
        coverage.loc[coverage.gene_id.eq("8"), "has_own_human_model"] = True
        coverage.to_parquet(data / "candidate_coverage.parquet", index=False)
        coverage.head(100).to_parquet(data / "top100_candidates.parquet", index=False)
    else:
        trace = pd.read_parquet(data / "evidence_match_trace.parquet")
        if change == "scope":
            mask = trace.gene_id.eq("4")
            trace.loc[mask, "expansion_scope"] = "permitted"
            trace.loc[mask, "reviewable_absent_support"] = True
        else:
            trace.loc[trace.gene_id.eq("1"), "source_gene_id"] = "7"
        trace.to_parquet(data / "evidence_match_trace.parquet", index=False)
        trace.to_parquet(data / "top100_evidence.parquet", index=False)
        trace.loc[
            trace.role.eq("own_model") & trace.organism.eq("HUMAN")
            & trace.exact_query_match & trace.reviewable_absent_support
        ].drop_duplicates(
            ["gene_id", "original_disease_id", "source_gene_id", "match_hpo_id"]
        ).reset_index(drop=True).to_parquet(data / "reviewable_exact_assertions.parquet", index=False)
    manifest["processed_sha256"] = {p.name: file_hash(p) for p in data.glob("*.parquet")}
    write_json(output / "manifest.json", manifest)
    verifier = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/verify_coronary_evidence_trace.py"))
    with pytest.raises(ValueError, match={
        "coverage": "Derived coverage flag", "scope": "embargo derivation", "raw_identity": "Raw evidence identity",
    }[change]):
        verifier["verify"](output)
