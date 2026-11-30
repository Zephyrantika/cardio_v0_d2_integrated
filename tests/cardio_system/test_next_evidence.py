"""Small offline qualification fixtures; no external downloads."""
from __future__ import annotations
import pandas as pd
from cardio_mechanism_system.next_evidence import canonical_doi, qualify_functional_candidates, qualify_genetic_records, reconstruct_abstract


def test_doi_and_abstract_normalization() -> None:
    assert canonical_doi("https://doi.org/10.1234/ABC") == "10.1234/abc"
    assert reconstruct_abstract({"LDL": [0, 2], "uptake": [1]}) == "LDL uptake LDL"


def test_qualification_never_invents_universe_or_independence() -> None:
    rows = pd.DataFrame([
        {"doi": "10.1/existing", "title": "Existing", "abstract": ""},
        {"doi": "10.1/new", "title": "Abstract 1: LDL screen", "abstract": ""},
        {"doi": "10.1/new", "title": "Abstract 1: LDL screen", "abstract": ""},
        {"doi": "10.1/lpa", "title": "Lp(a) uptake", "abstract": ""},
        {"doi": "10.1/followup", "title": "Gene study", "abstract": "previously identified in a screen"},
    ])
    result = qualify_functional_candidates(rows, pd.DataFrame({"doi": ["10.1/existing"]}))
    assert result.decision.tolist() == ["existing_publication_family",
        "conference_abstract_without_measured_universe", "duplicate_discovery_record",
        "different_lipoprotein_endpoint", "followup_of_existing_screen_not_new_universe"]
    assert not result.eligible_independent_validation.any()
    assert not result.training_inclusion.any()


def test_genetic_candidate_mapping_and_duplicate_are_audited() -> None:
    record = {"ensembl_id": "ENSG1", "study_id": "S1", "study_locus_id": "L1",
        "pmid": "123", "source_trait": "LDL", "ancestry": "European"}
    hgnc = pd.DataFrame({"status": ["Approved"], "ensembl_gene_id": ["ENSG1"], "entrez_id": ["100"]})
    old = pd.DataFrame({"ensembl_id": ["ENSG1"], "study_id": ["S1"], "study_locus_id": ["L1"], "pmid": ["123"]})
    output = qualify_genetic_records(pd.DataFrame([record, record, {**record, "ensembl_id": "MISSING"}]), hgnc, old)
    assert output.gene_id.tolist() == ["100", "100", ""]
    assert output.decision.tolist() == ["existing_exact_study_locus_gene_assertion", "duplicate_source_assertion", "unresolved_or_ambiguous_approved_gene"]
    assert not output.colocalization_established.any()
    assert not output.training_inclusion.any()
