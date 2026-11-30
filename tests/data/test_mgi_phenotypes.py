from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.mgi_phenotypes import (
    MGI_COLUMNS, build_mgi_evidence, nonpositive_mp_terms, read_mgi_report,
)
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology


def ontology() -> PhenotypeOntology:
    ids = ["MP:0000001", "MP:0000002", "MP:0000003", "MP:0002873", "MP:0002874", "MP:0002169"]
    return PhenotypeOntology(
        pd.DataFrame({"term_id": ids}),
        pd.DataFrame([
            ["MP:0000002", "MP:0000001", "is_a"],
            ["MP:0000003", "MP:0000002", "is_a"],
            ["MP:0002874", "MP:0002873", "is_a"],
        ], columns=["child_id", "parent_id", "relation"]),
        {"MP:0000099": "MP:0000002"}, pd.DataFrame(), {},
    )


def assertion(row: int = 1, **changes: str) -> dict:
    return {
        **dict(zip(MGI_COLUMNS, [
            "A<tm1>/A<tm1>", "A<tm1>", "MGI:10", "background",
            "MP:0000002", "1234", "MGI:1", "MGI:20",
        ], strict=True)), "source_row": row, **changes,
    }


def orthologs() -> pd.DataFrame:
    return pd.DataFrame({"mouse_id": ["MGI:1", "MGI:2"], "gene_id": ["1", "2"], "source_row": [1, 2]})


def test_format_audits_every_malformed_line(tmp_path: Path) -> None:
    path = tmp_path / "mgi.rpt"
    path.write_text("\t".join(assertion()[c] for c in MGI_COLUMNS) + "\nbad\trow\n\n", encoding="utf-8")
    rows, audit, count = read_mgi_report(path)
    assert count == 3 and len(rows) == 1 and len(audit) == 2
    assert audit.source_row.tolist() == [2, 3]
    assert audit.raw_line.tolist() == ["bad\trow", ""]
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty"):
        read_mgi_report(path)


def test_obsolete_mapping_binary_duplicates_and_full_provenance() -> None:
    rows = pd.DataFrame([
        assertion(), assertion(2, original_mp_id="MP:0000099", pubmed_ids="2345|1234", genotype_id="MGI:21"),
    ])
    result = build_mgi_evidence(rows, orthologs(), ontology(), {"1", "2", "3"})
    assert len(result.edges) == 1 and result.edges.iloc[0].weight == 1.
    edge = result.edges.iloc[0]
    assert edge.source_rows == [1, 2] and edge.pubmed_ids == ["1234", "2345"]
    assert edge.genotype_ids == ["MGI:20", "MGI:21"]
    assert result.qc["replaced_mp_records"] == 1
    assert result.qc["duplicate_edge_records"] == 1
    assert result.evidence.statistical_p_value.isna().all()


@pytest.mark.parametrize(("change", "expected"), [
    ({"marker_ids": "MGI:1|MGI:2"}, "multiple_gene_genotype"),
    ({"marker_ids": "wrong"}, "invalid_mouse_marker_identifier"),
    ({"marker_ids": "MGI:99"}, "no_frozen_one_to_one_ortholog"),
    ({"allele_ids": ""}, "invalid_or_missing_allele_identifier"),
    ({"genotype_id": ""}, "invalid_genotype_identifier"),
    ({"genetic_background": ""}, "incomplete_genotype_provenance"),
    ({"allelic_composition": "+/+"}, "wild_type_genotype"),
    ({"pubmed_ids": "J:123"}, "missing_or_invalid_pubmed_reference"),
    ({"original_mp_id": "MP:9999999"}, "unresolved_mp_identifier"),
    ({"original_mp_id": "MPATH:1"}, "invalid_mp_identifier"),
    ({"original_mp_id": "MP:0000001"}, "normal_or_root_phenotype_not_positive"),
    ({"original_mp_id": "MP:0002874"}, "normal_or_root_phenotype_not_positive"),
    ({"original_mp_id": "MP:0002169"}, "normal_or_root_phenotype_not_positive"),
])
def test_conservative_filters_are_audited(change: dict, expected: str) -> None:
    result = build_mgi_evidence(pd.DataFrame([assertion(**change)]), orthologs(), ontology(), {"1", "2"})
    assert result.edges.empty and result.evidence.empty
    assert result.audit.iloc[0].reason == expected
    assert expected in result.audit.iloc[0].failed_checks
    assert result.qc["input_records"] == result.qc["removed_records"] == 1


def test_root_exclusion_does_not_discard_all_abnormal_descendants() -> None:
    excluded = nonpositive_mp_terms(ontology())
    assert "MP:0000001" in excluded and "MP:0002874" in excluded
    assert "MP:0000002" not in excluded and "MP:0000003" not in excluded


def test_all_failures_preserved_and_outside_candidate_rejected() -> None:
    rows = pd.DataFrame([assertion(allele_ids="", genotype_id="", pubmed_ids=""), assertion(2, marker_ids="MGI:2")])
    result = build_mgi_evidence(rows, orthologs(), ontology(), {"1"})
    assert len(result.audit.iloc[0].failed_checks) == 3
    assert result.audit.iloc[1].reason == "outside_fixed_candidate_pool"


@pytest.mark.parametrize("kind", ["labels", "duplicate_source", "ambiguous_ortholog"])
def test_unsafe_schema_or_orthology_rejected(kind: str) -> None:
    rows, orth = pd.DataFrame([assertion()]), orthologs()
    if kind == "labels":
        rows["disease_id"] = "MONDO:1"
    elif kind == "duplicate_source":
        rows = pd.concat([rows, rows])
    else:
        orth.loc[1, "gene_id"] = "1"
    with pytest.raises(ValueError):
        build_mgi_evidence(rows, orth, ontology(), {"1", "2"})
