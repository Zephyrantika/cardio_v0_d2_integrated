"""Synthetic source records only; no public services or real biomedical data."""

import json
import runpy
from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.orphadata import (
    FREQUENCIES, accounting, canonicalize_genes, canonicalize_phenotypes,
    fold_scope, parse_product, project_increment,
)


def mapping() -> pd.DataFrame:
    return pd.DataFrame({
        "original_disease_id": ["ORPHA:1", "ORPHA:2", "ORPHA:3"],
        "disease_id": ["MONDO:1", "MONDO:1", None],
    })


def phenotypes(rows: list[dict] | None = None) -> pd.DataFrame:
    base = {
        "original_disease_id": "ORPHA:1", "original_hpo_id": "HP:1",
        "frequency_id": "28412", "frequency_raw": FREQUENCIES["28412"][0],
        "validation_status": "y", "online": "y",
    }
    return pd.DataFrame([{**base, **r} for r in (rows if rows is not None else [{}])])


def canonical_p(rows: pd.DataFrame, old: pd.DataFrame | None = None) -> pd.DataFrame:
    return canonicalize_phenotypes(
        rows, mapping(), pd.DataFrame({"hpo_id": ["HP:1", "HP:2"]}),
        pd.DataFrame({"original_hpo_id": ["HP:old"], "replacement_hpo_id": ["HP:1"]}),
        {"HP:1"}, old if old is not None else pd.DataFrame(
            columns=["disease_id", "hpo_id", "assertion_status"],
        ),
    )


def test_frequency_midpoints_obsolete_and_duplicate_audit() -> None:
    result = canonical_p(phenotypes([{}, {"original_hpo_id": "HP:old"}]))
    assert result.frequency_weight.tolist() == [.895, .895]
    assert result.decision.tolist() == ["eligible", "duplicate_source_assertion"]
    assert result.hpo_mapping.tolist() == ["active_identifier", "unique_obsolete_replacement"]
    qc = accounting(result)
    assert qc["input_records"] == qc["output_records"] + qc["removed_records"] == 2


@pytest.mark.parametrize("row,expected", [
    ({"original_disease_id": "ORPHA:3"}, "unresolved_or_ambiguous_disease"),
    ({"original_hpo_id": "HP:unknown"}, "unresolved_hpo"),
    ({"original_hpo_id": "HP:2"}, "not_phenotypic_abnormality"),
    ({"validation_status": "n"}, "unvalidated_or_offline"),
    ({"frequency_id": "unknown"}, "unresolved_frequency"),
    ({"frequency_raw": "changed category"}, "unresolved_frequency"),
    ({"frequency_id": "28440", "frequency_raw": "Excluded (0%)"}, "negative_or_zero_frequency"),
])
def test_invalid_or_negative_never_becomes_positive(row: dict, expected: str) -> None:
    result = canonical_p(phenotypes([row]))
    assert result.decision.tolist() == [expected]


def test_negative_conflicts_and_frozen_hpoa_not_veto_alias() -> None:
    rows = phenotypes([{}, {"frequency_id": "28440", "frequency_raw": "Excluded (0%)"}])
    assert canonical_p(rows).decision.tolist() == [
        "conflicting_original_parent", "negative_or_zero_frequency",
    ]
    old = pd.DataFrame({
        "disease_id": ["MONDO:1"], "hpo_id": ["HP:1"], "assertion_status": ["negative_phenotype"],
    })
    assert canonical_p(phenotypes(), old).decision.tolist() == ["conflicting_frozen_hpoa_parent"]


def genes(rows: list[dict] | None = None) -> pd.DataFrame:
    base = {
        "original_disease_id": "ORPHA:1",
        "external_references": json.dumps([{"source": "HGNC", "reference": "1"}]),
        "association_type_id": "17949", "association_type": "Disease-causing germline mutation(s) in",
        "association_status_id": "17991", "association_status": "Assessed",
    }
    return pd.DataFrame([{**base, **r} for r in (rows if rows is not None else [{}])])


def test_gene_status_type_identity_and_adverse_conflicts() -> None:
    hgnc = pd.DataFrame({"hgnc_id": ["HGNC:1"], "gene_id": ["10"]})
    frame = canonicalize_genes(genes(), mapping(), hgnc, set())
    assert frame.gene_id.tolist() == ["10"]
    assert frame.decision.tolist() == ["eligible"]
    assert canonicalize_genes(genes(), mapping(), hgnc, {("MONDO:1", "10")}).decision.tolist() == [
        "conflicting_clingen_adverse_pair",
    ]
    rows = genes([
        {"association_status": "Not yet assessed"},
        {"association_type_id": "17961", "association_type": "Major susceptibility factor in"},
        {"association_type_id": "17955", "association_type": "Disease-causing somatic mutation(s) in"},
        {"external_references": "[]"},
    ])
    result = canonicalize_genes(rows, mapping(), hgnc, set())
    assert result.decision.tolist() == [
        "association_not_assessed", "not_prespecified_germline_disease_causing",
        "not_prespecified_germline_disease_causing", "unresolved_gene",
    ]


def test_all_assertions_record_scope_decision() -> None:
    frame = pd.DataFrame({"disease_id": ["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4"]})
    result = fold_scope(frame, {"MONDO:2"}, {"MONDO:1", "MONDO:2", "MONDO:3"}, {"MONDO:1"})
    assert result.scope_decision.tolist() == [
        "permitted", "embargoed_disease_or_family", "benchmark_not_training", "permitted",
    ]
    with pytest.raises(ValueError):
        fold_scope(frame, {"MONDO:1"}, {"MONDO:1"}, {"MONDO:1"})


def test_same_orpha_join_does_not_cross_mondo_alias_profiles() -> None:
    old_p = pd.DataFrame(columns=["disease_id", "hpo_id"])
    old_g = pd.DataFrame(columns=["disease_id", "gene_id"])
    new_p = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:1"], "original_disease_id": ["ORPHA:1", "ORPHA:2"],
        "hpo_id": ["HP:1", "HP:2"],
    })
    new_g = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:1"], "original_disease_id": ["ORPHA:1", "ORPHA:2"],
        "gene_id": ["10", "20"],
    })
    edges = pd.DataFrame(columns=["hpo_id", "gene_id", "weight"])
    result, qc = project_increment(
        old_p, old_g, old_g, new_p, new_g,
        pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 1.]}),
        {"10", "20"}, edges, edges,
    )
    assert set(zip(result.hpo_id, result.gene_id)) == {("HP:1", "10"), ("HP:2", "20")}
    assert qc["new_hpo_gene_support_pairs_beyond_clingen"] == 2
    assert qc["newly_annotated_candidates_vs_control"] == 2
    duplicate, other_qc = project_increment(
        old_p, old_g, old_g, pd.concat([new_p, new_p]), pd.concat([new_g, new_g]),
        pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 1.]}),
        {"10", "20"}, edges, edges,
    )
    assert other_qc == qc
    pd.testing.assert_frame_equal(result, duplicate)


def test_projection_never_counts_outside_candidates_or_zero_ic() -> None:
    p = pd.DataFrame({"disease_id": ["MONDO:1"], "original_disease_id": ["ORPHA:1"], "hpo_id": ["HP:1"]})
    g = pd.DataFrame({
        "disease_id": ["MONDO:1"], "original_disease_id": ["ORPHA:1"], "gene_id": ["10"],
    })
    empty_p = p.iloc[:0]
    empty_g = g.iloc[:0]
    edges = pd.DataFrame(columns=["hpo_id", "gene_id", "weight"])
    for candidates, information in ((set(), 1.), ({"10"}, 0.)):
        result, qc = project_increment(
            empty_p, empty_g, empty_g, p, g,
            pd.DataFrame({"hpo_id": ["HP:1"], "ic": [information]}), candidates, edges, edges,
        )
        assert not result.decision.eq("eligible").any()
        assert qc["new_hpo_gene_support_pairs_vs_control"] == 0


def test_xml_counts_truncation_and_observed_orpha_code(tmp_path: Path) -> None:
    runner = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/fetch_orphadata.py"))
    path = tmp_path / "p.xml"
    text = (
        '<JDBOR date="2026-01-01"><HPODisorderSetStatusList count="1">'
        '<HPODisorderSetStatus><Disorder><OrphaCode>1</OrphaCode>'
        '<HPODisorderAssociationList count="1"><HPODisorderAssociation>'
        '<HPO><HPOId>HP:1</HPOId></HPO></HPODisorderAssociation>'
        '</HPODisorderAssociationList></Disorder><ValidationStatus>y</ValidationStatus>'
        '</HPODisorderSetStatus></HPODisorderSetStatusList></JDBOR>'
    )
    path.write_text(text, encoding="utf-8")
    assert runner["inspect_xml"](path)["disorders"] == 1
    frame, parents = parse_product(path, "phenotypes")
    assert frame.original_disease_id.tolist() == ["ORPHA:1"]
    assert len(parents) == 1
    path.write_text(text.replace('count="1"', 'count="2"', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="count"):
        runner["inspect_xml"](path)
    path.write_text(text[:-20], encoding="utf-8")
    with pytest.raises(Exception):
        runner["inspect_xml"](path)
