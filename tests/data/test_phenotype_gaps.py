"""Small frozen-source gap fixtures; no public downloads or disease-name guessing."""

from io import BytesIO

import pandas as pd
import pronto
import pytest

from phenotype_network_v0.data.background_expansion import _mondo_mapping
from phenotype_network_v0.data.phenotype_gaps import (
    audit_missing_phenotypes,
    audit_subtype_support,
    audit_unresolved_assertions,
    qualify_raw_identities,
)


def ontology() -> pronto.Ontology:
    return pronto.Ontology(BytesIO((
        "format-version: 1.2\nontology: mondo\n\n"
        "[Term]\nid: MONDO:1\nname: broad class\n\n"
        "[Term]\nid: MONDO:2\nname: specific disease\nxref: OMIM:2\nis_a: MONDO:1\n\n"
        "[Term]\nid: MONDO:3\nname: unrelated\nxref: OMIM:3\nxref: OMIM:77\n\n"
        "[Term]\nid: MONDO:4\nname: another\nxref: OMIM:77\n\n"
        "[Term]\nid: MONDO:9\nname: obsolete\nis_obsolete: true\nreplaced_by: MONDO:2\n\n"
        "[Term]\nid: MONDO:8\nname: obsolete consider\nis_obsolete: true\nconsider: MONDO:2\n\n"
    ).encode()))


def parents(records: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "original_disease_id": disease, "hpo_id": hpo, "original_hpo_id": hpo,
            "frequency_weight": 1.0 if status != "zero_frequency" else 0.0,
            "assertion_status": status, "source_table": "hpoa", "source_row": i,
        }
        for i, (disease, hpo, status) in enumerate(records, 1)
    ], columns=[
        "original_disease_id", "hpo_id", "original_hpo_id", "frequency_weight",
        "assertion_status", "source_table", "source_row",
    ])


def existing(records: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"original_disease_id": original, "disease_id": disease,
         "hpo_id": hpo, "frequency_weight": 1.0,
         "evidence_decision": "eligible_positive_parent"}
        for original, disease, hpo in records
    ], columns=["original_disease_id", "disease_id", "hpo_id",
                "frequency_weight", "evidence_decision"])


def pairs(diseases: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "disease_id": diseases, "gene_id": ["10"] * len(diseases),
        "existing_pair": False, "has_qualified_positive_hpo": False,
        "assertion_keys": [[f"clingen:{i}"] for i in range(len(diseases))],
    })


def assertions(diseases: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "assertion_key": [f"clingen:{i}" for i in range(len(diseases))],
        "disease_id": diseases, "original_disease_id": diseases,
    })


def test_granularity_is_diagnostic_not_permission_to_transfer() -> None:
    result = audit_missing_phenotypes(
        pairs(["MONDO:1", "MONDO:4"]),
        parents([("OMIM:2", "HP:1", "positive_phenotype")]),
        existing([("OMIM:2", "MONDO:2", "HP:1")]),
        assertions(["MONDO:1", "MONDO:4"]), ontology(),
    )
    table = result.tables["gap_disease_audit"].set_index("disease_id")
    assert table.loc["MONDO:1", "primary_reason"] == "broader_category_than_available_profiles"
    assert table.loc["MONDO:4", "primary_reason"] == "no_same_or_lineage_profile_in_frozen_source"
    assert result.summary["recoverable_dg_pairs"] == 0
    assert not result.tables["hierarchy_diagnostic_links"].transfer_permitted.any()
    assert result.tables["same_identity_recovery_proposals"].empty


def test_unique_xref_and_replaced_by_recover_only_same_identity() -> None:
    for original in ("OMIM:2", "MONDO:9"):
        result = audit_missing_phenotypes(
            pairs(["MONDO:2"]), parents([(original, "HP:1", "positive_phenotype")]),
            existing([]), assertions(["MONDO:2"]), ontology(),
        )
        recovery = result.tables["same_identity_recovery_proposals"]
        assert list(recovery.original_disease_id) == [original]
        assert list(recovery.disease_id) == ["MONDO:2"]
        assert result.summary["recoverable_dg_pairs"] == 1


@pytest.mark.parametrize("status", [
    "negative_phenotype", "zero_frequency", "unresolved_frequency", "unsupported_qualifier",
])
def test_negative_conflict_and_unknown_never_recovered(status: str) -> None:
    result = audit_missing_phenotypes(
        pairs(["MONDO:2"]), parents([
            ("OMIM:2", "HP:1", "positive_phenotype"), ("OMIM:2", "HP:1", status),
        ]), existing([]), assertions(["MONDO:2"]), ontology(),
    )
    assert result.tables["same_identity_recovery_proposals"].empty
    assert result.summary["raw_parent_accounting"]["input_records"] == 2
    assert result.summary["raw_parent_accounting"]["removed_records"] == 2


def test_positive_alias_never_erases_another_original_identity_negative() -> None:
    p = parents([
        ("OMIM:2", "HP:1", "negative_phenotype"),
        ("MONDO:2", "HP:1", "positive_phenotype"),
    ])
    rows = qualify_raw_identities(p, _mondo_mapping(set(p.original_disease_id), ontology()))
    assert rows.loc[rows.original_disease_id.eq("OMIM:2"), "recovery_decision"].item() == (
        "negative_or_zero_original_parent"
    )
    assert rows.loc[rows.original_disease_id.eq("MONDO:2"), "recovery_decision"].item() == (
        "eligible_same_identity"
    )


def test_ambiguous_xref_and_consider_are_not_equivalence() -> None:
    result = audit_missing_phenotypes(
        pairs(["MONDO:3"]), parents([
            ("OMIM:77", "HP:1", "positive_phenotype"),
            ("MONDO:8", "HP:2", "positive_phenotype"),
        ]), existing([]), assertions(["MONDO:3"]), ontology(),
    )
    assert result.summary["ambiguous_identity_links"] == 1
    assert result.summary["recoverable_source_records"] == 0
    assert result.tables["gap_disease_audit"].primary_reason.item() == (
        "ambiguous_identity_requires_curation"
    )


def test_ancestor_profile_not_copied_to_specific_disease() -> None:
    result = audit_missing_phenotypes(
        pairs(["MONDO:2"]), parents([("MONDO:1", "HP:1", "positive_phenotype")]),
        existing([("MONDO:1", "MONDO:1", "HP:1")]), assertions(["MONDO:2"]), ontology(),
    )
    assert result.tables["gap_disease_audit"].primary_reason.item() == (
        "only_ancestor_profiles_available"
    )
    assert result.summary["recoverable_dg_pairs"] == 0


def test_existing_subtype_support_requires_same_gene_and_respects_embargo() -> None:
    result = audit_missing_phenotypes(
        pairs(["MONDO:1"]), parents([("OMIM:2", "HP:1", "positive_phenotype")]),
        existing([("OMIM:2", "MONDO:2", "HP:1")]), assertions(["MONDO:1"]), ontology(),
    )
    genes = pd.DataFrame({"disease_id": ["MONDO:2"], "gene_id": ["10"]})
    args = [result.tables["gap_pair_audit"], result.tables["hierarchy_diagnostic_links"],
            genes, {"MONDO:2"}]
    assert len(audit_subtype_support(*args, set(), set(), set(), {"10"})) == 1
    assert audit_subtype_support(*args, {"MONDO:2"}, set(), set(), {"10"}).empty
    assert audit_subtype_support(*args, {"MONDO:1"}, set(), set(), {"10"}).empty
    assert audit_subtype_support(*args, set(), {"MONDO:2"}, set(), {"10"}).empty
    assert audit_subtype_support(*args, set(), set(), set(), {"20"}).empty
    genes["gene_id"] = "20"
    assert audit_subtype_support(*args, set(), set(), set(), {"10", "20"}).empty


def test_unresolved_assertions_report_consider_absence_and_no_upgrade() -> None:
    a = assertions(["MONDO:8", "MONDO:999"]).assign(disease_id=None)
    result = audit_unresolved_assertions(a, ontology())
    assert len(result) == 2
    assert not result.recovery_approved.any()
    assert result.loc[result.original_disease_id.eq("MONDO:8"), "consider_candidates"].item() == ["MONDO:2"]
    assert result.loc[result.original_disease_id.eq("MONDO:999"), "ontology_status"].item() == (
        "absent_from_frozen_ontology"
    )


def test_duplicate_source_rows_and_inconsistent_gap_flags_fail_closed() -> None:
    p = parents([("OMIM:2", "HP:1", "positive_phenotype")])
    with pytest.raises(ValueError, match="Duplicate raw"):
        qualify_raw_identities(pd.concat([p, p]), _mondo_mapping({"OMIM:2"}, ontology()))
    with pytest.raises(ValueError, match="Gap flags"):
        audit_missing_phenotypes(
            pairs(["MONDO:2"]), p, existing([("OMIM:2", "MONDO:2", "HP:1")]),
            assertions(["MONDO:2"]), ontology(),
        )


def test_no_gaps_is_valid_and_complete() -> None:
    g = pairs(["MONDO:2"]).assign(has_qualified_positive_hpo=True)
    result = audit_missing_phenotypes(
        g, parents([("OMIM:2", "HP:1", "positive_phenotype")]),
        existing([("OMIM:2", "MONDO:2", "HP:1")]), assertions(["MONDO:2"]), ontology(),
    )
    assert result.summary["gap_pairs"] == 0
    assert result.summary["non_gap_pairs"] == 1
    assert result.tables["gap_pair_audit"].empty
