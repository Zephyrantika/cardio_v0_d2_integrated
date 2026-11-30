"""Small synthetic G2P records only; no downloads or full biomedical fixtures."""

import csv
import runpy
from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.g2p import (
    REQUIRED, assertion_phenotypes, canonicalize_assertions, disease_identifiers,
    gap_recovery, project_assertion_support, read_cardiac,
)
from phenotype_network_v0.data.orphadata import fold_scope


def source(rows: list[dict] | None = None) -> pd.DataFrame:
    base = {
        "g2p id": "G2P001", "hgnc id": "1", "disease MONDO": "MONDO:0000001",
        "disease mim": "100001", "confidence": "definitive",
        "allelic requirement": "monoallelic_autosomal", "molecular mechanism": "undetermined",
        "phenotypes": "HP:0000001", "publications": "123",
        "date of last review": "2026-01-01", "panel": "DD; Cardiac",
    }
    frame = pd.DataFrame([{**base, **row} for row in (rows if rows is not None else [{}])])
    frame["source_row"] = range(2, len(frame) + 2)
    frame["source_table"] = "cardiac.csv"
    frame["assertion_key"] = "g2p:" + frame.source_row.astype(str)
    return frame


def canonical(frame: pd.DataFrame, adverse: set | None = None) -> pd.DataFrame:
    mapping = pd.DataFrame({
        "original_disease_id": ["MONDO:0000001", "MONDO:0000002", "OMIM:100001",
                                "OMIM:100002", "OMIM:100003"],
        "disease_id": ["MONDO:0000001", "MONDO:0000002", "MONDO:0000001",
                       "MONDO:0000002", None],
    })
    genes = pd.DataFrame({"hgnc_id": ["HGNC:1", "HGNC:2"], "gene_id": ["10", "20"]})
    return canonicalize_assertions(frame, mapping, genes, adverse or set())


def phenotypes(frame: pd.DataFrame, veto: set | None = None) -> pd.DataFrame:
    return assertion_phenotypes(
        frame, pd.DataFrame({"hpo_id": ["HP:0000001", "HP:0000002", "HP:0000006"]}),
        pd.DataFrame({"original_hpo_id": ["HP:0000099"], "replacement_hpo_id": ["HP:0000001"]}),
        {"HP:0000001", "HP:0000002"}, veto or set(),
    )


def test_original_mechanism_moi_and_concordant_gene_mapping_preserved() -> None:
    frame = canonical(source())
    assert frame.decision.tolist() == ["eligible"]
    assert frame.gene_id.tolist() == ["10"]
    assert frame["molecular mechanism"].tolist() == ["undetermined"]
    assert frame["allelic requirement"].tolist() == ["monoallelic_autosomal"]
    assert frame.disease_mapping_inputs.tolist() == ["MONDO:0000001|OMIM:100001"]


@pytest.mark.parametrize("change,decision", [
    ({"disease mim": "100002"}, "conflicting_disease_identifiers"),
    ({"disease mim": "100003"}, "unresolved_or_ambiguous_disease"),
    ({"disease mim": "not an id"}, "malformed_disease_identifier"),
    ({"disease MONDO": "", "disease mim": ""}, "unresolved_disease"),
    ({"hgnc id": "unknown"}, "unresolved_gene"),
    ({"allelic requirement": "unknown"}, "unresolved_allelic_requirement"),
    ({"panel": "DD"}, "not_cardiac_panel"),
    ({"confidence": "limited"}, "confidence_not_prespecified_positive"),
    ({"g2p id": "bad"}, "malformed_assertion_id"),
])
def test_identity_and_confidence_never_silently_fall_back(change: dict, decision: str) -> None:
    assert canonical(source([change])).decision.tolist() == [decision]


def test_missing_optional_omim_permitted_but_malformed_supplied_id_rejected() -> None:
    assert canonical(source([{"disease mim": ""}])).decision.tolist() == ["eligible"]
    assert disease_identifiers("MONDO:0000001", "100001; 100002")[0] == [
        "MONDO:0000001", "OMIM:100001", "OMIM:100002",
    ]


def test_adverse_conflicts_across_moi_and_source() -> None:
    frame = source([{}, {"g2p id": "G2P002", "confidence": "refuted",
                         "allelic requirement": "biallelic_autosomal"}])
    assert canonical(frame).decision.tolist() == [
        "conflicting_adverse_pair", "confidence_not_prespecified_positive",
    ]
    assert canonical(source(), {("MONDO:0000001", "10")}).decision.tolist() == [
        "conflicting_adverse_pair",
    ]


def test_duplicate_ids_and_conflicting_stable_id_do_not_add_votes() -> None:
    assert canonical(source([{}, {}])).decision.tolist() == ["eligible", "duplicate_source_assertion"]
    assert canonical(source([{}, {"molecular mechanism": "loss of function"}])).decision.tolist() == [
        "conflicting_stable_assertion_id", "conflicting_stable_assertion_id",
    ]


def test_hpo_obsolete_duplicates_moi_negative_and_empty_lists_audited() -> None:
    frame = canonical(source([{
        "phenotypes": "HP:0000099; HP:0000001; HP:0000006; HP:9999999; NOT HP:0000002",
    }, {"g2p id": "G2P002", "phenotypes": ""}]))
    result = phenotypes(frame)
    assert result.decision.tolist() == [
        "eligible", "duplicate_assertion_phenotype", "not_phenotypic_abnormality",
        "unresolved_hpo", "malformed_hpo", "empty_phenotype_list",
    ]
    assert result.hpo_mapping.iloc[0] == "unique_obsolete_replacement"
    assert phenotypes(canonical(source()), {("MONDO:0000001", "HP:0000001")}).decision.tolist() == [
        "conflicting_frozen_parent",
    ]


def test_assertion_hpo_never_transferred_to_other_gene_or_mechanism() -> None:
    frame = canonical(source([
        {}, {"g2p id": "G2P002", "hgnc id": "2", "phenotypes": "HP:0000002",
             "molecular mechanism": "gain of function"},
    ]))
    result = phenotypes(frame)
    assert set(zip(result.gene_id, result.hpo_id)) == {
        ("10", "HP:0000001"), ("20", "HP:0000002"),
    }
    gaps = pd.DataFrame({"disease_id": ["MONDO:0000001"] * 3, "gene_id": ["10", "20", "30"]})
    recovery = gap_recovery(gaps, result)
    assert recovery.same_disease_listed_hpo_count.tolist() == [2, 2, 2]
    assert recovery.exact_assertion_hpo_count.tolist() == [1, 1, 0]
    assert recovery.recovered_exact_pair.tolist() == [True, True, False]


def test_fold_embargo_and_candidate_ic_gates() -> None:
    frame = phenotypes(canonical(source()))
    assert fold_scope(frame, {"MONDO:0000001"}, set(), set()).scope_decision.tolist() == [
        "embargoed_disease_or_family",
    ]
    edges = pd.DataFrame(columns=["hpo_id", "gene_id"])
    for candidates, ic, expected in (
        (set(), 1., "outside_fixed_candidates"),
        ({"10"}, 0., "nonpositive_or_missing_training_ic"),
        ({"10"}, 1., "eligible"),
    ):
        projected, qc = project_assertion_support(
            frame, pd.DataFrame({"hpo_id": ["HP:0000001"], "ic": [ic]}),
            candidates, {"prior_combined": edges},
        )
        assert projected.decision.tolist() == [expected]
        assert qc["new_support_vs_prior_combined"] == int(expected == "eligible")
        assert qc["input_records"] == qc["output_records"] + qc["removed_records"]
    old = pd.DataFrame({"hpo_id": ["HP:0000001"], "gene_id": ["10"]})
    _, qc = project_assertion_support(
        frame, pd.DataFrame({"hpo_id": ["HP:0000001"], "ic": [1.]}), {"10"}, {"control": old},
    )
    assert qc["new_support_vs_control"] == 0


def test_only_existing_qualified_profiles_may_support_other_assertions() -> None:
    assertions = canonical(source([
        {}, {"g2p id": "G2P002", "hgnc id": "2", "phenotypes": ""},
    ]))
    terms = phenotypes(assertions)
    terms = terms.loc[terms.decision.eq("eligible")]
    profiles = pd.DataFrame({
        "disease_id": ["MONDO:0000001"], "hpo_id": ["HP:0000002"],
        "profile_identity": ["ORPHA:1"], "profile_origin": ["g2p_dg_frozen_orphadata"],
    })
    projected, qc = project_assertion_support(
        terms, pd.DataFrame({"hpo_id": ["HP:0000001", "HP:0000002"], "ic": [1., 1.]}),
        {"10", "20"}, {}, assertions, profiles,
    )
    assert set(zip(projected.gene_id, projected.hpo_id)) == {
        ("10", "HP:0000001"), ("10", "HP:0000002"), ("20", "HP:0000002"),
    }
    assert ("20", "HP:0000001") not in set(zip(projected.gene_id, projected.hpo_id))
    assert qc["unique_positive_support_pairs"] == 3


def test_csv_columns_malformed_rows_and_duplicate_headers(tmp_path: Path) -> None:
    frame = source().drop(columns=["source_row", "source_table", "assertion_key"])
    path = tmp_path / "cardiac.csv"
    frame.to_csv(path, index=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("malformed\n")
    result, bad, qc = read_cardiac(path)
    assert len(result) == len(bad) == 1
    assert qc["input_records"] == 2
    assert REQUIRED <= set(qc["columns"])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*frame.columns, "confidence"])
    with pytest.raises(ValueError, match="duplicate"):
        read_cardiac(path)


def test_unsafe_output_or_policy_rejected() -> None:
    from phenotype_network_v0.config import load_config

    root = Path(__file__).resolve().parents[2]
    runner = runpy.run_path(str(root / "scripts/audit_g2p.py"))
    config = load_config(root / "configs/g2p_audit.yaml")
    with pytest.raises(ValueError):
        runner["roots"](config, "../escape")
    config["g2p_audit"]["processed_dir"] = config["paths"]["raw"]
    with pytest.raises(ValueError, match="Unsafe"):
        runner["roots"](config, "test")
    config = load_config(root / "configs/g2p_audit.yaml")
    config["g2p_audit"]["phenotype_policy"] = "all_disease_genes"
    with pytest.raises(ValueError, match="policy"):
        runner["roots"](config, "test")
