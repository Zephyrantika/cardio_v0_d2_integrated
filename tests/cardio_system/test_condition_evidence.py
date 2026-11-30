"""Synthetic source qualification, label preservation and evidence-gap tests."""
from __future__ import annotations

import pandas as pd
import pytest

from cardio_mechanism_system.condition_evidence import (
    build_condition_evidence_tables, condition_registry, primary_gap_queue,
    qualified_functional_records, rna_target_evidence, source_pair_eligibility,
)


def _registry() -> pd.DataFrame:
    return pd.DataFrame([
        dict(assay_id="a", study_id="A", doi="https://doi.org/10.1/Example", pmid="1", cell_context="HuH7",
             perturbation="CRISPR_KO", endpoint="LDL_uptake", binary_kind="author", study_role="core_hepatic", verified_culture="FBS"),
        dict(assay_id="alias", study_id="A_other_accession", doi="10.1/example", pmid="", cell_context="HuH7",
             perturbation="CRISPR_KO", endpoint="LDL_uptake", binary_kind="author", study_role="core_hepatic", verified_culture="FBS"),
        dict(assay_id="b", study_id="B", doi="10.2/other", pmid="2", cell_context="HuH7",
             perturbation="CRISPR_KO", endpoint="LDL_uptake", binary_kind="author", study_role="core_hepatic", verified_culture="unknown"),
    ])


def _facts() -> pd.DataFrame:
    return pd.DataFrame([
        dict(assay_id="a", gene_id="1", detected_increase=False, detected_decrease=True, binary_defined=True, effect=-2.0, source_row=12),
        dict(assay_id="a", gene_id="2", detected_increase=False, detected_decrease=False, binary_defined=True, effect=0.0, source_row=13),
        dict(assay_id="a", gene_id="3", detected_increase=True, detected_decrease=False, binary_defined=True, effect=1.0, source_row=14),
    ])


def _ledger() -> pd.DataFrame:
    return pd.DataFrame(dict(gene_id=["1", "2", "3"], gene_symbol=["G1", "G2", "G3"],
        type_of_gene=["protein-coding", "ncRNA", "ncRNA"], graph_isolated=[True, False, True],
        direct_LDL_HPO=[False, False, True], selected_task_Reactome_member=[False, True, False]))


def test_same_publication_alias_is_forbidden_as_transfer_source() -> None:
    registry = condition_registry(_registry())
    pairs = source_pair_eligibility(registry)
    alias = pairs.loc[pairs.target_assay.eq("a") & pairs.source_assay.eq("alias")].iloc[0]
    assert not alias.different_publication_family
    assert not alias.strict_transfer_eligible
    assert "same_publication_family" in alias.failure_reasons
    assert len(pairs) == 9


def test_unknown_culture_never_qualifies_and_known_independent_source_does() -> None:
    frame = _registry()
    pairs = source_pair_eligibility(condition_registry(frame))
    target = pairs.loc[pairs.target_assay.eq("a") & pairs.source_assay.eq("b")].iloc[0]
    assert not target.strict_transfer_eligible
    frame.loc[frame.assay_id.eq("b"), "verified_culture"] = "FBS"
    pairs = source_pair_eligibility(condition_registry(frame))
    assert pairs.loc[pairs.target_assay.eq("a") & pairs.source_assay.eq("b"), "strict_transfer_eligible"].item()


def test_transitive_study_and_identifier_links_share_a_family() -> None:
    frame = _registry()
    frame.loc[2, "pmid"] = "1"
    result = condition_registry(frame)
    assert result.source_family.nunique() == 1
    assert result.source_family_multiple_DOIs.all()
    assert len(result) == 3


def test_every_functional_source_row_and_author_label_is_preserved() -> None:
    facts = _facts()
    result = qualified_functional_records(facts, condition_registry(_registry()))
    pd.testing.assert_frame_equal(facts, result[facts.columns])
    assert not result.entered_background_graph.any()
    assert not result.unlisted_gene_is_confirmed_negative.any()


def test_primary_queue_keeps_direction_gene_type_and_source_identity() -> None:
    registry = condition_registry(_registry())
    facts = qualified_functional_records(_facts(), registry)
    qc = pd.DataFrame([dict(study_id="A", field="valid_cell_counts", available=False),
                       dict(study_id="A", field="final_toxicity_exclusion_flags", available=True)])
    queue, counts = primary_gap_queue(facts, _ledger(), registry, qc, [{"assay": "a", "direction": "any"}])
    assert queue.gene_id.tolist() == ["1", "3"]
    assert queue.review_bucket.tolist() == ["isolated_protein_coding", "isolated_noncoding_or_other"]
    assert queue.gap_QC_known_unavailable.all()
    assert queue.source_row.tolist() == [12, 14]
    assert counts.iloc[0].input_count == 3
    assert counts.iloc[0].output_count == 2
    assert counts.iloc[0].removed_count == 1
    assert not queue.author_labels_rewritten.any()


def test_unassessed_qc_is_distinct_from_known_unavailable_qc() -> None:
    registry = condition_registry(_registry())
    facts = qualified_functional_records(_facts(), registry)
    queue, _ = primary_gap_queue(facts, _ledger(), registry, pd.DataFrame(), [{"assay": "a", "direction": "decrease"}])
    assert queue.gene_id.tolist() == ["1"]
    assert queue.QC_valid_cell_counts.item() == "not_assessed"
    assert queue.gap_QC_unresolved.item()
    assert not queue.gap_QC_known_unavailable.item()


def test_continuous_only_endpoints_cannot_create_gap_labels() -> None:
    facts = _facts()
    facts["binary_defined"] = False
    registry = condition_registry(_registry())
    with pytest.raises(ValueError, match="binary outcomes"):
        primary_gap_queue(facts, _ledger(), registry, pd.DataFrame(), [{"assay": "a", "direction": "decrease"}])


def test_outside_ledger_and_unknown_assays_fail_explicitly() -> None:
    registry = condition_registry(_registry())
    facts = _facts()
    facts.loc[0, "assay_id"] = "missing"
    with pytest.raises(ValueError, match="registered"):
        qualified_functional_records(facts, registry)
    facts = _facts()
    facts.loc[0, "gene_id"] = "999"
    with pytest.raises(ValueError, match="outside"):
        primary_gap_queue(facts, _ledger(), registry, pd.DataFrame(), [{"assay": "a", "direction": "decrease"}])


def test_rna_direct_target_and_program_response_remain_separate() -> None:
    registry = condition_registry(_registry())
    programs = pd.DataFrame(dict(gene_id=["1", "1", "1"], target=["G1"] * 3, pathway_id=["R-HSA-1"] * 3,
        evaluable=[True, True, True], target_excluded=[True, False, True], culture_condition_verified=[True, True, False]))
    result = rna_target_evidence(programs, registry, study_id="A")
    assert result.qualified_descriptive_response.tolist() == [True, False, False]
    assert len(result) == len(programs)
    assert not result.accepted_as_LDL_uptake_label.any()
    assert result.same_publication_as_functional_screen.all()
    assert not result.new_independent_experiment.any()


def test_build_tables_accounts_for_all_original_records() -> None:
    result = build_condition_evidence_tables(_registry(), _facts(), _ledger(), pd.DataFrame(),
                                            [{"assay": "a", "direction": "decrease"}])
    assert set(result) == {"assay_registry", "functional_evidence", "primary_gap_queue", "source_pair_eligibility", "transformation_counts"}
    counts = result["transformation_counts"]
    assert (counts.input_count == counts.output_count + counts.removed_count).all()
    assert counts.unresolved_identifiers.sum() == 0


def test_zero_author_hits_produces_an_empty_audited_queue() -> None:
    facts = _facts()
    facts[["detected_increase", "detected_decrease"]] = False
    registry = condition_registry(_registry())
    queue, counts = primary_gap_queue(facts, _ledger(), registry, pd.DataFrame(), [{"assay": "a", "direction": "any"}])
    assert queue.empty
    assert counts.output_count.item() == 0
    assert counts.removed_count.item() == 3
