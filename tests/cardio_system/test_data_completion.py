"""Synthetic checks for invalid downloads, batch leakage and unknown endpoints."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.bridge_cycle import rpm_columns
from cardio_mechanism_system.data_completion import batch_program_responses, content_qualification, supplemental_hit_rows
from cardio_mechanism_system.data_chain import program_endpoint_links


def example() -> tuple:
    names = ["RPM_SER_sgCTRL_r1", "RPM_SER_sgCTRL_r2", "RPM_SER_sgX_r1", "RPM_SER_sgX_r2",
        "0921HepG2sguCd8SERr1", "0921HepG2sguCd8SERr2", "0921HepG2sgXSERr1", "0921HepG2sgXSERr2",
        "031221_UCD8_rep_1_RPM", "031221_UCD8_rep_2_RPM", "031221_X_rep_1_RPM", "031221_X_rep_2_RPM"]
    expression = pd.DataFrame(np.tile([1., 1., 3., 3., 99., 99., 199., 199., 7., 7., 15., 15.], (6, 1)),
        index=[str(i) for i in range(1, 7)], columns=names)
    targets = pd.DataFrame(dict(source_symbol=["X"], gene_id=["1"]))
    membership = pd.DataFrame(dict(pathway_id=["p"]*6, gene_id=expression.index))
    pathways = pd.DataFrame(dict(pathway_id=["p"], pathway_name=["synthetic"]))
    return expression, rpm_columns(names), targets, membership, pathways


def test_same_batch_controls_and_self_exclusion() -> None:
    expression, design, targets, members, paths = example()
    expression.loc["1"] = 100000.
    scores, details, _ = batch_program_responses(expression, design, targets, members, paths)
    primary = scores.loc[scores.target_excluded]
    assert primary.evaluable.all()
    assert primary.mean_log2_expression_delta.tolist() == pytest.approx([1., 1., 1.])
    assert primary.control_source_target.tolist() == ["CTRL", "uCd8", "UCD8"]
    assert not details.loc[details.target_excluded, "member_gene_id"].eq("1").any()
    assert not scores.used_to_train_graph.any()


def test_unknown_culture_is_not_condition_matched() -> None:
    expression, design, targets, members, paths = example()
    scores, _, _ = batch_program_responses(expression, design, targets, members, paths)
    unknown = scores.loc[scores.batch.eq("3") & scores.target_excluded]
    assert not unknown.culture_condition_verified.any()
    facts = pd.DataFrame(dict(gene_id=["1"], assay_id=["a"], effect=[1.], detected_increase=[True], detected_decrease=[False]))
    registry = pd.DataFrame(dict(assay_id=["a"], study_id=["Hamilton2023"], cell_context=["HepG2"], perturbation=["CRISPR_KO"],
        condition=["17K_SER_b37_t37"], endpoint=["LDL_uptake"]))
    links = program_endpoint_links(unknown, facts, registry)
    assert not links.condition_match.any()
    assert not links.mediation_proven.any()


def test_missing_separate_replicate_remains_unevaluable() -> None:
    values = list(example())
    values[1] = values[1].loc[~values[1].column.eq("RPM_SER_sgX_r2")]
    scores, _, _ = batch_program_responses(*values)
    primary = scores.loc[scores.batch.eq("1") & scores.target_excluded]
    assert not primary.evaluable.any()
    assert primary.mean_log2_expression_delta.isna().all()


def test_author_exclusion_and_merged_replicates_are_not_rescued() -> None:
    expression, design, targets, members, paths = example()
    extra = rpm_columns(["031221_RAB10_rep_1_RPM", "031221_RAB10_rep_2_RPM", "RPM_SER_sgY_r1_2"])
    scores, _, audited = batch_program_responses(expression, pd.concat([design, extra]), targets, members, paths)
    assert not scores.target.isin(["RAB10", "Y"]).any()
    assert not audited.loc[audited.target.isin(["RAB10", "Y"]), "included_program_column"].any()


@pytest.mark.parametrize("name", ["screen.csv", "screen.xlsx", "screen.pdf"])
def test_verification_html_is_never_a_dataset(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text('<html><script>const POW_CHALLENGE = "test"</script></html>', encoding="utf-8")
    row = content_qualification(path)
    assert row["verification_page"]
    assert not row["expected_content_matches"]
    assert not row["usable_full_functional_benchmark"]


def test_hit_list_preserves_duplicate_ids_and_unknown_unlisted_genes() -> None:
    rows = [dict(excel_row=1, cells={"A": "Heading"})]
    rows += [dict(excel_row=i, cells={"B": "X", "C": "1", "E": "01_A01", "F": "0", "G": "0", "H": "0"}) for i in (2, 3)]
    frame = supplemental_hit_rows(rows)
    assert len(frame) == 2
    assert frame.duplicate_source_gene.all()
    assert frame.author_paper_listed_hit.all()
    assert not frame.literal_two_replicate_hit.any()
    assert frame.unlisted_gene_state.eq("unknown_not_in_hit_list").all()


def test_malformed_hit_numeric_is_retained_for_audit() -> None:
    frame = supplemental_hit_rows([dict(excel_row=3, cells={"C": "12", "B": "X", "F": "bad", "G": "2", "H": "2"})])
    assert len(frame) == 1
    assert not frame.numeric_valid.any()
    assert not frame.literal_two_replicate_hit.any()
    assert frame.author_paper_listed_hit.all()


def test_annotations_are_retained_and_drug_control_not_used_for_gene_KO() -> None:
    expression, design, targets, members, paths = example()
    extra = rpm_columns(["031221_DMSO_rep_1_RPM", "031221_DMSO_rep_2_RPM", "Batch 3"])
    extra.loc[extra.column.eq("Batch 3"), "batch"] = ""
    expression["031221_DMSO_rep_1_RPM"] = 10000.
    expression["031221_DMSO_rep_2_RPM"] = 10000.
    scores, _, audited = batch_program_responses(expression, pd.concat([design, extra]), targets, members, paths)
    assert len(audited) == len(design) + len(extra)
    assert not audited.loc[audited.original_target.eq("DMSO"), "included_program_column"].any()
    assert scores.loc[scores.batch.eq("3") & scores.target_excluded, "mean_log2_expression_delta"].tolist() == pytest.approx([1.])
