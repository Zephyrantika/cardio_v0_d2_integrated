"""Small scope and source-isolation fixtures; no external downloads."""
from __future__ import annotations

import pandas as pd
import pytest

from cardio_mechanism_system.disease_scope_audit import audit_disease_scope, build_shared_pretraining_tables


def inputs() -> tuple[pd.DataFrame, ...]:
    p = pd.DataFrame(dict(disease_id=["MONDO:0000001", "MONDO:0000001", "MONDO:0000002", "MONDO:0000003"],
        hpo_id=["HP:0000001", "HP:0000001", "HP:0000002", "HP:0000003"]))
    g = pd.DataFrame(dict(disease_id=["MONDO:0000001", "MONDO:0000002", "MONDO:0000004"], gene_id=["1", "2", "3"]))
    allowed = pd.DataFrame(dict(disease_id=["MONDO:0000001"]))
    embargo = pd.DataFrame(dict(disease_id=["MONDO:0000002", "BFO:0000001"]))
    lineage = pd.DataFrame(dict(hpo_id=["HP:0000001"], gene_id=["1"], contributing_disease_ids=[["MONDO:0000001"]]))
    return p, g, allowed, embargo, lineage


def test_all_sources_are_not_mistaken_for_graph_scope_or_new_diseases() -> None:
    result = audit_disease_scope(*inputs(), candidates=pd.DataFrame(dict(gene_id=["1", "2", "3", "4"])),
        benchmark_diseases=pd.DataFrame(dict(disease_id=["MONDO:0000002"])))
    s = result["summary"].set_index("metric").value
    assert s.all_source_diseases == 4 and s.diseases_with_both_source_types == 2
    assert s.allowed_background_diseases == 1 and s.current_graph_contributing_diseases == 1
    assert s.lineage_leak_rows == 0 and s.lineage_invalid_rows == 0
    assert s.phenotype_source_retained_rows == 4
    assert result["transformation_counts"].iloc[0].duplicate_assertion_rows == 1
    d = result["disease_decisions"].set_index("disease_id")
    assert d.loc["MONDO:0000002", "decision"] == "embargoed"
    assert d.loc["MONDO:0000004", "decision"] == "not_in_frozen_allowed_scope"
    c = result["gene_coverage"].set_index("gene_id")
    assert c.loc["2", "all_source_diseases"] == 1 and c.loc["2", "allowed_source_diseases"] == 0
    assert c.loc["4", "current_HPO_edges"] == 0


def test_unknown_disease_and_gene_rows_remain_auditable_with_source_identity() -> None:
    p, g, a, b, e = inputs()
    g = pd.concat([g, pd.DataFrame(dict(disease_id=[None, "MONDO:0000001"], gene_id=["4", "bad"],
        original_disease_id=["OMIM:missing", "OMIM:1"], original_gene_id=["NCBIGene:4", "bad"], source_row=[19, 20]))], ignore_index=True)
    result = audit_disease_scope(p, g, a, b, e)
    bad = result["malformed_sources"]
    assert len(bad) == 2 and bad.source_row.tolist() == [19, 20]
    assert bad.original_disease_id.tolist() == ["OMIM:missing", "OMIM:1"]
    counts = result["transformation_counts"].iloc[1]
    assert counts.input_records == 5 and counts.output_records == 3 and counts.removed_records == 2
    assert counts.unresolved_identifiers == 2


def test_embargoed_and_unknown_lineage_contributors_are_exposed_not_dropped() -> None:
    p, g, a, b, e = inputs()
    e.at[0, "contributing_disease_ids"] = ["MONDO:0000001", "MONDO:0000002", "MONDO:0000009"]
    result = audit_disease_scope(p, g, a, b, e)
    audit = result["lineage_audit"]
    assert len(audit) == 3 and audit.leak_violation.sum() == 2
    assert audit.decision.str.contains("contributor_embargoed").sum() == 1
    assert result["summary"].set_index("metric").loc["lineage_leak_rows", "value"] == 2


def test_empty_contribution_list_and_duplicate_edges_are_invalid() -> None:
    p, g, a, b, e = inputs()
    e.at[0, "contributing_disease_ids"] = []
    e = pd.concat([e, e], ignore_index=True)
    result = audit_disease_scope(p, g, a, b, e)
    assert len(result["lineage_audit"]) == 2
    assert result["lineage_audit"].decision.str.contains("duplicate_edge").all()
    assert result["lineage_audit"].leak_violation.all()


def test_duplicate_source_contributors_do_not_hide_in_edge_counts() -> None:
    p, g, a, b, e = inputs()
    e.at[0, "contributing_disease_ids"] = ["MONDO:0000001", "MONDO:0000001"]
    result = audit_disease_scope(p, g, a, b, e)
    assert result["lineage_audit"].duplicate_contribution.all()
    assert result["summary"].set_index("metric").loc["lineage_invalid_rows", "value"] == 2


def test_malformed_lineage_gene_is_retained_without_breaking_coverage_sort() -> None:
    p, g, a, b, e = inputs()
    e.loc[0, "gene_id"] = "bad"
    result = audit_disease_scope(p, g, a, b, e)
    assert result["lineage_audit"].iloc[0].decision == "invalid_gene_id"
    assert result["gene_coverage"].gene_id.tolist() == ["1", "2", "3"]


def test_overlapping_scope_and_reused_candidate_ids_fail_closed() -> None:
    p, g, a, b, e = inputs()
    with pytest.raises(ValueError, match="overlap"):
        audit_disease_scope(p, g, a, a, e)
    with pytest.raises(ValueError, match="candidate"):
        audit_disease_scope(p, g, a, b, e, candidates=pd.DataFrame(dict(gene_id=["1", "1"])))


def test_scope_audit_is_deterministic_and_never_changes_inputs() -> None:
    args = inputs()
    copies = [frame.copy(deep=True) for frame in args]
    a, b = audit_disease_scope(*args), audit_disease_scope(*args)
    for key in a:
        pd.testing.assert_frame_equal(a[key], b[key])
    for before, after in zip(copies, args, strict=True):
        pd.testing.assert_frame_equal(before, after)


def shared_inputs() -> tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame], list[pd.DataFrame]]:
    p, g, _, _, _ = inputs()
    p["original_disease_id"] = ["OMIM:1", "ORPHA:1", "OMIM:2", "OMIM:3"]
    p["source_row"] = [100, 101, 102, 103]
    g["original_gene_id"] = ["NCBIGene:1", "NCBIGene:2", "NCBIGene:3"]
    g["source_row"] = [200, 201, 202]
    # Disease 2 is allowed in four folds but held out in the fifth.
    allowed = [pd.DataFrame(dict(disease_id=["MONDO:0000001", "MONDO:0000002", "MONDO:0000003", "MONDO:0000004"])) for _ in range(4)]
    allowed.append(pd.DataFrame(dict(disease_id=["MONDO:0000001", "MONDO:0000003", "MONDO:0000004"])))
    embargo = [pd.DataFrame(dict(disease_id=["BFO:0000001"])) for _ in range(4)]
    embargo.append(pd.DataFrame(dict(disease_id=["MONDO:0000002", "BFO:0000001"])))
    return p, g, allowed, embargo


def test_shared_dataset_excludes_any_fold_holdout_before_pretraining() -> None:
    p, g, allowed, embargo = shared_inputs()
    result = build_shared_pretraining_tables(p, g, allowed, embargo)
    assert result["shared_diseases"].disease_id.tolist() == ["MONDO:0000001"]
    assert set(result["shared_phenotypes"].disease_id) == {"MONDO:0000001"}
    assert set(result["shared_genes"].disease_id) == {"MONDO:0000001"}
    reasons = result["shared_exclusions"].set_index("disease_id")
    assert reasons.loc["MONDO:0000002", "allowed_fold_count"] == 4
    assert reasons.loc["MONDO:0000002", "decision"] == "excluded_union_embargo"
    assert reasons.loc["MONDO:0000003", "decision"] == "missing_valid_source_type"
    assert reasons.loc["MONDO:0000004", "decision"] == "missing_valid_source_type"


def test_shared_sources_preserve_assertions_and_original_references_without_cartesian_join() -> None:
    p, g, allowed, embargo = shared_inputs()
    g = pd.concat([g, g.iloc[:1]], ignore_index=True)
    result = build_shared_pretraining_tables(p, g, allowed, embargo)
    out_p, out_g = result["shared_phenotypes"], result["shared_genes"]
    assert len(out_p) == 2 and len(out_g) == 2
    assert out_p.source_row.tolist() == [100, 101] and out_g.source_row.tolist() == [200, 200]
    assert out_p.original_disease_id.tolist() == ["OMIM:1", "ORPHA:1"]
    assert out_g.original_gene_id.tolist() == ["NCBIGene:1", "NCBIGene:1"]
    counts = result["shared_counts"].set_index("metric").value
    assert counts.unique_shared_disease_HPO_pairs == 1 and counts.unique_shared_disease_gene_pairs == 1
    assert counts.duplicate_phenotype_assertion_rows == 1 and counts.duplicate_gene_assertion_rows == 1
    assert counts.input_phenotype_records == counts.output_phenotype_records+counts.removed_phenotype_records


def test_shared_malformed_rows_are_quarantined_with_their_original_ids() -> None:
    p, g, allowed, embargo = shared_inputs()
    g.loc[0, "gene_id"] = "NCBIGene:bad"
    result = build_shared_pretraining_tables(p, g, allowed, embargo)
    assert result["shared_diseases"].empty and result["shared_genes"].empty
    audit = result["shared_source_audit"]
    assert len(audit) == 1 and audit.iloc[0].source_row == 200
    assert audit.iloc[0].original_entity_id == "NCBIGene:1"
    assert "invalid_canonical_gene_id" in audit.iloc[0].reason
    assert result["shared_counts"].set_index("metric").loc["unresolved_source_rows", "value"] == 1


def test_shared_scope_requires_complete_five_fold_contract_and_is_immutable() -> None:
    p, g, allowed, embargo = shared_inputs()
    copies = [frame.copy(deep=True) for frame in [p, g, *allowed, *embargo]]
    with pytest.raises(ValueError, match="five"):
        build_shared_pretraining_tables(p, g, allowed[:4], embargo[:4])
    first, second = build_shared_pretraining_tables(p, g, allowed, embargo), build_shared_pretraining_tables(p, g, allowed, embargo)
    for key in first:
        pd.testing.assert_frame_equal(first[key], second[key])
    for a, b in zip(copies, [p, g, *allowed, *embargo], strict=True):
        pd.testing.assert_frame_equal(a, b)
