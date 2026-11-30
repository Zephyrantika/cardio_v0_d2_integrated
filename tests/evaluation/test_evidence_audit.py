from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "audit_background_evidence.py"


@pytest.fixture(scope="module")
def api():
    return runpy.run_path(str(SCRIPT))


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"in_candidates": False}, "outside_fixed_candidate_universe"),
        ({"annotated": True}, "direct_annotation_present"),
        ({"raw_gene_records": 0}, "gene_absent_from_raw_source"),
        ({"mapped_diseases": set()}, "all_gene_records_removed_during_source_processing"),
        ({"positive_diseases": set()}, "no_retained_positive_hpo_for_mapped_gene_diseases"),
        ({"effective_diseases": set()}, "no_positive_ic_hpo_for_mapped_gene_diseases"),
        ({"effective_diseases": {"allowed"}}, "allowed_positive_source_but_no_positive_edge"),
        ({}, "only_query_disease_evidence_embargoed"),
        ({"effective_diseases": {"query", "heldout"}}, "query_and_other_heldout_evidence_embargoed"),
        ({"effective_diseases": {"query", "family"}}, "also_family_or_ancestor_evidence_embargoed"),
        ({"effective_diseases": {"unselected"}}, "other_source_selection_exclusion"),
    ],
)
def test_gap_reasons_are_exclusive(api, changes, expected) -> None:
    arguments = {
        "in_candidates": True, "annotated": False, "raw_gene_records": 1,
        "mapped_diseases": {"query", "family", "heldout", "allowed", "unselected"},
        "positive_diseases": {"query", "family", "heldout", "allowed", "unselected"},
        "effective_diseases": {"query"},
        "allowed": {"allowed"}, "blocked": {"query", "family", "heldout"},
        "heldout": {"query", "heldout"}, "query": "query",
    }
    arguments.update(changes)
    assert api["classify_evidence_gap"](**arguments) == expected


def source_partition() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = pd.DataFrame({"source_row": [2, 3], "id": ["x", "y"]})
    kept = pd.DataFrame({"source_row": [2], "original_id": ["x"]})
    removed = pd.DataFrame({"source_row": [3], "original_id": ["y"], "reason": ["unresolved"]})
    return raw, kept, removed


def test_partition_accounts_for_every_raw_row_without_mutating(api) -> None:
    raw, kept, removed = source_partition()
    before = raw.copy(deep=True)
    assert api["check_source_partition"](raw, kept, removed, {"id": "original_id"}) == {
        "input_records": 2, "output_records": 1, "removed_records": 1, "unaccounted_records": 0,
    }
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.parametrize("problem", ["missing", "overlap", "duplicate", "changed", "unjustified"])
def test_partition_rejects_silent_loss_or_untraceable_removals(api, problem) -> None:
    raw, kept, removed = source_partition()
    if problem == "missing":
        removed = removed.iloc[:0]
    elif problem == "overlap":
        removed.loc[0, "source_row"] = 2
    elif problem == "duplicate":
        kept = pd.concat([kept, kept], ignore_index=True)
    elif problem == "changed":
        kept.loc[0, "original_id"] = "wrong"
    else:
        removed.loc[0, "reason"] = ""
    with pytest.raises(ValueError):
        api["check_source_partition"](raw, kept, removed, {"id": "original_id"})


def test_direct_evidence_reconstruction_weights_duplicates_and_numeric_ties(api) -> None:
    ic = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 2.]})
    edges = pd.DataFrame({
        "hpo_id": ["HP:1", "HP:1", "HP:2"],
        "gene_id": ["20", "10", "3"], "weight": [0.6, 0.6, 0.9],
    })
    query = pd.DataFrame({
        "hpo_id": ["HP:1", "HP:1", "HP:2", "HP:unknown"],
        "frequency_weight": [0.5, 1., 0.25, 0.],
    })
    candidates = ("20", "10", "3", "1")
    matrix = api["direct_evidence_matrix"](edges, ic, candidates)
    scores, ranks = api["direct_query_scores"](matrix, query, ic, candidates)
    np.testing.assert_allclose(scores, [0.4, 0.4, 0.3, 0.])
    np.testing.assert_array_equal(ranks, [2, 1, 3, 4])


def test_direct_evidence_uniform_fallback_and_zero_ties(api) -> None:
    ic = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [0., 0.]})
    edges = pd.DataFrame({"hpo_id": ["HP:1"], "gene_id": ["20"], "weight": [1.]})
    query = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "frequency_weight": [1., 0.2]})
    candidates = ("20", "10", "3")
    matrix = api["direct_evidence_matrix"](edges, ic, candidates)
    scores, ranks = api["direct_query_scores"](matrix, query, ic, candidates)
    np.testing.assert_allclose(scores, [0.5, 0., 0.])
    np.testing.assert_array_equal(ranks, [1, 3, 2])


@pytest.mark.parametrize("problem", ["duplicate", "unknown", "negative", "nan"])
def test_invalid_annotation_matrix_is_not_silently_accepted(api, problem) -> None:
    ic = pd.DataFrame({"hpo_id": ["HP:1"], "ic": [1.]})
    edges = pd.DataFrame({"hpo_id": ["HP:1"], "gene_id": ["1"], "weight": [1.]})
    if problem == "duplicate":
        edges = pd.concat([edges, edges], ignore_index=True)
    elif problem == "unknown":
        edges.loc[0, "gene_id"] = "2"
    else:
        edges.loc[0, "weight"] = -1. if problem == "negative" else np.nan
    with pytest.raises(ValueError):
        api["direct_evidence_matrix"](edges, ic, ("1",))


@pytest.mark.parametrize("problem", ["empty", "unknown", "negative", "nan"])
def test_invalid_query_is_not_silently_accepted(api, problem) -> None:
    ic = pd.DataFrame({"hpo_id": ["HP:1"], "ic": [1.]})
    edges = pd.DataFrame({"hpo_id": ["HP:1"], "gene_id": ["1"], "weight": [1.]})
    query = pd.DataFrame({"hpo_id": ["HP:1"], "frequency_weight": [1.]})
    if problem == "empty":
        query.loc[0, "frequency_weight"] = 0.
    elif problem == "unknown":
        query.loc[0, "hpo_id"] = "HP:2"
    else:
        query.loc[0, "frequency_weight"] = -1. if problem == "negative" else np.nan
    matrix = api["direct_evidence_matrix"](edges, ic, ("1",))
    with pytest.raises(ValueError):
        api["direct_query_scores"](matrix, query, ic, ("1",))


def test_obsolete_context_preserves_consider_without_inventing_mapping(api, tmp_path: Path) -> None:
    ontology = tmp_path / "mondo.obo"
    ontology.write_text(
        "format-version: 1.2\n\n[Term]\nid: MONDO:1\nname: obsolete condition\n"
        'xref: Orphanet:123 {source="MONDO:obsoleteEquivalent"}\n'
        "is_obsolete: true\nconsider: MONDO:2\n\n"
        "[Term]\nid: MONDO:2\nname: active condition\n",
        encoding="utf-8",
    )
    context = api["ontology_context"](ontology, {"ORPHA:123"})
    assert len(context) == 1
    assert context.iloc[0].mondo_term_id == "MONDO:1"
    assert bool(context.iloc[0].is_obsolete)
    assert context.iloc[0].consider == ["MONDO:2"]
    assert context.iloc[0].replaced_by == []
    assert not bool(context.iloc[0].mapping_changed)


def test_audit_refuses_to_overwrite_existing_run_or_protected_paths(api, tmp_path: Path) -> None:
    config = {"paths": {key: tmp_path / key for key in (
        "raw", "interim", "processed", "folds", "graphs", "outputs",
    )}}
    existing = tmp_path / "outputs" / "evidence_audit" / "run"
    existing.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        api["audit"](config, tmp_path / "diagnostics", tmp_path / "qdgp", existing)
    with pytest.raises(ValueError, match="named run"):
        api["audit"](config, tmp_path / "diagnostics", tmp_path / "qdgp", tmp_path / "raw")
