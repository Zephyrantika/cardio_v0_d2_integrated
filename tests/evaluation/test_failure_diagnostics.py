"""Small synthetic tests of post-hoc evidence and failure attribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from phenotype_network_v0.evaluation.failure_diagnostics import (
    EvidenceIndex, diagnose_query, paired_diseases, retain_reference_pairs,
)


def test_reference_deduplication_and_scope_have_record_audit() -> None:
    source = pd.DataFrame({
        "disease_id": ["D", "D", "D", "E"], "gene_id": ["10", "10", "9999", "20"],
        "source": ["a", "b", "c", "d"],
    })
    kept, audit, qc = retain_reference_pairs(source, {"D"})
    assert kept.gene_id.tolist() == ["10", "9999"]
    assert set(audit.source_row) == {1, 3}
    assert set(audit.reason) == {"duplicate_reference_pair", "outside_evaluation_diseases"}
    assert qc == {"input_records": 4, "output_records": 2, "removed_records": 2, "unresolved_identifiers": 0}
    with pytest.raises(ValueError, match="missing reference"):
        retain_reference_pairs(source, {"D", "F"})
    with pytest.raises(ValueError, match="Unresolved"):
        retain_reference_pairs(source.assign(gene_id=None), {"D"})


def test_directed_reachability_ignores_explicit_zeros_and_uses_only_active_seeds() -> None:
    # H1 -> gene10 -> gene20; H2 -> gene30. Gene30 cannot flow back to H1.
    nodes = pd.DataFrame({
        "node_index": range(5), "node_type": ["phenotype"] * 2 + ["gene"] * 3,
        "node_id": ["H1", "H2", "10", "20", "30"],
    })
    transition = csr_matrix(([1.] * 5, ([0, 1, 2, 3, 4], [2, 4, 3, 3, 4])), shape=(5, 5))
    annotations = csr_matrix(([1., 1., 0.], ([0, 1, 0], [2, 4, 3])), shape=(5, 5))
    ppi = csr_matrix(([1.], ([2], [3])), shape=(5, 5))
    index = EvidenceIndex(nodes, transition, annotations, ppi, csr_matrix((5, 5)))
    feature, qc = index.query(np.array([1., 0., 0., 0., 0.]))
    assert feature.seed_reachable.tolist() == [True, True, False]
    assert feature.background_hpo_annotations.tolist() == [1, 0, 1]
    assert feature.exact_active_query_edges.tolist() == [1, 0, 0]
    assert feature.one_step_seed_mass.tolist() == [1., 0., 0.]
    assert qc["seed_reachable_candidate_genes"] == 2
    assert qc["active_seed_hpos"] == 1
    other, _ = index.query(np.array([0., 1., 0., 0., 0.]))
    assert other.seed_reachable.tolist() == [False, False, True]
    with pytest.raises(ValueError, match="HPO seed"):
        index.query(np.array([0., 0., 1., 0., 0.]))


def ranking_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    genes = [str(i) for i in range(1, 603)]
    ranks = pd.DataFrame({
        "gene_id": genes, "rank": range(1, 603),
        "raw_rwr_score": np.arange(602, 0, -1, dtype=float) / 100000.,
    })
    features = pd.DataFrame({
        "gene_id": genes, "background_hpo_annotations": 1, "background_annotation_weight": .5,
        "exact_active_query_edges": 0, "one_step_seed_mass": 0., "seed_reachable": True,
        "ppi_degree": 1, "pathway_degree": 0,
    })
    return ranks, features


@pytest.mark.parametrize(("positive", "annotation", "reachable", "stage"), [
    ("9999", False, False, "outside_candidates"),
    ("20", True, True, "top20_hit"),
    ("21", False, True, "no_annotated_positive"),
    ("501", True, True, "annotated_outside_top500"),
    ("500", True, True, "annotated_rank21_to500"),
    ("501", False, False, "no_seed_reachable_positive"),
])
def test_failure_partition_has_explicit_precedence(
    positive: str, annotation: bool, reachable: bool, stage: str,
) -> None:
    ranks, features = ranking_fixture()
    features["background_hpo_annotations"] = int(annotation)
    features["seed_reachable"] = reachable
    row, _ = diagnose_query(ranks, {positive}, features, {})
    assert row["failure_stage"] == stage


def test_multi_positive_disease_does_not_drop_uncovered_labels_or_ties() -> None:
    ranks, features = ranking_fixture()
    ranks.loc[ranks["rank"].ge(500), "raw_rwr_score"] = 0.
    features["background_hpo_annotations"] = 0
    features.loc[features.gene_id.eq("20"), "exact_active_query_edges"] = 1
    features.loc[features.gene_id.eq("20"), "background_hpo_annotations"] = 1
    row, detail = diagnose_query(ranks, {"20", "500", "9999"}, features, {})
    assert row["recall_at_500"] == pytest.approx(2 / 3)
    assert row["hit_at_20"] == 1
    assert row["mrr"] == .05
    assert len(detail) == 3
    tied = detail.loc[detail.gene_id.eq("500")].iloc[0]
    assert tied.score_tie_first_rank == 500 and tied.score_tie_last_rank == 602
    assert set(detail.evidence_layer) == {"exact_active_query_annotation", "network_only", "outside_candidates"}
    with pytest.raises(ValueError, match="Incomplete"):
        diagnose_query(ranks.iloc[:-1], {"20"}, features, {})


def test_pairing_includes_lower_equal_and_higher_without_filtering() -> None:
    rows = []
    for arm in ("cohort_only", "all_disease"):
        for i, value in enumerate((.1, .2, .3) if arm == "cohort_only" else (.2, .1, .3)):
            rows.append({
                "disease_id": f"D{i}", "fold": i, "arm": arm, "mrr": value,
                "annotated_positives": 1, "exact_query_positives": 0,
                "positive_one_step_mass": .1, "positive_final_score_mass": .2,
            })
    frame = pd.DataFrame(rows)
    result = paired_diseases(frame.sample(frac=1., random_state=42))
    assert result.direction.value_counts().to_dict() == {"equal": 1, "higher": 1, "lower": 1}
    with pytest.raises(ValueError, match="Missing paired"):
        paired_diseases(frame.iloc[1:])
    with pytest.raises(ValueError, match="Invalid arm"):
        paired_diseases(pd.concat([frame, frame.iloc[:1]]))
