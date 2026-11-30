"""Rank repairs preserve candidates and cannot select using outer answers."""
from __future__ import annotations

from types import SimpleNamespace
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.evidence_resolution_ranking import (
    EvidenceResolutionRanking, SemanticView, choose_inner_method, complementarity, fusion_scores, rank_order,
)
from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files


def test_top500_reorder_keeps_members_tail_and_zero_ties() -> None:
    genes = np.asarray([str(i) for i in range(1, 605)])
    c0 = np.arange(len(genes), 0, -1, dtype=float)
    semantic = np.zeros(len(genes)); semantic[499] = 1.; semantic[600] = 2.
    old = rank_order(genes, c0)
    new = rank_order(genes, fusion_scores(genes, c0, semantic, "C0_top500_semantic"))
    assert set(old[:500]) == set(new[:500])
    np.testing.assert_array_equal(new[500:], old[500:])
    assert new[0] == 499
    np.testing.assert_array_equal(new[1:500], old[:499])


def test_rrf_zero_semantic_has_no_gene_id_tie_contribution() -> None:
    genes = np.asarray(["9", "1", "20", "3"])
    c0, semantic = np.asarray([1., 0., 2., 0.]), np.zeros(4)
    values = fusion_scores(genes, c0, semantic, "RRF_60")
    assert values[1] == values[3] == 0.
    assert values[2] == 1/61 and values[0] == 1/62
    np.testing.assert_array_equal(rank_order(genes, values), rank_order(genes, c0))
    with pytest.raises(ValueError, match="constant"):
        fusion_scores(genes, c0, semantic, "RRF_60", k=10)


def test_selection_refuses_outer_roles_and_uses_predeclared_ties() -> None:
    table = pd.DataFrame(dict(role=["inner_selection"]*2,
        method=["RRF_60", "C0_top500_semantic"], mrr=[.2, .2], hit_at_20=[.3, .3], recall_at_500=[.4, .4]))
    assert choose_inner_method(table) == "C0_top500_semantic"
    table.loc[0, "mrr"] = .21
    assert choose_inner_method(table) == "RRF_60"
    with pytest.raises(ValueError, match="inner-only"):
        choose_inner_method(table.assign(role="outer_evaluation"))


def test_complementarity_reports_variable_union_and_outside_positives() -> None:
    genes = np.asarray([str(i) for i in range(1, 1001)])
    a, b = np.arange(1000, 0, -1, dtype=float), np.arange(1000, dtype=float)
    result = complementarity(genes, a, b, {"1", "1000", "1001"})
    assert result["union_set_size"] == 1000 and result["union_hits"] == 2
    assert result["union_candidate_recall"] == 2/3
    assert result["only_c0_hits"] == result["only_semantic_hits"] == 1
    assert not result["usable_for_prediction_or_rule_selection"]


def test_semantic_fixed_ic_max_is_monotonic_and_new_donor_explains_competitor() -> None:
    source = SimpleNamespace(hpo_ids=("HP:0000001", "HP:0000002"), hpo_lookup={"HP:0000001": 0, "HP:0000002": 1},
        hp_ancestors={"HP:0000001": {"HP:0000001"}, "HP:0000002": {"HP:0000002"}},
        candidates=np.asarray(["1", "2"]), gene_lookup={"1": 0, "2": 1},
        phenotype_sets={"MONDO:0000001": {"HP:0000001"}, "MONDO:0000002": {"HP:0000001", "HP:0000002"}},
        positive_sets={"MONDO:0000001": {"1"}, "MONDO:0000002": {"2"}})
    ic = pd.DataFrame(dict(hpo_id=source.hpo_ids, ic=[1., 1.]))
    old = SemanticView.build(source, {"MONDO:0000001"}, ic)
    new = SemanticView.build(source, {"MONDO:0000001", "MONDO:0000002"}, ic)
    before, _ = old.score({"HP:0000002"})
    after, similarities = new.score({"HP:0000002"})
    assert (after >= before).all() and after[1] > 0
    assert new.best_donor(1, similarities) == "MONDO:0000002"


def test_complete_small_nested_cycle_preserves_baselines_and_locks_before_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_path = Path(__file__).with_name("test_shared_supervision_cycle.py")
    spec = importlib.util.spec_from_file_location("resolution_ranking_small_fixture", fixture_path)
    assert spec is not None and spec.loader is not None
    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    reference, _ = fixture._synthetic_cycle(tmp_path, monkeypatch)
    reference.run()
    # Donor=reference in this control: every IC arm must reproduce exactly.
    for outer in range(3):
        assignment = pd.read_parquet(reference.proc/f"outer_{outer}/crossfit_assignment.parquet")
        heldout = set(reference.families.loc[reference.families.eligible & reference.families.outer_fold.eq(outer), "disease_id"])
        for suffix in ("validation_background", "inner_0", "inner_1", "inner_2"):
            folder = reference.proc/f"outer_{outer}"/suffix
            embargo = pd.read_parquet(folder/"embargo.parquet")
            embargo.to_parquet(folder/"donor_embargo.parquet", index=False)
            queries = heldout if suffix == "validation_background" else heldout | set(assignment.loc[assignment.inner_fold.eq(int(suffix[-1])), "disease_id"])
            pd.DataFrame({"disease_id": sorted(queries)}).to_parquet(folder/"donor_query_set.parquet", index=False)
    final = reference.proc/"final_shared_background"
    benchmark_ids = set(pd.read_parquet(tmp_path/"benchmark/assignments.parquet").disease_id)
    pd.DataFrame({"disease_id": sorted(benchmark_ids)}).to_parquet(final/"donor_embargo.parquet", index=False)
    pd.DataFrame({"disease_id": pd.Series(dtype=str)}).to_parquet(final/"donor_query_set.parquet", index=False)
    coverage_rows = []
    for outer in range(3):
        edges = pd.read_parquet(reference.proc/f"outer_{outer}/validation_background/phenotype_gene_edges.parquet")
        genes = set(edges.loc[edges.weight.gt(0), "gene_id"])
        for disease in reference.families.loc[reference.families.eligible & reference.families.outer_fold.eq(outer), "disease_id"]:
            supported = bool(reference.evaluation_positive_sets[disease] & genes)
            coverage_rows.append(dict(disease_id=disease, before_any_positive=supported, after_any_positive=supported))
    pd.DataFrame(coverage_rows).to_parquet(reference.proc/"coverage_before_after.parquet", index=False)
    config = dict(run_id="tiny_resolution_ranking", processed="data/processed/tiny_resolution", output="outputs/tiny_resolution",
        plan="plan.md", reference_config=reference.config_path.relative_to(tmp_path).as_posix(),
        expanded_processed=reference.proc.relative_to(tmp_path).as_posix(), restricted_processed=reference.proc.relative_to(tmp_path).as_posix(),
        formal_candidates=["C0_top500_semantic", "RRF_60"], rrf_k=60, batch_size=4, seed=17, bootstrap_draws=20)
    path = tmp_path/"configs/resolution.json"; write_json(path, config)
    cycle = EvidenceResolutionRanking(tmp_path, path)
    cycle.inputs = relative_files(tmp_path, [path])
    write_json(cycle.out/"input_freeze.json", dict(inputs=cycle.inputs))
    monkeypatch.setattr(cycle, "freeze", lambda: verify_files(tmp_path, cycle.inputs))
    cycle.run(); cycle.verify(); reference.verify()
    actual = pd.read_parquet(cycle.proc/"outer_metrics.parquet")
    assert actual.disease_id.nunique() == 18
    assert set(actual.method) == {"C0", "semantic_max", "C0_top500_semantic", "RRF_60", "inner_selected_rule"}
    top500 = actual.loc[actual.method.eq("C0_top500_semantic")].set_index("disease_id")
    c0 = actual.loc[actual.method.eq("C0")].set_index("disease_id").loc[top500.index]
    np.testing.assert_array_equal(top500.recall_at_500, c0.recall_at_500)
    assert (cycle.out/"final_rule_lock.json").stat().st_mtime <= (cycle.out/"retrospective_complete.json").stat().st_mtime
    retrospective = pd.read_parquet(cycle.proc/"retrospective_metrics.parquet")
    assert retrospective.disease_id.nunique() == 5
    assert set(retrospective.candidate_scope) == {"original_16606", "expanded_65692"}
    outside = retrospective.loc[retrospective.disease_id.eq("MONDO:3000001") & retrospective.candidate_scope.eq("original_16606")]
    assert outside.positive_genes.eq(2).all() and outside.outside_candidate_positives.eq(1).all()
    locks = [json.loads((cycle.out/f"outer_{outer}_rule_lock.json").read_text(encoding="utf-8")) for outer in range(3)]
    assert all(record["selection_role"] == "inner_selection" and not record["outer_labels_used"] for record in locks)
    score_path = next((cycle.proc/"score_batches").glob("**/*.npz"))
    score_path.write_bytes(score_path.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="changed"):
        cycle.verify()
