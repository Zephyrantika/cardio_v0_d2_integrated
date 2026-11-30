"""方向二完整整合的桥接层测试（不依赖外部下载）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from cardio_mechanism_system.v1d2_full import bundle_root, graded_row, module_table


def _has_bundle() -> bool:
    try:
        bundle_root()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _has_bundle(), reason="仓库内未包含 v1d2_full 冻结包")
def test_module_table_schema_and_size() -> None:
    table = module_table()
    assert len(table) == 452
    expected = {"disease_id", "fold", "n_genes", "grade", "z_spec", "p_spec", "replication", "hub", "go_fdr", "gene_ids"}
    assert expected.issubset(set(table.columns))
    assert set(table["grade"].unique()) <= {"A", "B", "C"}
    assert table["gene_ids"].notna().all()


@pytest.mark.skipif(not _has_bundle(), reason="仓库内未包含 v1d2_full 冻结包")
def test_graded_row_returns_metrics() -> None:
    table = module_table()
    disease = str(table.iloc[0]["disease_id"])
    fold = int(table.iloc[0]["fold"])
    row = graded_row(disease, fold)
    for key in ("z_spec", "p_spec", "replication", "hub", "go_fdr", "grade"):
        assert key in row


@pytest.mark.skipif(not _has_bundle(), reason="仓库内未包含 v1d2_full 冻结包")
def test_bundle_contains_runnable_pipeline() -> None:
    base = bundle_root()
    assert (base / "code" / "73_refined_grading.py").exists()
    assert (base / "code" / "85_pareto_r1.py").exists()
    assert (base / "v0_lite" / "data" / "graphs" / "fold_0" / "transition_matrix.npz").exists()
    assert (base / "outputs" / "scores" / "fold_0" / "score_matrix.npz").exists()
