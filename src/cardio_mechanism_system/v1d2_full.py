"""方向二（v1d2）完整整合桥接层。

此前仓库里的 ``undergraduate_integration.py`` 只移植了核心邻居交换，缺完整的
26 候选选点、100 次扰动共识与 A/B/C 分级流程。本模块把随仓库发布的
``v1d2_full/``（完整代码 + 运行输入 + 上游最小数据）接进来，提供四个入口：

* :func:`module_table` 读已冻结的模块总表（452 行，含等级与四项判据）
* :func:`graded_row` 取某个疾病已分级的结果
* :func:`run_pipeline` 在本地重跑单折流程（选点 + 分级）
* :func:`reproduce_five_fold` 跑完五折并给出合并结果

所有计算都调用 ``v1d2_full`` 里随包发布的脚本，不在本仓库重写算法。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

BUNDLE_NAME = "v1d2_full"
DEFAULT_DRAWS = 100
DEFAULT_RUNS = 20

_ROOT = Path(__file__).resolve().parents[2]


def bundle_root(root: Path | None = None) -> Path:
    """返回冻结包目录，缺失时给出明确错误而不是静默降级。"""
    base = Path(root) if root is not None else _ROOT / BUNDLE_NAME
    if not (base / "code" / "73_refined_grading.py").exists():
        raise FileNotFoundError(
            f"未找到方向二冻结包: {base}。请确认仓库内保留了 {BUNDLE_NAME}/ 目录。"
        )
    return base


def module_table(root: Path | None = None) -> pd.DataFrame:
    """模块总表：每行一个疾病，含等级、z、p、复现率、hub、GO 与基因列表。"""
    path = bundle_root(root) / "tables" / "module_table.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少模块总表: {path}")
    return pd.read_csv(path)


def graded_row(disease_id: str, fold: int, root: Path | None = None) -> dict:
    """取某疾病已冻结的分级结果（来自五折复现输出）。"""
    path = bundle_root(root) / "outputs" / "refined_grading" / f"fold_{fold}_r1" / "refined_graded.parquet"
    if not path.exists():
        raise FileNotFoundError(f"缺少分级结果: {path}")
    table = pd.read_parquet(path)
    table["disease_id"] = table["disease_id"].astype(str)
    match = table[table["disease_id"] == str(disease_id)]
    if match.empty:
        raise KeyError(f"{disease_id} 不在 fold {fold} 的测试集中")
    return match.iloc[0].to_dict()


def _python() -> str:
    return sys.executable or "python"


def _run(script: str, args: list[str], root: Path, timeout: int | None = None) -> subprocess.CompletedProcess:
    base = bundle_root(root)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(base / "src")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.run(
        [_python(), str(base / "code" / script), *args],
        cwd=base, env=env, capture_output=True, text=True, timeout=timeout,
    )


@dataclass
class PipelineResult:
    fold: int
    grade_counts: dict[str, int]
    fraction_a: float
    output_dir: str


def run_pipeline(fold: int, draws: int = DEFAULT_DRAWS, runs: int = DEFAULT_RUNS,
                 root: Path | None = None) -> PipelineResult:
    """重跑单折：选点（85 号）→ 分级（73 号），结果写到 outputs/refined_grading。"""
    base = bundle_root(root)
    v0 = base / "v0_lite"
    if not v0.exists():
        raise FileNotFoundError(f"缺少上游最小数据: {v0}")

    select = _run("85_pareto_r1.py", ["--v0-root", str(v0), "--fold", str(fold)], base)
    if select.returncode != 0:
        raise RuntimeError(f"选点失败: {select.stderr[-800:]}")

    members = base / "outputs" / "pareto_r1" / f"members_fold{fold}.parquet"
    selected = base / "outputs" / "pareto_r1" / f"selected_fold{fold}.parquet"
    grade = _run(
        "73_refined_grading.py",
        ["--v0-root", str(v0), "--fold", str(fold), "--draws", str(draws),
         "--members", str(members), "--rep-source", str(selected), "--tag", "v1d2_full"],
        base,
    )
    if grade.returncode != 0:
        raise RuntimeError(f"分级失败: {grade.stderr[-800:]}")

    summary_path = base / "outputs" / "refined_grading" / f"fold_{fold}_v1d2_full" / "refined_graded.parquet"
    table = pd.read_parquet(summary_path)
    counts = table["grade"].value_counts().to_dict()
    return PipelineResult(fold=fold, grade_counts={k: int(v) for k, v in counts.items()},
                          fraction_a=float((table["grade"] == "A").mean()),
                          output_dir=str(summary_path.parent))


def reproduce_five_fold(draws: int = DEFAULT_DRAWS, runs: int = DEFAULT_RUNS,
                        root: Path | None = None) -> dict:
    """按 fold 0–4 依次重跑，返回逐折 A 级数与合并比例（基线对照需另跑 91+73）。"""
    base = bundle_root(root)
    per_fold = []
    for fold in range(5):
        result = run_pipeline(fold=fold, draws=draws, runs=runs, root=base)
        per_fold.append({"fold": fold, "A": result.grade_counts.get("A", 0),
                         "total": sum(result.grade_counts.values()),
                         "fraction_a": round(result.fraction_a, 4)})
    total = sum(item["total"] for item in per_fold)
    hits = sum(item["A"] for item in per_fold)
    payload = {"per_fold": per_fold, "total": total, "A": hits,
               "fraction_a": round(hits / max(total, 1), 4)}
    out = base / "outputs" / "v1d2_five_fold.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 完整性清点与冻结结果对照（轻量验证，不需要重跑模型）
# ---------------------------------------------------------------------------

REQUIRED_PARTS: dict[str, str] = {
    "包代码": "src/phenotype_modules_v0/__init__.py",
    "脚本目录": "code/73_refined_grading.py",
    "选点脚本": "code/85_pareto_r1.py",
    "基线准备": "code/91_prep_base.py",
    "分数矩阵": "outputs/scores/fold_0/score_matrix.npz",
    "扰动划分": "outputs/partitions/fold_0/partitions.parquet",
    "基线模块": "outputs/modules_doc/fold_0/modules.parquet",
    "候选精修": "outputs/lam_refine/fold_0_lam1.0_mu1.0_size25/lam_refine.parquet",
    "最终选点": "outputs/pareto_r1/members_fold0.parquet",
    "基线分级": "outputs/refined_grading/fold_0_base_same/refined_graded.parquet",
    "方法分级": "outputs/refined_grading/fold_0_r1/refined_graded.parquet",
    "数据链": "data/chain/fact_disease_gene.parquet",
    "上游图": "v0_lite/data/graphs/fold_0/transition_matrix.npz",
    "模块总表": "tables/module_table.csv",
}


def verify_bundle(root: Path | None = None) -> dict:
    """清点冻结包是否含全量项目：逐项检查必需文件并统计规模。"""
    base = bundle_root(root)
    checks = {name: (base / rel).exists() for name, rel in REQUIRED_PARTS.items()}
    counts = {
        "code_py": len(list((base / "code").glob("*.py"))),
        "src_py": len(list((base / "src").rglob("*.py"))),
        "docs": len(list((base / "docs").glob("*.md"))),
        "tables": len(list((base / "tables").glob("*.csv"))),
    }
    size_mb = round(sum(p.stat().st_size for p in base.rglob("*") if p.is_file()) / 1024 / 1024, 1)
    return {"bundle": str(base), "size_mb": size_mb, "checks": checks,
            "all_present": all(checks.values()), "counts": counts}


def compare_frozen(fold: int, root: Path | None = None) -> dict:
    """用冻结的五折结果对照基线与方法，不需要重跑。"""
    base = bundle_root(root)
    base_path = base / "outputs" / "refined_grading" / f"fold_{fold}_base_same" / "refined_graded.parquet"
    method_path = base / "outputs" / "refined_grading" / f"fold_{fold}_r1" / "refined_graded.parquet"
    for path in (base_path, method_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少冻结分级结果: {path}")

    def summarize(frame: pd.DataFrame) -> dict:
        return {
            "diseases": int(len(frame)),
            "A": int((frame["grade"] == "A").sum()),
            "A_fraction": round(float((frame["grade"] == "A").mean()), 4),
            "z_median": round(float(frame["z_spec"].median()), 3),
            "p_le_001": round(float((frame["p_spec"] <= 0.01).mean()), 4),
            "rep_ge_07": round(float((frame["replication"] >= 0.7).mean()), 4),
            "hub_median": round(float(frame["hub"].median()), 3),
        }

    baseline = summarize(pd.read_parquet(base_path))
    method = summarize(pd.read_parquet(method_path))
    return {"fold": fold, "baseline": baseline, "method": method,
            "delta_A_fraction": round(method["A_fraction"] - baseline["A_fraction"], 4),
            "ratio_A": round(method["A_fraction"] / baseline["A_fraction"], 3) if baseline["A_fraction"] else None}


def compare_five_fold(root: Path | None = None) -> dict:
    """五折合并对照（冻结结果）。"""
    base = bundle_root(root)
    per_fold = []
    for fold in range(5):
        per_fold.append(compare_frozen(fold, base))
    total = sum(item["method"]["diseases"] for item in per_fold)
    base_a = sum(item["baseline"]["A"] for item in per_fold)
    method_a = sum(item["method"]["A"] for item in per_fold)
    return {"per_fold": per_fold, "diseases": total, "baseline_A": base_a, "method_A": method_a,
            "baseline_fraction": round(base_a / max(total, 1), 4),
            "method_fraction": round(method_a / max(total, 1), 4),
            "delta": round((method_a - base_a) / max(total, 1), 4)}
