"""Execute and seal the finite evidence-resolution research cycle."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.next_delivery import git_delivery_inventory, relative_files, source_files, verify_files, verify_stage_receipt
from run_cardio_next_cycle import run_tests

LOGGER = logging.getLogger("cardio_mechanism_system.evidence_resolution")
CHILDREN = {"audit", "ranking", "qualification"}


def markdown_table(table: pd.DataFrame) -> str:
    """Render full absolute values without an optional tabulate dependency."""
    def cell(value: object) -> str:
        return (format(value, ".10f") if isinstance(value, float) else str(value)).replace("|", "/")
    return "\n".join(["| " + " | ".join(map(str, table.columns)) + " |",
        "| " + " | ".join(["---"] * len(table.columns)) + " |",
        *("| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False, name=None))])


def source_effect(root: Path, config: dict, output: Path) -> tuple[dict, list[str]]:
    """Apply the existing source gate to fixed overall and diagnostic strata."""
    if not config.get("source_metrics"):
        return {}, []
    table = pd.read_parquet(root / config["source_metrics"])
    coverage = pd.read_parquet(root / config["baseline_coverage"])
    coverage = coverage[["disease_id", "before_any_positive", "after_any_positive"]].copy()
    coverage["coverage_stratum"] = ["previously_supported" if a else "newly_supported" if b else "still_unsupported"
        for a, b in zip(coverage.before_any_positive, coverage.after_any_positive, strict=True)]
    development = table.loc[table.stage.eq("development")].merge(coverage, on="disease_id", validate="many_to_one")
    if development.groupby("version").disease_id.nunique().to_dict() != {
        "frozen_expanded": 2333, "qualified_source_increment": 2333}:
        raise ValueError("Source evaluation must retain the full development task")
    columns = ["mrr", "hit_at_10", "hit_at_20", "recall_at_500"]
    strata = development.groupby(["version", "coverage_stratum"]).agg(
        diseases=("disease_id", "size"), **{name: (name, "mean") for name in columns},
        median_first_positive_rank=("first_positive_rank", "median")).reset_index()
    strata.to_parquet(output / "source_stratified_metrics.parquet", index=False)
    overall = development.groupby("version")[columns].mean()
    checks = {"overall_" + name: bool(overall.loc["qualified_source_increment", name] + 1e-14 >= overall.loc["frozen_expanded", name])
        for name in ("mrr", "hit_at_20", "recall_at_500")}
    indexed = strata.set_index(["version", "coverage_stratum"])
    for group in ("previously_supported", "newly_supported"):
        checks[group + "_mrr"] = bool(indexed.loc[("qualified_source_increment", group), "mrr"] + 1e-14
            >= indexed.loc[("frozen_expanded", group), "mrr"])
    decision = dict(status="complete", noninferiority_checks=checks, full_source_acceptance=all(checks.values()),
        default_changed=False, source_effect_is_separate_from_ranking=True,
        retrospective_used_for_source_selection=False, clinical_validation=False,
        transformation_audit=dict(input_records=len(table), selected_development_records=len(development),
            output_aggregate_records=len(strata), removed_records=len(table)-len(development), unresolved_identifiers=0,
            removal_reason="retrospective_rows_reported_separately_not_used_for_development_stratification",
            aggregation="version_by_frozen_diagnostic_stratum"))
    write_json(output / "source_effect_acceptance.json", decision)
    summary = pd.read_parquet(root / config["source_summary"])
    return decision, ["## 新来源的单因素绝对结果", "",
        "以下只改变合格来源，不改语义方法、开发标签、候选或划分。旧基线逐疾病精确复现；未将新数据与新排序混在一起归因。", "",
        markdown_table(summary), "", "### 固定诊断分层", "",
        markdown_table(strata), "", "预登记非劣检查：`" + json.dumps(checks, ensure_ascii=False) + "`。完整数据保留门槛通过：`"
        + str(decision["full_source_acceptance"]) + "`。这些使用阳性的分层仅用于诊断与验收，不作为推理路由；451为锁定后回顾，不用于选来源。", ""]


def implementation_inputs(root: Path) -> dict[str, str]:
    """Bind precisely the code, config and fixture registry tested in full."""
    return relative_files(root, [p for p in source_files(root)
        if p.relative_to(root).parts[0] in {"src", "scripts", "tests", "configs"}
        or p.name == "pyproject.toml"])


def ensure_transfer_compatibility_freeze(root: Path, config_path: Path) -> None:
    """Register the historical adapter contract before a fresh V2 transfer."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (root / config["output"]).resolve()
    if not output.is_relative_to(root.resolve()) or output.is_relative_to(root / "data/raw"):
        raise ValueError("Unsafe compatibility output")
    if not (output / "execution_compatibility_freeze.json").exists():
        from cardio_mechanism_system.evidence_resolution_transfer_compatibility import CompatibleEvidenceResolutionRanking
        CompatibleEvidenceResolutionRanking(root, config_path).freeze()


def run_child(root: Path, child: dict[str, Any]) -> None:
    """Run an independently resumable scientific child with bounded threads."""
    environment = dict(os.environ)
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    preparation = child.get("preparation")
    if preparation:
        subprocess.run([sys.executable, "-X", "utf8", str(root / preparation["script"]),
            "--root", str(root), "--config", str(root / child["config"]), "--stage", preparation["stage"]],
            cwd=root, env=environment, check=True)
    if child.get("legacy_compatibility_bootstrap"):
        ensure_transfer_compatibility_freeze(root, root / child["config"])
    subprocess.run([sys.executable, "-X", "utf8", str(root / child["script"]),
        "--root", str(root), "--config", str(root / child["config"]), "--stage", "all"],
        cwd=root, env=environment, check=True)


def report(root: Path, config: dict, output: Path) -> None:
    """Assemble every scientific decision and full absolute child findings."""
    decisions: dict[str, dict] = {}
    sections = []
    for child in config["children"]:
        path = root / child["manifest"]
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") != "complete":
            raise ValueError("Cannot report incomplete branch: " + child["name"])
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        folder = path.parent
        stage_path, report_path = folder / "stage_decisions.json", folder / "report_zh.md"
        for required in (stage_path, report_path):
            if required.relative_to(root).as_posix() not in value["outputs"]:
                raise ValueError("Scientific explanation not sealed: " + str(required))
        stage_values = json.loads(stage_path.read_text(encoding="utf-8"))
        if set(decisions) & set(stage_values):
            raise ValueError("Duplicate scientific decision ownership")
        decisions.update(stage_values)
        sections.append("## " + child["name"] + "：完整分支结果\n\n" + report_path.read_text(encoding="utf-8"))
    if set(decisions) != {"P" + str(i) for i in range(6)}:
        raise ValueError("Missing P0-P5 scientific decisions")
    for supplement in config.get("supplements", []):
        path = root / supplement["manifest"]
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") != "complete":
            raise ValueError("Incomplete source supplement: " + supplement["name"])
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        report_path = path.parent / "report_zh.md"
        if report_path.relative_to(root).as_posix() not in value["outputs"]:
            raise ValueError("Unsealed supplement explanation")
        decision_path = path.parent / "decision.json"
        if decision_path.relative_to(root).as_posix() not in value["outputs"]:
            raise ValueError("Unsealed supplement decision")
        decisions["P2"]["supplement_" + supplement["name"]] = dict(status="complete", manifest=supplement["manifest"],
            reason="source_specific_qualification_gap_found_by_independent_code_review", default_changed=False,
            scientific_decision=json.loads(decision_path.read_text(encoding="utf-8")))
        sections.append("## " + supplement["name"] + "：资格补充对照\n\n" + report_path.read_text(encoding="utf-8"))
    acceptance, source_sections = source_effect(root, config, output)
    if acceptance:
        decisions["P2"]["parent_single_factor_acceptance"] = acceptance
    if config.get("controls"):
        controls_path = root / config["controls"]["manifest"]
        controls = json.loads(controls_path.read_text(encoding="utf-8"))
        verify_files(root, controls["inputs"])
        verify_files(root, controls["outputs"])
        decisions["P4"].update(full_propagation_module_detection_control_completed=True,
            full_control_manifest=config["controls"]["manifest"], synthetic_controls_passed=controls["controls_passed"])
        if not decisions["P4"].get("input_matching_feasible", False):
            decisions["P4"]["branch_literal_reason"] = decisions["P4"].get("reason")
            decisions["P4"]["reason"] = "all_profiles_fail_prespecified_role_matching_SD_and_distance_limits; not_a_unique_draw_count_failure"
            decisions["P4"]["unique_profiles_below_999_is_not_a_stop_condition"] = True
            decisions["P5"].update(node_matched_deletion="stopped_dependency_no_qualified_new_mechanism",
                source_removal_controls="stopped_dependency_no_qualified_new_mechanism")
    write_json(output / "stage_decisions.json", decisions)
    tests = json.loads((output / "pytest_receipt.json").read_text(encoding="utf-8"))
    lines = ["# 证据缺口与排序保护：真实结果与交付", "",
        "运行：`" + config["run_id"] + "`；日期：2026-11-24。依据冻结方案及执行协议。", "",
        "本轮保留原任务、家族隔离和完整候选，分开判断证据、排序、机制与独立验证。默认仍为C0持续HPO边界扩散＋Leiden。", ""]
    if config.get("ranking_summary"):
        lines += ["## 排序对照绝对结果", "", "2,333开发疾病、65,692候选；`inner_selected_rule`每个外折只使用其对应内层决定方法。MRR、Hit和Recall为逐疾病宏平均，首阳排名为中位数。", "",
            markdown_table(pd.read_parquet(root / config["ranking_summary"])), "",
            "供体×IC反事实显示：固定IC时阳性最大语义得分未因加入供体下降，旧支持组的名次损失主要来自竞争基因涨分。只改变IC与只改变供体的结果分别见下文，不将该结论外推为全部C0图层或所有聚合特征的原因。", ""]
    lines += ["## 阶段完成与停止决定", "", "| 阶段 | 状态 | 原因 |", "| --- | --- | --- |"]
    for stage, item in sorted(decisions.items()):
        reason = str(item.get("reason", "详见分支结果")).replace("|", "/").replace("\n", " ")
        lines.append("| " + stage + " | " + str(item["status"]) + " | " + reason + " |")
    lines += ["", "## 工程验收与迁移", "",
        f"全仓`pytest -q`：{tests['passed']} passed；退出码{tests['exit_code']}；收据耗时{tests['wall_seconds']:.2f}秒。完整日志与绑定实现集合的收据保存在总输出目录。", "",
        "完成清单同时登记所有科学子运行和P0–P5决定。raw及旧封存文件不覆盖。研究包由`dist/cardio_evidence_resolution_research_20261124_v1.receipt.json`登记，实际解压查询由`outputs/cardio_evidence_resolution_acceptance/research_20261124_v1.receipt.json`登记；Linux服务器执行另行实测。", "",
        "已暴露疾病与功能研究是回顾开发；机制资格停止不等于机制成功，疾病MRR也不能替代细胞功能AP、稳定模块或临床效果。完整研究重放须先补齐包清单登记的外部输入。", ""]
    lines += source_sections
    if config.get("source_review"):
        lines += ["## 独立实现审阅", "", (root / config["source_review"]).read_text(encoding="utf-8"), ""]
    if config.get("aggregation_review"):
        lines += ["## 聚合特征解释边界", "", (root / config["aggregation_review"]).read_text(encoding="utf-8"), ""]
    lines += sections
    if config.get("controls"):
        path = root / config["controls"]["manifest"]
        record = json.loads(path.read_text(encoding="utf-8"))
        verify_files(root, record["inputs"])
        verify_files(root, record["outputs"])
        lines += ["", "## 固定拓扑控制", "", (path.parent / "report_zh.md").read_text(encoding="utf-8")]
    path = (root / config["report"]).resolve()
    if not path.is_relative_to(root) or path.is_relative_to(root / "data/raw"):
        raise ValueError("Unsafe final report path")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("evidence_resolution_reported stages=%d", len(decisions))


def seal(root: Path, config_path: Path, config: dict, output: Path) -> None:
    """Require complete children, current passed tests and final explanations."""
    receipt = json.loads((output / "pytest_receipt.json").read_text(encoding="utf-8"))
    if receipt.get("exit_code") != 0 or receipt["inputs"] != implementation_inputs(root):
        raise ValueError("A successful current full test receipt is required")
    verify_stage_receipt(root, receipt)
    if {child["name"] for child in config["children"]} != CHILDREN or len(config["children"]) != 3:
        raise ValueError("All three planned scientific branches are required exactly once")
    files = source_files(root) + [config_path, root / config["plan"], root / config["protocol"]]
    children = []
    for child in [*config["children"], *config.get("supplements", [])]:
        path = root / child["manifest"]
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") != "complete":
            raise ValueError("Incomplete scientific branch: " + child["name"])
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        files += [path] + [root / name for group in ("inputs", "outputs") for name in value[group]]
        children.append(dict(name=child["name"], manifest=child["manifest"], sha256=file_hash(path)))
    files += [root / name for name in config["required_reports"]]
    files += [root / config[name] for name in ("source_metrics", "source_summary", "baseline_coverage", "ranking_summary", "source_review", "aggregation_review") if config.get(name)]
    for name in config.get("additional_manifests", []):
        path = root / name
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") not in {"complete", "complete_read_only_posthoc_feasibility_diagnostic"}:
            raise ValueError("Incomplete diagnostic record: " + name)
        verify_files(root, record["inputs"])
        verify_files(root, record["outputs"])
        files += [path] + [root / item for group in ("inputs", "outputs") for item in record[group]]
    if config.get("controls"):
        path = root / config["controls"]["manifest"]
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "complete":
            raise ValueError("Unfinished synthetic graph controls")
        verify_files(root, record["inputs"])
        verify_files(root, record["outputs"])
        files += [path] + [root / name for group in ("inputs", "outputs") for name in record[group]]
    decisions = json.loads((output / "stage_decisions.json").read_text(encoding="utf-8"))
    if set(decisions) != {"P0", "P1", "P2", "P3", "P4", "P5"}:
        raise ValueError("Every P0-P5 decision must be explicit")
    if any(not isinstance(value.get("status"), str)
           or not value["status"]
           or any(token in value["status"].lower() for token in ("pending", "running"))
           for value in decisions.values()):
        raise ValueError("Unresolved scientific stage")
    target = output / "completion_manifest.json"
    # Scientific child files are bound through their completed manifests above;
    # mutable, unregistered child verification logs are not delivery outputs.
    outputs = [p for p in output.iterdir() if p.is_file() and p != target]
    write_json(target, dict(status="complete", run_id=config["run_id"],
        created_utc=datetime.now(timezone.utc).isoformat(),
        inputs=relative_files(root, files), outputs=relative_files(root, outputs), children=children,
        stage_decisions=decisions, default_changed=False, clinical_validation=False,
        new_independent_validation=False, relative_paths_only=True))
    LOGGER.info("evidence_resolution_sealed inputs=%d outputs=%d", len(set(files)), len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_evidence_resolution.json"))
    parser.add_argument("--stage", choices=("all", "controls", "children", "supplements", "audit", "ranking", "qualification", "report", "inventory", "tests", "seal", "verify"), default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger()
    root = args.root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (root / config["output"]).resolve()
    if not output.is_relative_to(root) or output.is_relative_to(root / "data/raw"):
        parser.error("Output must stay inside this project and outside raw")
    target = output / "completion_manifest.json"
    if args.stage == "verify" or target.exists():
        value = json.loads(target.read_text(encoding="utf-8"))
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        LOGGER.info("evidence_resolution_verified inputs=%d outputs=%d", len(value["inputs"]), len(value["outputs"]))
        return
    output.mkdir(parents=True, exist_ok=True)
    stages = ("controls", "children", "supplements", "tests", "report", "inventory", "seal") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "controls":
            run_child(root, config["controls"])
        elif stage == "children":
            with ThreadPoolExecutor(max_workers=min(int(config["max_workers"]), 2)) as executor:
                pending = [executor.submit(run_child, root, child) for child in config["children"]]
                for future in pending:
                    future.result()
        elif stage in CHILDREN:
            run_child(root, next(child for child in config["children"] if child["name"] == stage))
        elif stage == "supplements":
            for supplement in config.get("supplements", []):
                run_child(root, supplement)
        elif stage == "inventory":
            write_json(output / "git_source_counts.json", git_delivery_inventory(root, output / "git_source_inventory.parquet"))
        elif stage == "tests":
            run_tests(root, output)
        elif stage == "report":
            report(root, config, output)
        elif stage == "seal":
            seal(root, config_path, config, output)


if __name__ == "__main__":
    main()
