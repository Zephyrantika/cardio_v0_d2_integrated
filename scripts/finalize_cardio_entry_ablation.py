"""Freeze the tested, reviewed entry-dependence experiment without overwrites."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
CODE = [
    "configs/cardio_entry_ablation.yaml", "docs/cardio_entry_ablation_plan.md",
    "docs/cardio_entry_ablation_results.md", "src/cardio_mechanism_system/entry_ablation.py",
    "scripts/run_cardio_entry_ablation.py", "scripts/report_cardio_entry_ablation.py",
    "scripts/verify_cardio_entry_ablation.py", "scripts/finalize_cardio_entry_ablation.py",
    "tests/cardio_system/test_entry_ablation.py",
]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    settings = yaml.safe_load((ROOT / "configs/cardio_entry_ablation.yaml").read_text(encoding="utf-8"))
    out, data = (ROOT / settings[key] for key in ("output", "processed"))
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed experiment is immutable")
    verification = read(out / "report_verification.json")
    if not verification["all_passed"]:
        raise ValueError("Report verification failed")
    for name in ("protocol.json", "prediction_freeze.json", "analysis_freeze.json", "report_freeze.json"):
        frozen = read(out / name)
        for key in ("input_sha256", "code_sha256", "artifact_sha256"):
            for path, expected in frozen.get(key, {}).items():
                if file_hash(Path(path)) != expected:
                    raise ValueError("Frozen input, code or result changed: " + path)
    test_log = out / "pytest_final.log"
    test_text = test_log.read_text(encoding="utf-8-sig")
    result = re.search(r"(?:^|\n)(\d+) passed in ([0-9.]+)s", test_text)
    if not result or re.search(r"\b(?:failed|errors?)\b", test_text, re.IGNORECASE):
        raise ValueError("Final full pytest log is incomplete or contains failures")
    count, duration = int(result.group(1)), float(result.group(2))
    if count != 859:
        raise ValueError("Unexpected test count")
    write_json(out / "test_execution.json", {
        "command": ".venv/python.exe -m pytest -q -p no:cacheprovider",
        "passed": count, "failed": 0, "duration_seconds": duration,
        "log": str(test_log), "log_sha256": file_hash(test_log),
        "previous_full_test_log_sha256": file_hash(out / "pytest_full.log"),
        "scope": "software_tests_not_independent_biomedical_validation",
    })
    (out / "验收记录.md").write_text(
        "# 表型入口依赖检查验收\n\n"
        "已完成五组入口干预、51 个配对场景、255 次计划干预拟合；"
        "1,020 条效应、153 条整节点对照和 280 条路径已核验。"
        "6 次子采样已无目标入口的单基因屏蔽保留记录，未计为有效重复。\n\n"
        f"完整测试：{count} 项通过，0 失败，耗时 {duration:.2f} 秒。"
        f"完成前计算与交付表核验：{verification['check_count']} 项全部通过。"
        "completion_manifest.json 固化新增源文件与全部运行产物；"
        "final_verification.json 在固化后另行检查全部哈希。\n\n"
        "本轮结果：EPHX2→M008 直接入口屏蔽使其余信号下降 97.61%；"
        "APOB→M005 下降 31.82%；APOA2→M005 下降 6.16%；"
        "M005 两入口联合下降 50.02%。这些数值是模型信号损失。"
        "入口效应/整节点效应比值未截断，不作因果比例解释。\n\n"
        "HiPhive、PoPS、L2G 原排序与全部历史冻结运行由哈希复核；"
        "原始数据未改写。新增独立验证记录为 0，无患者资料，"
        "尚无精度或临床效果提升的独立证据。draft 中的连续临床表型、"
        "机制真实性与外部验证要求尚未完成。\n",
        encoding="utf-8",
    )
    code = [ROOT / path for path in CODE]
    artifacts = sorted(path for folder in (out, data) for path in folder.rglob("*")
        if path.is_file() and path.name not in {"completion_manifest.json", "final_verification.json"})
    write_json(out / "completion_manifest.json", {
        "status": "complete", "run_id": settings["run_id"],
        "code_sha256": {str(path): file_hash(path) for path in code},
        "artifact_sha256": {str(path): file_hash(path) for path in artifacts},
        "protocol_sha256": file_hash(out / "protocol.json"),
        "parent_completion_sha256": file_hash(ROOT / settings["parent_run"] / "completion_manifest.json"),
        "scenarios": 51, "interventions": 5, "structural_effect_rows": 1020,
        "whole_node_comparison_rows": 153, "path_count": 280,
        "tests_passed": count, "pre_completion_checks": verification["check_count"],
        "independent_validation_records": 0, "accuracy_improvement_demonstrated": False,
        "scope": "model_entry_dependence_not_biomedical_causal_validation",
        "requires_existing_graph_and_parent_run": True,
    })
    configure_logger().info("stage=entry_ablation_complete tests=%s artifacts=%s", count, len(artifacts))


if __name__ == "__main__":
    main()
