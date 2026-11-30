"""Seal the tested source comparison and all review artifacts additively."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
ADDITIONAL_CODE = ["scripts/report_cardio_source_compare.py", "scripts/verify_cardio_source_compare.py",
    "scripts/finalize_cardio_source_compare.py", "tests/cardio_system/test_source_compare.py", "docs/cardio_source_compare_results.md"]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    settings = yaml.safe_load((ROOT / "configs/cardio_source_compare.yaml").read_text(encoding="utf-8"))
    out, data = ROOT / settings["output"], ROOT / settings["processed"]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed run cannot be overwritten")
    verified = read(out / "report_verification.json")
    if not verified["all_passed"]:
        raise ValueError("Final report checks failed")
    for name in ("protocol.json", "preparation_freeze.json", "prediction_freeze.json", "analysis_freeze.json", "report_freeze.json"):
        frozen = read(out / name)
        for field in ("input_sha256", "code_sha256", "artifact_sha256", "checkpoint_sha256"):
            for path, expected in frozen.get(field, {}).items():
                if file_hash(Path(path)) != expected:
                    raise ValueError("Frozen file changed: " + path)
    log = out / "pytest_full.log"
    text = log.read_text(encoding="utf-8-sig")
    match = re.search(r"(?:^|\n)(\d+) passed in ([0-9.]+)s", text)
    if not match or re.search(r"\b(?:failed|errors?)\b", text, re.I) or int(match[1]) != 868:
        raise ValueError("Full tests incomplete or unexpected result")
    write_json(out / "test_execution.json", {"passed": int(match[1]), "failed": 0, "duration_seconds": float(match[2]),
        "command": ".venv/python.exe -m pytest -q -p no:cacheprovider", "log_sha256": file_hash(log),
        "scope": "software_tests_not_independent_biomedical_validation"})
    decision = read(out / "decision.json")
    (out / "验收记录.md").write_text(
        "# 来源留出与三算法比较验收\n\n"
        "已完成五折 451 病、65,692 人类候选、三算法的 1,353 条开发评价；"
        "冠脉五来源条件 × 三算法，15 个基础拟合和 750 个有效扰动拟合，"
        "全部 840 个路径请求有结果或缺失记录。\n\n"
        f"全项目 {match[1]} 项软件测试通过，0 失败，耗时 {float(match[2]):.2f} 秒。"
        f"完成前结果与交付核验 {verified['check_count']} 项通过；"
        "固化后的最终检查见 final_verification.json。\n\n"
        + decision["decision"] + "\n\n"
        "来源按整组疾病贡献重建，IC 保留原家族禁入，并重新计算新留出后的权重。"
        "缺少 PMID、STRING/Reactome 的论文级重叠仍有限制；"
        "451 病已反复查看，独立验证为 0。原主排序和默认算法没有改变。"
        "本轮不证明临床精度提升，也未完成 draft 的连续临床表型与机制真实性验证。\n",
        encoding="utf-8")
    code = dict(read(out / "protocol.json")["code_sha256"])
    code.update({str(ROOT / path): file_hash(ROOT / path) for path in ADDITIONAL_CODE})
    artifacts = [path for folder in (out, data) for path in folder.rglob("*")
                 if path.is_file() and path.name not in {"completion_manifest.json", "final_verification.json"}]
    write_json(out / "completion_manifest.json", {"status": "complete", "run_id": settings["run_id"],
        "code_sha256": code, "artifact_sha256": {str(path): file_hash(path) for path in sorted(artifacts)},
        "tests_passed": int(match[1]), "checks_before_completion": verified["check_count"],
        "benchmark_diseases": 451, "methods": 3, "candidate_genes": 65692, "case_conditions": 15,
        "independent_validation_records": 0, "default_changed": False,
        "requires_existing_graphs_and_parent_runs": True})
    complete = read(out / "completion_manifest.json")
    final_checks = dict(verified["checks"])
    final_checks["complete_code_hashes"] = all(file_hash(Path(path)) == expected for path, expected in complete["code_sha256"].items())
    final_checks["complete_artifact_hashes"] = all(file_hash(Path(path)) == expected for path, expected in complete["artifact_sha256"].items())
    final_checks["original_inputs_still_match_computational_verification"] = all(
        file_hash(Path(path)) == expected for path, expected in read(out / "protocol.json")["input_sha256"].items())
    if not all(final_checks.values()):
        raise ValueError("Post-completion hash verification failed")
    write_json(out / "final_verification.json", {"all_passed": True, "check_count": len(final_checks),
        "checks": final_checks, "computational_checks_reused_from": "report_verification.json",
        "report_verification_sha256": file_hash(out / "report_verification.json"),
        "completion_manifest_sha256": file_hash(out / "completion_manifest.json"),
        "post_completion_scope": "recheck_frozen_code_results_and_inputs_after_seal_reuse_unchanged_computational_checks",
        "independent_validation_records": 0})
    configure_logger().info("stage=source_comparison_complete tests=%s artifacts=%s", match[1], len(artifacts))


if __name__ == "__main__":
    main()
