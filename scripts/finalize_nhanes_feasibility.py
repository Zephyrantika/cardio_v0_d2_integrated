"""Seal the independently checked public-input milestone and its source code."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
CODE = ["configs/nhanes_feasibility.yaml", "src/cardio_mechanism_system/nhanes_feasibility.py",
    "scripts/fetch_nhanes_feasibility.py", "scripts/run_nhanes_feasibility.py",
    "scripts/verify_nhanes_feasibility.py", "scripts/report_nhanes_feasibility.py",
    "scripts/finalize_nhanes_feasibility.py", "tests/cardio_system/test_nhanes_feasibility.py",
    "docs/nhanes_feasibility_results.md"]


def main() -> None:
    config = yaml.safe_load((ROOT / CODE[0]).read_text(encoding="utf-8"))
    raw, data, out = [ROOT / config[k] for k in ("raw", "processed", "output")]
    completion = out / "completion_manifest.json"
    if completion.exists():
        raise FileExistsError("Completed public-input run already sealed")
    verification = json.loads((out / "verification_analysis.json").read_text(encoding="utf-8"))
    tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
    if verification["status"] != "passed" or verification["checks_passed"] < 210 or tests["exit_code"] != 0 or tests["tests_passed"] < 886:
        raise ValueError("Independent verification and complete project tests must pass")
    test_started = datetime.fromisoformat(tests["started_utc"]).timestamp()
    for filename in ["src/cardio_mechanism_system/nhanes_feasibility.py", "tests/cardio_system/test_nhanes_feasibility.py"]:
        if (ROOT / filename).stat().st_mtime > test_started:
            raise ValueError("Production code or test changed after tests started")
    snapshot = out / "code_snapshot"
    for filename in CODE:
        target = snapshot / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(ROOT / filename, target)
    write_json(out / "analysis_status.json", {"status": "complete_public_measurement_input_milestone",
        "all_participants": 19225, "fasting_eligible": 4525, "triple_complete": 4398, "common_support": 4289,
        "clinical_calibration_approved": False, "hpo_abnormalities_asserted": False, "model_training_performed": False,
        "algorithm_improvement_proven": False, "new_independent_CAD_truth": 0, "historical_ranking_preserved": True,
        "next_step": "freeze research encoding on 2015-2016 then examine 2017-2018 input/mechanism stability",
        "tests_passed": tests["tests_passed"], "analysis_checks_passed": verification["checks_passed"]})
    (out / "验收记录.md").write_text(
        f"# 公开连续表型输入验收\n\n三指标齐全且有效权重：4,398 人；CRP 共同范围：4,289 人。\n\n"
        f"全项目 {tests['tests_passed']} 项测试通过；独立分析 {verification['checks_passed']} 项检查通过。"
        "原始数据、完整解码副本、个体排除、缺失交集、用药跳答和检测删失均可追溯。\n\n"
        "本轮验收的是公开观测输入与数据可行性；没有临床阈值批准、没有新增网络模型结果或精度提升证据。"
        "封存后使用 verify_nhanes_feasibility.py --sealed 再核对逐文件哈希。\n", encoding="utf-8")
    prerequisites = {ROOT / p for p in ["AGENTS.md", "pyproject.toml", "requirements-lock.txt",
        "src/cardio_mechanism_system/io.py", "data/processed/hpo_nodes.parquet",
        "outputs/cardio_fusion/fusion_20261027_v1/primary_ranking.parquet"]}
    files = prerequisites | {ROOT / p for p in CODE}
    for folder in [raw, data, out]:
        files.update(path for path in folder.rglob("*") if path.is_file() and
            "pytest_cache" not in path.parts and path.name not in {"verification_sealed.json", "completion_manifest.json"})
    entries = [{"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path), "bytes": path.stat().st_size,
        "role": "preexisting_prerequisite" if path in prerequisites else "nhanes_increment"} for path in sorted(files)]
    draft = Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
    write_json(completion, {"status": "complete", "run_id": config["run_id"],
        "sealed_utc": datetime.now(timezone.utc).isoformat(), "files": entries,
        "tests_passed": tests["tests_passed"], "analysis_checks_passed": verification["checks_passed"],
        "public_individual_measurements": True, "user_clinical_data": False,
        "new_model_accuracy_claim": False, "draft_requirements_file": str(draft), "draft_sha256": file_hash(draft)})
    configure_logger().info("stage=nhanes_finalize status=sealed files=%s", len(entries))


if __name__ == "__main__":
    main()
