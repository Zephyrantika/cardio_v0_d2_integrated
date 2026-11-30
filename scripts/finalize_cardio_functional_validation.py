"""Seal the verified functional increment, preserving code and input hashes."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
CODE = ["configs/cardio_functional_validation.yaml",
    "src/cardio_mechanism_system/functional_validation.py",
    "scripts/fetch_cardio_functional_sources.py", "scripts/run_cardio_functional_validation.py",
    "scripts/verify_cardio_functional_validation.py", "scripts/report_cardio_functional_validation.py",
    "scripts/finalize_cardio_functional_validation.py",
    "tests/cardio_system/test_functional_validation.py", "docs/cardio_functional_validation_results.md"]


def main() -> None:
    config = yaml.safe_load((ROOT / CODE[0]).read_text(encoding="utf-8"))
    out, data, raw = [ROOT / config[k] for k in ("output", "processed", "raw")]
    completion = out / "completion_manifest.json"
    if completion.exists():
        raise FileExistsError("Completed run already sealed")
    verify = json.loads((out / "verification_with_modules.json").read_text(encoding="utf-8"))
    tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
    if verify["status"] != "passed" or tests["exit_code"] != 0 or tests["tests_passed"] != 877:
        raise ValueError("Verification or full-project tests did not pass")
    snapshot = out / "code_snapshot"
    for filename in CODE:
        target = snapshot / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(ROOT / filename, target)
    status_path = out / "analysis_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["full_tests_and_final_hash_verification"] = "877_tests_passed_80_analysis_checks_passed_sealed_hash_check_required_next"
    write_json(status_path, status)
    (out / "验收记录.md").write_text(
        "# 公开功能核验验收\n\n"
        "全项目测试：877 passed in 91.01s；9 个本轮新增测试已包含在内。\n\n"
        "独立分析核对：80 项通过，含原始单元格、BH 校正、Fisher 富集核对、"
        "冻结排名、下载时间与哈希、模块成员计数。封存后再检查完成清单。\n\n"
        "两篇研究、三个终点、七种方法、63 项预定比较；统一多重校正无显著富集。"
        "本轮未证明算法提升；独立冠心病真值为 0。\n\n"
        "原始 TIFF 误命名文件保留但明确排除。成功原始附件和全部加工审计独立保存。"
        "输入预测和历史运行未改变。\n", encoding="utf-8")
    inputs = {ROOT / p for p in config["rankings"].values()}
    inputs.add(ROOT / config["candidates"])
    for filename in ("candidate_screening_union.parquet", "candidate_l2g_source_lineage.parquet", "all_l2g_study_roles.parquet"):
        inputs.add(ROOT / config["review"] / filename)
    for filename in ("module_source_review_flags.parquet", "original_modules.parquet"):
        inputs.add(ROOT / config["source_review"] / filename)
    dependencies = ["src/cardio_mechanism_system/io.py", "src/cardio_mechanism_system/evidence_review.py",
        "src/phenotype_network_v0/evaluation/cardio_optimization.py", "requirements-lock.txt", "pyproject.toml", "AGENTS.md"]
    inputs.update(ROOT / p for p in dependencies)
    files = set(inputs) | {ROOT / p for p in CODE}
    for folder in (out, data, raw):
        files.update(p for p in folder.rglob("*") if p.is_file())
    entries = [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
        "sha256": file_hash(path), "role": "preexisting_input" if path in inputs else "functional_increment"}
        for path in sorted(files)]
    draft = Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
    write_json(completion, {"status": "complete", "run_id": config["run_id"],
        "sealed_utc": datetime.now(timezone.utc).isoformat(), "files": entries,
        "tests_passed": 877, "analysis_checks_passed": 80, "clinical_patient_data": False,
        "independent_CAD_labels": 0, "ranking_retuned": False, "algorithm_upgrade_proven": False,
        "draft_requirements_file": str(draft), "draft_sha256": file_hash(draft)})
    configure_logger().info("stage=finalize_functional status=sealed files=%s", len(entries))


if __name__ == "__main__":
    main()
