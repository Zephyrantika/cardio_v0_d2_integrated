"""Seal branch comparison, code, audits and prerequisites after verification."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
CODE = ["configs/cardio_branch_modules.yaml", "docs/cardio_branch_modules_plan.md", "docs/cardio_branch_modules_results.md",
        "src/cardio_mechanism_system/branch_modules.py", "tests/cardio_system/test_branch_modules.py"]
CODE += ["scripts/" + name + "_cardio_branch_modules.py" for name in ["run", "verify", "report", "finalize"]]


def main() -> None:
    config = yaml.safe_load((ROOT / CODE[0]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed comparison preserved")
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    tests, verify = read(out / "pytest_receipt.json"), read(out / "verification_analysis.json")
    if tests["exit_code"] != 0 or tests["tests_passed"] < 908 or verify["status"] != "passed":
        raise ValueError("Full tests and independent verification required")
    started = datetime.fromisoformat(tests["started_utc"]).timestamp()
    for relative in ["src/cardio_mechanism_system/branch_modules.py", "tests/cardio_system/test_branch_modules.py"]:
        if (ROOT / relative).stat().st_mtime > started:
            raise ValueError("Code/test changed after full tests started: " + relative)
    decision = read(out / "decision.json")
    if decision["status"] != "retain_leiden_no_local_algorithm_promotion":
        raise ValueError("Review the decision before finalizing")
    for relative in CODE:
        target = out / "code_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    write_json(out / "analysis_status.json", {**decision,
        "status": "complete_branch_module_comparison", "decision": decision["status"],
        "default_promoted": False, "tests_passed": tests["tests_passed"], "analysis_checks_passed": verify["checks_passed"]})
    (out / "验收记录.md").write_text(
        f"# 三分支机制与模块对照验收\n\n全项目 {tests['tests_passed']} 项测试通过，独立分析 {verify['checks_passed']} 项核验通过。\n\n"
        "150 次配对复算完成；事先指定的6个主模块全部未通过共同门槛；Leiden保留8个次级结构候选。"
        "33项联合功能检验无显著结果；保留旧算法与默认入口。没有确认精度、因果或临床效果提升。\n", encoding="utf-8")
    protocol = read(out / "protocol.json")
    prerequisites = {Path(p) for p in protocol["input_sha256"]} | {Path(p) for p in protocol["source_sha256"]}
    prerequisites |= {ROOT / p for p in ["AGENTS.md", "pyproject.toml", "requirements-lock.txt", "src/phenotype_network_v0/graph/graph_builder.py"]}
    files = prerequisites | {ROOT / p for p in CODE}
    for folder in [data, out]:
        files |= {p for p in folder.rglob("*") if p.is_file() and "pytest_cache" not in p.parts and
                  p.name not in {"completion_manifest.json", "verification_sealed.json"}}
    records = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": file_hash(p),
                "role": "preexisting_prerequisite" if p in prerequisites else "branch_increment"} for p in sorted(files)]
    draft = Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
    write_json(out / "completion_manifest.json", {"status": "complete", "run_id": config["run_id"],
        "sealed_utc": datetime.now(timezone.utc).isoformat(), "files": records,
        "tests_passed": tests["tests_passed"], "analysis_checks_passed": verify["checks_passed"],
        "new_blind_validation": False, "clinical_prediction": False, "algorithm_upgrade_proven": False,
        "draft_requirements_file": str(draft), "draft_sha256": file_hash(draft)})
    configure_logger().info("stage=branch_finalize status=sealed files=%s", len(records))


if __name__ == "__main__":
    main()
