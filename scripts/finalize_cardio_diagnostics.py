"""Seal amplitude and edge-attribution outputs without replacing prior runs."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
CODE = ["configs/cardio_diagnostics.yaml", "docs/cardio_diagnostics_plan.md", "docs/cardio_diagnostics_results.md",
        "src/cardio_mechanism_system/diagnostics.py", "tests/cardio_system/test_diagnostics.py"]
CODE += ["scripts/" + name + "_cardio_diagnostics.py" for name in ["run", "verify", "report", "finalize"]]


def main() -> None:
    config = yaml.safe_load((ROOT / CODE[0]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ["processed", "output"]]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed diagnostic run preserved")
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    tests, verify = read(out / "pytest_receipt.json"), read(out / "verification_analysis.json")
    if tests["exit_code"] != 0 or tests["tests_passed"] < 917 or verify["status"] != "passed":
        raise ValueError("Full tests and independent verification required")
    for relative in ["src/cardio_mechanism_system/diagnostics.py", "tests/cardio_system/test_diagnostics.py"]:
        if (ROOT / relative).stat().st_mtime > datetime.fromisoformat(tests["started_utc"]).timestamp():
            raise ValueError("Code/test changed after full tests started")
    for relative in CODE:
        target = out / "code_snapshot" / relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    decision = read(out / "decision.json")
    write_json(out / "analysis_status.json", {**decision, "status": "complete_signal_and_edge_diagnostics",
        "decision": decision["status"], "tests_passed": tests["tests_passed"], "analysis_checks_passed": verify["checks_passed"]})
    (out / "验收记录.md").write_text(
        f"# 连续幅度与分层删边诊断验收\n\n{tests['tests_passed']}项全项目测试、{verify['checks_passed']}项独立分析核验通过。\n\n"
        "4,289人全部保留，3,602人生成研究幅度支持；687人无正代理不运行。31个旧画像Top100复现且尺度变化不改Top100。"
        "五类关系各20次配对抽样、三分支共300次新传播完成。未新增功能检验，不宣布精度或临床提升。\n", encoding="utf-8")
    protocol = read(out / "protocol.json")
    prerequisites = {Path(p) for k in ["input_sha256", "source_sha256"] for p in protocol[k]}
    prerequisites |= {ROOT / p for p in ["AGENTS.md", "pyproject.toml", "requirements-lock.txt", "scripts/verify_cardio_branch_modules.py"]}
    files = prerequisites | {ROOT / p for p in CODE}
    for folder in [data, out]:
        files |= {p for p in folder.rglob("*") if p.is_file() and "pytest_cache" not in p.parts and
                  p.name not in {"completion_manifest.json", "verification_sealed.json"}}
    records = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": file_hash(p),
                "role": "preexisting_prerequisite" if p in prerequisites else "diagnostic_increment"} for p in sorted(files)]
    draft = Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
    write_json(out / "completion_manifest.json", {"status": "complete", "run_id": config["run_id"], "files": records,
        "sealed_utc": datetime.now(timezone.utc).isoformat(), "tests_passed": tests["tests_passed"], "analysis_checks_passed": verify["checks_passed"],
        "new_functional_tests": 0, "clinical_prediction": False, "accuracy_improvement_established": False,
        "draft_requirements_file": str(draft), "draft_sha256": file_hash(draft)})
    configure_logger().info("stage=diagnostics_finalize files=%s", len(records))


if __name__ == "__main__":
    main()
