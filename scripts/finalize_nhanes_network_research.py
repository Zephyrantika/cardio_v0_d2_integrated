"""Seal the public research-input comparison without changing historical results."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
CODE = ["configs/nhanes_network_research.yaml", "docs/nhanes_network_research_plan.md",
    "docs/nhanes_network_research_results.md", "src/cardio_mechanism_system/public_research_signal.py",
    "scripts/run_nhanes_network_research.py", "scripts/verify_nhanes_network_research.py",
    "scripts/report_nhanes_network_research.py", "scripts/finalize_nhanes_network_research.py",
    "tests/cardio_system/test_public_research_signal.py"]


def main() -> None:
    config = yaml.safe_load((ROOT / CODE[0]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    completion = out / "completion_manifest.json"
    if completion.exists():
        raise FileExistsError("Completed research run already sealed")
    verify = json.loads((out / "verification_analysis.json").read_text(encoding="utf-8"))
    tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
    if verify["status"] != "passed" or verify["checks_passed"] < 612 or tests["exit_code"] != 0 or tests["tests_passed"] < 897:
        raise ValueError("Independent analysis and full project tests must pass")
    test_started = datetime.fromisoformat(tests["started_utc"]).timestamp()
    for relative in ["src/cardio_mechanism_system/public_research_signal.py", "tests/cardio_system/test_public_research_signal.py"]:
        if (ROOT / relative).stat().st_mtime > test_started:
            raise ValueError("Production code or tests changed after full tests started")
    snapshot = out / "code_snapshot"
    for relative in CODE:
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(ROOT / relative, target)
    decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    write_json(out / "analysis_status.json", {"status": "complete_research_input_network_comparison",
        "research_signal_used_in_network": True, "clinically_approved_input": False,
        "new_blind_validation": False, "algorithm_replaced": False, "default_promoted": False,
        "accuracy_improvement_established": False, "primary_accepted_modules": 0,
        "historical_primary_ranking_preserved": True, "decision": decision["status"],
        "tests_passed": tests["tests_passed"], "analysis_checks_passed": verify["checks_passed"]})
    (out / "验收记录.md").write_text(
        f"# 公开连续表型网络对照验收\n\n4,289 人完成研究编码，31 个画像完成网络计算，4 个主画像完整扰动。\n\n"
        f"全项目 {tests['tests_passed']} 项测试通过；独立分析 {verify['checks_passed']} 项检查通过。"
        "连续/等权 Top100 交集为 100、98；58 个主组候选模块中 0 个通过完整门槛；45 项功能富集校正后均不显著。\n\n"
        "研究编码、来源及解释路径可追溯；未获得临床校准批准、独立 CAD 真值或算法性能升级证据。"
        "冻结预测及旧主排名保持可核查。封存后使用 verify_nhanes_network_research.py --sealed 校验全部哈希。\n", encoding="utf-8")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    prerequisites = {Path(path) for path in protocol["input_sha256"]}
    prerequisites |= {ROOT / path for path in ["AGENTS.md", "pyproject.toml", "requirements-lock.txt",
        "src/cardio_mechanism_system/io.py", "src/cardio_mechanism_system/graph.py",
        "src/cardio_mechanism_system/simplified.py", "src/cardio_mechanism_system/mechanism.py",
        "src/cardio_mechanism_system/ranking.py", "src/cardio_mechanism_system/functional_validation.py",
        "src/phenotype_network_v0/graph/graph_builder.py"]}
    files = prerequisites | {ROOT / path for path in CODE}
    for folder in [data, out]:
        files.update(path for path in folder.rglob("*") if path.is_file() and "pytest_cache" not in path.parts and
            path.name not in {"completion_manifest.json", "verification_sealed.json"})
    records = [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": file_hash(path),
        "role": "preexisting_prerequisite" if path in prerequisites else "research_increment"} for path in sorted(files)]
    draft = Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
    write_json(completion, {"status": "complete", "run_id": config["run_id"], "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "files": records, "tests_passed": tests["tests_passed"], "analysis_checks_passed": verify["checks_passed"],
        "new_blind_validation": False, "clinical_prediction": False, "algorithm_upgrade_proven": False,
        "draft_requirements_file": str(draft), "draft_sha256": file_hash(draft)})
    configure_logger().info("stage=research_finalize status=sealed files=%s", len(records))


if __name__ == "__main__":
    main()
