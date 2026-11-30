"""Seal the nested consensus experiment after independent verification and tests."""
from __future__ import annotations

from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

import yaml

from cardio_mechanism_system.io import configure_logger,file_hash,write_json

ROOT=Path(__file__).resolve().parents[1]
CODE=["configs/cardio_consensus.yaml","docs/cardio_consensus_plan.md","docs/cardio_consensus_results.md",
      "src/cardio_mechanism_system/consensus.py","tests/cardio_system/test_consensus.py"]
CODE += ["scripts/"+name+"_cardio_consensus.py" for name in ["run","verify","report","finalize"]]


def main() -> None:
    config=yaml.safe_load((ROOT/CODE[0]).read_text(encoding="utf-8"))
    data,out=[ROOT/config[k] for k in ["processed","output"]]
    if (out/"completion_manifest.json").exists():
        raise FileExistsError("Completed experiment preserved")
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    tests,verify=read(out/"pytest_receipt.json"),read(out/"verification_analysis.json")
    if tests["exit_code"]!=0 or tests["tests_passed"]<927 or verify["status"]!="passed":
        raise ValueError("Full tests and independent checks required")
    table_check=read(out/"report_table_verification.json")
    if table_check["status"]!="passed":
        raise ValueError("Report tables must pass independent checks")
    for path,digest in table_check["input_sha256"].items():
        if file_hash(Path(path))!=digest:
            raise ValueError("Report table changed since independent check")
    for relative in ["src/cardio_mechanism_system/consensus.py","tests/cardio_system/test_consensus.py"]:
        if (ROOT/relative).stat().st_mtime>datetime.fromisoformat(tests["started_utc"]).timestamp():
            raise ValueError("Code/test changed after full tests started")
    for relative in CODE:
        target=out/"code_snapshot"/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target)
    decision=read(out/"decision.json")
    write_json(out/"analysis_status.json",{**decision,"status":"complete_nested_lipid_consensus","decision":decision["status"],
        "tests_passed":tests["tests_passed"],"analysis_checks_passed":verify["checks_passed"]})
    (out/"验收记录.md").write_text(f"# 脂质共识模块嵌套对照验收\n\n{tests['tests_passed']}项全项目测试、{verify['checks_passed']}项独立核验通过。\n\n"
        "51个中心、1020次内层传播、40次新外层传播全部记录。旧M001身份和新模块稳定性分别验收。"
        "本轮不读功能结果，不宣称精度或临床升级。具体取舍见报告与decision.json。\n",encoding="utf-8")
    protocol=read(out/"protocol.json")
    prerequisites={Path(p) for kind in ["input_sha256","source_sha256"] for p in protocol[kind]}
    prerequisites |= {ROOT/p for p in ["AGENTS.md","pyproject.toml","requirements-lock.txt","scripts/verify_cardio_branch_modules.py",
        "scripts/verify_cardio_diagnostics.py"]}
    files=prerequisites|{ROOT/p for p in CODE}
    for folder in [data,out]:
        files |= {p for p in folder.rglob("*") if p.is_file() and "pytest_cache" not in p.parts and p.name not in {"completion_manifest.json","verification_sealed.json"}}
    records=[{"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":file_hash(p),
        "role":"preexisting_prerequisite" if p in prerequisites else "consensus_increment"} for p in sorted(files)]
    draft=Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
    write_json(out/"completion_manifest.json",{"status":"complete","run_id":config["run_id"],"sealed_utc":datetime.now(timezone.utc).isoformat(),
        "files":records,"tests_passed":tests["tests_passed"],"analysis_checks_passed":verify["checks_passed"],
        "new_functional_tests":0,"new_biological_holdout":False,"algorithm_default_promoted":False,
        "draft_requirements_file":str(draft),"draft_sha256":file_hash(draft)})
    configure_logger().info("stage=consensus_finalize files=%s",len(records))


if __name__=="__main__":
    main()
