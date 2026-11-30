"""Seal a fully checked public-source cycle and export its bounded delivery bundle."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import zipfile

import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from verify_cardio_new_sources import verify

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_NAMES = ["fetch_cardio_new_source_metadata", "freeze_cardio_new_sources", "fetch_cardio_new_source_tables",
                "run_cardio_new_sources", "run_cardio_identifier_sensitivity", "verify_cardio_new_sources",
                "report_cardio_new_sources", "finalize_cardio_new_sources", "run_cardio_public_cycle"]
CODE = ["configs/cardio_new_sources.yaml", "docs/cardio_autonomous_execution_20261027.md",
        "docs/cardio_new_sources_results.md", "src/cardio_mechanism_system/new_source_evaluation.py",
        "tests/cardio_system/test_new_source_evaluation.py"] + ["scripts/" + n + ".py" for n in SCRIPT_NAMES]


def report_check(data: Path, out: Path) -> dict:
    """Independently parse rendered primary and mapping tables back into counts."""
    report = (out / "公开数据完整执行周期报告.md").read_text(encoding="utf-8")
    metrics = pd.read_parquet(data / "assay_recovery_metrics.parquet")
    method_names = ["HiPhive", "PoPS", "HiPhive＋PoPS", "脂质分支固定边界传播", "混合表型固定边界传播"]
    methods = ["hiphive", "pops_cad2022", "hiphive_pops", "lipid_mechanism", "mixed_mechanism"]
    checks = 0
    for endpoint in ["HepG2_lovastatin_GI", "HeLa_lovastatin_GI", "Huh7_Lpa_uptake"]:
        section = report.split("### " + endpoint + "\n", 1)[1].split("\n### ", 1)[0]
        lines = [line for line in section.splitlines() if line.startswith("| ")]
        for method, label in zip(methods, method_names):
            cells = next(line for line in lines if line.startswith("| " + label + " | ")).strip("| ").split(" | ")
            g = metrics.loc[metrics.assay_endpoint.eq(endpoint) & metrics.method.eq(method)]
            primary = g.loc[g.scope.eq("measured_top") & g.k.eq(100)].iloc[0]
            top500 = g.loc[g.scope.eq("measured_top") & g.k.eq(500)].iloc[0]
            global100 = g.loc[g.scope.eq("global_top")].iloc[0]
            expected = [label, str(primary.assay_hits_selected), str(top500.assay_hits_selected),
                f"{global100.assay_hits_selected}/{global100.measured_selected}",
                f"{primary.assay_recall:.4%}", f"{primary.enrichment_q_all_reported_tests:.6f}"]
            if cells != expected:
                raise ValueError("Report numeric table mismatch: " + endpoint + method)
            checks += 6
    input_hashes = json.loads((out / "report_input_hashes.json").read_text(encoding="utf-8"))
    for path, digest in input_hashes["inputs"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError("Report input changed")
        checks += 1
    if file_hash(out / "公开数据完整执行周期报告.md") != input_hashes["report_sha256"]:
        raise ValueError("Report changed")
    if (ROOT / "docs/cardio_new_sources_results.md").read_text(encoding="utf-8") != report:
        raise ValueError("Project report differs from delivered report")
    return {"status": "passed", "numeric_and_provenance_checks": checks + 2}


def export(config: dict, destination: Path) -> None:
    """Package exactly manifest members, verify every archived byte, and save receipt."""
    out = ROOT / config["output"]
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "心血管公开数据完整执行报告_20261027.md"
    bundle = destination / "心血管公开数据完整执行包_20261027.zip"
    receipt_path = destination / "心血管完整执行交付回执_20261027.json"
    manifest_path = out / "completion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["files"] + [{"path": manifest_path.relative_to(ROOT).as_posix(),
        "sha256": file_hash(manifest_path), "bytes": manifest_path.stat().st_size}]
    if not bundle.exists():
        with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for item in records:
                archive.write(ROOT / item["path"], item["path"])
    import hashlib
    with zipfile.ZipFile(bundle) as archive:
        if set(archive.namelist()) != {x["path"] for x in records}:
            raise ValueError("Delivery membership differs from sealed manifest")
        for item in records:
            if hashlib.sha256(archive.read(item["path"])).hexdigest() != item["sha256"]:
                raise ValueError("Delivered member hash mismatch")
    if not report_path.exists():
        shutil.copy2(out / "公开数据完整执行周期报告.md", report_path)
    if file_hash(report_path) != file_hash(out / "公开数据完整执行周期报告.md"):
        raise ValueError("Delivered report mismatch")
    receipt = {"run_id": config["run_id"], "verified_utc": datetime.now(timezone.utc).isoformat(),
        "package": str(bundle), "bytes": bundle.stat().st_size, "sha256": file_hash(bundle),
        "members": len(records), "all_archived_member_hashes_verified": True,
        "report": str(report_path), "report_sha256": file_hash(report_path),
        "tests_passed": manifest["tests_passed"], "clinical_efficacy_demonstrated": False,
        "routine_continue_required": False}
    if not receipt_path.exists():
        write_json(receipt_path, receipt)
    configure_logger().info("stage=new_sources_export status=verified members=%s path=%s", len(records), bundle)


def main() -> None:
    """Seal only unchanged, independently verified code, tests, data, and reports."""
    config = yaml.safe_load((ROOT / "configs/cardio_new_sources.yaml").read_text(encoding="utf-8"))
    raw, data, out = [ROOT / config[k] for k in ("raw", "processed", "output")]
    if not (out / "completion_manifest.json").exists():
        tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
        verification = json.loads((out / "verification_analysis.json").read_text(encoding="utf-8"))
        if tests["exit_code"] != 0 or tests["tests_passed"] < 939 or verification["status"] != "passed":
            raise ValueError("Full tests and independent verification required")
        for path, digest in tests["tested_code_sha256"].items():
            if file_hash(ROOT / path) != digest:
                raise ValueError("Code changed after full testing: " + path)
        write_json(out / "report_table_verification.json", report_check(data, out))
        for relative in CODE:
            target = out / "code_snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        write_json(out / "execution_status.json", {"phase": "complete_and_sealed", "remaining": [],
            "routine_continue_from_user_required": False, "scientific_default_promoted": False,
            "clinical_patient_validation": "not_completed_no_patient_data",
            "posthoc_identifier_repair_is_new_holdout": False,
            "tests_passed": tests["tests_passed"], "analysis_checks": verification["independent_checks"]})
        prerequisites = {ROOT / p for p in config["rankings"].values()}
        prerequisites |= {ROOT / config["candidates"], ROOT / config["review"] / "candidate_l2g_source_lineage.parquet",
            ROOT / config["review"] / "all_l2g_study_roles.parquet", ROOT / "AGENTS.md", ROOT / "pyproject.toml",
            ROOT / "requirements-lock.txt", ROOT / "scripts/fetch_cardio_functional_sources.py"}
        # Source dependencies are small and make the evaluation increment reviewable.
        prerequisites |= set((ROOT / "src").rglob("*.py"))
        files = prerequisites | {ROOT / p for p in CODE}
        for folder in [raw, data, out]:
            files |= {p for p in folder.rglob("*") if p.is_file() and "pytest_cache" not in p.parts
                      and p.name not in {"completion_manifest.json", "verification_sealed.json"}}
        records = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size,
                    "sha256": file_hash(p)} for p in sorted(files)]
        draft = Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
        write_json(out / "completion_manifest.json", {"run_id": config["run_id"], "status": "complete",
            "sealed_utc": datetime.now(timezone.utc).isoformat(), "files": records,
            "tests_passed": tests["tests_passed"], "independent_analysis_checks": verification["independent_checks"],
            "new_default_algorithm": False, "clinical_efficacy_demonstrated": False,
            "draft_path": str(draft), "draft_sha256": file_hash(draft)})
    verify(write_receipt=False)
    export(config, ROOT / "outputs/cardio_public_cycle_delivery/new_sources_20261027_v1")


if __name__ == "__main__":
    main()
