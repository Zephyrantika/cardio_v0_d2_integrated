"""Collect actual resource gates without inventing downstream model results."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import file_hash, write_json

LOGGER = logging.getLogger(__name__)


def project_path(root: Path, relative: str) -> Path:
    """Resolve portable evidence paths and reject escapes through symlinks."""
    if Path(relative).is_absolute():
        raise ValueError("Evidence paths must be relative to the project")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Evidence path leaves the project")
    return path


def validate_hashes(root: Path, records: dict[str, str]) -> None:
    """Refuse missing or changed evidence, including a legal-looking path escape."""
    for name, expected in records.items():
        if file_hash(project_path(root, name)) != expected:
            raise ValueError("Evidence hash mismatch: " + name)


def snapshot(root: Path, paths: list[Path]) -> dict[str, str]:
    """Bind existing files with portable names."""
    return {path.resolve().relative_to(root.resolve()).as_posix(): file_hash(path)
            for path in sorted(set(paths))}


def branch_decision(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    """Keep unavailable input distinct from a tested model's lack of gain."""
    if summary.get("trained", False):
        raise ValueError("This feasibility protocol does not authorise training")
    predicted = bool(summary.get("rankings_generated", False))
    if predicted:
        raise ValueError("New scores require a separate prediction-freeze evaluation stage")
    if summary.get("mechanism_independently_validated", False):
        raise ValueError("Independent validation is not established by this input audit")
    reasons = summary.get("stop_reasons", [])
    if not isinstance(reasons, list) or not all(isinstance(x, str) for x in reasons):
        raise ValueError("Stop reasons must be an explicit list")
    return dict(module=name, status=str(summary["status"]),
        rankings_generated=False, trained=False,
        calibration_executed=bool(summary.get("calibration_executed", False)),
        functional_improvement="not_estimated_no_new_ranking",
        mechanism_validation="not_established",
        stop_reasons="; ".join(reasons))


def validate_branch_evidence(root: Path, c: dict[str, Any]) -> None:
    """Check source receipts rather than merely resnapshotting changed branch data."""
    out, raw = project_path(root, c["output"]), project_path(root, c["raw"])
    summary_path = out / "pinnacle/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validate_hashes(root, {f"{c['raw']}/pinnacle/{k}": v for k, v in summary["raw_sha256"].items()})
    interpretation = json.loads((out / "pinnacle/interpretation_receipt.json").read_text(encoding="utf-8"))
    if file_hash(summary_path) != interpretation["first_probe_summary_sha256"]:
        raise ValueError("PINNACLE interpretation belongs to a different initial probe")
    validate_hashes(root, interpretation["final_code_sha256"])
    validate_hashes(root, json.loads((out / "carnival/input_manifest.json").read_text(encoding="utf-8")))
    for receipt in (raw / "carnival").glob("*.receipt.json"):
        item = json.loads(receipt.read_text(encoding="utf-8"))
        if item.get("sha256") is not None:
            body = receipt.with_name(receipt.name.removesuffix(".receipt.json"))
            if file_hash(body) != item["sha256"]:
                raise ValueError("CARNIVAL source response changed")


def implementation_paths(root: Path, c: dict[str, Any]) -> list[Path]:
    """Bind all code and tests actually checked by the full-suite process."""
    names = ("pinnacle_frozen_probe", "carnival_feasibility", "model_feasibility")
    paths = [root / f"{area}/{prefix}{name}.py" for name in names
             for area, prefix in (("src/cardio_mechanism_system", ""), ("tests/cardio_system", "test_"))]
    paths += [project_path(root, p) for p in c["branches"].values()]
    paths += [root / "scripts/run_cardio_model_feasibility.py", root / "configs/cardio_model_feasibility.json",
              project_path(root, c["plan"]), root / "docs/cardio_model_feasibility_protocol_review_20261125.md"]
    return paths


def functional_inventory(facts: pd.DataFrame, catalog: set[str]) -> pd.DataFrame:
    """Audit every measured assay, preserving continuous-only and unknown rows."""
    required = {"assay_id", "study_id", "gene_id", "binary_kind", "detected_increase",
                "detected_decrease", "confirmed_biological_negative"}
    if not required <= set(facts):
        raise ValueError("Functional facts lack required author endpoint fields")
    rows = []
    for (study, assay), part in facts.groupby(["study_id", "assay_id"], sort=True, dropna=False):
        if part.gene_id.duplicated().any():
            raise ValueError("Duplicate measured gene within assay")
        kinds = part.binary_kind.unique().tolist()
        if len(kinds) != 1 or part.confirmed_biological_negative.fillna(False).any():
            raise ValueError("Mixed endpoint definitions or confirmed-negative claim")
        defined = kinds[0] != "none"
        up = part.detected_increase.fillna(False).astype(bool)
        down = part.detected_decrease.fillna(False).astype(bool)
        rows.append(dict(study_id=str(study), assay_id=str(assay),
            input_count=len(part), output_count=len(part), removed_count=0,
            unresolved_identifiers=int((~part.gene_id.astype(str).isin(catalog)).sum()),
            binary_definition=str(kinds[0]),
            any_author_hits=int((up | down).sum()) if defined else None,
            decrease_author_hits=int(down.sum()) if defined else None,
            increase_author_hits=int(up.sum()) if defined else None,
            role="previously_exposed_development_evaluation",
            new_blind_validation=False, used_to_train=False))
    return pd.DataFrame(rows)


def read_config(root: Path, config: Path) -> dict[str, Any]:
    """Reject policies that silently expand this finite, untrained comparison."""
    c = json.loads(config.read_text(encoding="utf-8"))
    p = c["policy"]
    if (c["schema_version"] != 1 or p["train_new_model"]
            or p["automatic_default_promotion"] or p["new_blind_validation"]
            or p["missing_evidence_is_negative"] or p["raw_overwrite"]
            or p["functional_labels_choose_anchors_or_parameters"]):
        raise ValueError("Configuration violates the finite feasibility protocol")
    out = project_path(root, c["output"])
    processed = project_path(root, c["processed"])
    if out.is_relative_to(root / "data/raw") or processed.is_relative_to(root / "data/raw"):
        raise ValueError("Derived evidence cannot be written under raw")
    return c


def assess(root: Path, config: Path, *, run_branches: bool = True) -> dict[str, Any]:
    """Verify frozen baselines and collect both real input assessments."""
    root = root.resolve()
    c = read_config(root, config)
    out, processed = project_path(root, c["output"]), project_path(root, c["processed"])
    if (out / "completion_manifest.json").exists():
        return verify(root, out / "completion_manifest.json")
    out.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    code = ["src/cardio_mechanism_system/model_feasibility.py",
            "scripts/run_cardio_model_feasibility.py",
            "tests/cardio_system/test_model_feasibility.py"]
    source_names = [c[k] for k in ("plan", "current_entry", "c0_config", "reference_acceptance",
                    "reference_metrics", "functional_facts", "context_features", "candidate_catalog", "anchor_background")]
    source_names.extend(code)
    paths = [project_path(root, name) for name in source_names] + [config]
    inputs = snapshot(root, paths)
    protocol = out / "protocol.json"
    if protocol.exists():
        saved = json.loads(protocol.read_text(encoding="utf-8"))
        if saved["inputs"] != inputs:
            raise ValueError("Feasibility inputs changed; use a separately versioned run")
    else:
        write_json(protocol, dict(run_id=c["run_id"], seed=c["seed"], inputs=inputs,
            created_utc=datetime.now(timezone.utc).isoformat(),
            acquisition_preceded_integration_freeze=True,
            prediction_or_training_before_freeze=False, new_blind_validation=False,
            functional_labels_used_for_resource_selection=False))

    # Validate all prior acceptance evidence before presenting any old results.
    reference = json.loads(project_path(root, c["reference_acceptance"]).read_text(encoding="utf-8"))
    for group in ("inputs", "outputs"):
        validate_hashes(root, reference[group])
    c0 = json.loads(project_path(root, c["c0_config"]).read_text(encoding="utf-8"))
    validate_hashes(root, c0["asset_hashes"])
    if run_branches:
        for name, entry in c["branches"].items():
            LOGGER.info("stage=branch module=%s", name)
            subprocess.run([sys.executable, "-X", "utf8", str(project_path(root, entry))],
                           cwd=root, check=True, timeout=300)

    validate_branch_evidence(root, c)
    decisions, gates = [], []
    for name in c["branches"]:
        branch_path = out / name / "summary.json"
        summary = json.loads(branch_path.read_text(encoding="utf-8"))
        decisions.append(branch_decision(name, summary))
        qualifier = processed / name / "qualification.parquet"
        table = pd.read_parquet(qualifier)
        table.insert(0, "module", name)
        gates.append(table)
    decision = pd.DataFrame(decisions)
    decision.to_parquet(processed / "branch_decisions.parquet", index=False)
    pd.concat(gates, ignore_index=True).to_parquet(processed / "all_qualification.parquet", index=False)

    catalog = pd.read_parquet(project_path(root, c["candidate_catalog"]))
    ids = catalog.gene_id.astype(str)
    if ids.duplicated().any():
        raise ValueError("Candidate catalogue has duplicate identifiers")
    features = pd.read_parquet(project_path(root, c["context_features"]))
    if features.gene_id.astype(str).duplicated().any():
        raise ValueError("Context reference has duplicate identifiers")
    anchors = pd.read_parquet(project_path(root, c["anchor_background"]))
    relevant = anchors.loc[anchors.hpo_id.isin(["HP:0003141", "HP:0011227"])].copy()
    relevant["status"] = np.where(relevant.gene_id.astype(str).isin(set(ids))
        & np.isfinite(relevant.weight) & relevant.weight.gt(0), "eligible_knowledge_anchor", "ineligible_preserved")
    relevant["functional_labels_used"] = False
    relevant.to_parquet(processed / "HPO_anchor_qualification.parquet", index=False)
    context = []
    for label, column in (("HuH7", "expression_value_HuH7"), ("HepG2", "expression_value_HepG2"),
                          ("primary_hepatocyte_proxy", "primary_hepatocyte_percentile"), ("PPI", "PPI_degree")):
        values = features.set_index(features.gene_id.astype(str))[column].reindex(ids)
        available = np.isfinite(values.to_numpy(float))
        context.append(dict(context=label, input_count=len(ids), output_count=len(ids),
            available=int(available.sum()), unknown=int((~available).sum()),
            removed_count=0, unknown_is_negative=False))
    pd.DataFrame(context).to_parquet(processed / "existing_context_coverage.parquet", index=False)
    # Existing author outcomes are used only for an inventory and old result replay.
    facts = pd.read_parquet(project_path(root, c["functional_facts"]))
    inventory = functional_inventory(facts, set(ids))
    inventory.to_parquet(processed / "functional_inventory.parquet", index=False)
    main = pd.read_csv(project_path(root, c["reference_metrics"]))
    main["result_role"] = "verified_existing_reference_not_new_model_result"
    main.to_parquet(processed / "existing_reference_metrics.parquet", index=False)
    summary = dict(run_id=c["run_id"], status="completed_input_assessment",
        candidate_count=len(ids), functional_records=len(facts),
        functional_studies=int(inventory.study_id.nunique()), functional_conditions=len(inventory),
        branch_decisions=decisions, new_rankings=0, trained_models=0,
        new_functional_results=0, new_independently_validated_mechanisms=0,
        official_resources_or_validated_inputs_missing=True,
        baseline_manifest_verified=True, C0_assets_verified=True,
        old_default_changed=False, new_blind_validation=False, linux_execution_verified=False,
        interpretation="Inputs assessed; new model benefit not estimated. Unavailable is not an unsuccessful fitted model.")
    write_json(out / "summary.json", summary)
    columns = ["study_id", "method", "measured_genes", "assay_hits", "AP", "top100_hits", "top500_hits", "recall_at_500"]
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    rows.extend("| " + " | ".join(str(row[k]) for k in columns) + " |" for row in main.to_dict("records"))
    report = ["# 功能基因与机制模块：实际输入核查结果", "", "2026-11-25。执行了资源获取、资格核对和现有参照完整性复核。新方法尚未生成可评价排名，不能报告功能指标提升或下降。", "",
        "## 分支决定", ""]
    report.extend(f"- {r['module']}：{r['status']}；{r['stop_reasons']}。" for r in decisions)
    report += ["", "具体网络响应、环境检查、表达对比/留出输入以各分支summary与Parquet审计为准；输入准备不等于官方模型运行。", "",
        "## 当前已核验的旧参照", "", "以下是上一轮封存结果，非本轮新增模型成绩。", "", *rows, "",
        "## 本轮能得出的结论", "", f"完整事实保留{len(facts):,}条、{len(inventory)}条件、{inventory.study_id.nunique()}研究；目录{len(ids):,}基因。未因资源未覆盖而删评价分母。",
        "本轮新增排名0、新训练模型0、新独立验证机制0。PINNACLE资源不可用不能解释为其算法无效；CARNIVAL准备的活动输入也不能解释为机制已验证。",
        "HiPhive主入口和C0图均经SHA256核验，未替换默认。旧功能材料已暴露，保持开发角色。", "",
        "## 下一步触发条件", "", "PINNACLE：取得作者真实冻结向量、标识表、细胞标签及许可后再登记适用细胞和无训练对照。",
        "CARNIVAL：官方R包/兼容求解器、可靠有向正负PKN齐备后才运行有限校准；独立验证还需要未用于求解的合格响应。",
        "暂不训练Speos或小排序器。新模块不自动满足持续HPO约束、表型特异性、模块稳定性与节点贡献要求。"]
    (out / "report_zh.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    LOGGER.info("stage=assessment status=complete candidates=%d studies=%d conditions=%d", len(ids), inventory.study_id.nunique(), len(inventory))
    return summary


def seal(root: Path, config: Path) -> dict[str, Any]:
    """Seal completed evidence only after a successful full-suite JUnit receipt."""
    c = read_config(root, config)
    out = project_path(root, c["output"])
    manifest = out / "completion_manifest.json"
    if manifest.exists():
        return verify(root, manifest)
    receipt = json.loads((out / "tests/full_suite_receipt.json").read_text(encoding="utf-8"))
    if receipt["exit_code"] != 0 or receipt["scope"] != "full_repository_pytest_q":
        raise ValueError("Full repository pytest did not complete successfully")
    junit = project_path(root, receipt["junit_path"])
    if file_hash(junit) != receipt["junit_sha256"]:
        raise ValueError("Test receipt changed")
    validate_hashes(root, receipt["tested_implementation_and_evidence"])
    validate_branch_evidence(root, c)
    suites = list(ET.parse(junit).getroot().iter("testsuite"))
    count = sum(int(s.attrib.get("tests", 0)) for s in suites)
    if count <= 0 or any(int(s.attrib.get(k, 0)) for s in suites for k in ("failures", "errors")):
        raise ValueError("JUnit contains no tests or reports failures")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    validate_hashes(root, protocol["inputs"])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed_input_assessment":
        raise ValueError("Assessment incomplete")
    files = []
    for key in ("raw", "processed", "output"):
        files += [p for p in project_path(root, c[key]).rglob("*") if p.is_file() and p != manifest]
    code = implementation_paths(root, c) + [config]
    result = dict(status="complete", scientific_status="new_model_benefit_not_estimated",
        completed_tests=count, created_utc=datetime.now(timezone.utc).isoformat(),
        inputs={**protocol["inputs"], **snapshot(root, code)}, outputs=snapshot(root, files),
        new_rankings=0, independently_validated_mechanisms=0, default_changed=False,
        linux_execution_verified=False)
    write_json(manifest, result)
    return verify(root, manifest)


def run_full_tests(root: Path, config: Path) -> int:
    """Record the actual full-suite process and JUnit identity before sealing."""
    c = read_config(root, config)
    out = project_path(root, c["output"])
    if (out / "completion_manifest.json").exists():
        raise ValueError("A sealed run cannot be retested in place")
    folder = out / "tests"
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / "full_suite_receipt.json"
    if receipt_path.exists():
        raise FileExistsError("Test receipt exists; preserve the original test evidence")
    junit = folder / "pytest.xml"
    command = [sys.executable, "-m", "pytest", "-q", "--junitxml=" + str(junit)]
    validate_branch_evidence(root, c)
    checked = implementation_paths(root, c) + [config]
    for key in ("raw", "processed", "output"):
        checked += [p for p in project_path(root, c[key]).rglob("*") if p.is_file() and not p.is_relative_to(folder)]
    before = snapshot(root, checked)
    started = datetime.now(timezone.utc).isoformat()
    with (folder / "pytest.log").open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=False)
    write_json(receipt_path, dict(scope="full_repository_pytest_q", command=command,
        exit_code=result.returncode, started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        tested_implementation_and_evidence=before,
        junit_path=junit.relative_to(root).as_posix(),
        junit_sha256=file_hash(junit) if junit.is_file() else None))
    LOGGER.info("stage=full_tests exit_code=%d log=%s", result.returncode, folder / "pytest.log")
    return result.returncode


def verify(root: Path, manifest: Path) -> dict[str, Any]:
    """Recheck a portable sealed run without network, fitting or output writes."""
    value = json.loads(manifest.read_text(encoding="utf-8"))
    if value["status"] != "complete":
        raise ValueError("Run is not sealed")
    for group in ("inputs", "outputs"):
        validate_hashes(root, value[group])
    LOGGER.info("stage=verify inputs=%d outputs=%d", len(value["inputs"]), len(value["outputs"]))
    return value
