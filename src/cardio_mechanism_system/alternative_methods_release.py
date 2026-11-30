"""Release independent functional, regulatory and reliability experiments honestly."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.model_feasibility import project_path, snapshot, validate_hashes

LOGGER = logging.getLogger(__name__)


def load_config(root: Path, config: Path) -> dict[str, Any]:
    """Require separate endpoints and no automatic promotion of development results."""
    c = json.loads(config.read_text(encoding="utf-8"))
    p = c["policy"]
    if (c["schema_version"] != 1 or p["new_blind_validation"] or p["automatic_default_promotion"]
            or p["functional_unlabelled_is_negative"] or p["existing_raw_overwrite"]
            or not p["branch_results_are_separate_endpoints"]):
        raise ValueError("Alternative experiment policy is inconsistent")
    for field in ("output", "processed", "raw", "plan", "parent_manifest", "reference_manifest"):
        project_path(root, c[field])
    return c


def read_verified_manifest(root: Path, path: Path) -> dict[str, Any]:
    """Check every pinned parent input and output without changing its seal."""
    m = json.loads(path.read_text(encoding="utf-8"))
    if m["status"] != "complete":
        raise ValueError("Parent or release is incomplete")
    for group in ("inputs", "outputs"):
        validate_hashes(root, m[group])
    return m


def scientific_boundary(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    """Separate a fitted response model from functional and independent validation."""
    if not isinstance(summary.get("status"), str):
        raise ValueError("Branch must report its actual execution status")
    if (summary.get("new_independent_validation", False)
            or summary.get("mechanism_independently_validated", False)
            or summary.get("independent_mechanism_validation", False)
            or summary.get("new_blind_validation", False)
            or summary.get("default_changed", False)):
        raise ValueError("Development experiments cannot silently acquire stronger claims")
    return dict(branch=name, status=summary["status"],
        interpretation={"regulatory": "heldout_expression_response_development",
                        "coessential": "functional_ranking_development_or_resource_gate",
                        "reliability": "within_study_effect_precision_and_condition_description"}[name],
        independent_validation=False, default_changed=False)


def verify_branch(root: Path, output: Path, name: str) -> dict[str, Any]:
    """Require the branch's original seal before accepting its scientific summary."""
    folder = output / name
    manifest = read_verified_manifest(root, folder / "completion_manifest.json")
    summary_path = folder / "summary.json"
    if summary_path.relative_to(root).as_posix() not in manifest["outputs"]:
        raise ValueError("Branch summary is absent from its original seal")
    return manifest


def replay_response_metrics(root: Path, c: dict[str, Any]) -> pd.DataFrame:
    """Independently recompute heldout errors from released predictions and observations."""
    from scipy.stats import spearmanr

    base = project_path(root, c["processed"]) / "regulatory"
    prediction = pd.read_parquet(base / "heldout_predictions.parquet")
    outcome = pd.read_parquet(base / "heldout_observations_after_freeze.parquet")
    metrics = pd.read_parquet(base / "metrics.parquet")
    if prediction.duplicated(["target", "gene_id", "method"]).any() or outcome.duplicated(["target", "gene_id"]).any():
        raise ValueError("Duplicate response predictions or observations")
    joined = prediction.merge(outcome, on=["target", "gene_id"], how="left", validate="many_to_one")
    if joined.observed_delta.isna().any():
        raise ValueError("Missing heldout observation in released predictions")
    checks = []
    for row in metrics.to_dict("records"):
        d = joined.loc[joined.target.eq(row["target"]) & joined.method.eq(row["method"])].copy()
        signed = prediction.loc[prediction.target.eq(row["target"]) & prediction.method.eq("signed_MLM")]
        if row["scope"] == "signed_footprint_covered":
            d = d.loc[d.gene_id.isin(signed.loc[signed.footprint_covered, "gene_id"])]
        elif row["scope"] != "all_heldout":
            raise ValueError("Unknown response evaluation scope")
        if len(d) != row["genes"]:
            raise ValueError("Response denominator differs from frozen metrics")
        y, p = d.observed_delta.to_numpy(float), d.predicted_delta.to_numpy(float)
        expected = dict(MSE=float(np.mean((y - p)**2)), MAE=float(np.mean(np.abs(y - p))))
        rho = float(spearmanr(y, p).statistic) if np.ptp(y) > 0 and np.ptp(p) > 0 else None
        for field, value in expected.items():
            if not np.isclose(value, row[field], rtol=0, atol=1e-14):
                raise ValueError("Independent response metric mismatch: " + field)
        if (rho is None and pd.notna(row["Spearman"])) or (rho is not None and not np.isclose(rho, row["Spearman"], rtol=0, atol=1e-14)):
            raise ValueError("Independent response correlation mismatch")
        checks.append(dict(target=row["target"], method=row["method"], scope=row["scope"],
            genes=len(d), MSE=expected["MSE"], MAE=expected["MAE"], Spearman=rho, verified=True))
    return pd.DataFrame(checks)


def implementation_files(root: Path, c: dict[str, Any]) -> list[Path]:
    """Locate this cycle's implementation, never arbitrary dirty-worktree changes."""
    modules = ("alternative_methods_release", "regulatory_response_trial", "coessential_trial", "effect_reliability_trial")
    files = [root / f"{area}/{prefix}{name}.py" for name in modules
             for area, prefix in (("src/cardio_mechanism_system", ""), ("tests/cardio_system", "test_"))]
    files += [project_path(root, entry) for entry in c["branches"].values()]
    files += [root / "scripts/run_cardio_alternative_methods.py", root / "scripts/workers/cardio_regulatory_mlm.py",
              root / "scripts/workers/cardio_effect_limma.R", root / "configs/cardio_alternative_methods.json",
              project_path(root, c["plan"])]
    for glob in ("configs/cardio_regulatory_response_trial.json", "configs/cardio_coessential_trial.json",
                 "configs/cardio_effect_reliability_trial.json", "docs/cardio_regulatory_response_protocol_20261126.md",
                 "docs/cardio_coessential_protocol_20261126.md", "docs/cardio_effect_reliability_protocol_20261126.md",
                 "docs/cardio_alternative_methods_results_20261126.md"):
        p = root / glob
        if p.is_file():
            files.append(p)
    return files


def collect_files(root: Path, c: dict[str, Any], *, exclude_tests: bool) -> list[Path]:
    """Include branch raw responses and every processed audit, including empty ones."""
    out = project_path(root, c["output"])
    files = []
    for area in ("raw", "processed", "output"):
        base = project_path(root, c[area])
        if base.exists():
            files.extend(p for p in base.rglob("*") if p.is_file()
                and p != out / "completion_manifest.json"
                and (not exclude_tests or not p.is_relative_to(out / "tests")))
    return files


def prepare(root: Path, config: Path) -> dict[str, Any]:
    """Pin current defaults and parent evidence before collecting new experiments."""
    c = load_config(root, config)
    out = project_path(root, c["output"])
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / "release_protocol.json"
    names = [c[k] for k in ("plan", "parent_manifest", "reference_manifest", "current_entry", "c0_config")]
    inputs = snapshot(root, [project_path(root, p) for p in names] + [config])
    if protocol.exists():
        previous = json.loads(protocol.read_text(encoding="utf-8"))
        if previous["inputs"] != inputs:
            raise ValueError("Release protocol inputs changed; preserve this run")
        return previous
    read_verified_manifest(root, project_path(root, c["parent_manifest"]))
    read_verified_manifest(root, project_path(root, c["reference_manifest"]))
    c0 = json.loads(project_path(root, c["c0_config"]).read_text(encoding="utf-8"))
    validate_hashes(root, c0["asset_hashes"])
    result = dict(run_id=c["run_id"], inputs=inputs, seed=c["seed"],
        created_utc=datetime.now(timezone.utc).isoformat(),
        branch_protocols_frozen_separately=True, old_default_promotion=False,
        new_blind_validation=False, same_study_response_holdout_is_independent_study=False)
    write_json(protocol, result)
    return result


def aggregate(root: Path, config: Path, *, run_branches: bool = False) -> dict[str, Any]:
    """Keep each real branch's endpoint and failure reason visible in the handoff."""
    c = load_config(root, config)
    out, processed = project_path(root, c["output"]), project_path(root, c["processed"])
    if (out / "completion_manifest.json").exists():
        return read_verified_manifest(root, out / "completion_manifest.json")
    protocol = prepare(root, config)
    validate_hashes(root, protocol["inputs"])
    if run_branches:
        for name, entry in c["branches"].items():
            LOGGER.info("stage=branch name=%s", name)
            subprocess.run([sys.executable, "-X", "utf8", str(project_path(root, entry))],
                           cwd=root, check=True)
    processed.mkdir(parents=True, exist_ok=True)
    branches, boundaries = {}, []
    for name in c["branches"]:
        verify_branch(root, out, name)
        summary = json.loads((out / name / "summary.json").read_text(encoding="utf-8"))
        boundaries.append(scientific_boundary(name, summary))
        branches[name] = summary
    pd.DataFrame(boundaries).to_parquet(processed / "branch_outcomes.parquet", index=False)
    replay_response_metrics(root, c).to_parquet(processed / "response_metric_independent_replay.parquet", index=False)
    reference_metrics = root / "outputs/cardio_primary/primary_20261125_v1/acceptance/main_functional_comparison.csv"
    old = pd.read_csv(reference_metrics)
    old["role"] = "verified_old_reference_not_new_trial_result"
    old.to_parquet(processed / "existing_functional_references.parquet", index=False)
    result = dict(status="completed_three_branch_cycle", run_id=c["run_id"], branches=branches,
        boundaries=boundaries, default_changed=False, independent_mechanism_validation=False,
        new_blind_validation=False, linux_execution_verified=False,
        conclusions_require_endpoint_specific_comparisons=True)
    write_json(out / "summary.json", result)
    LOGGER.info("stage=aggregate branches=%d", len(branches))
    return result


def run_tests(root: Path, config: Path) -> int:
    """Bind real full-suite execution to the exact branch code and scientific evidence."""
    c = load_config(root, config)
    out = project_path(root, c["output"])
    if (out / "completion_manifest.json").exists():
        raise ValueError("Sealed evidence is read-only")
    folder = out / "tests"
    folder.mkdir(exist_ok=True)
    receipt_path = folder / "full_suite_receipt.json"
    if receipt_path.exists():
        raise FileExistsError("Existing test receipt must be preserved")
    before = snapshot(root, implementation_files(root, c) + [config] + collect_files(root, c, exclude_tests=True))
    junit = folder / "pytest.xml"
    command = [sys.executable, "-X", "utf8", "-m", "pytest", "-q", "--junitxml=" + str(junit)]
    env = dict(os.environ)
    if os.name == "nt":
        env["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + env.get("PATH", "")
    started = datetime.now(timezone.utc).isoformat()
    with (folder / "pytest.log").open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    write_json(receipt_path, dict(exit_code=result.returncode, scope="full_repository_pytest_q",
        command=command, started_utc=started, ended_utc=datetime.now(timezone.utc).isoformat(),
        tested_inputs_and_outputs=before, junit=junit.relative_to(root).as_posix(),
        junit_sha256=file_hash(junit) if junit.is_file() else None))
    LOGGER.info("stage=full_tests exit_code=%d", result.returncode)
    return result.returncode


def seal(root: Path, config: Path) -> dict[str, Any]:
    """Freeze real results after tests; changed code cannot inherit a prior pass."""
    c = load_config(root, config)
    out = project_path(root, c["output"])
    path = out / "completion_manifest.json"
    if path.exists():
        return read_verified_manifest(root, path)
    protocol = json.loads((out / "release_protocol.json").read_text(encoding="utf-8"))
    validate_hashes(root, protocol["inputs"])
    result = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if result["status"] != "completed_three_branch_cycle":
        raise ValueError("Branch collection incomplete")
    receipt = json.loads((out / "tests/full_suite_receipt.json").read_text(encoding="utf-8"))
    if receipt["exit_code"] != 0 or receipt["scope"] != "full_repository_pytest_q":
        raise ValueError("Full test suite failed or is missing")
    validate_hashes(root, receipt["tested_inputs_and_outputs"])
    junit = project_path(root, receipt["junit"])
    if file_hash(junit) != receipt["junit_sha256"]:
        raise ValueError("JUnit identity mismatch")
    suites = list(ET.parse(junit).getroot().iter("testsuite"))
    n = sum(int(s.get("tests", 0)) for s in suites)
    if n <= 0 or any(int(s.get(k, 0)) for s in suites for k in ("errors", "failures")):
        raise ValueError("JUnit reports no tests or failures")
    read_verified_manifest(root, project_path(root, c["parent_manifest"]))
    read_verified_manifest(root, project_path(root, c["reference_manifest"]))
    all_scientific_inputs: dict[str, str] = {}
    for branch in c["branches"]:
        branch_manifest = verify_branch(root, out, branch)
        all_scientific_inputs.update(branch_manifest["inputs"])
        for filename in ("input_manifest.json", "inputs.json", "protocol.json"):
            p = out / branch / filename
            if p.is_file():
                payload = json.loads(p.read_text(encoding="utf-8"))
                records = payload.get("inputs", payload) if isinstance(payload, dict) else {}
                hashes = {k: v for k, v in records.items() if isinstance(v, str) and len(v) == 64
                          and all(ch in "0123456789abcdef" for ch in v)}
                validate_hashes(root, hashes)
                all_scientific_inputs.update(hashes)
    manifest = dict(status="complete", run_id=c["run_id"], full_tests=n,
        inputs={**protocol["inputs"], **all_scientific_inputs,
                **snapshot(root, implementation_files(root, c) + [config])},
        outputs=snapshot(root, collect_files(root, c, exclude_tests=False)),
        default_changed=False, independent_mechanism_validation=False, linux_execution_verified=False,
        sealed_utc=datetime.now(timezone.utc).isoformat())
    write_json(path, manifest)
    LOGGER.info("stage=seal tests=%d inputs=%d outputs=%d", n, len(manifest["inputs"]), len(manifest["outputs"]))
    return read_verified_manifest(root, path)
