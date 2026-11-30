"""Finite next-cycle orchestration, exact C0 checks and immutable delivery seal."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.inference_assets import InferenceAssets, write_query_result
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.next_delivery import git_delivery_inventory, relative_files, source_files, verify_files, verify_stage_receipt

LOGGER = logging.getLogger("cardio_mechanism_system.next_cycle")


def run_inference(root: Path, c: dict, out: Path) -> None:
    """Reproduce all four historical profiles without research-pool loading."""
    receipt = out / "inference_complete.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if previous.get("inputs"):
            verify_stage_receipt(root, previous)
            return
    assets = InferenceAssets.load(root, Path(c["inference_config"]))
    input_files = [root / c["inference_config"], root / c["reference_processed"] / "base_modules.parquet"]
    input_files += [root / name for name in assets.hashes]
    input_files += [p for p in source_files(root) if p.suffix == ".py" and p.relative_to(root).parts[0] in {"src", "scripts"}]
    rows = []
    modules = pd.read_parquet(root / c["reference_processed"] / "base_modules.parquet")
    for query in c["queries"]:
        name = query["name"]
        records = [dict(hpo_id=h, weight=w, source="frozen_public_research_scenario")
            for h, w in zip(query["hpo_ids"], query["weights"], strict=True)]
        actual, _, _ = assets.infer(records)
        reference = pd.read_parquet(root / c["reference_processed"] / f"potentials/{name}/C0_clamped_Leiden.parquet")
        input_files.append(root / c["reference_processed"] / f"potentials/{name}/C0_clamped_Leiden.parquet")
        scores_exact = np.array_equal(actual.result.scores, reference.score.to_numpy(float))
        trace_exact = np.array_equal(actual.result.trajectory_support, reference.trajectory_support.to_numpy(float))
        ref = modules.loc[modules["query"].eq(name) & modules.method.eq("C0_clamped_Leiden")]
        member_exact = True
        for key in ("module_id", "node_indices", "gene_ids", "pathway_ids", "gene_count", "signal_mass", "module_statistic"):
            a, b = actual.modules[key].tolist(), ref[key].tolist()
            if key in {"node_indices", "gene_ids", "pathway_ids"}:
                a, b = [list(x) for x in a], [list(x) for x in b]
            member_exact = member_exact and a == b
        if not (scores_exact and trace_exact and member_exact):
            raise ValueError("Minimal inference changed frozen C0: " + name)
        folder = out / f"query_{name}"
        source = out / f"input_{name}.json"
        if not source.exists():
            write_json(source, records)
        if not (folder / "query_manifest.json").exists():
            write_query_result(assets, records, source, folder)
        persisted = json.loads((folder / "query_manifest.json").read_text(encoding="utf-8"))
        verify_files(folder, persisted["outputs"])
        saved_ranking = pd.read_parquet(folder / "gene_rankings.parquet").sort_values("node_index")
        if not np.array_equal(saved_ranking.score.to_numpy(float), actual.result.scores[saved_ranking.node_index.to_numpy(int)]):
            raise ValueError("Persisted query differs from fresh C0 reproduction")
        rows.append(dict(query=name, nodes=len(assets.nodes), genes=int(assets.nodes.node_type.eq("gene").sum()),
            scores_exact=scores_exact, trace_exact=trace_exact, module_members_exact=member_exact,
            modules=len(actual.modules), maximum_score_error=float(np.max(np.abs(actual.result.scores-reference.score.to_numpy(float)))),
            research_null_pools_required=False, java_required=False, raw_assay_labels_required=False))
        LOGGER.info("C0_exact_reproduction query=%s nodes=%d modules=%d", name, len(assets.nodes), len(actual.modules))
    pd.DataFrame(rows).to_parquet(out / "inference_reproduction.parquet", index=False)
    outputs = list(out.glob("input_*.json")) + [out / "inference_reproduction.parquet"]
    outputs += [p for p in out.glob("query_*/*") if p.is_file()]
    write_json(receipt, dict(status="complete", inputs=relative_files(root, input_files), outputs=relative_files(root, outputs), profiles=rows))


def run_tests(root: Path, out: Path) -> None:
    """Run required full synthetic tests once after implementation settles."""
    started = time.perf_counter()
    inputs = relative_files(root, [p for p in source_files(root) if p.relative_to(root).parts[0] in {"src", "scripts", "tests", "configs"}
        or p.name == "pyproject.toml"])
    result = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q"], cwd=root,
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = out / "pytest_full.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    matched = re.findall(r"(\d+) passed", result.stdout)
    receipt = dict(command="python -X utf8 -m pytest -q", exit_code=result.returncode,
        passed=int(matched[-1]) if matched else 0, wall_seconds=time.perf_counter()-started,
        log_sha256=file_hash(log), utc=datetime.now(timezone.utc).isoformat(), runtime=runtime_versions())
    receipt["inputs"] = inputs
    receipt["outputs"] = relative_files(root, [log])
    verify_stage_receipt(root, receipt)
    write_json(out / "pytest_receipt.json", receipt)
    LOGGER.info("full_tests_complete passed=%d exit_code=%d seconds=%.2f", receipt["passed"], result.returncode, receipt["wall_seconds"])
    if result.returncode:
        raise RuntimeError("Full pytest failed; inspect " + str(log))


def seal(root: Path, config_path: Path, c: dict, out: Path) -> None:
    """Freeze implementation, verified child results and the final report."""
    target = out / "completion_manifest.json"
    if target.exists():
        value = json.loads(target.read_text(encoding="utf-8"))
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        return
    tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
    if tests["exit_code"] != 0:
        raise ValueError("Cannot seal failed tests")
    verify_stage_receipt(root, tests)
    verify_stage_receipt(root, json.loads((out / "inference_complete.json").read_text(encoding="utf-8")))
    current_test_inputs = relative_files(root, [p for p in source_files(root) if p.relative_to(root).parts[0] in {"src", "scripts", "tests", "configs"}
        or p.name == "pyproject.toml"])
    if tests["inputs"] != current_test_inputs:
        raise ValueError("Implementation or fixture set changed after full tests")
    if not {"shared_supervision", "node_calibrated_modules", "next_evidence"}.issubset({x["name"] for x in c["children"]}):
        raise ValueError("All three scientific child runs must be registered before delivery")
    children = []
    inputs = source_files(root)
    for child in c["children"]:
        manifest = root / child["manifest"]
        value = json.loads(manifest.read_text(encoding="utf-8"))
        if value.get("status") != "complete":
            raise ValueError("Unfinished child: " + child["name"])
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        inputs += [manifest] + [root / name for name in value["inputs"]] + [root / name for name in value["outputs"]]
        children.append(dict(name=child["name"], manifest=child["manifest"], sha256=file_hash(manifest)))
    assets = InferenceAssets.load(root, Path(c["inference_config"]))
    inputs += [config_path] + [root / name for name in assets.hashes]
    inputs += [root / c["reference_processed"] / "base_modules.parquet"]
    inputs += [root / c["reference_processed"] / f"potentials/{q['name']}/C0_clamped_Leiden.parquet" for q in c["queries"]]
    outputs = [p for p in out.rglob("*") if p.is_file() and p != target]
    for name in c["required_reports"]:
        inputs.append(root / name)
    record = dict(status="complete", run_id=c["run_id"], created_utc=datetime.now(timezone.utc).isoformat(),
        inputs=relative_files(root, inputs), outputs=relative_files(root, outputs), children=children,
        default_method="C0_clamped_Leiden", automatic_default_promotion=False, independent_clinical_validation=False)
    write_json(target, record)
    LOGGER.info("next_cycle_sealed inputs=%d outputs=%d", len(record["inputs"]), len(record["outputs"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_next_cycle.json"))
    parser.add_argument("--stage", choices=["all", "inference", "inventory", "children", "tests", "seal", "verify"], default="all")
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    c = json.loads(config_path.read_text(encoding="utf-8"))
    out = (root / c["output"]).resolve()
    if not out.is_relative_to(root) or out.is_relative_to(root / "data/raw"):
        parser.error("Unsafe cycle output")
    if args.stage == "verify" or (out / "completion_manifest.json").exists():
        record = json.loads((out / "completion_manifest.json").read_text(encoding="utf-8"))
        verify_files(root, record["inputs"])
        verify_files(root, record["outputs"])
        LOGGER.info("next_cycle_verified inputs=%d outputs=%d", len(record["inputs"]), len(record["outputs"]))
        return
    out.mkdir(parents=True, exist_ok=True)
    stages = ["inference", "children", "inventory", "tests", "seal"] if args.stage == "all" else [args.stage]
    with threadpool_limits(limits=1):
        for stage in stages:
            if stage == "inference":
                run_inference(root, c, out)
            elif stage == "children":
                for child in c["children"]:
                    if child["name"] == "shared_supervision":
                        # The historical adapter CLI only resumes a locked fit.
                        # Dispatch the compatible cycle here for fresh runs too.
                        from cardio_mechanism_system.shared_supervision_transfer import TransferCompatibleSharedCycle
                        cycle = TransferCompatibleSharedCycle(root, root / child["config"])
                        if (cycle.out / "completion_manifest.json").exists():
                            cycle.verify()
                        elif (cycle.out / "locked_model.json").exists():
                            cycle.complete_locked_transfer()
                        else:
                            cycle.run()
                    else:
                        subprocess.run([sys.executable, "-X", "utf8", str(root / child["script"]), "--stage", "all",
                            "--config", str(root / child["config"])], cwd=root, check=True)
            elif stage == "inventory":
                counts = git_delivery_inventory(root, out / "git_source_inventory.parquet")
                write_json(out / "git_source_counts.json", counts)
            elif stage == "tests":
                run_tests(root, out)
            elif stage == "seal":
                seal(root, config_path, c, out)


if __name__ == "__main__":
    main()
