"""Run, test and seal the two independent graph-alignment experiments."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.next_delivery import (
    git_delivery_inventory, relative_files, source_files, verify_files, verify_stage_receipt,
)
from run_cardio_next_cycle import run_tests

LOGGER = logging.getLogger("cardio_mechanism_system.graph_alignment")


def run_child(root: Path, child: dict[str, str]) -> None:
    """Execute a child with a bounded CPU thread budget and fail on errors."""
    environment = dict(os.environ)
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-X", "utf8", str(root / child["script"]),
        "--config", str(root / child["config"]), "--stage", "all"],
        cwd=root, env=environment, check=True)


def implementation_inputs(root: Path) -> dict[str, str]:
    """Match the implementation and fixture registry used by full test receipts."""
    return relative_files(root, [p for p in source_files(root)
        if p.relative_to(root).parts[0] in {"src", "scripts", "tests", "configs"}
        or p.name == "pyproject.toml"])


def seal(root: Path, config_path: Path, config: dict, output: Path) -> None:
    """Bind both completed scientific runs, final reports and current tests."""
    receipt = json.loads((output / "pytest_receipt.json").read_text(encoding="utf-8"))
    if receipt["exit_code"] or receipt["inputs"] != implementation_inputs(root):
        raise ValueError("Final implementation requires a successful current full test receipt")
    verify_stage_receipt(root, receipt)
    files = source_files(root) + [config_path, root / config["plan"]]
    children = []
    if {c["name"] for c in config["children"]} != {"expanded_donors", "affinity_modules"}:
        raise ValueError("Exactly both planned experiments must be registered")
    for child in config["children"]:
        path = root / child["manifest"]
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") != "complete":
            raise ValueError("Incomplete experiment: " + child["name"])
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        files += [path] + [root / p for group in ("inputs", "outputs") for p in value[group]]
        children.append(dict(name=child["name"], manifest=child["manifest"], sha256=file_hash(path)))
    files += [root / name for name in config["required_reports"]]
    target = output / "completion_manifest.json"
    outputs = [p for p in output.rglob("*") if p.is_file() and p != target]
    write_json(target, dict(status="complete", run_id=config["run_id"],
        created_utc=datetime.now(timezone.utc).isoformat(),
        inputs=relative_files(root, files), outputs=relative_files(root, outputs), children=children,
        default_changed=False, clinical_validation=False, new_independent_validation=False))
    LOGGER.info("graph_alignment_sealed inputs=%d outputs=%d", len(set(files)), len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_graph_alignment.json"))
    parser.add_argument("--stage", choices=("all", "children", "inventory", "tests", "seal", "verify"), default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger()
    root = args.root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (root / config["output"]).resolve()
    if not output.is_relative_to(root) or output.is_relative_to(root / "data/raw"):
        parser.error("Output must remain inside this project and outside raw")
    target = output / "completion_manifest.json"
    if args.stage == "verify" or target.exists():
        value = json.loads(target.read_text(encoding="utf-8"))
        verify_files(root, value["inputs"])
        verify_files(root, value["outputs"])
        LOGGER.info("graph_alignment_verified inputs=%d outputs=%d", len(value["inputs"]), len(value["outputs"]))
        return
    output.mkdir(parents=True, exist_ok=True)
    stages = ("children", "inventory", "tests", "seal") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "children":
            with ThreadPoolExecutor(max_workers=2) as executor:
                pending = [executor.submit(run_child, root, child) for child in config["children"]]
                for future in pending:
                    future.result()
        elif stage == "inventory":
            counts = git_delivery_inventory(root, output / "git_source_inventory.parquet")
            write_json(output / "git_source_counts.json", counts)
        elif stage == "tests":
            run_tests(root, output)
        elif stage == "seal":
            seal(root, config_path, config, output)


if __name__ == "__main__":
    main()
