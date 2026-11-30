"""Extract a new server bundle and compare its real query with the sealed C0."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from cardio_mechanism_system.io import configure_logger, file_hash, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    archive_path = args.archive if args.archive.is_absolute() else root / args.archive
    destination = (args.destination if args.destination.is_absolute() else root / args.destination).resolve()
    if destination.exists() or not destination.is_relative_to(root) or destination.is_relative_to(root / "data/raw"):
        parser.error("Acceptance destination must be a new workspace directory outside raw")
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if Path(name).is_absolute() or not (destination / name).resolve().is_relative_to(destination):
                raise ValueError("Unsafe archive member")
        archive.extractall(destination)
    # The parent directory is intentionally not the original checkout or bundle.
    cwd = root.parent
    commands = [[sys.executable, "-X", "utf8", str(destination / "scripts/verify_cardio_next_package.py")],
        [sys.executable, "-X", "utf8", str(destination / "scripts/query_cardio_next.py"),
            "--input", str(destination / "examples/cardio_integrated_query.json"),
            "--output", str(destination / "outputs/query_acceptance")]]
    logs = []
    for command in commands:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        logs.append(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError("Relocated acceptance failed: " + logs[-1])
    query = destination / "outputs/query_acceptance"
    actual = pd.read_parquet(query / "gene_rankings.parquet").sort_values("node_index")
    reference = pd.read_parquet(root / "data/processed/cardio_integrated/integrated_20261114_v1/potentials/lipid_inflammation/C0_clamped_Leiden.parquet")
    expected = reference.set_index("node_index").loc[actual.node_index, "score"].to_numpy(float)
    exact = np.array_equal(actual.score.to_numpy(float), expected)
    metadata = json.loads((query / "query_manifest.json").read_text(encoding="utf-8"))
    if not exact or len(actual) != 65692 or metadata["modules"] != 12:
        raise ValueError("Relocated C0 results differ from sealed reference")
    log = destination.parent / (destination.name + ".log")
    log.write_text("\n".join(logs), encoding="utf-8")
    receipt = dict(status="passed", archive=archive_path.relative_to(root).as_posix() if archive_path.is_relative_to(root) else str(archive_path), archive_sha256=file_hash(archive_path),
        destination=destination.relative_to(root).as_posix(), cwd_scope="outside_original_and_extracted_checkout",
        gene_scores_exact=exact, genes=len(actual), modules=metadata["modules"],
        linux_execution_verified=sys.platform.startswith("linux"), windows_venv_copied=False,
        java_required=False, functional_labels_required=False, null_pools_required=False,
        log_sha256=file_hash(log), ranking_sha256=file_hash(query / "gene_rankings.parquet"))
    write_json(destination.parent / (destination.name + ".receipt.json"), receipt)
    logging.getLogger("cardio_mechanism_system.relocation_acceptance").info(
        "relocation_accepted genes=%d modules=%d exact=%s linux=%s", len(actual), metadata["modules"], exact, receipt["linux_execution_verified"])


if __name__ == "__main__":
    main()
