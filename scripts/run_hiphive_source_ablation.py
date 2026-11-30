"""Independently freeze official HiPhive source modes, then compare fixed queries.

Start the official service separately with the verified local assets. This
command never downloads resources, starts services, reads labels while freezing,
or infers a strict-discovery result from a no-human source mode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import zipfile
import zlib

import yaml

from cardio_mechanism_system.ablation import run_source_ablation
from cardio_mechanism_system.io import configure_logger, file_hash, load_settings, write_json
from cardio_mechanism_system.pipeline import _safe_destination
from cardio_mechanism_system.preparation import prepare_hiphive_inputs
from cardio_mechanism_system.ranking import FrozenHiPhiveStore

MODES = {
    "human_only": "human",
    "no_human": "mouse,fish,ppi",
    "no_ppi": "human,mouse,fish",
}


def wait_for_stores(sources: dict[str, Any], *, timeout: float, interval: float) -> None:
    """Wait for independent freeze jobs, failing on a reported source failure."""
    if not 0 < interval <= 60 or timeout <= 0:
        raise ValueError("Wait timeout must be positive and poll interval must be in (0, 60]")
    deadline = time.monotonic() + timeout
    logger, previous = configure_logger(), None
    while True:
        pending = []
        for name, settings in sources.items():
            folder = Path(settings["store"])
            status_path = folder / "preparation_status.json"
            status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
            if status.get("status") == "failed":
                raise RuntimeError(f"Source freeze failed: {name}: {status.get('error')}")
            ready_files = all((folder / filename).is_file() for filename in ("manifest.json", "scores.parquet"))
            if not ready_files or (status_path.exists() and status.get("status") != "complete"):
                pending.append(name)
        if not pending:
            return
        if pending != previous:
            logger.info("stage=wait_for_frozen_sources pending=%s", pending)
            previous = pending
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for source stores: {pending}")
        time.sleep(min(interval, remaining))


def verify_resources(root: Path, provenance: dict[str, Any]) -> dict[str, Any]:
    """Check JAR/archive SHA256 and every extracted resource against ZIP CRC32.

    CRC32 checks extraction integrity, not authenticity; the enclosing immutable
    ZIP SHA256 is the provenance identity. The service endpoint itself is not
    remotely attested.
    """
    logger = configure_logger()
    artifacts = {}
    for name, filename in (
        ("jar", "exomiser-rest-prioritiser-15.1.0.jar"),
        ("knowledge_base", "2512_phenotype.zip"),
    ):
        path = root / filename
        logger.info("stage=verify_assets asset=%s", name)
        actual = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        if any(actual[key] != provenance[name][key] for key in actual):
            raise ValueError(f"Official resource identity differs: {name}")
        artifacts[name] = actual
    extracted = []
    directory = (root / "exomiser-data").resolve()
    with zipfile.ZipFile(root / "2512_phenotype.zip") as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            path = (directory / entry.filename).resolve()
            if not path.is_relative_to(directory) or path.stat().st_size != entry.file_size:
                raise ValueError(f"Extracted resource path or size differs: {entry.filename}")
            crc = 0
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    crc = zlib.crc32(block, crc)
            if crc != entry.CRC:
                raise ValueError(f"Extracted resource CRC differs: {entry.filename}")
            extracted.append({"file": entry.filename, "bytes": entry.file_size, "crc32": crc})
            logger.info("stage=verify_extracted file=%s", entry.filename)
    return {"assets": artifacts, "extracted_resources": extracted, "endpoint_remotely_attested": False}


def main() -> None:
    """Run portable, resumable source experiments using already installed assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/cardio_system_v0_2.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--all-store", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, required=True, help="Local comparator cache; never modified")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-id", default="cardio_hiphive_sources_v1")
    parser.add_argument("--sources", nargs="+", choices=tuple(MODES), default=list(MODES))
    parser.add_argument("--stage", choices=("freeze", "evaluate", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wait-frozen", action="store_true", help="Wait for already running freeze jobs before evaluation")
    parser.add_argument("--wait-timeout", type=float, default=10800, help="Maximum waiting seconds, default 3 hours")
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--verify", action="store_true", help="Independently verify the completed evaluation")
    args = parser.parse_args()
    if args.stage == "freeze" and (args.wait_frozen or args.verify):
        parser.error("--wait-frozen and --verify require an evaluation stage")
    config = load_settings(
        args.config, data_root=args.data_root, output_root=args.output_root,
        hiphive_store=args.all_store.resolve(),
    )
    store = FrozenHiPhiveStore(config["resolved_paths"]["hiphive_store"])
    root = config["resolved_paths"]["output_root"] / args.run_id
    _safe_destination(root, config["resolved_paths"])
    # prepare_hiphive_inputs also validates mode-specific run IDs before writing.
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        raise ValueError("Unsafe source experiment run identifier")
    if root.exists() and not args.resume:
        raise FileExistsError("Existing source experiment requires --resume")
    root.mkdir(parents=True, exist_ok=True)
    if args.stage in ("freeze", "all"):
        verification = verify_resources(args.resource_root.resolve(), store.manifest["provenance"])
        write_json(root / "asset_verification.json", verification)
        for name in args.sources:
            declaration = root / f"service_{name}.json"
            provenance = {**store.manifest["provenance"], "prioritiserParams": MODES[name]}
            if declaration.exists():
                if json.loads(declaration.read_text(encoding="utf-8")) != provenance:
                    raise ValueError("Service provenance changed")
            else:
                write_json(declaration, provenance)
            prepare_hiphive_inputs(
                config, run_id=f"{args.run_id}_{name}", allow_service=True,
                service_provenance=declaration, resume=args.resume, prioritiser_params=MODES[name],
            )
    sources = {"all": {"store": str(args.all_store.resolve()), "prioritiser_params": ""}}
    sources.update({
        name: {
            "store": str(config["resolved_paths"]["output_root"] / f"{args.run_id}_{name}" / "hiphive_store"),
            "prioritiser_params": params,
        }
        for name, params in MODES.items()
    })
    specification = root / "source_specification.yaml"
    specification.write_text(
        yaml.safe_dump({"schema_version": 1, "sources": sources}, sort_keys=False), encoding="utf-8",
    )
    if args.stage in ("evaluate", "all"):
        if args.wait_frozen:
            wait_for_stores(sources, timeout=args.wait_timeout, interval=args.poll_seconds)
        missing = [
            name for name, settings in sources.items()
            if not (Path(settings["store"]) / "manifest.json").is_file()
        ]
        if missing:
            raise ValueError(f"All prespecified source stores must be frozen before evaluation: {missing}")
        folder = run_source_ablation(
            config, specification=specification, benchmark_dir=args.benchmark_dir.resolve(),
            run_id=args.run_id,
        )
        configure_logger().info("stage=source_ablation_complete output=%s", folder)
        if args.verify:
            subprocess.run([
                sys.executable, str(Path(__file__).with_name("verify_hiphive_source_ablation.py")),
                "--ablation-dir", str(folder), "--benchmark-dir", str(args.benchmark_dir.resolve()),
            ], check=True)


if __name__ == "__main__":
    main()
