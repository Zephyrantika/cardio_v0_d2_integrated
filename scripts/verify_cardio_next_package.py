"""Verify extracted bundle files and list any separately acquired raw inputs."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_mechanism_system.io import configure_logger, file_hash
from cardio_mechanism_system.next_delivery import verify_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--require-full-replay", action="store_true")
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    metadata = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
    verify_files(root, metadata["files"])
    missing = []
    for name, expected in metadata["external_required_files"].items():
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError("Unsafe external input path")
        if not path.is_file():
            missing.append(name)
        elif file_hash(path) != expected:
            raise ValueError("Changed external input: " + name)
    logger = logging.getLogger("cardio_mechanism_system.package_verification")
    logger.info("package_verified scope=%s files=%d separately_required_raw_missing=%d linux_executed=%s",
        metadata["scope"], len(metadata["files"]), len(missing), metadata["linux_execution_verified"])
    for name in missing:
        logger.info("external_source_required path=%s", name)
    if missing and args.require_full_replay:
        parser.exit(2, "Obtain registered external sources before full research replay\n")


if __name__ == "__main__":
    main()
