"""Run fixed-topology synthetic controls independently of biological labels."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.evidence_resolution_controls import run_controls
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.next_delivery import verify_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_evidence_resolution_controls.json"))
    parser.add_argument("--stage", choices=("all", "verify"), default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger()
    root = args.root.resolve()
    path = args.config if args.config.is_absolute() else root / args.config
    with threadpool_limits(limits=1):
        if args.stage == "verify":
            config = json.loads(path.read_text(encoding="utf-8"))
            value = json.loads((root / config["output"] / "completion_manifest.json").read_text(encoding="utf-8"))
            verify_files(root, value["inputs"])
            verify_files(root, value["outputs"])
        else:
            run_controls(root, path)


if __name__ == "__main__":
    main()
