"""Finish both registered joint-model cycles without per-stage confirmation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.joint_fused_cycle import FusedCycle, configure_methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_joint_fused.json"))
    parser.add_argument("--stage", choices=["all", "prepare", "calibrate", "candidates", "nulls", "stability", "explain", "evaluate", "report", "test", "verify"], default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger(); configure_methods()
    if args.stage == "all":
        subprocess.run([sys.executable, str(args.root / "scripts/run_cardio_joint_cycle.py"), "--root", str(args.root)], check=True)
    config = args.config if args.config.is_absolute() else args.root / args.config
    with threadpool_limits(limits=1):
        FusedCycle(args.root, config).run(args.stage)


if __name__ == "__main__":
    main()
