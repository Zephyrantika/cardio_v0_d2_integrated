"""Run one bounded, family-isolated shared-disease supervision experiment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent/"Library/bin")+os.pathsep+os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT/"src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.shared_supervision import SharedSupervisionCycle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_shared_supervision.json"))
    parser.add_argument("--stage", choices=["prepare", "run", "all", "verify"], default="all")
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    with threadpool_limits(limits=1):
        cycle = SharedSupervisionCycle(root, args.config if args.config.is_absolute() else root/args.config)
        if args.stage == "prepare":
            cycle.prepare()
        elif args.stage == "verify":
            cycle.verify()
        else:
            cycle.run()


if __name__ == "__main__":
    main()
