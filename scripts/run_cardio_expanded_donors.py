"""Run the single-factor, frozen-comparison qualified donor restoration."""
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
from cardio_mechanism_system.expanded_donor_supervision import ExpandedDonorSupervisionCycle
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_expanded_donors.json"))
    parser.add_argument("--stage", choices=["all", "prepare", "coverage", "verify"], default="all")
    args = parser.parse_args()
    configure_logger()
    with threadpool_limits(limits=1):
        root = args.root.resolve()
        cycle = ExpandedDonorSupervisionCycle(root, args.config if args.config.is_absolute() else root/args.config)
        if args.stage == "verify":
            cycle.verify()
        elif args.stage == "prepare":
            cycle.prepare()
        elif args.stage == "coverage":
            cycle.prepare()
            cycle.coverage_gate()
        else:
            cycle.run()


if __name__ == "__main__":
    main()
