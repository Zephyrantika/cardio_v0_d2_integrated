"""Finish locked shared supervision using unchanged historical candidate IDs."""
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
from cardio_mechanism_system.shared_supervision_transfer import TransferCompatibleSharedCycle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_shared_supervision_v4.json"))
    parser.add_argument("--stage", choices=["all", "verify"], default="all")
    args = parser.parse_args()
    configure_logger()
    with threadpool_limits(limits=1):
        root = args.root.resolve()
        cycle = TransferCompatibleSharedCycle(root, args.config if args.config.is_absolute() else root/args.config)
        if args.stage == "verify":
            cycle.verify()
        else:
            cycle.complete_locked_transfer()


if __name__ == "__main__":
    main()
