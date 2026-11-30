"""Run the condition-qualified broad-to-task evidence version on CPU."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from cardio_mechanism_system.broad_evidence_cycle import BroadEvidenceCycle


def main() -> None:
    """Keep source and output paths portable across workstations and servers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_broad_evidence.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "prepare", "predict", "evaluate", "audit", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    root = args.root.resolve()
    BroadEvidenceCycle(root, args.config if args.config.is_absolute() else root/args.config).run(args.stage)


if __name__=="__main__":
    main()
