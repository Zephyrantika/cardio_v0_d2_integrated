"""Run typed graph ablations with phenotype-constrained mechanism evaluation."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from cardio_mechanism_system.typed_graph_cycle import TypedGraphCycle


def main() -> None:
    """Resolve data relative to the repository from Windows or Linux callers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_typed_graph.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "prepare", "calibrate", "predict", "nulls", "stability", "explain", "evaluate", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    root = args.root.resolve()
    TypedGraphCycle(root, args.config if args.config.is_absolute() else root/args.config).run(args.stage)


if __name__=="__main__":
    main()
