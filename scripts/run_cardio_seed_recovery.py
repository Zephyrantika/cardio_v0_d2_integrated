"""Run label-assisted seed recovery and evidence-layer diagnostics on CPU."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from cardio_mechanism_system.seed_recovery_cycle import SeedRecoveryCycle


def main() -> None:
    """Resolve all experiment paths against an explicit portable root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_seed_recovery.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "ledger", "trials", "summarize", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    root = args.root.resolve()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    SeedRecoveryCycle(root, args.config if args.config.is_absolute() else root/args.config).run(args.stage)


if __name__ == "__main__":
    main()
