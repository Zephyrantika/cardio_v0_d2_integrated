"""Run or verify the local CPU identity recovery and functional-channel audit."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from cardio_mechanism_system.condition_recovery_cycle_v2 import ConditionRecoveryCycle


def main() -> None:
    """Resolve all experiment inputs relative to the repository on any machine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_condition_recovery_v2.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "prepare", "predict", "evaluate", "decision", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT/args.config
    ConditionRecoveryCycle(ROOT, config).run(args.stage)


if __name__ == "__main__":
    main()
