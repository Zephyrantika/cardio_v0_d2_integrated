"""Complete qualified functional data and intervention-program evidence on CPU."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.data_completion_cycle import DataCompletionCycle


def main() -> None:
    """Run bounded stages, or verify an existing seal without rewriting outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_data_completion.json")
    parser.add_argument("--stage", choices=["acquire", "audit", "programs", "tests", "report", "verify", "all"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cycle = DataCompletionCycle(ROOT, args.config)
    cycle.run(args.stage)


if __name__ == "__main__":
    main()
