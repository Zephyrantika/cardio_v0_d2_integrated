"""Execute or verify the frozen CPU functional transfer comparison."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.study_functional_cycle import StudyFunctionalCycle


def main() -> None:
    """Resolve every path against the repository, independent of shell cwd."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_functional_transfer.json"))
    parser.add_argument("--stage", choices=["all","freeze","search","predict","evaluate","decision","test","report","verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    path = args.config if args.config.is_absolute() else ROOT / args.config
    StudyFunctionalCycle(ROOT, path).run(args.stage)


if __name__ == "__main__":
    main()
