"""Run the finite external-candidate evidence qualification cycle."""
from __future__ import annotations
import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_mechanism_system.next_evidence import NextEvidenceCycle


def main() -> None:
    """Resolve configuration against repository root and execute one bounded run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_next_evidence_contract.json"))
    parser.add_argument("--stage", choices=["all", "verify"], default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else args.root / args.config
    cycle = NextEvidenceCycle(args.root, config)
    cycle.verify() if args.stage == "verify" else cycle.run()


if __name__ == "__main__":
    main()
