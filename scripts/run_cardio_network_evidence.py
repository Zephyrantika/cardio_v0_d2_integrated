"""Run the finite source-channel experiment or verify its portable artifacts."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from cardio_mechanism_system.network_evidence_cycle import NetworkEvidenceCycle


def main() -> None:
    """Resolve inputs relative to the repository, independently of working dir."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_network_evidence.json"))
    parser.add_argument("--stage", default="all", choices=["all", "freeze", "prepare", "predict", "evaluate", "decision", "test", "report", "verify"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT/args.config
    NetworkEvidenceCycle(ROOT, config).run(args.stage)


if __name__ == "__main__":
    main()
