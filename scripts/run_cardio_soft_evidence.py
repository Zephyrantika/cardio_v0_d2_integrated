"""Run the fixed, versioned four-arm genetic evidence integration comparison."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.soft_evidence_cycle import SoftEvidenceCycle


def main() -> None:
    """Resolve configuration against the repository on Windows or Linux."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_soft_evidence.json"))
    parser.add_argument("--stage", choices=["all", "prepare", "infer", "evaluate", "report", "test", "seal", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT / args.config
    SoftEvidenceCycle(ROOT, config).run(args.stage)


if __name__ == "__main__":
    main()
