"""Execute the versioned public data chain or verify a sealed run."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.data_chain_cycle import DataChainCycle


def main() -> None:
    """Resolve all paths against the repository for local/server execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_data_chain.json"))
    parser.add_argument("--stage", choices=["all", "inventory", "bridge", "vessel_cohorts", "resources", "regional", "regional_recovery", "harmonize", "cohort_screen", "chain_cards", "experiment", "evaluate", "report", "test", "seal", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT / args.config
    DataChainCycle(ROOT, config).run(args.stage)


if __name__ == "__main__":
    main()
