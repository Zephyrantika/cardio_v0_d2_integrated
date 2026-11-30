"""Audit missing same-disease HPO evidence without transferring subtype phenotypes."""

from __future__ import annotations

import argparse
from pathlib import Path

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.phenotype_gaps import run_gap_audit
from phenotype_network_v0.logging_utils import configure_logging


def main() -> None:
    """Run a new, non-overwriting local-source audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phenotype_gap_audit.yaml"))
    parser.add_argument("--run-id", default="clingen_gaps_20261020")
    args = parser.parse_args()
    logger = configure_logging()
    run_gap_audit(load_config(args.config), args.run_id, logger)


if __name__ == "__main__":
    main()
