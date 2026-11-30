"""Run frozen public-data baselines and generate data improvement queues."""

from __future__ import annotations

import argparse
from pathlib import Path

from phenotype_network_v0.evaluation.public_data_milestone import run, verify
from phenotype_network_v0.logging_utils import configure_logging


def main() -> None:
    """Run a new milestone or verify an existing one without overwriting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("all", "verify"), default="all")
    args = parser.parse_args()
    root = args.root.resolve()
    logger = configure_logging(logger_name="public_data_milestone")
    result = verify(root, args.run_id) if args.stage == "verify" else run(root, args.run_id, logger)
    logger.info("public_data_result=%s", result)


if __name__ == "__main__":
    main()
