"""Run a frozen, source-only IMPC versus IMPC+MGI ranking comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from phenotype_network_v0.config import load_config
from phenotype_network_v0.evaluation import mgi_ranking
from phenotype_network_v0.logging_utils import configure_logging

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Use root-relative contracts for the same local/server execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mgi_ranking.yaml")
    parser.add_argument("--run-id", default="mgi_ranking_20261024")
    parser.add_argument("--stage", choices=("prepare", "run", "verify", "report", "all"), default="all")
    args = parser.parse_args()
    root = args.data_root.resolve()
    settings = mgi_ranking.configuration(root, load_config(args.config)["mgi_ranking"])
    logger = configure_logging(logger_name=__name__)
    if args.stage in {"prepare", "all"}:
        mgi_ranking.prepare(root, settings, args.run_id, logger)
    if args.stage in {"run", "all"}:
        mgi_ranking.predict(root, settings, args.run_id, logger)
    if args.stage in {"report", "all"}:
        mgi_ranking.report(root, settings, args.run_id, logger)
    if args.stage == "verify":
        logger.info("mgi_ranking_verification=%s",
                    mgi_ranking.verify(root, settings, args.run_id, logger, completed=True))


if __name__ == "__main__":
    main()
