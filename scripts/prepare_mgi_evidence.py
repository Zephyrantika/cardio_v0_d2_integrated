"""Freeze and audit a broader MGI genotype-phenotype source, without labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from phenotype_network_v0.data.evidence_acquisition import acquire_sources
from phenotype_network_v0.data.mgi_acquisition import acquire_mgi_report
from phenotype_network_v0.logging_utils import configure_logging

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Separate source acquisition from immutable coverage preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mgi_evidence.yaml")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="mgi_evidence_20261023")
    parser.add_argument("--stage", choices=("download", "prepare", "verify", "all"), default="all")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = args.data_root.resolve()
    raw = (root / settings["raw_dir"]).resolve()
    if not raw.is_relative_to(root):
        raise ValueError("Raw directory escapes data root")
    logger = configure_logging(logger_name=__name__)
    if args.stage in {"download", "all"}:
        acquire_mgi_report(
            raw, root / "data/interim/mgi_evidence", settings["sources"]["annotations"], logger=logger,
        )
        acquire_sources(raw, {"documentation": settings["sources"]["documentation"]}, logger=logger)
    if args.stage != "download":
        from phenotype_network_v0.evaluation.mgi_expansion import prepare, verify

        if args.stage in {"prepare", "all"}:
            prepare(root, args.run_id, settings, logger=logger)
        logger.info("mgi_evidence_verification=%s", verify(root, args.run_id, settings, logger=logger))


if __name__ == "__main__":
    main()
