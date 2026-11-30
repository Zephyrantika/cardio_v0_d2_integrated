"""Prepare and audit candidate and cross-species evidence without reading labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.evidence_acquisition import acquire_sources
from phenotype_network_v0.logging_utils import configure_logging

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Acquire frozen public evidence or prepare a new coverage-only experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cross_species_evidence.yaml")
    parser.add_argument("--stage", choices=("download", "prepare", "verify", "all"), default="all")
    parser.add_argument("--run-id", default="cross_species_20261023")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    config = load_config(args.config)
    logger = configure_logging(logger_name=__name__)
    settings = config["cross_species_evidence"]
    for key in ("raw_dir", "mouse_raw_dir"):
        path = Path(settings[key])
        settings[key] = args.data_root.resolve() / path.relative_to(config["project_root"])
    if args.stage in {"download", "all"}:
        acquire_sources(Path(settings["raw_dir"]), settings["sources"], logger=logger)
    if args.stage in {"prepare", "verify", "all"}:
        from phenotype_network_v0.evaluation.cross_species_coverage import prepare, verify

        if args.stage == "verify":
            logger.info("verification=%s", verify(config, args.data_root, args.run_id))
        else:
            prepare(config, args.data_root, args.run_id, logger=logger)


if __name__ == "__main__":
    main()
