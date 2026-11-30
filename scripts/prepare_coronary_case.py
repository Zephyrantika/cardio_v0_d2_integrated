"""Build a review-only coronary phenotype/evidence packet without installation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardio_mechanism_system.case_packet import prepare_coronary_case_packet
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    """Resolve portable case inputs and prepare an immutable new run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/coronary_case_packet.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--data-root", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--fetch-sources", action="store_true", help="Fetch DOI/PMID metadata only")
    sources.add_argument("--source-cache", type=Path, help="Reuse saved metadata without network")
    args = parser.parse_args()
    try:
        prepare_coronary_case_packet(
            args.config, run_id=args.run_id, fold=args.fold, data_root=args.data_root,
            fetch_sources=args.fetch_sources, source_cache=args.source_cache,
        )
    except (ValueError, OSError, KeyError) as error:
        configure_logger().error("coronary_case_failed error=%s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
