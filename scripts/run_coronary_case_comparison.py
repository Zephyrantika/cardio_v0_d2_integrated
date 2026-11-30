"""Run a frozen, unlabelled research case without installing dependencies."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardio_mechanism_system.case_comparison import run_case_comparison
from cardio_mechanism_system.io import configure_logger, load_settings


def main() -> None:
    """Compare one exact query, preserving all previous runs and raw sources."""
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=base / "configs/cardio_system_v0_2.yaml")
    parser.add_argument("--data-root", type=Path, default=base)
    parser.add_argument("--output-root", type=Path, default=base / "outputs/cases/coronary_comparisons")
    parser.add_argument("--case-packet", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ordinary-top-k", type=int, default=300)
    parser.add_argument("--hiphive-store", type=Path, help="Exactly matching frozen query/candidates; no service required")
    parser.add_argument("--live-hiphive", action="store_true", help="Call a separately managed official local service")
    parser.add_argument("--service-provenance", type=Path)
    parser.add_argument("--resource-verification", type=Path)
    args = parser.parse_args()
    if args.live_hiphive and args.hiphive_store:
        parser.error("Choose live scoring or an existing exact frozen store, not both")
    if not args.live_hiphive and args.hiphive_store is None:
        parser.error("Provide --live-hiphive or an exactly matching --hiphive-store")
    config = load_settings(
        args.config, data_root=args.data_root, output_root=args.output_root, hiphive_store=args.hiphive_store,
    )
    run_case_comparison(
        config, args.case_packet, run_id=args.run_id, top_k=args.ordinary_top_k,
        live_service=args.live_hiphive, service_provenance=args.service_provenance,
        resource_verification=args.resource_verification,
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        configure_logger().error("case_comparison_failed error=%s", error)
        raise SystemExit(1) from error
