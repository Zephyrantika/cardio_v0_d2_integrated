"""Trace a frozen case's official HiPhive evidence without changing its graph."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardio_mechanism_system.evidence_trace import run_trace


def main() -> None:
    """Use explicit portable roots and a new non-overwriting run identifier."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=root)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--hiphive-store", type=Path, required=True)
    parser.add_argument("--knowledge-run-id", default="hiphive_knowledge_20261020")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run_trace(
        args.data_root, args.comparison_dir, args.hiphive_store, args.knowledge_run_id,
        args.output_root or args.data_root / "outputs/cases/evidence_tracing", args.run_id,
    )


if __name__ == "__main__":
    main()
