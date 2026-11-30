"""Run fixed graph-weight/noise diagnostics or verify the completed run."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from cardio_mechanism_system.graph_audit_cycle import GraphAuditCycle


def main() -> None:
    """Use repository-relative data paths from any caller working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_graph_audit.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "prepare", "predict", "evaluate", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    GraphAuditCycle(ROOT, args.config if args.config.is_absolute() else ROOT/args.config).run(args.stage)


if __name__=="__main__":
    main()
