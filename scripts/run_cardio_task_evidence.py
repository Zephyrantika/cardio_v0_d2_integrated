"""Run the task-evidence factorial experiment or verify a completed run."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from cardio_mechanism_system.task_evidence_cycle import TaskEvidenceCycle


def main() -> None:
    """Resolve every data path from the repository, independent of caller cwd."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_task_evidence.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "prepare", "predict", "evaluate", "decision", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT/args.config
    TaskEvidenceCycle(ROOT, config).run(args.stage)


if __name__ == "__main__":
    main()
