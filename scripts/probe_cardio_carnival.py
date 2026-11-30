"""Prepare audited real CARNIVAL inputs and report execution qualification."""
from __future__ import annotations

import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.carnival_feasibility import run_feasibility


def main() -> None:
    """Run a CPU-only, bounded resource and real-input qualification."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    summary = run_feasibility(ROOT)
    logging.getLogger(__name__).info("status=%s stop_reasons=%s", summary["status"], summary["stop_reasons"])


if __name__ == "__main__":
    main()
