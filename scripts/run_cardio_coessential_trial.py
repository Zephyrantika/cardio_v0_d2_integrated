"""Inspect the official 2021 coessentiality resource without training a model."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.coessential_trial import execute_module_trial, run_probe
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    """Use immutable acquisition receipts and explicit network qualification."""
    logger = configure_logger()
    run_probe(ROOT)
    result = execute_module_trial(ROOT)
    logger.info("stage=coessential_probe status=%s", result["status"])


if __name__ == "__main__":
    main()
