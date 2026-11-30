"""Run the frozen, CPU-only public expression-context effect comparison."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle


def main() -> None:
    """Resolve paths from the repository and resume only hash-verified stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_context_effect.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "predictions", "evaluate", "decision",
        "supplement", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT / args.config
    ContextEffectCycle(ROOT, config).run(args.stage)


if __name__ == "__main__":
    main()
