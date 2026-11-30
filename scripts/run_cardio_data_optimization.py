"""Run or resume the bounded public-data optimization on a local CPU or server."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.data_optimization_cycle import DataOptimizationCycle


def main() -> None:
    """Resolve versioned configuration relative to the repository, independent of cwd."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_data_optimization.json"))
    parser.add_argument("--stage", choices=["all", "acquire", "D0", "D1", "D2", "D3", "D4", "D5", "D6", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    cycle = DataOptimizationCycle(ROOT, args.config if args.config.is_absolute() else ROOT / args.config)
    if args.stage == "verify":
        cycle.verify()
        return
    if (cycle.out / "completion_manifest.json").exists():
        cycle.verify()
        return
    cycle.acquire()
    stages = {"D0": cycle.inventory, "D1": cycle.context, "D2": cycle.program_function, "D3": cycle.genetics}
    if hasattr(cycle, "vessel"):
        stages.update({"D4": cycle.vessel, "D5": cycle.validation, "D6": cycle.deliver})
    if args.stage == "acquire":
        return
    for name, function in stages.items():
        function()
        if args.stage == name:
            return
    if args.stage == "all" and hasattr(cycle, "seal"):
        cycle.seal()


if __name__ == "__main__":
    main()
