"""Run or verify the node-calibrated mechanism experiment on CPU."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent/"Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT/"src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger, write_json
from cardio_mechanism_system.node_calibrated_modules import NodeCalibratedCycle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_node_calibrated_modules.json"))
    parser.add_argument("--stage", default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger()
    root = args.root.resolve()
    config = args.config if args.config.is_absolute() else root/args.config
    began = time.perf_counter()
    with threadpool_limits(limits=1):
        cycle = NodeCalibratedCycle(root, config)
        cycle.run(args.stage)
    logging.getLogger(__name__).info("node_calibrated_cycle_complete stage=%s seconds=%.3f", args.stage, time.perf_counter()-began)


if __name__ == "__main__":
    main()
