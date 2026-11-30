"""Run the fixed-score C0-affinity module comparison on CPU."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent/"Library/bin")+os.pathsep+os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT/"src"))
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.affinity_modules import AffinityModulesCycle
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_affinity_modules.json"))
    parser.add_argument("--stage", default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger(); root = args.root.resolve()
    began = time.perf_counter()
    with threadpool_limits(limits=1):
        cycle = AffinityModulesCycle(root, args.config if args.config.is_absolute() else root/args.config)
        cycle.run(args.stage)
    logging.getLogger(__name__).info("affinity_modules_complete stage=%s seconds=%.3f", args.stage, time.perf_counter()-began)


if __name__ == "__main__":
    main()
