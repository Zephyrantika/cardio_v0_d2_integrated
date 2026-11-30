"""Resume frozen 2x2 scoring with an audited five-ID scope adapter."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent/"Library/bin")+os.pathsep+os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT/"src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.typed_graph_trial_compatibility import CompatibleTypedGraphTrial


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_typed_graph_trial.json"))
    parser.add_argument("--stage", choices=("freeze", "score", "report", "all", "verify"), default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python3.11 required")
    configure_logger(); root = args.root.resolve()
    config = args.config if args.config.is_absolute() else root/args.config
    if args.stage == "verify":
        CompatibleTypedGraphTrial.verify_run(root, config)
        return
    with threadpool_limits(limits=1):
        CompatibleTypedGraphTrial(root, config).run(args.stage)


if __name__ == "__main__":
    main()
