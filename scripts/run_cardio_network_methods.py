"""Run separate NE, GeneMANIA-inspired weights, and PCSF experiments."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
# Conda's Windows BLAS forwarders need the activated Library/bin search path.
# Resolve from this interpreter, never from a developer's machine-specific path.
_library_bin = Path(sys.prefix)/"Library/bin"
if os.name=="nt" and _library_bin.is_dir():
    os.environ["PATH"] = str(_library_bin)+os.pathsep+os.environ.get("PATH", "")

from cardio_mechanism_system.network_methods_cycle import NetworkMethodsCycle


def main() -> None:
    """Resolve all data against the repository, independently of caller cwd."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_network_methods_v3.json"))
    parser.add_argument("--stage", choices=["all", "freeze", "prepare", "predict", "modules", "evaluate", "test", "report", "verify"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    NetworkMethodsCycle(ROOT, args.config if args.config.is_absolute() else ROOT/args.config).run(args.stage)


if __name__=="__main__":
    main()
