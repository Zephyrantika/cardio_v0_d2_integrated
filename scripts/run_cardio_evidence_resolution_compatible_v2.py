"""Resume the frozen comparison with audited None/NaN rank compatibility."""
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
from cardio_mechanism_system.evidence_resolution_transfer_compatibility_v2 import V2CompatibleEvidenceResolutionRanking
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_evidence_resolution_ranking.json"))
    parser.add_argument("--stage", default="all", choices=("all", "retrospective", "report", "verify"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python3.11 required")
    configure_logger(); root = args.root.resolve()
    with threadpool_limits(limits=1):
        V2CompatibleEvidenceResolutionRanking(root, args.config if args.config.is_absolute() else root/args.config).run(args.stage)


if __name__ == "__main__":
    main()
