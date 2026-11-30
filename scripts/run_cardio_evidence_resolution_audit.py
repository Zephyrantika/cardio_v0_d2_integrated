"""Run the complete frozen positive-evidence audit on CPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.evidence_resolution_audit import EvidenceResolutionAudit
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_evidence_resolution_audit.json"))
    parser.add_argument("--stage", choices=("all", "verify"), default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger()
    with threadpool_limits(limits=1):
        root = args.root.resolve()
        cycle = EvidenceResolutionAudit(root, args.config if args.config.is_absolute() else root / args.config)
        cycle.verify() if args.stage == "verify" else cycle.run()


if __name__ == "__main__":
    main()
