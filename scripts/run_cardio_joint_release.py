"""One entry for controls, joint model, dependence checks and optional bundle."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify existing sealed results without recomputing")
    parser.add_argument("--package", action="store_true", help="Create a verified server ZIP after completion")
    args = parser.parse_args()

    def run(script: str, *flags: str) -> None:
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *flags], cwd=ROOT, check=True)

    sealed = ROOT / "outputs/cardio_joint/joint_fused_20261114_v1/completion_manifest.json"
    if args.verify or sealed.exists():
        run("run_cardio_joint_cycle.py", "--stage", "verify")
        run("run_cardio_joint_complete.py", "--stage", "verify")
    else:
        run("run_cardio_joint_cycle.py")
        run("run_cardio_joint_complete.py", "--stage", "candidates")
        run("review_cardio_joint_coupling.py")
        run("run_cardio_joint_complete.py")
    if args.package:
        run("package_cardio_joint.py")


if __name__ == "__main__":
    main()
