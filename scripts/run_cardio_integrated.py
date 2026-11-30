"""Complete or verify the old-core/new-contract integration on CPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.integrated_cycle import IntegratedCycle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_integrated.json"))
    parser.add_argument("--stage", choices=["all","prepare","calibrate","candidates","nulls","stability","explain","evaluate","report","test","verify"], default="all")
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger()
    root = args.root.resolve()
    config = args.config if args.config.is_absolute() else root / args.config
    with threadpool_limits(limits=1):
        IntegratedCycle(root, config).run(args.stage)
    if args.package:
        subprocess.run([sys.executable,str(root / "scripts/package_cardio_integrated.py"),"--root",str(root)],check=True)


if __name__ == "__main__":
    main()
