"""Run the bounded official PINNACLE resource and exact-context gate."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.pinnacle_frozen_probe import run_probe


def main() -> None:
    """Inspect or verify cached resources without training or changing defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    run_probe(args.project_root)


if __name__ == "__main__":
    main()
