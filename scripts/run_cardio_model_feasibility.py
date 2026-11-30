"""Run bounded PINNACLE/CARNIVAL input gates and verify their sealed evidence."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.model_feasibility import assess, project_path, read_config, run_full_tests, seal, verify


def main() -> None:
    """Keep the project location independent of the invoking working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", default="configs/cardio_model_feasibility.json")
    parser.add_argument("--stage", choices=("all", "assess", "test", "seal", "verify"), default="all")
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    config = project_path(root, args.config)
    c = read_config(root, config)
    manifest = project_path(root, c["output"]) / "completion_manifest.json"
    if args.stage == "all" and manifest.exists():
        verify(root, manifest)
        return
    if args.stage in {"all", "assess"}:
        assess(root, config, run_branches=args.stage == "all")
        if args.stage == "all":
            tests = project_path(root, c["output"]) / "tests/full_suite_receipt.json"
            if not tests.exists() and run_full_tests(root, config):
                raise SystemExit(1)
            seal(root, config)
    elif args.stage == "seal":
        seal(root, config)
    elif args.stage == "test":
        raise SystemExit(run_full_tests(root, config))
    else:
        verify(root, manifest)


if __name__ == "__main__":
    main()
