"""Execute and verify the finite three-branch functional/mechanism study."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.alternative_methods_release import aggregate, load_config, prepare, read_verified_manifest, run_tests, seal
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.model_feasibility import project_path


def main() -> None:
    """Resolve relative assets independently of the caller's working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", default="configs/cardio_alternative_methods.json")
    parser.add_argument("--stage", choices=("all", "prepare", "aggregate", "test", "seal", "verify"), default="all")
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    config = project_path(root, args.config)
    c = load_config(root, config)
    manifest = project_path(root, c["output"]) / "completion_manifest.json"
    if args.stage == "verify" or (args.stage == "all" and manifest.is_file()):
        read_verified_manifest(root, manifest)
    elif args.stage == "prepare":
        prepare(root, config)
    elif args.stage in {"all", "aggregate"}:
        aggregate(root, config, run_branches=args.stage == "all")
        if args.stage == "all":
            receipt = project_path(root, c["output"]) / "tests/full_suite_receipt.json"
            if not receipt.is_file() and run_tests(root, config):
                raise SystemExit(1)
            seal(root, config)
    elif args.stage == "test":
        raise SystemExit(run_tests(root, config))
    else:
        seal(root, config)


if __name__ == "__main__":
    main()
