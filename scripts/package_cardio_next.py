"""Build separately scoped C0 inference or research-result server packages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.io import configure_logger, write_json
from cardio_mechanism_system.next_delivery import package_archive, relative_files, sealed_dependency_files, source_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scope", choices=["inference", "research"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    config = json.loads((root / "configs/cardio_next_inference.json").read_text(encoding="utf-8"))
    implementation = [p for p in source_files(root) if p.parts[len(root.parts)] == "src"]
    files = implementation + [root / name for name in ["configs/cardio_next_inference.json", "scripts/query_cardio_next.py",
        "scripts/package_cardio_next.py", "scripts/verify_cardio_next_package.py", "examples/cardio_integrated_query.json",
        "tests/cardio_system/test_inference_assets.py", "tests/cardio_system/test_next_delivery.py",
        "requirements/cardio_next_cpu_20261124.txt", "CARDIO_NEXT_ENTRY.md", "docs/cardio_next_server_20261124.md",
        "pyproject.toml", "README.md", "AGENTS.md"]]
    files += [root / name for name in config["assets"].values()]
    files += [root / name for name in ("docs/cardio_next_results_20261124.md", "configs/cardio_next_state.json") if (root / name).is_file()]
    hashes = relative_files(root, files)
    external = {}
    if args.scope == "research":
        if not args.manifest:
            parser.error("Research archive requires explicit completed manifests")
        hashes.update(relative_files(root, source_files(root)))
        dependencies = sealed_dependency_files(root, [(p if p.is_absolute() else root / p) for p in args.manifest])
        source_mirrors = {
            "data/processed/cardio_next_evidence/next_evidence_20261124_v1/genetic_source_records.parquet",
            "data/processed/cardio_next_evidence/next_evidence_20261124_v1/genetic_decisions.parquet",
        }
        for name, sha in dependencies.items():
            if name.startswith("data/raw/") or name in source_mirrors:
                external[name] = sha
            else:
                hashes[name] = sha
    output = args.output if args.output.is_absolute() else root / args.output
    receipt = package_archive(root, output, hashes, scope=args.scope, external_requirements=external)
    write_json(output.with_suffix(".receipt.json"), receipt)


if __name__ == "__main__":
    main()
