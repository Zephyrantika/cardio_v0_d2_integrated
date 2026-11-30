"""Default system query: official all-source HiPhive plus independent C0."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.inference_assets import InferenceAssets, write_rejected_input
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.primary_ranking import load_primary_config, managed_hiphive, write_primary_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_primary_ranking.json"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, default=os.environ.get("CARDIO_EXOMISER_HOME"))
    parser.add_argument("--java", type=Path)
    parser.add_argument("--port", type=int, help="Use another unused loopback port")
    args = parser.parse_args()
    configure_logger()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    if args.resource_root is None:
        parser.error("Set CARDIO_EXOMISER_HOME or --resource-root to the local official resource directory")
    root = args.root.resolve()
    output = args.output.resolve()
    if output.is_relative_to((root / "data/raw").resolve()):
        parser.error("Output cannot be inside data/raw")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Output must be new or empty")
    try:
        text = args.input.read_text(encoding="utf-8")
        try:
            records = json.loads(text)
        except json.JSONDecodeError:
            write_rejected_input(root, args.input, output, text, "malformed_JSON")
            raise ValueError("Malformed JSON; original input saved") from None
        if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
            write_rejected_input(root, args.input, output, text, "expected_list_of_records")
            raise ValueError("Expected JSON list of phenotype records")
        config = load_primary_config(root, args.config)
        if args.port is not None:
            config["service"]["port"] = args.port
        with threadpool_limits(limits=1):
            assets = InferenceAssets.load(root, Path(config["c0_config"]))
            with managed_hiphive(config, args.resource_root, output.parent / (output.name + "_service"), java=args.java) as service:
                write_primary_query(assets, records, args.input, output, service)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError, OSError) as error:
        logging.getLogger(__name__).error("primary_query_failed reason=%s", error)
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
