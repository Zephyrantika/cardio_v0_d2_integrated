"""Run C0 directly from minimal relocatable inference assets."""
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
from cardio_mechanism_system.inference_assets import InferenceAssets, write_query_result, write_rejected_input
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_next_inference.json"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    configure_logger()
    try:
        original = args.input.read_text(encoding="utf-8")
        try:
            records = json.loads(original)
        except json.JSONDecodeError:
            write_rejected_input(args.root, args.input, args.output, original, "malformed_JSON")
            raise ValueError("Malformed JSON; rejected input preserved in audit") from None
        if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
            write_rejected_input(args.root, args.input, args.output, original, "expected_JSON_list_of_records")
            raise ValueError("Expected a JSON list of phenotype records")
        with threadpool_limits(limits=1):
            assets = InferenceAssets.load(args.root, args.config)
            write_query_result(assets, records, args.input, args.output)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        logging.getLogger("cardio_mechanism_system.next_query").error("query_rejected reason=%s", error)
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
