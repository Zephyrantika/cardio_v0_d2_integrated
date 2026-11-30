"""Acquire a bounded official NHANES release with immutable provenance."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def acquire(path: Path, url: str, expected_kind: str) -> dict:
    """Validate content and preserve successful downloads without overwriting raw."""
    receipt_path = path.with_suffix(path.suffix + ".receipt.json")
    if path.exists():
        old = json.loads(receipt_path.read_text(encoding="utf-8"))
        if file_hash(path) != old["sha256"]:
            raise ValueError("Raw bytes changed: " + str(path))
        return old
    with tempfile.TemporaryDirectory(prefix="nhanes_public_") as temporary:
        staged = Path(temporary) / "response"
        process = subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error",
            "--max-time", "90", "--connect-timeout", "12", "--retry", "1",
            "--write-out", "%{json}", "--output", str(staged), url],
            capture_output=True, text=True, timeout=195)
        if process.returncode:
            return {"status": "failed", "url": url, "error": process.stderr[-1200:]}
        metadata = json.loads(process.stdout)
        content = staged.read_bytes()
    valid = content.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!") if expected_kind == "xpt" else b"<html" in content[:3000].lower() or b"<!doctype html" in content[:3000].lower()
    if not valid:
        return {"status": "failed_content_validation", "url": url,
            "http_code": metadata["http_code"], "bytes": len(content),
            "response_type": metadata.get("content_type", ""), "expected_kind": expected_kind}
    with path.open("xb") as stream:
        stream.write(content)
    result = {"status": "downloaded", "url": url, "final_url": metadata["url_effective"],
        "http_code": metadata["http_code"], "content_type": metadata.get("content_type", ""),
        "acquired_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(content),
        "sha256": file_hash(path), "expected_kind": expected_kind}
    write_json(receipt_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/nhanes_feasibility.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw, out = ROOT / config["raw"], ROOT / config["output"]
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if not protocol_path.exists():
        write_json(protocol_path, {"created_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config, "config_sha256": file_hash(args.config),
            "documentation_seen_before_freeze": True, "individual_records_seen_before_freeze": False,
            "scope": "bounded_public_population_data_feasibility_audit",
            "model_training": False, "disease_prediction": False, "clinical_calibration_approved": False,
            "new_blind_algorithm_validation": False,
            "historical_ranking_sha256": file_hash(ROOT / "outputs/cardio_fusion/fusion_20261027_v1/primary_ranking.parquet")})
    if json.loads(protocol_path.read_text(encoding="utf-8"))["config_sha256"] != file_hash(args.config):
        raise ValueError("Configuration changed after audit protocol freeze")
    tasks = []
    for cycle in config["cycles"]:
        for component in config["components"]:
            filename = component + "_" + cycle["suffix"]
            base = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle['year']}/DataFiles/"
            for extension, kind in [("htm", "html"), ("xpt", "xpt")]:
                tasks.append((raw / (filename + "." + extension), base + filename + "." + extension, kind))
    receipts = []
    logger = configure_logger()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(acquire, *task) for task in tasks]
        for task, future in zip(tasks, futures):
            try:
                result = future.result()
            except Exception as error:
                result = {"status": "failed", "url": task[1], "error": repr(error)}
            receipts.append({"file": task[0].name, **result})
            logger.info("stage=nhanes_acquisition file=%s status=%s", task[0].name, result["status"])
    # Failed attempts are append-only receipts; retries retain all successful files.
    receipt_file = raw / ("acquisition_attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    write_json(receipt_file, {"files": receipts, "official_release_only": True,
        "institutional_login_used": False, "institutional_or_individual_data_requested": False})
    failed = [r for r in receipts if r["status"] != "downloaded"]
    if failed:
        raise RuntimeError(f"Public source acquisition incomplete: {len(failed)}/{len(tasks)}; see {receipt_file}")
    logger.info("stage=nhanes_acquisition status=complete files=%s", len(receipts))


if __name__ == "__main__":
    main()
