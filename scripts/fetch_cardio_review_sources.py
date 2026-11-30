"""Acquire a bounded set of public source records with immutable receipts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def acquire_one(task: tuple[Path, str]) -> dict:
    """Fetch one public file, recording errors and preserving existing raw files."""
    destination, url = task
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_suffix(destination.suffix + ".part")
    command = ["curl.exe", "-sS", "-L", "--fail", "--max-time", "45",
               "--connect-timeout", "12", url, "-o", str(temporary)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=55)
    receipt = {"file": str(destination), "url": url,
               "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
               "returncode": result.returncode, "error": result.stderr[-1000:]}
    if result.returncode == 0 and temporary.exists() and temporary.stat().st_size:
        temporary.rename(destination)
        receipt.update(status="downloaded", bytes=destination.stat().st_size,
                       sha256=file_hash(destination))
    else:
        if temporary.exists():
            temporary.rename(destination.with_suffix(destination.suffix + ".failed"))
        receipt["status"] = "failed_no_evidence_extracted"
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_evidence_review.yaml")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw, out = ROOT / settings["raw"], ROOT / settings["output"]
    raw.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    frozen = ROOT / settings["fusion_run"] / "completion_manifest.json"
    write_json(out / "protocol.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "configuration": settings,
        "config_sha256": file_hash(args.config), "fusion_completion_sha256": file_hash(frozen),
        "predictions_preexist": True, "prior_labels_exposed": True,
        "candidate_specific_literature_selection": False,
        "literature_search_scope": "bounded_three_source_screen_not_systematic_review",
        "literature_discovered_before_protocol": True,
        "new_blind_test": False, "patient_data": False})
    tasks = []
    for source in settings["sources"]:
        key = source["key"]
        query = urlencode({"query": "DOI:" + source["doi"], "format": "json", "resultType": "core"})
        tasks += [(raw / (key + "_metadata.json"),
                   "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + query),
                  (raw / (key + ".xml"),
                   "https://www.ebi.ac.uk/europepmc/webservices/rest/" + source["pmcid"] + "/fullTextXML")]
        if source.get("table_url"):
            tasks.append((raw / (key + ".xlsx"), source["table_url"]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(acquire_one, tasks))
    write_json(raw / "acquisition_receipts.json", {"receipts": receipts,
        "failed_previous_routes": ["Nature idp redirect via web", "EuropePMC endothelial manuscript XML HTTP500/SSL EOF"],
        "institutional_authentication_used": False})
    configure_logger().info("stage=review_sources total=%s downloaded=%s", len(receipts),
                            sum(r["status"] == "downloaded" for r in receipts))


if __name__ == "__main__":
    main()
