"""Download a bounded pair of primary-source assay supplements after freeze."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from fetch_cardio_functional_sources import acquire
from freeze_cardio_new_sources import main as check_freeze
from cardio_mechanism_system.io import configure_logger, write_json

ROOT = Path(__file__).resolve().parents[1]
RUN = "new_sources_20261027_v1"


def main() -> None:
    """Acquire exact XML-linked files; retain an explicit failure for each route."""
    check_freeze()
    raw = ROOT / "data/raw/cardio_new_sources" / RUN
    out = ROOT / "outputs/cardio_new_sources" / RUN
    targets = [
        ("cholesterol_screen.xlsx", "https://media.springernature.com/original/springer-static/esm/"
         "art%3A10.1186%2Fs13059-025-03531-8/MediaObjects/13059_2025_3531_MOESM2_ESM.xlsx"),
        ("lpa_preprint_supplements.zip", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11100788/supplementaryFiles"),
    ]
    root = ET.parse(raw / "cholesterol_fulltext.xml")
    if not any(e.get("{http://www.w3.org/1999/xlink}href") == "13059_2025_3531_MOESM2_ESM.xlsx"
               for e in root.findall(".//supplementary-material/media")):
        raise ValueError("Screen supplement not in the archived article")
    records = []
    for filename, url in targets:
        try:
            receipt = acquire(raw / filename, url)
            if not zipfile.is_zipfile(raw / filename):
                raise ValueError("Expected ZIP or XLSX container")
            records.append({"file": filename, "status": "open_access_downloaded", **receipt})
        except Exception as error:
            records.append({"file": filename, "url": url, "status": "failed_after_retry",
                            "error": str(error), "utc": datetime.now(timezone.utc).isoformat()})
        write_json(out / "supplement_acquisition.json", records)
        configure_logger().info("stage=new_source_table file=%s status=%s", filename, records[-1]["status"])


if __name__ == "__main__":
    main()
