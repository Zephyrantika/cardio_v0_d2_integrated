"""Acquire only bibliographic metadata and OA methods before assay-table freeze."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

from fetch_cardio_functional_sources import acquire
from cardio_mechanism_system.io import configure_logger, write_json

ROOT = Path(__file__).resolve().parents[1]
RUN = "new_sources_20261027_v1"


def main() -> None:
    """Preserve two candidate studies, methods, and attachment metadata."""
    raw = ROOT / "data/raw/cardio_new_sources" / RUN
    out = ROOT / "outputs/cardio_new_sources" / RUN
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for key, doi in [("cholesterol", "10.1186/s13059-025-03531-8"),
                     ("lpa", "10.1016/j.atherosclerosis.2025.119174")]:
        acquire(raw / f"{key}_metadata.json",
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" +
                urlencode({"query": "DOI:" + doi, "format": "json"}))
        data = json.loads((raw / f"{key}_metadata.json").read_text(encoding="utf-8"))
        matches = [r for r in data["resultList"]["result"] if r.get("doi", "").lower() == doi]
        record = next(r for r in matches if r.get("pmcid"))
        fulltext = raw / f"{key}_fulltext.xml"
        access_note = "published_OA_fulltext"
        if key == "lpa" and (raw / "lpa_preprint_fulltext.xml").exists() and not fulltext.exists():
            # The earlier HTTP500 is recorded in protocol.json; do not endlessly retry it.
            fulltext = raw / "lpa_preprint_fulltext.xml"
            access_note = "preprint_only_published_API_HTTP500_do_not_assume_identical_versions"
        else:
            acquire(fulltext, "https://www.ebi.ac.uk/europepmc/webservices/rest/" +
                    record["pmcid"] + "/fullTextXML")
        root = ET.parse(fulltext).getroot()
        supplements = [{"id": n.get("id"), "text": " ".join(n.itertext()),
                        "hrefs": [e.get("{http://www.w3.org/1999/xlink}href")
                                  for e in n.iter() if e.get("{http://www.w3.org/1999/xlink}href")]}
                       for n in root.findall(".//supplementary-material")]
        records.append({"key": key, "doi": doi, "metadata": record, "supplements": supplements,
                        "access_note": access_note})
        configure_logger().info("stage=new_source_metadata source=%s status=acquired", key)
    write_json(out / "candidate_metadata_and_attachments.json", records)


if __name__ == "__main__":
    main()
