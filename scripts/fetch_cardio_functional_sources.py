"""Freeze a bounded assay protocol before acquiring gene-level outcome tables."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from urllib.parse import urlencode

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def acquire(path: Path, url: str) -> dict:
    """Preserve raw bytes and acquisition provenance; refuse any overwrite."""
    if path.exists():
        receipt = path.with_suffix(path.suffix + ".receipt.json")
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old["sha256"] != file_hash(path):
            raise ValueError("Raw data hash mismatch: " + str(path))
        return old
    # A total transfer deadline also bounds slowly streamed publisher redirects.
    with tempfile.TemporaryDirectory(prefix="cardio_functional_") as temporary:
        staged = Path(temporary) / "download"
        transfer = subprocess.run(["curl.exe", "--fail", "--location", "--silent",
            "--show-error", "--max-time", "180", "--connect-timeout", "12",
            "--write-out", "%{json}", "--output", str(staged), url],
            capture_output=True, text=True, timeout=190)
        if transfer.returncode:
            raise RuntimeError("Bounded public download failed: " + transfer.stderr[-800:])
        metadata = json.loads(transfer.stdout)
        content, final, status = staged.read_bytes(), metadata["url_effective"], metadata["http_code"]
    with path.open("xb") as stream:
        stream.write(content)
    receipt = {"url": url, "final_url": final, "http_status": status,
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "bytes": len(content), "sha256": file_hash(path)}
    write_json(path.with_suffix(path.suffix + ".receipt.json"), receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_functional_validation.yaml")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw, out = ROOT / config["raw"], ROOT / config["output"]
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / "protocol.json"
    if not protocol.exists():
        write_json(protocol, {"created_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config, "config_sha256": file_hash(args.config),
            "frozen_rankings": {name: {"path": path, "sha256": file_hash(ROOT / path)}
                                for name, path in config["rankings"].items()},
            "title_abstract_and_methods_exposed_before_protocol": True,
            "new_gene_outcome_tables_read_before_protocol": False,
            "previous_CAD_and_vascular_assay_results_exposed": True,
            "prospectively_blinded_test": False,
            "scope": "bounded_two_study_functional_endpoint_check_not_systematic_review",
            "discovery_queries": [
                "genome wide CRISPR screen hepatocyte apolipoprotein B secretion lipid 2025 2026",
                "genome-wide CRISPR screen LDL uptake 2024 2025 2026 hepatocytes supplementary data"],
            "academic_MCP_tools": "unavailable_used_primary_EuropePMC_Crossref_publisher_interfaces",
            "failed_routes": ["PMC browser recaptcha; not bypassed", "Nature browser identity redirect",
                "EuropePMC LDL fullTextXML SSL unexpected EOF; publisher OA fallback"],
            "clinical_patient_data": False, "independent_CAD_gene_labels": 0})
    frozen = json.loads(protocol.read_text(encoding="utf-8"))
    if frozen["config_sha256"] != file_hash(args.config):
        raise ValueError("Configuration changed after protocol freeze")
    for item in frozen["frozen_rankings"].values():
        if file_hash(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Prediction changed after protocol freeze")
    if args.freeze_only:
        configure_logger().info("stage=functional_protocol status=frozen")
        return
    for source in config["sources"]:
        query = urlencode({"query": "DOI:" + source["doi"], "format": "json"})
        acquire(raw / (source["key"] + "_metadata.json"),
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + query)
    acquire(raw / "neutral_lipid_fulltext.xml",
            "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13061601/fullTextXML")
    acquire(raw / "neutral_lipid_crossref.json",
            "https://api.crossref.org/works/10.1038/s41586-025-10064-4")
    # Filename comes directly from the archived open-access article XML.
    tree = ET.parse(raw / "neutral_lipid_fulltext.xml")
    attachment = config["sources"][0]["primary_attachment"]
    refs = [m.attrib.get("{http://www.w3.org/1999/xlink}href")
            for m in tree.findall(".//supplementary-material/media")]
    if attachment not in refs:
        raise ValueError("Attachment not present in article XML")
    url = ("https://media.springernature.com/original/springer-static/esm/"
           "art%3A10.1038%2Fs41586-025-10064-4/MediaObjects/" + attachment)
    acquire(raw / "neutral_lipid_primary.xlsx", url)
    # Archive official publisher HTML to derive the exact supporting table links.
    acquire(raw / "ldl_publisher.html",
            "https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1009285")
    from html import unescape
    from urllib.parse import urljoin
    for number in (1, 2):
        # Supporting figure numbers and supporting table numbers have different
        # attachment suffixes. Resolve the visible table label, never infer it.
        matches = re.findall(r'<a[^>]+href="([^"]+)"[^>]*>S' + str(number) +
                             r' Table[.]\s*</a>',
                             (raw / "ldl_publisher.html").read_text(encoding="utf-8"))
        if len(matches) != 1:
            raise ValueError("Cannot uniquely resolve publisher table label")
        path = raw / f"ldl_primary_table_S{number}.xlsx"
        acquire(path, urljoin("https://journals.plos.org/plosgenetics/article", unescape(matches[0])))
        import zipfile
        if not zipfile.is_zipfile(path):
            raise ValueError("Publisher table response is not an XLSX workbook")
    configure_logger().info("stage=functional_sources status=acquired")


if __name__ == "__main__":
    main()
