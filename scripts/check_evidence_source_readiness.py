"""Bounded official-source/schema probes; never publish raw or build graph inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

from phenotype_network_v0.logging_utils import configure_logging


def probe(url: str, *, prefix: bool = False) -> tuple[dict[str, Any], bytes]:
    """One bounded GET, normal certificate validation, no retries/429 bypass."""
    host = urlparse(url).hostname or ""
    if urlparse(url).scheme != "https" or not (
        host == "www.ebi.ac.uk" or host == "orphadata.com" or host.endswith(".orphadata.com")
    ):
        raise ValueError("Only explicit official HTTPS endpoints are permitted")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl required for this read-only source probe")
    command = [
        curl, "--location", "--proto", "=https", "--proto-redir", "=https",
        "--silent", "--show-error", "--fail-with-body", "--connect-timeout", "8",
        "--max-time", "25", "--max-filesize", "2097152",
        "--write-out", "\n%{json}", "--header", "Accept: */*",
    ]
    if prefix:
        command += ["--range", "0-65535"]
    command.append(url)
    result = subprocess.run(command, capture_output=True, timeout=35, check=False)
    body, _, trailer = result.stdout.rpartition(b"\n")
    try:
        metadata = json.loads(trailer)
    except (ValueError, UnicodeError):
        body, metadata = result.stdout, {}
    complete = result.returncode == 0 and metadata.get("http_code") == 200 and not prefix
    status = {
        "url": url, "effective_url": metadata.get("url_effective"),
        "http_status": metadata.get("http_code"), "curl_exit_code": result.returncode,
        "observed_bytes": len(body), "observed_sha256": hashlib.sha256(body).hexdigest(),
        "content_type": metadata.get("content_type"), "complete_resource": complete,
        "request_kind": "bounded_schema_prefix_not_full_snapshot" if prefix else "bounded_document",
        "error": result.stderr.decode("utf-8", errors="replace")[:1000],
        "headers_file_or_raw_data_published": False,
    }
    return status, body


def inspect_schema(data: bytes, kind: str) -> dict[str, Any]:
    """Report observed fields only; incomplete XML is explicitly a prefix sample."""
    text = data.decode("utf-8-sig", errors="replace")
    if kind == "csv":
        records = list(csv.reader(io.StringIO(text)))
        if not records or len(records[0]) < 3:
            return {"schema_observed": False}
        rows = list(csv.DictReader(io.StringIO(text)))
        return {
            "schema_observed": True, "columns": records[0],
            "observed_data_rows": len(records) - 1,
            "rows_with_wrong_column_count": sum(len(row) != len(records[0]) for row in records[1:]),
            "confidence_counts": dict(Counter(row.get("confidence", "") for row in rows)),
            "identifier_field_examples": {
                column: next((row[column][:200] for row in rows if row.get(column)), None)
                for column in ("g2p id", "hgnc id", "disease MONDO", "disease mim",
                               "allelic requirement", "phenotypes")
                if column in records[0]
            },
        }
    if kind == "xsd":
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            return {"schema_observed": False, "reason": "not_complete_valid_xsd"}
        return {
            "schema_observed": True,
            "named_fields": sorted({node.attrib["name"] for node in root.iter() if "name" in node.attrib}),
        }
    if kind == "xml":
        if "<JDBOR" not in text or "<Disorder" not in text:
            return {"schema_observed": False}
        return {
            "schema_observed": True,
            "observed_tags": sorted(set(re.findall(r"<([A-Za-z][A-Za-z0-9_]*)[\s>]", text))),
            "root_attributes": re.findall(r"<JDBOR[^>]*>", text)[:1],
            "sample_hpo_ids": list(dict.fromkeys(re.findall(r"HP:\d{7}", text)))[:5],
            "not_a_complete_download_or_record_count": True,
        }
    return {"schema_observed": False}


def main() -> None:
    """Save only availability/field metadata, never source rows in training trees."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", choices=("all", "orphadata_gene_schema", "g2p_fields"), default="all")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    root = Path(__file__).resolve().parents[1]
    if not output.is_relative_to(root / "outputs" / "evidence_source_readiness"):
        raise ValueError("Use a new directory under outputs/evidence_source_readiness")
    if output.exists():
        raise FileExistsError("Refusing to overwrite previous readiness checks")
    logger = configure_logging(logger_name=__name__)
    output.mkdir(parents=True)
    resources = [
        ("g2p_panels", "https://www.ebi.ac.uk/gene2phenotype/api/panels/", "json", False),
        ("g2p_cardiac_csv", "https://www.ebi.ac.uk/gene2phenotype/api/panel/Cardiac/download/", "csv", False),
        ("orphadata_phenotype_page", "https://sciences.orphadata.com/phenotypes/", "html", False),
        ("orphadata_gene_page", "https://sciences.orphadata.com/genes/", "html", False),
        ("orphadata_phenotype_xsd", "https://www.orphadata.com/xsd-jpg/Product4_HPO_2020_full_v3.xsd", "xsd", False),
        ("orphadata_hpo_xml_sample", "https://www.orphadata.com/data/xml/en_product4.xml", "xml", True),
        ("orphadata_gene_xsd", "https://www.orphadata.com/xsd-jpg/product6_2020_v2_evo.xsd", "xsd", False),
        ("orphadata_gene_xml_sample", "https://www.orphadata.com/data/xml/en_product6.xml", "xml", True),
    ]
    if args.source == "orphadata_gene_schema":
        resources = [item for item in resources if item[0] in ("orphadata_gene_xsd", "orphadata_gene_xml_sample")]
    elif args.source == "g2p_fields":
        resources = [item for item in resources if item[0] == "g2p_cardiac_csv"]
    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "availability_and_schema_only", "raw_published": False,
        "training_data_or_graphs_modified": False, "resources": {},
        "license_policy": "No ingestion or redistribution until source-specific terms are checked.",
        "independence_policy": "A different database is not automatically independent validation.",
    }
    for name, url, kind, prefix in resources:
        try:
            status, body = probe(url, prefix=prefix)
            status["schema"] = inspect_schema(body, kind)
            if kind == "json" and status["complete_resource"]:
                status["observed_response"] = json.loads(body)
            if kind == "html":
                links = re.findall(r"""href=["']([^"']+)""", body.decode("utf-8", errors="replace"))
                status["relevant_links"] = sorted({
                    unescape(link) for link in links
                    if any(token in link.lower() for token in (
                        "product4", "product6", "creativecommons", "licen", "genotype", "gene-association",
                    ))
                })
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            status = {"url": url, "complete_resource": False, "error": str(error)}
        report["resources"][name] = status
        with (output / f"{name}.json").open("x", encoding="utf-8") as stream:
            json.dump(status, stream, indent=2, sort_keys=True)
            stream.write("\n")
        logger.info("source=%s http=%s bytes=%s complete=%s", name, status.get("http_status"),
                    status.get("observed_bytes"), status["complete_resource"])
    with (output / "readiness.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
