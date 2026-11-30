"""Freeze complete official Orphadata products, schemas and attribution evidence."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging


def inspect_xml(path: Path) -> dict[str, Any]:
    """Require a closed XML document, its declared disorder count, and unique IDs."""
    seen: set[str] = set()
    root_attributes: dict[str, str] = {}
    declared: int | None = None
    for event, node in ET.iterparse(path, events=("start", "end")):
        if event == "start" and not root_attributes:
            if node.tag != "JDBOR":
                raise ValueError("Unexpected Orphadata XML root")
            root_attributes = dict(node.attrib)
        if event == "start" and node.tag in {"DisorderList", "HPODisorderSetStatusList"}:
            declared = int(node.attrib["count"])
        if event == "end" and node.tag == "Disorder":
            code = node.findtext("OrphaCode") or node.findtext("OrphaNumber")
            if not code or not code.isdecimal() or code in seen:
                raise ValueError("Missing, malformed or duplicate Orpha identity")
            seen.add(code)
            node.clear()
    if declared is None or len(seen) != declared or not seen:
        raise ValueError("Truncated XML or incorrect disorder count")
    return {"root_attributes": root_attributes, "disorders": len(seen),
            "declared_disorders": declared, "closed_document": True}


def download(
    name: str, spec: dict[str, Any], stage: Path, logger: logging.Logger,
) -> tuple[str, dict[str, Any]]:
    """One bounded HTTPS GET; do not retry rate limits or publish partial content."""
    url = spec["url"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {
        "www.orphadata.com", "sciences.orphadata.com",
    }:
        raise ValueError("Only explicit official Orphadata HTTPS hosts are allowed")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required; no dependency installation attempted")
    path = stage / spec["filename"]
    temporary = stage / (spec["filename"] + ".part")
    logger.info("Downloading resource=%s url=%s", name, url)
    result = subprocess.run([
        curl, "--location", "--proto", "=https", "--proto-redir", "=https",
        "--silent", "--show-error", "--fail-with-body", "--compressed",
        "--connect-timeout", "20", "--max-time", "600",
        "--max-filesize", str(spec["max_bytes"]), "--output", str(temporary),
        "--dump-header", str(stage / (name + ".headers.txt")),
        "--write-out", "%{json}", url,
    ], capture_output=True, timeout=615, check=False)
    try:
        metadata = json.loads(result.stdout)
    except ValueError:
        metadata = {}
    evidence = {
        "url": url, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "http_status": metadata.get("http_code"), "curl_exit_code": result.returncode,
        "effective_url": metadata.get("url_effective"), "bytes": metadata.get("size_download"),
        "content_type": metadata.get("content_type"),
        "error": result.stderr.decode("utf-8", errors="replace")[:2000],
    }
    with (stage / (name + ".response.json")).open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2)
    if result.returncode or metadata.get("http_code") != 200:
        raise RuntimeError(f"Incomplete {name}; retained interim only: {evidence}")
    if not temporary.is_file() or not 0 < temporary.stat().st_size <= spec["max_bytes"]:
        raise ValueError("Empty or oversized source")
    if path.suffix == ".xml":
        evidence["xml"] = inspect_xml(temporary)
    elif path.suffix == ".xsd":
        if ET.parse(temporary).getroot().tag != "{http://www.w3.org/2001/XMLSchema}schema":
            raise ValueError("Unexpected XSD document")
    elif path.suffix == ".html":
        text = temporary.read_text(encoding="utf-8").lower()
        if "creativecommons.org/licenses/by/4.0" not in text:
            raise ValueError("Current official page does not confirm expected CC BY 4.0")
        evidence["license"] = "CC BY 4.0"
    temporary.rename(path)
    evidence["resource"] = source_fingerprint(path)
    logger.info("Validated resource=%s bytes=%d", name, path.stat().st_size)
    return name, evidence


def fetch(config: dict[str, Any], logger: logging.Logger) -> dict[str, Any]:
    """Stage every resource, validate both products, then publish raw exclusively."""
    settings = config["orphadata_audit"]
    raw = Path(settings["raw_dir"])
    if raw.exists():
        raise FileExistsError(f"Raw snapshot already exists: {raw}")
    stage = Path(settings["interim_dir"]) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stage.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(download, name, spec, stage, logger)
                   for name, spec in settings["sources"].items()]
        resources = dict(future.result() for future in futures)
    roots = [resources[name]["xml"]["root_attributes"] for name in ("phenotypes", "genes")]
    if roots[0].get("date", "")[:10] != roots[1].get("date", "")[:10]:
        raise ValueError("Orphadata products have different release dates")
    manifest = {
        "resources": resources, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "attribution": "Orphadata / Orphanet, INSERM; CC BY 4.0",
        "checksum_policy": "Local SHA256, not an official publisher checksum",
        "schema_policy": "XML closure/count/identity validation; stale XSD not full validation",
        "release_date_is_not_retrieval_date": True,
    }
    raw.mkdir(parents=True, exist_ok=False)
    for name, entry in resources.items():
        source = stage / settings["sources"][name]["filename"]
        with source.open("rb") as inp, (raw / source.name).open("xb") as out:
            shutil.copyfileobj(inp, out)
        if source_fingerprint(raw / source.name) != entry["resource"]:
            raise ValueError("Published resource checksum differs")
        for suffix in (".headers.txt", ".response.json"):
            shutil.copyfile(stage / (name + suffix), raw / (name + suffix))
    with (raw / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    logger.info("Published complete immutable Orphadata snapshot: %s", raw)
    return manifest


def main() -> None:
    """Fetch using a dedicated portable configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/orphadata_audit.yaml"))
    args = parser.parse_args()
    fetch(load_config(args.config), configure_logging(logger_name=__name__))


if __name__ == "__main__":
    main()
