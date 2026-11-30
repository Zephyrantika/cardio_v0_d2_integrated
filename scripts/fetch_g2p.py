"""Freeze complete official G2P Cardiac data and contemporaneous licence evidence."""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.g2p import read_cardiac
from phenotype_network_v0.logging_utils import configure_logging


def download(name: str, spec: dict[str, Any], stage: Path) -> dict[str, Any]:
    """One bounded official HTTPS request; incomplete data remain interim only."""
    url = spec["url"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "www.ebi.ac.uk":
        raise ValueError("Only official EBI HTTPS resources allowed")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl unavailable; no installation attempted")
    temporary = stage / (spec["filename"] + ".part")
    result = subprocess.run([
        curl, "--location", "--proto", "=https", "--proto-redir", "=https",
        "--silent", "--show-error", "--fail-with-body", "--compressed",
        "--connect-timeout", "15", "--max-time", "60",
        "--max-filesize", str(spec["max_bytes"]), "--output", str(temporary),
        "--dump-header", str(stage / (name + ".headers.txt")), "--write-out", "%{json}", url,
    ], capture_output=True, timeout=70, check=False)
    try:
        meta = json.loads(result.stdout)
    except ValueError:
        meta = {}
    response = {
        "url": url, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "effective_url": meta.get("url_effective"), "http_status": meta.get("http_code"),
        "curl_exit_code": result.returncode,
        "error": result.stderr.decode("utf-8", errors="replace")[:1500],
    }
    with (stage / (name + ".response.json")).open("x", encoding="utf-8") as stream:
        json.dump(response, stream, indent=2)
    if result.returncode or meta.get("http_code") != 200:
        raise RuntimeError(f"Incomplete G2P resource; retained interim only: {response}")
    if urlparse(meta["url_effective"]).hostname != "www.ebi.ac.uk":
        raise ValueError("Redirect left official EBI host")
    if not 0 < temporary.stat().st_size <= spec["max_bytes"]:
        raise ValueError("Empty or oversized resource")
    path = stage / spec["filename"]
    temporary.rename(path)
    return {**response, "resource": source_fingerprint(path)}


def fetch(config: dict[str, Any], logger: logging.Logger) -> dict[str, Any]:
    """Validate export against panel totals; only then exclusively publish raw."""
    settings = config["g2p_audit"]
    raw = Path(settings["raw_dir"])
    if raw.exists():
        raise FileExistsError("Immutable G2P snapshot already exists")
    stage = Path(settings["interim_dir"]) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stage.mkdir(parents=True, exist_ok=False)
    resources = {}
    for name, spec in settings["sources"].items():
        logger.info("Downloading G2P resource=%s", name)
        resources[name] = download(name, spec, stage)
    site = (stage / settings["sources"]["site"]["filename"]).read_text(encoding="utf-8")
    match = re.search(r'<script[^>]+src="([^"]+\.js)"', site)
    if not match:
        raise ValueError("Cannot identify official site licence bundle")
    resources["license_bundle"] = download("license_bundle", {
        "url": urljoin(settings["sources"]["site"]["url"], match.group(1)),
        "filename": "site_licence_bundle.js", "max_bytes": 10000000,
    }, stage)
    bundle = (stage / "site_licence_bundle.js").read_text(encoding="utf-8")
    phrase = "The G2P dataset is released under"
    pos = bundle.find(phrase)
    if pos < 0 or "Creative Commons Attribution 4.0 (CC BY 4.0)" not in bundle[pos:pos + 400]:
        raise ValueError("Current official site does not confirm dataset CC BY 4.0")
    data, malformed, parsed = read_cardiac(stage / settings["sources"]["cardiac"]["filename"])
    panels = json.loads((stage / settings["sources"]["panels"]["filename"]).read_text())
    panel = next(item for item in panels["results"] if item["name"] == "Cardiac")
    stats = panel["stats"]
    counts = {str(k): int(v) for k, v in data.confidence.value_counts().items()}
    if (len(malformed) or len(data) != stats["total_records"] or counts != stats["by_confidence"]
            or data["hgnc id"].nunique() != stats["total_genes"]
            or data["g2p id"].duplicated().any()):
        raise ValueError("CSV completeness/identity disagrees with official panel metadata")
    manifest = {
        "resources": resources, "panel": panel, "csv": parsed,
        "license": "CC BY 4.0", "license_evidence": bundle[pos:pos + 450],
        "attribution": "Gene2Phenotype (G2P), EMBL-EBI and expert curators",
        "citation": "Official site requests citation of latest G2P publication",
        "checksum_policy": "Local SHA256, not publisher checksum",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "panel_last_updated": panel["last_updated"],
    }
    raw.mkdir(parents=True, exist_ok=False)
    for path in stage.iterdir():
        if path.is_file() and not path.name.endswith(".part"):
            with path.open("rb") as inp, (raw / path.name).open("xb") as out:
                shutil.copyfileobj(inp, out)
            if source_fingerprint(path) != source_fingerprint(raw / path.name):
                raise ValueError("Published checksum mismatch")
    with (raw / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    logger.info("Published G2P snapshot records=%d panel_date=%s", len(data), panel["last_updated"])
    return manifest


def main() -> None:
    """Fetch without overwriting any existing raw resource."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/g2p_audit.yaml"))
    args = parser.parse_args()
    fetch(load_config(args.config), configure_logging(logger_name=__name__))


if __name__ == "__main__":
    main()
