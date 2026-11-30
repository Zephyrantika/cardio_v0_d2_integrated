"""Bounded official MGI range acquisition with strong ETag consistency checks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
from uuid import uuid4

from phenotype_network_v0.data.background_expansion import source_fingerprint


def _json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)


def _headers(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="iso-8859-1").splitlines():
        if line.startswith("HTTP/"):
            result = {}
        elif ":" in line:
            key, value = line.split(":", 1)
            result[key.lower()] = value.strip()
    return result


def validate_range(
    metadata: dict[str, Any], headers: dict[str, str], *, url: str,
    start: int, stop: int, size: int, etag: str, actual_bytes: int,
) -> None:
    """Never accept an ignored range, mixed version or silently truncated chunk."""
    if (metadata.get("http_code") != 206 or metadata.get("url_effective") != url
            or headers.get("content-range") != f"bytes {start}-{stop}/{size}"
            or headers.get("etag") != etag or actual_bytes != stop - start + 1):
        raise ValueError("MGI range identity, status or size mismatch")


def acquire_mgi_report(
    raw: Path, interim: Path, spec: dict[str, Any], *, logger: logging.Logger,
) -> dict[str, Any]:
    """Publish once after complete same-ETag HTTPS acquisition; retain failed attempts."""
    url = spec["url"]
    if (url != "https://www.informatics.jax.org/downloads/reports/MGI_GenePheno.rpt"
            or spec["filename"] != "MGI_GenePheno.rpt"):
        raise ValueError("Only the official MGI phenotype report is allowed")
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / spec["filename"]
    receipt = raw / (spec["filename"] + ".receipt.json")
    if target.exists() or receipt.exists():
        if not target.is_file() or not receipt.is_file():
            raise FileExistsError("Incomplete frozen MGI publication")
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved["specification"] != spec or saved["fingerprint"] != source_fingerprint(target):
            raise ValueError("Frozen MGI data or specification changed")
        return saved
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl unavailable; no installation attempted")
    stage = interim / uuid4().hex
    stage.mkdir(parents=True, exist_ok=False)

    def request(name: str, options: list[str], maximum_bytes: int) -> tuple[Path, dict, dict]:
        destination = stage / name
        headers_path = stage / (name + ".headers")
        child = subprocess.run([
            curl, "-4", "--silent", "--show-error", "--fail", "--proto", "=https",
            "--connect-timeout", "10", "--max-time", "40", "--max-filesize", str(maximum_bytes),
            "--dump-header", str(headers_path), "--output", str(destination),
            "--write-out", "%{json}", *options, url,
        ], capture_output=True, timeout=50, check=False)
        try:
            meta = json.loads(child.stdout)
        except ValueError:
            meta = {}
        _json(stage / (name + ".response.json"), {
            "metadata": meta, "exit_code": child.returncode,
            "stderr": child.stderr.decode("utf-8", errors="replace")[:2000],
        })
        if child.returncode:
            raise OSError(f"MGI request failed; retained attempt: {name}")
        return destination, meta, _headers(headers_path)

    _, head_meta, head = request("head", ["--head"], int(spec["maximum_bytes"]))
    size = int(head.get("content-length", 0))
    etag = head.get("etag", "")
    if (head_meta.get("http_code") != 200 or head_meta.get("url_effective") != url
            or not 0 < size <= int(spec["maximum_bytes"])
            or not re.fullmatch(r'"[^"]+"', etag) or head.get("accept-ranges") != "bytes"):
        raise ValueError("MGI HEAD lacks bounded size, byte ranges or strong ETag")
    chunk_size = 512 * 1024

    def chunk(start: int) -> Path:
        stop = min(start + chunk_size, size) - 1
        for attempt in range(3):
            try:
                path, meta, headers = request(
                    f"range-{start}-{stop}-{attempt}",
                    ["--range", f"{start}-{stop}", "--header", f"If-Match: {etag}"],
                    stop - start + 1,
                )
                validate_range(meta, headers, url=url, start=start, stop=stop, size=size,
                               etag=etag, actual_bytes=path.stat().st_size)
                logger.info("mgi_range_completed start=%d stop=%d", start, stop)
                return path
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                logger.warning("mgi_range_failed start=%d attempt=%d error=%s", start, attempt + 1, exc)
        raise OSError(f"MGI range failed after bounded retries: {start}")

    assembled = stage / "MGI_GenePheno.complete.rpt"
    with ThreadPoolExecutor(max_workers=4) as pool, assembled.open("xb") as stream:
        for path in pool.map(chunk, range(0, size, chunk_size)):
            with path.open("rb") as source:
                shutil.copyfileobj(source, stream)
    # Assert the rolling resource has not changed during transfer.
    _, final_meta, final_head = request("final-head", ["--head"], int(spec["maximum_bytes"]))
    if (final_meta.get("http_code") != 200 or final_meta.get("url_effective") != url
            or final_head.get("etag") != etag
            or final_head.get("content-length") != str(size) or assembled.stat().st_size != size):
        raise ValueError("MGI resource changed during acquisition")
    with assembled.open("rb") as source, target.open("xb") as output:
        shutil.copyfileobj(source, output)
    if source_fingerprint(target)["sha256"] != source_fingerprint(assembled)["sha256"]:
        raise ValueError("Published MGI copy differs")
    saved = {
        "specification": spec, "fingerprint": source_fingerprint(target),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "actual_url": url, "response_headers": head,
        "etag": etag, "expected_bytes": size, "chunk_bytes": chunk_size,
        "completeness": "all_exact_206_ranges_same_strong_ETag_and_final_HEAD",
        "checksum_policy": "local_SHA256_not_publisher_digest",
        "attempt_dir": stage.name,
    }
    _json(receipt, saved)
    logger.info("mgi_source_frozen bytes=%d sha256=%s", size, saved["fingerprint"]["sha256"])
    return saved
