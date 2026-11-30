"""Fetch and audit new gene-validity sources without changing frozen graphs."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import subprocess
import http.client
import hashlib
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging


def write_json(path: Path, value: Any) -> None:
    """Write new structured metadata using exclusive creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def official_head(url: str, logger: logging.Logger) -> dict[str, str]:
    """Retry transient HEAD failures without weakening TLS or version checks."""
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": "phenotype-network-v0-gene-validity-audit"},
    )
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return {key.lower(): value for key, value in response.headers.items()}
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                raise
            logger.warning("HEAD retry attempt=%d error=%s", attempt, error)
            if attempt == 3:
                raise
    raise RuntimeError("Unreachable HEAD retry state")


def fetch(config: dict[str, Any], logger: logging.Logger) -> None:
    """Stage bounded official downloads, then publish a never-overwritten snapshot."""
    settings = config["gene_validity_audit"]
    destination = Path(settings["raw_dir"])
    if destination.exists():
        raise FileExistsError(f"Snapshot exists; refusing overwrite: {destination}")
    interim = Path(settings["interim_dir"])
    interim.mkdir(parents=True, exist_ok=True)
    resources: dict[str, Any] = {}
    snapshot = str(settings["snapshot"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", snapshot):
        raise ValueError("Unsafe snapshot name")
    staged = interim / snapshot
    staged.mkdir(exist_ok=True)
    for name, spec in settings["sources"].items():
        try:
            resources[name] = download_cached(name, spec, staged, logger)
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            now = datetime.now(timezone.utc)
            value = error.headers.get("Retry-After", "60").strip()
            try:
                until = (now + timedelta(seconds=int(value)) if value.isdigit()
                         else parsedate_to_datetime(value))
                if until.tzinfo is None:
                    until = until.replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                until = now + timedelta(seconds=60)
            retry = staged / f"{name}.retry-after.json"
            retry.write_text(json.dumps({
                "source_url": spec["url"], "http_status": 429,
                "received_at_utc": now.isoformat(), "retry_after": value,
                "not_before_utc": until.isoformat(),
                "policy": "no automatic request before official Retry-After deadline",
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            raise RuntimeError(f"Official rate limit; resume {name} after {until.isoformat()}") from error
    # All downloads must finish before any raw file is published.
    destination.mkdir(parents=True, exist_ok=False)
    for spec in settings["sources"].values():
        filename = str(spec["filename"])
        with (staged / filename).open("rb") as source, (destination / filename).open("xb") as target:
            shutil.copyfileobj(source, target)
    write_json(destination / "manifest.json", {
        "snapshot": snapshot, "resources": resources,
        "python": platform.python_version(),
        "date_policy": "retrieval date is not evidence availability or an independent temporal split",
    })
    logger.info("Published immutable snapshot=%s", destination)


def download_cached(
    name: str, spec: dict[str, Any], staged: Path, logger: logging.Logger,
) -> dict[str, Any]:
    """Reuse only complete fingerprinted interim files; retry network failures three times."""
    url, filename = str(spec["url"]), str(spec["filename"])
    if not url.startswith("https://") or Path(filename).name != filename:
        raise ValueError("Official HTTPS URL and simple filename required")
    path, metadata = staged / filename, staged / f"{filename}.json"
    if path.exists() and metadata.exists():
        entry = json.loads(metadata.read_text(encoding="utf-8"))
        if entry["source_url"] != url or entry["resource"] != source_fingerprint(path):
            raise ValueError(f"Interim cache identity mismatch: {name}")
        if path.stat().st_size > int(spec["max_bytes"]):
            raise ValueError("Cached source exceeds configured size limit")
        logger.info("Reusing verified interim source=%s bytes=%d", name, path.stat().st_size)
        return entry
    retry = staged / f"{name}.retry-after.json"
    if retry.exists():
        saved = json.loads(retry.read_text(encoding="utf-8"))
        if saved["source_url"] != url:
            raise ValueError("Rate-limit source identity mismatch")
        if datetime.now(timezone.utc) < datetime.fromisoformat(saved["not_before_utc"]):
            raise RuntimeError(f"Respecting official Retry-After until {saved['not_before_utc']}")
    head_headers = official_head(url, logger)
    if head_headers.get("accept-ranges") == "bytes" and head_headers.get("content-length") and head_headers.get("etag"):
        return download_ranges(name, spec, staged, head_headers, logger)
    partial = path.with_name(path.name + ".partial")
    for attempt in range(1, 4):
        logger.info("Downloading source=%s attempt=%d url=%s", name, attempt, url)
        request = urllib.request.Request(
            url, headers={"User-Agent": "phenotype-network-v0-gene-validity-audit"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as target:
                if response.status != 200:
                    raise ValueError(f"Unexpected download status for {name}")
                headers = {
                    key.lower(): value for key, value in response.headers.items()
                    if key.lower() in {
                        "last-modified", "etag", "content-type", "content-length", "content-disposition",
                    }
                }
                resolved_url = response.url
                next_progress = 5_000_000
                started = time.monotonic()
                while chunk := response.read1(64 * 1024):
                    target.write(chunk)
                    if time.monotonic() - started > 90:
                        raise TimeoutError("Download exceeded per-attempt deadline")
                    if target.tell() > int(spec["max_bytes"]):
                        raise ValueError(f"Download exceeds size limit: {name}")
                    if target.tell() >= next_progress:
                        logger.info("Download progress source=%s bytes=%d", name, target.tell())
                        next_progress += 5_000_000
            break
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                raise
            logger.warning("Network failure source=%s attempt=%d error=%s", name, attempt, error)
            if attempt == 3:
                raise
    if not partial.stat().st_size:
        raise ValueError(f"Empty source: {name}")
    expected_length = headers.get("content-length")
    if expected_length and int(expected_length) != partial.stat().st_size:
        raise ValueError(f"Incomplete source: {name}")
    # Overwriting interim is allowed; raw resources are never replaced.
    partial.replace(path)
    entry = {
        "source_url": url, "resolved_url": resolved_url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "response_headers": headers, "resource": source_fingerprint(path),
        "checksum_policy": "locally_computed_sha256_not_an_official_checksum",
        "terms_url": spec["terms_url"], "license_note": spec["license"],
    }
    metadata.write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return entry


def download_ranges(
    name: str, spec: dict[str, Any], staged: Path, headers: dict[str, str], logger: logging.Logger,
) -> dict[str, Any]:
    """Download bounded resumable segments with one server identity and strict byte ranges."""
    size, etag = int(headers["content-length"]), headers["etag"]
    if not 0 < size <= int(spec["max_bytes"]):
        raise ValueError("Official resource exceeds configured size limit")
    url, filename = str(spec["url"]), str(spec["filename"])
    identity = hashlib.sha256(f"{url}\n{etag}\n{size}".encode()).hexdigest()[:20]
    segments = staged / f"segments_{name}_{identity}"
    segments.mkdir(exist_ok=True)
    chunk_size = 2 * 1024 * 1024
    ranges = [(start, min(start + chunk_size, size) - 1) for start in range(0, size, chunk_size)]
    transport = str(spec.get("range_transport", "urllib"))
    if transport not in {"urllib", "curl"}:
        raise ValueError("Unknown range download transport")

    def get_segment(bounds: tuple[int, int]) -> Path:
        start, end = bounds
        expected = end - start + 1
        part = segments / f"{start:012d}-{end:012d}.bin"
        fingerprint = part.with_suffix(".json")
        if part.exists() and fingerprint.exists():
            saved = json.loads(fingerprint.read_text(encoding="utf-8"))
            if part.stat().st_size != expected or saved != source_fingerprint(part):
                raise ValueError("Cached segment fingerprint mismatch")
            return part
        partial = part.with_suffix(".partial")
        for attempt in range(1, 4):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > expected:
                raise ValueError("Partial segment exceeds range")
            if offset == expected:
                break
            request = urllib.request.Request(url, headers={
                "User-Agent": "phenotype-network-v0-gene-validity-audit",
                "Range": f"bytes={start + offset}-{end}", "If-Range": etag,
            })
            try:
                if transport == "curl":
                    download_curl_range(url, partial, start, end, size, etag)
                else:
                    with urllib.request.urlopen(request, timeout=20) as response:
                        expected_range = f"bytes {start + offset}-{end}/{size}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                            raise ValueError("Server did not honor exact range")
                        if response.headers.get("ETag") != etag:
                            raise ValueError("Source version changed during segmented download")
                        started = time.monotonic()
                        with partial.open("ab") as target:
                            while chunk := response.read1(64 * 1024):
                                target.write(chunk)
                                if target.tell() > expected:
                                    raise ValueError("Segment exceeds expected size")
                                if time.monotonic() - started > 60:
                                    raise TimeoutError("Segment deadline exceeded")
                if partial.stat().st_size != expected:
                    raise ConnectionError("Incomplete segment")
                break
            except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
                logger.warning("Segment retry source=%s start=%d attempt=%d error=%s",
                               name, start, attempt, error)
                if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                    raise
                if attempt == 3:
                    raise
        partial.replace(part)
        write_json(fingerprint, source_fingerprint(part))
        logger.info("Downloaded segment source=%s start=%d bytes=%d", name, start, expected)
        return part

    parts = [get_segment(bounds) for bounds in ranges]
    combined = staged / f"{filename}.assembled"
    with combined.open("wb") as target:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, target)
    if combined.stat().st_size != size:
        raise ValueError("Combined resource length mismatch")
    # Re-check that the official source has not changed while retrieving segments.
    final_headers = official_head(url, logger)
    if final_headers.get("etag") != etag or int(final_headers.get("content-length", "0")) != size:
        raise ValueError("Source identity changed before snapshot publication")
    path = staged / filename
    combined.replace(path)
    entry = {
        "source_url": url, "resolved_url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "response_headers": {key: value for key, value in headers.items() if key in {
            "last-modified", "etag", "content-type", "content-length", "content-disposition",
        }},
        "resource": source_fingerprint(path), "segments": len(parts), "range_transport": transport,
        "transport_policy": "exact Content-Range plus stable ETag checked before/after retrieval",
        "checksum_policy": "locally_computed_sha256_not_an_official_checksum",
        "terms_url": spec["terms_url"], "license_note": spec["license"],
    }
    (staged / f"{filename}.json").write_text(
        json.dumps(entry, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return entry


def append_validated_range(
    partial: Path, payload: Path, header_path: Path,
    segment_start: int, request_start: int, end: int, size: int, etag: str,
) -> None:
    """Append only bytes from an exact, identity-checked official range response."""
    text = header_path.read_text(encoding="iso-8859-1")
    blocks = re.split(r"\r?\n\r?\n", text.strip())
    response = next((block for block in reversed(blocks) if block.startswith("HTTP/")), "")
    lines = response.splitlines()
    if not lines or not re.match(r"HTTP/\S+\s+206(?:\s|$)", lines[0]):
        if lines and re.match(r"HTTP/\S+\s+429(?:\s|$)", lines[0]):
            headers = {key.strip(): value.strip() for key, value in
                       (line.split(":", 1) for line in lines[1:] if ":" in line)}
            raise urllib.error.HTTPError(
                "", 429, "Official service rate limit", headers, None,
            )
        raise ValueError("Server did not honor exact range")
    headers = {key.strip().lower(): value.strip() for key, value in
               (line.split(":", 1) for line in lines[1:] if ":" in line)}
    if headers.get("content-range") != f"bytes {request_start}-{end}/{size}":
        raise ValueError("Server did not honor exact range")
    if headers.get("etag") != etag:
        raise ValueError("Source version changed during segmented download")
    expected = end - request_start + 1
    if int(headers.get("content-length", str(expected))) != expected:
        raise ValueError("Range response length header mismatch")
    if not payload.exists() or not 0 < payload.stat().st_size <= expected:
        raise ValueError("Empty or oversized range payload")
    current = partial.stat().st_size if partial.exists() else 0
    if current != request_start - segment_start:
        raise ValueError("Partial range offset changed; refusing duplicate append")
    with partial.open("ab") as target, payload.open("rb") as source:
        shutil.copyfileobj(source, target)


def download_curl_range(
    url: str, partial: Path, start: int, end: int, size: int, etag: str,
) -> None:
    """Use an optional system curl without disabling TLS or bypassing rate limits."""
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise FileNotFoundError("curl is unavailable; select range_transport: urllib")
    offset = partial.stat().st_size if partial.exists() else 0
    payload = partial.with_suffix(".curl-body")
    headers = partial.with_suffix(".curl-headers")
    payload.unlink(missing_ok=True)
    headers.unlink(missing_ok=True)
    result = subprocess.run([
        curl, "--fail", "--silent", "--show-error", "--connect-timeout", "20",
        "--max-time", "60", "--range", f"{start + offset}-{end}",
        "--user-agent", "phenotype-network-v0-gene-validity-audit",
        "--header", f"If-Range: {etag}", "--dump-header", str(headers),
        "--output", str(payload), url,
    ], capture_output=True, text=True, timeout=70, check=False)
    if headers.exists() and headers.stat().st_size and (
        payload.exists() and payload.stat().st_size
        or re.search(r"HTTP/\S+\s+429(?:\s|$)", headers.read_text(encoding="iso-8859-1"))
    ):
        append_validated_range(partial, payload, headers, start, start + offset, end, size, etag)
    if result.returncode:
        raise ConnectionError(f"curl range failed code={result.returncode}: {result.stderr.strip()}")


def main() -> None:
    """Run only the explicitly requested audit stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/gene_validity_audit.yaml"))
    parser.add_argument("--stage", choices=("fetch", "audit"), required=True)
    parser.add_argument("--run-id", default="gencc_clingen_20261020")
    args = parser.parse_args()
    logger = configure_logging()
    config = load_config(args.config)
    if args.stage == "fetch":
        fetch(config, logger)
    else:
        from phenotype_network_v0.data.gene_validity import run_audit

        run_audit(config, args.run_id, logger)


if __name__ == "__main__":
    main()
