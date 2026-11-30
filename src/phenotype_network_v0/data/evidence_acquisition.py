"""Exclusive, byte-frozen acquisition for a separate evidence experiment."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import urllib.request
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from phenotype_network_v0.data.background_expansion import source_fingerprint


def _transfer(url: str, output: Any, spec: dict[str, Any], temporary: Path) -> tuple[int, dict[str, Any]]:
    """Stream a bounded HTTPS response; optional IPv4 curl handles local routing."""
    count = 0

    def copy(stream: Any) -> None:
        nonlocal count
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            count += len(chunk)
            if count > int(spec["maximum_bytes"]):
                raise ValueError("Source exceeds acquisition size limit")
            output.write(chunk)

    if spec.get("transport", "urllib") == "curl_ipv4_ranges":
        return _ranged_transfer(url, output, spec, temporary)
    if spec.get("transport", "urllib") == "curl_ipv4":
        binary = shutil.which("curl")
        if binary is None:
            raise ValueError("curl transport requested but curl is unavailable")
        with temporary.with_suffix(".http.log").open("xb") as errors:
            process = subprocess.Popen([
                binary, "-4", "--fail", "--location", "--max-time", "240",
                "--connect-timeout", "12", "--silent", "--show-error",
                "--speed-time", "25", "--speed-limit", "1024",
                *[part for entry in spec.get("curl_resolve", []) for part in ("--resolve", entry)],
                "--header", "Accept: application/octet-stream", url,
            ], stdout=subprocess.PIPE, stderr=errors)
            try:
                copy(process.stdout)
                if process.wait() != 0:
                    raise OSError(f"curl failed; see {temporary.with_suffix('.http.log').name}")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        return count, {"transport": "curl_ipv4", "http_errors": "curl --fail"}
    if spec.get("transport", "urllib") != "urllib":
        raise ValueError("Unknown acquisition transport")
    request = urllib.request.Request(url, headers={
        "User-Agent": "phenotype-network-v0/0.1", "Accept": "application/octet-stream",
    })
    with urllib.request.urlopen(request, timeout=45) as response:
        headers = {key: response.headers.get(key) for key in ("Last-Modified", "ETag", "Content-Length")}
        copy(response)
    return count, headers


def _ranged_transfer(
    url: str, output: Any, spec: dict[str, Any], temporary: Path,
) -> tuple[int, dict[str, Any]]:
    """Acquire bounded chunks concurrently; retain all attempts and verify final SHA."""
    binary = shutil.which("curl")
    size = int(spec.get("expected_bytes", 0))
    if binary is None or not spec.get("sha256") or not 0 < size <= int(spec["maximum_bytes"]):
        raise ValueError("Ranged transport requires curl, pinned SHA256 and bounded expected_bytes")
    chunk_size = 2 * 1024 * 1024
    download_url = url
    if url.startswith("https://api.github.com/repos/"):
        redirect = subprocess.run([
            binary, "-4", "--head", "--fail", "--silent", "--show-error", "--max-time", "20",
            "--connect-timeout", "8", "--header", "Accept: application/octet-stream",
            "--output", os.devnull,
            "--write-out", "%{redirect_url}", url,
        ], capture_output=True, text=True, check=True, timeout=25)
        download_url = redirect.stdout.strip()
        if not download_url.startswith("https://release-assets.githubusercontent.com/"):
            raise ValueError("Expected the official GitHub release-asset redirect")

    def acquire_range(start: int) -> Path:
        stop = min(size, start + chunk_size) - 1
        for attempt in range(3):
            chunk = temporary.parent / f"{temporary.name}.range-{start}-{stop}.{uuid4().hex}"
            with chunk.open("xb") as stream:
                child_spec = {**spec, "transport": "curl_ipv4", "maximum_bytes": stop - start + 1}
                with Path(str(chunk) + ".http.log").open("xb") as errors:
                    process = subprocess.Popen([
                        binary, "-4", "--fail", "--location", "--silent", "--show-error",
                        "--max-time", "90", "--connect-timeout", "8",
                        "--range", f"{start}-{stop}", "--header", "Accept: application/octet-stream",
                        download_url,
                    ], stdout=subprocess.PIPE, stderr=errors)
                    count = 0
                    try:
                        for block in iter(lambda: process.stdout.read(64 * 1024), b""):
                            count += len(block)
                            if count > child_spec["maximum_bytes"]:
                                raise ValueError("Server ignored the bounded range request")
                            stream.write(block)
                        code = process.wait()
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.wait()
            if code == 0 and count == stop - start + 1:
                with Path(str(chunk) + ".receipt.json").open("x", encoding="utf-8") as receipt:
                    json.dump({"url": url, "start": start, "stop": stop,
                               "fingerprint": source_fingerprint(chunk)}, receipt, indent=2)
                logging.getLogger(__name__).info("source_range_completed start=%d stop=%d", start, stop)
                return chunk
            logging.getLogger(__name__).warning(
                "source_range_retry start=%d attempt=%d bytes=%d", start, attempt + 1, count,
            )
        raise OSError(f"Source range failed: {start}-{stop}; retained all raw attempts")

    with ThreadPoolExecutor(max_workers=4) as pool:
        for chunk in pool.map(acquire_range, range(0, size, chunk_size)):
            with chunk.open("rb") as stream:
                shutil.copyfileobj(stream, output, length=1024 * 1024)
    return size, {"transport": "curl_ipv4_ranges", "chunk_bytes": chunk_size, "expected_bytes": size}


def acquire_sources(
    raw_dir: Path, sources: dict[str, Any], *, logger: logging.Logger,
) -> dict[str, Any]:
    """Acquire each source once; reject changed or unmanifested existing bytes."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}
    for name, spec in sources.items():
        filename = spec["filename"]
        if Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError("Source filename must be a basename")
        path = raw_dir / filename
        receipt = raw_dir / f"{filename}.receipt.json"
        if path.exists() or receipt.exists():
            if not path.is_file() or not receipt.is_file():
                raise FileExistsError(f"Incomplete acquisition; do not overwrite: {path}")
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if saved["specification"] != spec or saved["fingerprint"] != source_fingerprint(path):
                raise ValueError(f"Frozen source/configuration changed: {name}")
            result[name] = saved
            continue
        urls = [spec["url"], *spec.get("fallback_urls", [])]
        for url in urls:
            if not url.startswith("https://"):
                raise ValueError("Only HTTPS acquisition is permitted")
        for url in urls:
            # Each attempt is exclusive. Retain interrupted bytes and their
            # failure receipt; a retry never truncates anything under raw.
            temporary = raw_dir / f"{filename}.{uuid4().hex}.part"
            logger.info("acquiring_source=%s url=%s", name, url)
            try:
                with temporary.open("xb") as output:
                    count, headers = _transfer(url, output, spec, temporary)
                fingerprint = source_fingerprint(temporary)
                if spec.get("sha256") and fingerprint["sha256"] != spec["sha256"]:
                    raise ValueError(f"Source checksum mismatch: {name}")
                break
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                with temporary.with_suffix(".failure.json").open("x", encoding="utf-8") as stream:
                    json.dump({"url": url, "error": str(exc)}, stream, indent=2)
                logger.warning("acquisition_failed source=%s error=%s", name, exc)
                if url == urls[-1]:
                    raise
        if path.exists():
            raise FileExistsError(path)
        temporary.rename(path)
        entry = {
            "specification": spec, "fingerprint": source_fingerprint(path),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "response_headers": headers, "actual_url": url,
        }
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump(entry, stream, indent=2, sort_keys=True)
        result[name] = entry
        logger.info("frozen_source=%s bytes=%d sha256=%s", name, count, fingerprint["sha256"])
    return result
