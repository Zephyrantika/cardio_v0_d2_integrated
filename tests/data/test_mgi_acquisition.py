from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess

import pytest

from phenotype_network_v0.data import mgi_acquisition as module

URL = "https://www.informatics.jax.org/downloads/reports/MGI_GenePheno.rpt"


@pytest.mark.parametrize("change", ["status", "url", "etag", "range", "size", "none"])
def test_range_identity_and_completeness(change: str) -> None:
    meta = {"http_code": 206, "url_effective": URL}
    headers = {"content-range": "bytes 0-9/20", "etag": '"version"'}
    length = 10
    if change == "status":
        meta["http_code"] = 200
    elif change == "url":
        meta["url_effective"] += "?other"
    elif change == "etag":
        headers["etag"] = '"other"'
    elif change == "range":
        headers["content-range"] = "bytes 1-10/20"
    elif change == "size":
        length = 9
    if change == "none":
        module.validate_range(meta, headers, url=URL, start=0, stop=9, size=20, etag='"version"', actual_bytes=length)
    else:
        with pytest.raises(ValueError, match="mismatch"):
            module.validate_range(meta, headers, url=URL, start=0, stop=9, size=20, etag='"version"', actual_bytes=length)


def test_header_last_response_wins(tmp_path: Path) -> None:
    path = tmp_path / "headers"
    path.write_bytes(b'HTTP/1.1 100 Continue\r\nETag: "old"\r\n\r\nHTTP/2 206\r\nETag: "new"\r\n')
    assert module._headers(path) == {"etag": '"new"'}


@pytest.mark.parametrize("kind", ["success", "ignored_range", "changed_final_version"])
def test_acquisition_never_publishes_partial_or_mixed_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    calls = []
    monkeypatch.setattr(module.shutil, "which", lambda _: "curl")

    def fake_run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
        calls.append(command)
        assert "--proto" in command and "--insecure" not in command
        destination = Path(command[command.index("--output") + 1])
        header = Path(command[command.index("--dump-header") + 1])
        head = "--head" in command
        status = 200 if head or kind == "ignored_range" else 206
        version = '"other"' if kind == "changed_final_version" and destination.name == "final-head" else '"version"'
        fields = f'HTTP/1.1 {status} OK\r\nETag: {version}\r\nContent-Length: 10\r\nAccept-Ranges: bytes\r\n'
        if not head:
            fields += "Content-Range: bytes 0-9/10\r\n"
            assert command[command.index("--header") + 1] == 'If-Match: "version"'
        destination.write_bytes(b"" if head else b"0123456789")
        header.write_text(fields, encoding="iso-8859-1")
        return subprocess.CompletedProcess(command, 0, json.dumps({"http_code": status, "url_effective": URL}).encode(), b"")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    spec = {"url": URL, "filename": "MGI_GenePheno.rpt", "maximum_bytes": 100}
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    logger = logging.getLogger(__name__)
    if kind != "success":
        with pytest.raises((ValueError, OSError)):
            module.acquire_mgi_report(raw, interim, spec, logger=logger)
        assert not (raw / spec["filename"]).exists()
        assert list(interim.rglob("*.response.json"))
        return
    saved = module.acquire_mgi_report(raw, interim, spec, logger=logger)
    assert saved["expected_bytes"] == 10
    assert module.acquire_mgi_report(raw, interim, spec, logger=logger) == saved
    assert len(calls) == 3
    (raw / spec["filename"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        module.acquire_mgi_report(raw, interim, spec, logger=logger)
