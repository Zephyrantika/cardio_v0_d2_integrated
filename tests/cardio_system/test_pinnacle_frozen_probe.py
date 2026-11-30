"""Offline gates prevent unavailable or mismatched resources becoming predictions."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from cardio_mechanism_system.pinnacle_frozen_probe import (
    capture_resource, exact_context_match, figshare_metadata,
)


def test_healthy_liver_and_different_cell_lines_are_not_exact_huh7() -> None:
    assert exact_context_match("HuH-7")
    assert exact_context_match("Huh7 cell line")
    assert not exact_context_match("Hepatocyte")
    assert not exact_context_match("HepG2")
    assert not exact_context_match("liver")


def test_html_and_other_article_cannot_be_embedding_metadata() -> None:
    with pytest.raises(ValueError, match="not JSON"):
        figshare_metadata(b"<html>Access denied</html>")
    with pytest.raises(ValueError, match="identifier"):
        figshare_metadata(json.dumps({"id": 123, "title": "PINNACLE", "files": []}).encode())
    data = {"id": 22708126, "title": "PINNACLE", "files": []}
    assert figshare_metadata(json.dumps(data).encode()) == data


def test_http_denial_is_saved_once_then_verified_without_retry(tmp_path: Path) -> None:
    calls: list[str] = []

    def denied(request, **kwargs):
        calls.append(request.full_url)
        raise HTTPError(request.full_url, 403, "Forbidden", {}, BytesIO(b"denied"))

    first = capture_resource("official", "https://example.test/resource", tmp_path, opener=denied)
    assert first["attempts"][0]["http_status"] == 403
    assert (tmp_path / "official.attempt1.bin").read_bytes() == b"denied"
    assert capture_resource("official", "https://example.test/resource", tmp_path, opener=denied) == first
    assert len(calls) == 1
    (tmp_path / "official.attempt1.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        capture_resource("official", "https://example.test/resource", tmp_path, opener=denied)


def test_empty_accepted_page_is_not_usable_metadata(tmp_path: Path) -> None:
    class EmptyAccepted(BytesIO):
        status = 202
        headers = {"Content-Type": "text/html"}

        def geturl(self):
            return "https://example.test/resource"

    result = capture_resource("official", "https://example.test/resource", tmp_path,
                              opener=lambda *args, **kwargs: EmptyAccepted(b""))
    assert result["status"] == "empty_or_incomplete_response"
    assert len(result["attempts"]) == 1
