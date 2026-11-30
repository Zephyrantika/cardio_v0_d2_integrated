"""Schema probing does not ingest source rows or need network access in tests."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HELPERS = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/check_evidence_source_readiness.py"))


def test_bounded_prefix_is_not_a_complete_resource(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: "curl")
    metadata = {"http_code": 206, "url_effective": "https://www.orphadata.com/data/xml/en_product4.xml"}
    result = SimpleNamespace(
        stdout=b'<JDBOR><Disorder><OrphaCode>1</OrphaCode>\n' + json.dumps(metadata).encode(),
        stderr=b"", returncode=0,
    )
    calls = []
    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        return result
    monkeypatch.setattr("subprocess.run", run)
    status, body = HELPERS["probe"]("https://www.orphadata.com/data/xml/en_product4.xml", prefix=True)
    assert status["complete_resource"] is False
    assert "--range" in calls[0]
    assert "--insecure" not in calls[0]
    assert HELPERS["inspect_schema"](body, "xml")["schema_observed"] is True
    with pytest.raises(ValueError):
        HELPERS["probe"]("https://untrusted.test/data")


def test_csv_schema_and_xsd_are_not_guessed() -> None:
    assert HELPERS["inspect_schema"](b"<html>error</html>", "csv")["schema_observed"] is False
    csv = HELPERS["inspect_schema"](b"gene,disease,confidence\nG,D,strong\n", "csv")
    assert csv["columns"] == ["gene", "disease", "confidence"]
    assert csv["rows_with_wrong_column_count"] == 0
    assert HELPERS["inspect_schema"](b"<truncated", "xsd")["schema_observed"] is False
