"""Final alignment delivery must bind current tests and both scientific runs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files


def _runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("alignment_delivery_test_runner", scripts / "run_cardio_graph_alignment.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _complete_tiny_run(root: Path, runner: ModuleType) -> tuple[dict, Path, Path]:
    output = root / "outputs/alignment"
    output.mkdir(parents=True)
    config_path = root / "configs/alignment.json"
    config_path.parent.mkdir()
    plan = root / "plan.md"
    plan.write_text("Frozen protocol\n", encoding="utf-8")
    report = root / "report.md"
    report.write_text("Both experiments completed\n", encoding="utf-8")
    children = []
    for name in ("expanded_donors", "affinity_modules"):
        source = root / "configs" / (name + ".json")
        source.write_text("{}\n", encoding="utf-8")
        result = root / "outputs" / (name + ".json")
        result.write_text("{}\n", encoding="utf-8")
        manifest = root / "outputs" / (name + "_manifest.json")
        write_json(manifest, dict(status="complete", inputs=relative_files(root, [source]), outputs=relative_files(root, [result])))
        children.append(dict(name=name, manifest=manifest.relative_to(root).as_posix()))
    config = dict(run_id="tiny_alignment", plan="plan.md", children=children, required_reports=["report.md"])
    write_json(config_path, config)
    log = output / "pytest_full.log"
    log.write_text("2 passed\n", encoding="utf-8")
    write_json(output / "pytest_receipt.json", dict(exit_code=0, inputs=runner.implementation_inputs(root), outputs=relative_files(root, [log])))
    return config, config_path, output


def test_alignment_seal_rejects_stale_tests_and_changed_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(monkeypatch)
    config, config_path, output = _complete_tiny_run(tmp_path, runner)
    child = tmp_path / "outputs/expanded_donors.json"
    child.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        runner.seal(tmp_path, config_path, config, output)
    child.write_text("{}\n", encoding="utf-8")
    fixture = tmp_path / "tests/fixtures/new.obo"
    fixture.parent.mkdir(parents=True)
    fixture.write_text("format-version: 1.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="current full test"):
        runner.seal(tmp_path, config_path, config, output)
    assert not (output / "completion_manifest.json").exists()


def test_alignment_seal_contains_both_children_and_preserves_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(monkeypatch)
    config, config_path, output = _complete_tiny_run(tmp_path, runner)
    runner.seal(tmp_path, config_path, config, output)
    result = json.loads((output / "completion_manifest.json").read_text(encoding="utf-8"))
    assert {c["name"] for c in result["children"]} == {"expanded_donors", "affinity_modules"}
    assert result["status"] == "complete" and not result["default_changed"]
    verify_files(tmp_path, result["inputs"])
    verify_files(tmp_path, result["outputs"])
