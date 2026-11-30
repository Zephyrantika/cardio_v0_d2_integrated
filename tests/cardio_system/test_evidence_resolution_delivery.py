"""Evidence resolution seals require all branches and explicit finite decisions."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import pandas as pd

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files


def _runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("resolution_delivery_test_runner", scripts / "run_cardio_evidence_resolution.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture(root: Path, runner: ModuleType) -> tuple[dict, Path, Path]:
    output = root / "outputs/resolution"
    output.mkdir(parents=True)
    config_path = root / "configs/resolution.json"
    config_path.parent.mkdir()
    for name in ("plan.md", "protocol.md", "report.md"):
        (root / name).write_text(name + "\n", encoding="utf-8")
    children = []
    for name in ("audit", "ranking", "qualification"):
        source = root / "configs" / (name + ".json")
        source.write_text("{}\n", encoding="utf-8")
        result = root / "outputs" / (name + ".json")
        result.write_text("{}\n", encoding="utf-8")
        manifest = root / "outputs" / (name + "_manifest.json")
        write_json(manifest, dict(status="complete", inputs=relative_files(root, [source]), outputs=relative_files(root, [result])))
        children.append(dict(name=name, manifest=manifest.relative_to(root).as_posix()))
    config = dict(run_id="toy_resolution", plan="plan.md", protocol="protocol.md", children=children, required_reports=["report.md"])
    write_json(config_path, config)
    log = output / "pytest_full.log"
    log.write_text("passed\n", encoding="utf-8")
    write_json(output / "pytest_receipt.json", dict(exit_code=0, inputs=runner.implementation_inputs(root), outputs=relative_files(root, [log])))
    write_json(output / "stage_decisions.json", {"P" + str(i): dict(status="stopped_gate" if i == 4 else "complete") for i in range(6)})
    return config, config_path, output


def test_resolution_seal_binds_all_branches_and_stopped_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    config, path, output = _fixture(tmp_path, runner)
    runner.seal(tmp_path, path, config, output)
    value = json.loads((output / "completion_manifest.json").read_text(encoding="utf-8"))
    assert len(value["children"]) == 3
    assert value["stage_decisions"]["P4"]["status"] == "stopped_gate"
    assert value["default_changed"] is False
    verify_files(tmp_path, value["inputs"])
    verify_files(tmp_path, value["outputs"])


@pytest.mark.parametrize("unresolved", ["pending", "running", "complete_matching_pending_model", ""])
def test_resolution_seal_rejects_pending_and_changed_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unresolved: str) -> None:
    runner = _runner(monkeypatch)
    config, path, output = _fixture(tmp_path, runner)
    decisions = {"P" + str(i): dict(status="complete") for i in range(6)}
    decisions["P4"]["status"] = unresolved
    write_json(output / "stage_decisions.json", decisions)
    with pytest.raises(ValueError, match="Unresolved"):
        runner.seal(tmp_path, path, config, output)
    (tmp_path / "outputs/audit.json").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        runner.seal(tmp_path, path, config, output)
    assert not (output / "completion_manifest.json").exists()


def test_resolution_seal_rejects_new_untested_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    config, path, output = _fixture(tmp_path, runner)
    fixture = tmp_path / "tests/fixtures/new.obo"
    fixture.parent.mkdir(parents=True)
    fixture.write_text("format-version: 1.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="current full test"):
        runner.seal(tmp_path, path, config, output)


def test_resolution_report_requires_sealed_decisions_and_covers_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    config, _, output = _fixture(tmp_path, runner)
    owned = {"audit": ("P0",), "ranking": ("P1", "P3"), "qualification": ("P2", "P4", "P5")}
    config["report"] = "findings.md"
    for child in config["children"]:
        folder = tmp_path / "outputs" / child["name"]
        folder.mkdir()
        report = folder / "report_zh.md"
        report.write_text("Full absolute findings\n", encoding="utf-8")
        stages = folder / "stage_decisions.json"
        write_json(stages, {s: dict(status="stopped_gate" if s == "P4" else "complete", reason="Checked") for s in owned[child["name"]]})
        source = tmp_path / "configs" / (child["name"] + ".json")
        manifest = folder / "completion_manifest.json"
        write_json(manifest, dict(status="complete", inputs=relative_files(tmp_path, [source]), outputs=relative_files(tmp_path, [report, stages])))
        child["manifest"] = manifest.relative_to(tmp_path).as_posix()
    receipt = json.loads((output / "pytest_receipt.json").read_text(encoding="utf-8"))
    receipt.update(passed=10, wall_seconds=2.)
    write_json(output / "pytest_receipt.json", receipt)
    runner.report(tmp_path, config, output)
    decisions = json.loads((output / "stage_decisions.json").read_text(encoding="utf-8"))
    assert set(decisions) == {"P" + str(i) for i in range(6)}
    assert decisions["P4"]["status"] == "stopped_gate"
    assert "10 passed" in (tmp_path / "findings.md").read_text(encoding="utf-8")
    (tmp_path / config["children"][0]["manifest"]).parent.joinpath("report_zh.md").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        runner.report(tmp_path, config, output)


def test_source_overall_gain_cannot_hide_protected_stratum_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    output = tmp_path / "outputs"
    output.mkdir()
    ids = ["d" + str(i) for i in range(2333)]
    coverage = pd.DataFrame(dict(disease_id=ids,
        before_any_positive=[True] * 288 + [False] * 2045,
        after_any_positive=[True] * 684 + [False] * 1649))
    coverage.to_parquet(tmp_path / "coverage.parquet", index=False)
    frames = []
    for version in ("frozen_expanded", "qualified_source_increment"):
        frames.append(pd.DataFrame(dict(version=version, stage="development", disease_id=ids,
            mrr=[.1] * 2333 if version == "frozen_expanded" else [.099] * 288 + [.11] * 396 + [.12] * 1649,
            hit_at_10=.1, hit_at_20=.2, recall_at_500=.3, first_positive_rank=10.)))
    table = pd.concat(frames, ignore_index=True)
    table.to_parquet(tmp_path / "metrics.parquet", index=False)
    table.groupby("version").mrr.mean().reset_index().to_parquet(tmp_path / "summary.parquet", index=False)
    decision, sections = runner.source_effect(tmp_path, dict(source_metrics="metrics.parquet",
        source_summary="summary.parquet", baseline_coverage="coverage.parquet"), output)
    assert decision["noninferiority_checks"]["overall_mrr"] is True
    assert decision["noninferiority_checks"]["previously_supported_mrr"] is False
    assert decision["full_source_acceptance"] is False
    assert decision["default_changed"] is False
    assert "固定诊断分层" in "\n".join(sections)


def test_resolution_seal_binds_supplement_and_read_only_diagnostic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    config, config_path, output = _fixture(tmp_path, runner)
    source = tmp_path / "configs/audit.json"
    supplement = tmp_path / "outputs/source_requalification"
    supplement.mkdir()
    decision = supplement / "decision.json"
    report = supplement / "report_zh.md"
    write_json(decision, dict(default_changed=False, accepted=False))
    report.write_text("Absolute source effects\n", encoding="utf-8")
    manifest = supplement / "completion_manifest.json"
    write_json(manifest, dict(status="complete", inputs=relative_files(tmp_path, [source]),
        outputs=relative_files(tmp_path, [report, decision])))
    config["supplements"] = [dict(name="source_requalification", manifest=manifest.relative_to(tmp_path).as_posix())]
    diagnostic = tmp_path / "data/diagnostic"
    diagnostic.mkdir(parents=True)
    table = diagnostic / "summary.json"
    write_json(table, dict(posthoc=True, labels_used_for_model_selection=False))
    record = diagnostic / "completion_manifest.json"
    write_json(record, dict(status="complete_read_only_posthoc_feasibility_diagnostic",
        inputs=relative_files(tmp_path, [source]), outputs=relative_files(tmp_path, [table])))
    config["additional_manifests"] = [record.relative_to(tmp_path).as_posix()]
    runner.seal(tmp_path, config_path, config, output)
    result = json.loads((output / "completion_manifest.json").read_text(encoding="utf-8"))
    assert len(result["children"]) == 4
    assert table.relative_to(tmp_path).as_posix() in result["inputs"]
    table.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        runner.seal(tmp_path, config_path, config, output)


@pytest.mark.parametrize("missing", ["report_zh.md", "decision.json"])
def test_resolution_report_rejects_unsealed_supplement_explanation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    runner = _runner(monkeypatch)
    config, _, output = _fixture(tmp_path, runner)
    owned = {"audit": ("P0",), "ranking": ("P1", "P3"), "qualification": ("P2", "P4", "P5")}
    for child in config["children"]:
        folder = tmp_path / "outputs" / child["name"]
        folder.mkdir()
        report, stages = folder / "report_zh.md", folder / "stage_decisions.json"
        report.write_text("Findings\n", encoding="utf-8")
        write_json(stages, {s: dict(status="complete") for s in owned[child["name"]]})
        manifest = folder / "completion_manifest.json"
        write_json(manifest, dict(status="complete", inputs=relative_files(tmp_path, [tmp_path / "configs/audit.json"]),
            outputs=relative_files(tmp_path, [report, stages])))
        child["manifest"] = manifest.relative_to(tmp_path).as_posix()
    folder = tmp_path / "outputs/supplement"
    folder.mkdir()
    report, decision = folder / "report_zh.md", folder / "decision.json"
    report.write_text("Findings\n", encoding="utf-8")
    write_json(decision, dict(accepted=False))
    manifest = folder / "completion_manifest.json"
    write_json(manifest, dict(status="complete", inputs=relative_files(tmp_path, [tmp_path / "configs/audit.json"]),
        outputs=relative_files(tmp_path, [p for p in (report, decision) if p.name != missing])))
    config["supplements"] = [dict(name="source_requalification", manifest=manifest.relative_to(tmp_path).as_posix())]
    with pytest.raises(ValueError, match="Unsealed supplement"):
        runner.report(tmp_path, config, output)


def test_compatible_fresh_run_prepares_locked_ranking_before_transfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner(monkeypatch)
    commands: list[list[str]] = []
    def record(command: list[str], **kwargs: object) -> None:
        commands.append(command)
    def bootstrap(root: Path, config_path: Path) -> None:
        assert commands[0][-1] == "ranking"
        assert config_path == tmp_path / "configs/ranking.json"
        commands.append(["compatibility_freeze"])
    monkeypatch.setattr(runner.subprocess, "run", record)
    monkeypatch.setattr(runner, "ensure_transfer_compatibility_freeze", bootstrap)
    runner.run_child(tmp_path, dict(name="ranking", config="configs/ranking.json", script="scripts/compatible.py",
        preparation=dict(script="scripts/original.py", stage="ranking"), legacy_compatibility_bootstrap=True))
    assert len(commands) == 3
    assert commands[0][-1] == "ranking"
    assert commands[1] == ["compatibility_freeze"]
    assert commands[2][-1] == "all"
    assert commands[0][3].endswith("original.py")
    assert commands[2][3].endswith("compatible.py")
