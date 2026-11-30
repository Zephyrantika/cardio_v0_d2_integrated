"""Configuration, provenance, and audit utilities."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import pandas as pd
import yaml

AUDIT_COLUMNS = ["field", "original_id", "resolved_id", "reason"]


def file_hash(path: Path) -> str:
    """Hash a file in bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Write UTF-8 provenance without allowing nonfinite numbers."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def audit_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Retain a stable schema for empty and nonempty audit tables."""
    return pd.DataFrame(records, columns=AUDIT_COLUMNS)


def transformation_counts(
    name: str, input_count: int, output_count: int, audit: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize every excluded, replaced, and unresolved identifier."""
    unresolved_reasons = {
        "malformed", "unknown_hpo", "obsolete_without_unique_replacement",
        "not_in_graph", "unmapped_by_exomiser", "outside_candidate_universe",
        "outside_graph_universe", "ambiguous_or_missing_display_symbol",
    }
    return {
        "name": name, "input_count": int(input_count), "output_count": int(output_count),
        "removed_count": int(max(0, input_count - output_count)),
        "audit_count": len(audit),
        "unresolved_count": int(audit.reason.isin(unresolved_reasons).sum()),
        "reason_counts": {str(k): int(v) for k, v in audit.reason.value_counts().items()},
    }


def load_settings(
    path: Path, *, data_root: Path | None = None, output_root: Path | None = None,
    hiphive_store: Path | None = None,
) -> dict[str, Any]:
    """Resolve all relative paths against the configuration, not the shell cwd."""
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected cardio system configuration schema_version: 1")
    base = (path.parent / config.get("project_root", "..")).resolve()

    def resolve(value: str | Path, anchor: Path = base) -> Path:
        candidate = Path(value).expanduser()
        return (candidate if candidate.is_absolute() else anchor / candidate).resolve()

    root = resolve(data_root or os.environ.get("CARDIO_DATA_ROOT") or base)
    outputs = resolve(output_root or os.environ.get("CARDIO_OUTPUT_ROOT") or config["output_root"])
    store = resolve(
        hiphive_store or os.environ.get("CARDIO_HIPHIVE_STORE")
        or config["ranking"].get("store", "data/processed/v1/hiphive/default"),
        root,
    )
    config["resolved_paths"] = {
        "data_root": root, "output_root": outputs, "hiphive_store": store,
        "processed": root / "data/processed", "folds": root / "data/folds",
        "graphs": root / "data/graphs",
        "system_graphs": resolve(os.environ.get("CARDIO_GRAPH_ROOT") or config["graph_root"]),
    }
    config["config_path"] = path
    if config["ranking"]["engine"] not in {"hiphive", "rwr"}:
        raise ValueError("ranking.engine must be hiphive or rwr; no silent fallback")
    if config["ranking"].get("protocol") != "knowledge_assisted" and config["ranking"]["engine"] == "hiphive":
        raise ValueError("Official HiPhive requires protocol: knowledge_assisted")
    if not isinstance(config.get("seed"), int) or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    rwr = config["propagation"]
    if not 0 < float(rwr["alpha"]) <= 1 or float(rwr["tolerance"]) <= 0 or int(rwr["max_iterations"]) < 1:
        raise ValueError("Invalid propagation settings")
    modules = config["modules"]
    if (
        int(modules["rounds"]) < 1 or int(modules["top_genes"]) < 2
        or int(modules["top_pathways"]) < 0 or int(modules["minimum_genes"]) < 2
        or int(modules["maximum_genes"]) < int(modules["minimum_genes"])
        or float(modules["feedback_strength"]) < 0 or float(modules["resolution"]) <= 0
    ):
        raise ValueError("Invalid module settings")
    stability = config["stability"]
    if int(stability["runs_per_mode"]) < 1 or not 0 <= float(stability["drop_fraction"]) < 1:
        raise ValueError("Stability needs runs_per_mode >= 1 and 0 <= drop_fraction < 1")
    if float(stability["edge_noise_sigma"]) < 0:
        raise ValueError("edge_noise_sigma must be nonnegative")
    if int(stability.get("leiden_seed_runs", 0)) < 0:
        raise ValueError("leiden_seed_runs must be nonnegative")
    statistics = config.get("statistics", {})
    if (
        int(statistics.get("degree_null_runs", 200)) < 1
        or int(statistics.get("annotation_minimum_genes", 5)) < 1
        or not 0 < float(statistics.get("fdr_threshold", .05)) < 1
    ):
        raise ValueError("Invalid mechanism statistics settings")
    benchmark = config.get("benchmark", {})
    strengths = benchmark.get("feedback_strengths", [0., .1, .25, .5])
    if (
        not isinstance(strengths, list) or not strengths
        or any(not isinstance(x, (int, float)) or not 0 <= x <= 5 for x in strengths)
        or len(set(strengths)) != len(strengths) or 0 not in strengths
        or int(benchmark.get("bootstrap_runs", 1000)) < 1
        or not 0 < float(benchmark.get("confidence_level", .95)) < 1
        or benchmark.get("selection_metric", "recall_at_20") not in {"recall_at_20", "mrr", "average_precision"}
    ):
        raise ValueError("Invalid benchmark grid, selection metric or bootstrap settings")
    for name in ("top_nodes", "top_edges", "top_ranked_genes", "paths_per_gene", "beam_width"):
        if int(config["explanations"][name]) < 1:
            raise ValueError(f"explanations.{name} must be positive")
    evidence = config.get("evidence", {})
    for name in ("gwas_disease_map", "independent_table"):
        if evidence.get(name):
            evidence[name] = resolve(evidence[name], root)
    return config


class JsonFormatter(logging.Formatter):
    """One structured JSON event per line."""

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "level": record.levelname, "event": record.getMessage(),
            "timestamp": self.formatTime(record), "logger": record.name,
        }, ensure_ascii=False)


def configure_logger() -> logging.Logger:
    """Configure only this system's logger without changing V0 logging."""
    logger = logging.getLogger("cardio_mechanism_system")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


def runtime_versions() -> dict[str, Any]:
    """Record the actual installed CPU runtime without invoking installers."""
    distributions = {}
    for name in ("numpy", "pandas", "pyarrow", "scipy", "igraph", "leidenalg", "PyYAML"):
        try:
            distributions[name] = version(name)
        except PackageNotFoundError:
            distributions[name] = "unavailable"
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "distributions": distributions,
    }
