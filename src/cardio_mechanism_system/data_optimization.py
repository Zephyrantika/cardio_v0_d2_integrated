"""Audited expression contracts for the bounded public-data optimization cycle."""
from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path
import re
from typing import Any, TextIO

import numpy as np
import pandas as pd

from cardio_mechanism_system.bridge_cycle import resolve_symbols


def open_text(path: Path) -> TextIO:
    """Read plain or gzip-compressed public tables with strict UTF-8 decoding."""
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def geo_matrix(path: Path, sample_ids: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read GEO matrix metadata and optionally only predeclared sample columns."""
    fields: dict[str, list[list[str]]] = {}
    skip = 0
    with open_text(path) as stream:
        for line in stream:
            skip += 1
            if line.strip() == "!series_matrix_table_begin":
                break
            if line.startswith("!Sample_"):
                values = next(csv.reader([line], delimiter="\t"))
                fields.setdefault(values[0].removeprefix("!Sample_"), []).append(values[1:])
        else:
            raise ValueError("GEO matrix table marker missing")
    ids = fields.get("geo_accession", [[]])[0]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Missing or nonunique GEO sample identity")
    metadata = pd.DataFrame({"sample_id": ids})
    for name, repetitions in fields.items():
        if any(len(values) != len(ids) for values in repetitions):
            raise ValueError("GEO metadata width differs from sample count: " + name)
        metadata[name] = [" | ".join(values[i] for values in repetitions) for i in range(len(ids))]
    if sample_ids is not None and not set(sample_ids) <= set(ids):
        raise ValueError("Predeclared GEO samples absent")
    use = ["ID_REF", *(sample_ids or ids)]
    frame = pd.read_csv(path, sep="\t", skiprows=skip, comment="!", usecols=use, dtype={"ID_REF": str})
    if frame.ID_REF.duplicated().any():
        raise ValueError("Duplicate GEO expression row identity")
    return frame, metadata


def geo_platform(path: Path) -> pd.DataFrame:
    """Read an official SOFT platform table or the compact GEO annotation table."""
    with open_text(path) as stream:
        lines = list(stream)
    marker = next((i for i, line in enumerate(lines) if line.strip() in {"!platform_table_begin", "!platform_table_begin ="}), None)
    if marker is not None:
        body = [line for line in lines[marker + 1:] if not line.startswith("!")]
    else:
        body = [line for line in lines if not line.startswith(("#", "!", "^"))]
    frame = pd.read_csv(io.StringIO("".join(body)), sep="\t", dtype=str, keep_default_na=False)
    if "ID" not in frame or frame.ID.duplicated().any():
        raise ValueError("Platform requires unique ID field")
    return frame


def map_gene_rows(source: pd.Series, catalog: pd.DataFrame, *, kind: str) -> pd.DataFrame:
    """Retain all source IDs; never select a gene from an ambiguous mapping."""
    if kind == "symbol":
        result = resolve_symbols(source.reset_index(drop=True), catalog).rename(columns={"source_symbol": "original_id"})
    elif kind == "ncbi":
        current = set(catalog.gene_id.astype(str))
        result = pd.DataFrame({"source_index": np.arange(len(source)), "original_id": source.astype(str).to_numpy()})
        numeric = result.original_id.str.fullmatch(r"[1-9]\d*")
        result["gene_id"] = result.original_id.where(numeric & result.original_id.isin(current), None)
        result["mapping_status"] = np.where(result.gene_id.notna(), "current_NCBI_ID", "unresolved_or_retired_NCBI_ID")
    else:
        raise ValueError("Unknown mapping namespace")
    result["usable"] = result.gene_id.notna()
    duplicates = result.gene_id.notna() & result.gene_id.duplicated(keep=False)
    result.loc[duplicates, "usable"] = False
    result.loc[duplicates, "mapping_status"] = "multiple_source_rows_same_canonical_gene_retained_not_aggregated"
    return result


def assert_role_contract(registry: pd.DataFrame) -> None:
    """Enforce whole-study embargo, including control-derived context features."""
    required = {"source_family", "role", "used_for_model", "is_external_validation"}
    if not required <= set(registry) or registry.source_family.isna().any():
        raise ValueError("Incomplete source role contract")
    if not registry[["used_for_model", "is_external_validation"]].isin([True, False]).all().all():
        raise ValueError("Roles must be explicit booleans")
    grouped = registry.groupby("source_family")[["used_for_model", "is_external_validation"]].any()
    if (grouped.used_for_model & grouped.is_external_validation).any():
        raise ValueError("Whole external study embargo violated, including controls")


def context_values(
    matrix: pd.DataFrame, mapping: pd.DataFrame, groups: dict[str, list[str]], *,
    source_id: str, role: str, scale: str, detect: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize source-scale expression, preserving missing and invalid values."""
    if len(matrix) != len(mapping):
        raise ValueError("Expression/mapping row mismatch")
    records, invalid = [], []
    for context_id, columns in sorted(groups.items()):
        if not columns:
            raise ValueError("Empty expression context")
        values = matrix[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        valid = np.isfinite(values) & (values >= 0)
        n = valid.sum(axis=1)
        mean = np.divide(np.where(valid, values, 0).sum(axis=1), n, out=np.full(len(values), np.nan), where=n > 0)
        fraction = valid.sum(axis=1).astype(float) / len(columns)
        detected = np.divide(((values > 0) & valid).sum(axis=1), n, out=np.full(len(values), np.nan), where=n > 0)
        frame = mapping[["source_index", "original_id", "gene_id", "mapping_status", "usable"]].reset_index(drop=True).rename(columns={"source_index":"source_record"})
        frame["source_id"], frame["context_id"], frame["role"] = source_id, context_id, role
        frame["usable"] &= n == len(columns)
        frame["expression_scale"], frame["mean_expression"] = scale, mean
        frame["cells_or_samples"], frame["valid_values"], frame["valid_fraction"] = len(columns), n, fraction
        frame["detected_fraction"] = detected if detect else np.nan
        frame["expression_state"] = np.where(n == len(columns), "observed", "missing_or_invalid")
        frame["confirmed_negative"] = False
        records.append(frame)
        bad = frame.loc[n != len(columns), ["source_id", "source_record", "context_id", "original_id"]].copy()
        bad["reason"], bad["invalid_values"] = "missing_negative_or_nonfinite_expression", len(columns) - n[n != len(columns)]
        invalid.append(bad)
    return pd.concat(records, ignore_index=True), pd.concat(invalid, ignore_index=True)


def trait_semantics(label: str) -> dict[str, str]:
    """Separate measured blood traits, proxies, diagnoses and cellular endpoints."""
    text = str(label).lower()
    if "minimum" in text and ("ldl" in text or "low density" in text):
        trait, kind = "minimum_LDL_C", "proxy_for_serum_LDL_C"
    elif "uptake" in text:
        trait, kind = "cellular_LDL_uptake", "cellular_function"
    elif "neutral" in text and "lipid" in text:
        trait, kind = "neutral_lipid_content", "cellular_function"
    elif "ldl" in text or "low density lipoprotein" in text:
        trait, kind = "serum_LDL_C", "blood_quantitative_trait"
    elif "c-reactive" in text or "crp" in text:
        trait, kind = "serum_CRP", "blood_quantitative_trait"
    elif "urate" in text or "uric acid" in text:
        trait, kind = "serum_urate", "blood_quantitative_trait"
    elif "coronary" in text:
        trait, kind = "CAD_diagnosis", "disease_diagnosis"
    else:
        trait, kind = "unresolved", "unknown"
    transformed = bool(re.search(r"inverse.normal|\binv\b|_inv", text))
    return dict(canonical_trait=trait, semantic_type=kind,
        effect_scale="inverse_normal_transformed" if transformed else "as_reported_not_assumed_mg_dl",
        direction_interpretation="association_direction_not_KO_functional_direction")


def reference_allele_audit(aligned: pd.DataFrame, sequence: str, start: int) -> pd.DataFrame:
    """Validate biallelic SNP REF against a pinned positive-strand GRCh38 region."""
    frame = aligned.copy()
    sequence = sequence.upper().strip()
    if not re.fullmatch("[ACGTN]+", sequence):
        raise ValueError("Invalid reference sequence response")
    reference = []
    for row in frame.itertuples(index=False):
        offset = int(row.position_GRCh38) - start
        reference.append(sequence[offset] if 0 <= offset < len(sequence) else None)
    frame["independent_reference_base"] = reference
    if "qtl_reference_allele" not in frame:
        raise ValueError("Explicit QTL REF allele required for independent reference check")
    frame["reference_allele_matches"] = frame.independent_reference_base.eq(frame.qtl_reference_allele.str.upper())
    return frame


def rank_correlation(left: pd.Series, right: pd.Series) -> float:
    """Compute Spearman correlation with average ties and no BLAS matrix kernel."""
    x, y = left.to_numpy(float), right.to_numpy(float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    rx, ry = pd.Series(x[valid]).rank().to_numpy(), pd.Series(y[valid]).rank().to_numpy()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denominator = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    return float(np.sum(rx * ry) / denominator) if denominator > 0 else float("nan")
