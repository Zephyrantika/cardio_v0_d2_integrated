"""Audited adapters and grouped evaluation for a modular public-data pilot.

Third-party neural packages are imported only by their execution adapters, so
the established Python 3.11 scientific environment remains usable without them.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

LOGGER = logging.getLogger(__name__)


def digest_file(path: Path, algorithm: str = "sha256") -> str:
    """Hash an asset in bounded memory."""
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, value: Any) -> None:
    """Save a structured receipt; NaN is never valid JSON evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                               sort_keys=True) + "\n", encoding="utf-8")


def acquire_asset(
    url: str, destination: Path, *, expected_md5: str | None = None,
    expected_sha256: str | None = None, expected_bytes: int | None = None,
    maximum_bytes: int = 600_000_000, attempts: int = 3,
    timeout_seconds: float = 20, attempt_seconds: float = 180,
) -> dict[str, Any]:
    """Download into interim, verify, then publish a never-overwritten raw file."""
    destination = Path(destination)
    receipt_path = destination.with_name(destination.name + ".receipt.json")
    if destination.exists():
        if not receipt_path.exists():
            raise ValueError("Raw asset exists without receipt: " + str(destination))
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if digest_file(destination) != receipt["sha256"]:
            raise ValueError("Raw asset changed: " + str(destination))
        if expected_sha256 and receipt["sha256"] != expected_sha256:
            raise ValueError("Existing asset differs from requested author checksum")
        if expected_md5 and digest_file(destination, "md5") != expected_md5:
            raise ValueError("Existing asset differs from requested author MD5")
        if expected_bytes is not None and destination.stat().st_size != expected_bytes:
            raise ValueError("Existing asset differs from requested author size")
        return receipt
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.parent / (destination.name + ".partial")
    errors = []
    for attempt in range(attempts):
        try:
            started = time.monotonic()
            with urlopen(Request(url, headers={"User-Agent": "CardioModularResearch/1.0"}),
                         timeout=timeout_seconds) as response, partial.open("wb") as stream:
                size = 0
                last_log = time.monotonic()
                content_type = response.headers.get("Content-Type", "")
                content_length = response.headers.get("Content-Length")
                while chunk := response.read(64 * 1024):
                    if time.monotonic() - started > attempt_seconds:
                        raise TimeoutError("Declared per-attempt download time budget exhausted")
                    size += len(chunk)
                    if size > maximum_bytes:
                        raise ValueError("Asset exceeds declared download budget")
                    stream.write(chunk)
                    if time.monotonic() - last_log > 15:
                        LOGGER.info(json.dumps({"event": "download_progress", "asset": destination.name,
                                                "bytes": size}))
                        last_log = time.monotonic()
            if content_length and size != int(content_length):
                raise ValueError("Truncated Content-Length")
            if expected_bytes is not None and size != expected_bytes:
                raise ValueError("Asset byte size differs from author manifest")
            if expected_md5 and digest_file(partial, "md5") != expected_md5:
                raise ValueError("Author MD5 mismatch")
            if expected_sha256 and digest_file(partial) != expected_sha256:
                raise ValueError("Author SHA256 mismatch")
            receipt = {"url": url, "bytes": size, "sha256": digest_file(partial),
                       "author_md5": expected_md5, "author_sha256": expected_sha256,
                       "content_type": content_type, "previous_errors": errors,
                       "acquired_utc": datetime.now(timezone.utc).isoformat()}
            partial.rename(destination)
            save_json(receipt_path, receipt)
            return receipt
        except Exception as exc:
            errors.append({"attempt": attempt + 1, "error": type(exc).__name__, "detail": str(exc)})
            LOGGER.warning(json.dumps({"event": "download_failed", "asset": destination.name,
                                       **errors[-1]}))
    failure = destination.with_name(destination.name + ".failure.json")
    if failure.exists():
        failure = destination.with_name(destination.name + ".failure." + str(time.time_ns()) + ".json")
    save_json(failure, {"url": url, "errors": errors})
    raise RuntimeError("Acquisition attempts exhausted: " + destination.name)


def make_group_folds(
    sample_ids: list[str], subject_ids: list[str], labels: np.ndarray, *, folds: int, seed: int,
) -> pd.DataFrame:
    """Assign every participant to one fold and preserve input sample order."""
    y = np.asarray(labels)
    if len(sample_ids) != len(subject_ids) or len(y) != len(sample_ids):
        raise ValueError("Sample, subject and label lengths differ")
    if folds < 2 or pd.isna(subject_ids).any() or len(set(subject_ids)) < folds:
        raise ValueError("Missing subjects or too few independent groups")
    if len(set(sample_ids)) != len(sample_ids) or pd.isna(y).any():
        raise ValueError("Duplicate sample or missing endpoint")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    assigned = np.full(len(y), -1)
    for fold, (_, test) in enumerate(splitter.split(np.zeros((len(y), 1)), y, subject_ids)):
        assigned[test] = fold
    result = pd.DataFrame({"sample_id": sample_ids, "subject_id": subject_ids,
                           "label": y, "fold": assigned})
    if (assigned < 0).any() or result.groupby("subject_id").fold.nunique().gt(1).any():
        raise ValueError("A participant crosses fold boundaries")
    return result


def align_feature_table(features: pd.DataFrame, samples: list[str]) -> pd.DataFrame:
    """Require exact sample identity; row positions cannot silently join tables."""
    if "sample_id" not in features or features.sample_id.isna().any() or features.sample_id.duplicated().any():
        raise ValueError("Feature sample identity missing or duplicated")
    if set(features.sample_id) != set(samples) or len(set(samples)) != len(samples):
        raise ValueError("Features and registered samples differ")
    return features.set_index("sample_id").loc[samples].reset_index()


def prediction_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Evaluate four ordered PESA categories without calling them IVUS."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or len(p) != len(y) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability matrix")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6) or y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("Probabilities or label columns invalid")
    # Float32 foundation-model softmax can differ by roundoff after float64 conversion.
    p = p / p.sum(axis=1, keepdims=True)
    predicted = p.argmax(axis=1)
    return {"balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
            "multiclass_log_loss": float(log_loss(y, p, labels=np.arange(p.shape[1]))),
            "ordinal_mae": float(np.mean(np.abs(y - predicted)))}


def module_features_train_only(
    expression: pd.DataFrame, membership: pd.DataFrame, train: np.ndarray, test: np.ndarray,
    *, minimum_genes: int = 5, minimum_fraction: float = .5,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Standardize gene expression on training people only and score fixed modules."""
    if expression.index.duplicated().any() or expression.columns.duplicated().any():
        raise ValueError("Expression axes must have unique keys")
    values = expression.to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Expression contains nonfinite values")
    mean = values[train].mean(axis=0)
    sd = values[train].std(axis=0)
    valid = sd > 1e-12
    gene_index = {str(g): i for i, g in enumerate(expression.columns) if valid[i]}
    z = (values - mean) / np.where(valid, sd, 1)
    columns, feature_names, audit = [], [], []
    for key, group in membership.groupby("module_key", sort=True):
        members = set(group.gene_id.astype(str))
        used = sorted(members & gene_index.keys())
        eligible = len(used) >= minimum_genes and len(used) / len(members) >= minimum_fraction
        audit.append({"module_key": key, "members": len(members), "used": len(used),
                      "eligible": eligible, "normalization": "training_fold_only"})
        if eligible:
            columns.append(z[:, [gene_index[g] for g in used]].mean(axis=1))
            feature_names.append(str(key))
    if not columns:
        raise ValueError("No fixed modules have sufficient expression coverage")
    output = np.column_stack(columns)
    return output[train], output[test], feature_names, pd.DataFrame(audit)


def score_regulatory_ulm(
    expression: pd.DataFrame, network: pd.DataFrame, *, minimum_targets: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute signed ULM t statistics on each sample with explicit target coverage.

    The estimate matches simple regression of expression on signed resource
    weights, with intercept. It uses no endpoint labels or cohort-wide fit.
    """
    if not {"source", "target", "weight"} <= set(network):
        raise ValueError("Regulatory network columns missing")
    if expression.columns.duplicated().any():
        raise ValueError("Duplicate expression genes")
    values = expression.to_numpy(dtype=float)
    if values.shape[1] < 3 or not np.isfinite(values).all():
        raise ValueError("ULM requires at least three finite measured genes")
    centered = values - values.mean(axis=1, keepdims=True)
    genes = {str(g): i for i, g in enumerate(expression.columns)}
    sources, audit, rows, cols, weights = [], [], [], [], []
    for source, group in network.groupby("source", sort=True):
        if group.target.duplicated().any():
            raise ValueError("Duplicate target within regulatory source")
        # Avoid Arrow's repeated conversion of the whole gene dictionary per TF.
        selected = group.loc[[str(target) in genes for target in group.target]]
        eligible = len(selected) >= minimum_targets
        audit.append({"source": source, "resource_targets": len(group),
                      "measured_targets": len(selected), "eligible": eligible})
        if not eligible:
            continue
        w = selected.weight.to_numpy(float)
        if not np.isfinite(w).all():
            raise ValueError("Nonfinite regulatory weight")
        rows.extend(genes[str(g)] for g in selected.target)
        cols.extend([len(sources)] * len(selected))
        weights.extend(w)
        sources.append(str(source))
    if not sources:
        return pd.DataFrame(index=expression.index), pd.DataFrame(audit)
    adj = sparse.csc_matrix((weights, (rows, cols)), shape=(len(genes), len(sources)))
    variance = np.asarray(adj.power(2).sum(axis=0)).ravel() - np.asarray(adj.sum(axis=0)).ravel()**2 / len(genes)
    if (variance < 1e-12).any():
        raise ValueError("Invariant regulatory source on measured background")
    denom = np.linalg.norm(centered, axis=1, keepdims=True) * np.sqrt(variance)
    cov = centered @ adj
    r = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-12)
    r = np.clip(r, -1 + 1e-12, 1 - 1e-12)
    scores = r * np.sqrt((len(genes) - 2) / (1 - r**2))
    return pd.DataFrame(scores, index=expression.index, columns=sources), pd.DataFrame(audit)


def map_regulatory_targets(
    network: pd.DataFrame, candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map exact official gene symbols, retaining ambiguity and every resource row."""
    catalog = candidates[['gene_id', 'gene_symbol']].astype(str)
    lookup = catalog.groupby('gene_symbol').gene_id.agg(lambda x: sorted(set(x))).to_dict()
    audit = network.copy().reset_index(drop=True)
    audit['source_row'] = np.arange(1, len(audit) + 1)
    audit['original_target'] = audit.target.astype(str)
    matches = audit.original_target.map(lambda x: lookup.get(x, []))
    audit['candidate_gene_ids'] = matches
    audit['gene_id'] = matches.map(lambda x: x[0] if len(x) == 1 else None)
    audit['mapping_status'] = matches.map(lambda x: 'unique_exact_symbol' if len(x) == 1 else
                                         'ambiguous_exact_symbol' if x else 'unresolved_symbol')
    accepted = audit[audit.gene_id.notna()].copy()
    conflicts = accepted.groupby(['source', 'gene_id']).weight.nunique().gt(1)
    conflicting = set(conflicts[conflicts].index)
    audit['conflicting_weight'] = [(s, g) in conflicting for s, g in zip(audit.source, audit.gene_id)]
    audit['accepted'] = audit.gene_id.notna() & ~audit.conflicting_weight
    mapped = audit[audit.accepted][['source', 'gene_id', 'weight']].drop_duplicates()
    mapped = mapped.rename(columns={'gene_id': 'target'}).reset_index(drop=True)
    return mapped, audit


def log_cpm_from_counts(
    published: pd.DataFrame, mapping: pd.DataFrame, sample_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize each sample by its complete library before identifier exclusions."""
    counts = published[sample_columns].to_numpy(dtype=float)
    if (counts < 0).any() or not np.isfinite(counts).all() or (counts.sum(axis=0) <= 0).any():
        raise ValueError('Invalid raw expected counts or empty library')
    if published.ens_gene.duplicated().any() or mapping.published_ensembl_id.duplicated().any():
        raise ValueError('Duplicate Ensembl axis')
    if set(published.ens_gene) != set(mapping.published_ensembl_id):
        raise ValueError('Mapping must account for every original count row')
    libraries = counts.sum(axis=0)
    accepted = mapping.loc[mapping.gene_id.notna(), ['published_ensembl_id', 'gene_id']]
    joined = accepted.merge(published.rename(columns={'ens_gene': 'published_ensembl_id'}),
                            on='published_ensembl_id', how='inner', validate='one_to_one')
    summed = joined.groupby('gene_id', sort=True)[sample_columns].sum()
    normalized = np.log2(summed.to_numpy(float) / libraries * 1e6 + .5)
    expression = pd.DataFrame(normalized.T, index=sample_columns, columns=summed.index.astype(str))
    audit = pd.DataFrame({'sample_id': sample_columns, 'complete_library_expected_counts': libraries,
        'mapped_expected_counts': summed.sum(axis=0).to_numpy(), 'input_gene_rows': len(published),
        'accepted_Ensembl_rows': len(joined), 'output_NCBI_genes': len(summed),
        'unresolved_or_ambiguous_rows': len(published) - len(joined),
        'aggregation': 'sum_counts_before_log', 'normalization': 'per_sample_log2_CPM_plus0.5'})
    return expression, audit


def training_expression_mask(expression: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    """Decide measurable features using training subjects only."""
    values = expression.to_numpy(float)[train]
    return ((values > np.log2(1.5)).mean(axis=0) >= .8) & (values.std(axis=0) > 1e-12)


def paired_bootstrap_difference(
    labels: np.ndarray, first: np.ndarray, second: np.ndarray, *, seed: int, draws: int = 1000,
) -> dict[str, Any]:
    """Describe paired development OOF uncertainty, stratifying by category."""
    y = np.asarray(labels)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == cls) for cls in np.unique(y)]
    a, b = np.asarray(first).argmax(axis=1), np.asarray(second).argmax(axis=1)
    correctness_difference = (a == y).astype(float) - (b == y).astype(float)
    values = []
    for _ in range(draws):
        # Mean per-class recall differences are exactly the balanced-accuracy
        # difference. Preserve draw order while avoiding repeated sklearn validation.
        resampled = [rng.choice(g, len(g), replace=True) for g in groups]
        values.append(float(np.mean([correctness_difference[ix].mean() for ix in resampled])))
    return {"balanced_accuracy_difference": float(balanced_accuracy_score(y, a) - balanced_accuracy_score(y, b)),
            "ci_95": [float(x) for x in np.quantile(values, [.025, .975])], "draws": draws,
            "scope": "paired_stratified_OOF_descriptive_not_external_superiority_test"}
