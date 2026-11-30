"""Train-axis-only network preparation and heldout regulatory response evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import spearmanr

from cardio_mechanism_system.carnival_feasibility import split_response_roles


def network_variant(network: pd.DataFrame, genes: list[str], method: str, *, seed: int) -> pd.DataFrame:
    """Create fixed controls without accessing any expression values."""
    if network.duplicated(["source", "target"]).any() or not np.isfinite(network.weight).all():
        raise ValueError("Duplicate or malformed regulatory relations")
    result = network.copy()
    result["source_row"] = np.arange(1, len(result) + 1)
    result["original_target"] = result.target.astype(str)
    result["original_weight"] = result.weight
    if method == "unsigned_MLM":
        result["weight"] = result.weight.abs()
    elif method == "permuted_MLM":
        ordered = sorted(genes, key=int)
        shuffled = np.random.default_rng(seed).permutation(ordered)
        mapping = dict(zip(ordered, shuffled, strict=True))
        result["target"] = result.target.astype(str).map(lambda x: mapping.get(x, x))
    elif method != "signed_MLM":
        raise ValueError("Unknown frozen method")
    return result


def make_design(network: pd.DataFrame, train_genes: list[str], test_genes: list[str],
                *, minimum_targets: int = 5, qr_tolerance: float = 1e-8,
                maximum_condition: float = 1e8) -> dict[str, Any]:
    """Choose estimable TF columns solely from the training network, with audit."""
    if set(train_genes) & set(test_genes) or len(set(train_genes)) != len(train_genes):
        raise ValueError("Response roles overlap or duplicate")
    net = network.copy()
    net["target"] = net.target.astype(str)
    net["source"] = net.source.astype(str)
    if net.duplicated(["source", "target"]).any():
        raise ValueError("Regulatory source-target keys must be unique")
    counts = net.loc[net.target.isin(train_genes)].groupby("source").size()
    sources = sorted(counts.index[counts.ge(minimum_targets)].tolist())
    if not sources:
        raise ValueError("No TF has minimum training targets")
    wide = net.loc[net.source.isin(sources)].pivot(index="target", columns="source", values="weight")
    X = wide.reindex(index=train_genes, columns=sources).fillna(0).to_numpy(float)
    centered = X - X.mean(axis=0)
    _, R, pivots = linalg.qr(centered, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(R))
    rank = int(np.sum(diagonal > diagonal.max() * qr_tolerance))
    selected_idx = sorted(pivots[:rank])
    selected = [sources[i] for i in selected_idx]
    X = X[:, selected_idx]
    Y = wide.reindex(index=test_genes, columns=selected).fillna(0).to_numpy(float)
    design = np.column_stack([np.ones(len(train_genes)), X])
    condition = float(np.linalg.cond(design))
    if condition > maximum_condition or not selected or design.shape[0] <= design.shape[1]:
        raise ValueError(f"Unqualified MLM design: condition={condition}, TFs={len(selected)}")
    pivot_lookup = {sources[j]: i for i, j in enumerate(pivots)}
    all_sources = sorted(set(net.source))
    audit = pd.DataFrame([dict(source=s, training_targets=int(counts.get(s, 0)),
        pivot_rank=pivot_lookup.get(s), used=s in selected,
        reason="selected" if s in selected else "below_minimum_training_targets" if counts.get(s, 0) < minimum_targets else "QR_redundant_or_near_dependent")
        for s in all_sources])
    edge_audit = net.copy()
    edge_audit["response_role"] = np.select([edge_audit.target.isin(train_genes), edge_audit.target.isin(test_genes)],
        ["training", "heldout"], default="unmeasured_or_perturbed_target")
    edge_audit["source_used"] = edge_audit.source.isin(selected)
    edge_audit["used_to_fit"] = edge_audit.response_role.eq("training") & edge_audit.source_used
    return dict(X=X, Y=Y, sources=selected, source_audit=audit, edge_audit=edge_audit,
        fit_network=net.loc[net.source.isin(selected) & net.target.isin(train_genes), ["source", "target", "weight"]],
        rank=rank, candidate_TFs=len(sources), selected_TFs=len(selected), condition=condition,
        covered=(Y != 0).any(axis=1))


def reconstruct_response(y_train: np.ndarray, X: np.ndarray, Y: np.ndarray,
                         coefficients: np.ndarray) -> tuple[np.ndarray, float]:
    """Recover the official model intercept using training responses only."""
    y = np.asarray(y_train, float)
    beta = np.asarray(coefficients, float)
    if X.shape != (len(y), len(beta)) or Y.shape[1] != len(beta):
        raise ValueError("Response/design/coefficient axes mismatch")
    if not all(np.isfinite(a).all() for a in (y, X, Y, beta)):
        raise ValueError("Invalid regression values")
    intercept = float(np.mean(y - X @ beta))
    return intercept + Y @ beta, intercept


def response_roles(expression: pd.DataFrame, samples: pd.DataFrame, *, target: str,
                   target_gene_id: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return fixed response roles plus source sample audit; no effect-based filtering."""
    roles = split_response_roles(expression.gene_id.astype(str).tolist(), perturbed_gene_id=target_gene_id, seed=seed)
    chosen = samples.loc[samples.target.eq(target) | samples.role.eq("control")].copy()
    if chosen.sample_id.duplicated().any() or not chosen.primary_analysis.all():
        raise ValueError("Duplicate or ineligible samples")
    if chosen.cell_line.nunique() != 1 or chosen.condition.nunique() != 1:
        raise ValueError("Mixed biological conditions")
    controls = chosen.loc[chosen.role.eq("control"), "sample_id"]
    treatments = chosen.loc[chosen.target.eq(target), "sample_id"]
    if len(controls) != 3 or len(treatments) != 3 or set(controls) & set(treatments):
        raise ValueError("The fixed GSE221582 contrast requires 3 separate wells per arm")
    selected = expression.set_index("gene_id").reindex(roles.gene_id)
    if not np.isfinite(selected[chosen.sample_id].to_numpy(float)).all():
        raise ValueError("Nonfinite responses must not be silently removed")
    roles["observed_delta"] = (selected[treatments].mean(axis=1) - selected[controls].mean(axis=1)).to_numpy()
    return roles, chosen


def heldout_metrics(y: np.ndarray, prediction: np.ndarray, *, near_zero: float = .1) -> dict[str, Any]:
    """Describe a fixed heldout universe; constant predictions have missing correlation."""
    y, p = np.asarray(y, float), np.asarray(prediction, float)
    if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid heldout arrays")
    eligible = np.abs(y) >= near_zero
    nonzero = y != 0
    agreement = np.sign(y) == np.sign(p)
    rho = float(spearmanr(y, p).statistic) if np.ptp(y) > 0 and np.ptp(p) > 0 else None
    return dict(genes=len(y), MSE=float(np.mean((y-p)**2)), MAE=float(np.mean(np.abs(y-p))),
        Spearman=rho, nonzero_genes=int(nonzero.sum()), exact_zero_genes=int((~nonzero).sum()),
        near_zero_genes=int((~eligible).sum()), direction_agreement_all=float(agreement.mean()),
        direction_agreement_nonzero=float(agreement[nonzero].mean()) if nonzero.any() else None,
        direction_agreement_abs_delta_ge_point1=float(agreement[eligible].mean()) if eligible.any() else None,
        predictions_exact_zero=int((p == 0).sum()))


def immutable_json(path: Path, value: Any) -> None:
    """Refuse to replace protocol or prediction-freeze receipts."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
