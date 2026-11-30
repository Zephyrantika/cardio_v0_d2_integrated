"""Tie-aware, auditable late fusion of phenotype and published gene evidence."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def fuse_rankings(
    primary: pd.DataFrame, evidence: dict[str, pd.DataFrame], channels: list[str], *, k: float = 60.,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Average tied ranks within available channels, then sum reciprocal ranks.

    Each auxiliary table has canonical gene_id and evidence_score. Scores are
    never directly compared across channels. An absent channel contributes no
    support, without assigning a negative label or a fictitious last rank.
    """
    if not np.isfinite(k) or k <= 0 or not channels or len(set(channels)) != len(channels):
        raise ValueError("Positive finite k and distinct nonempty channels required")
    required = {"gene_id", "score", "rank", "scored"}
    if not required <= set(primary) or primary.gene_id.duplicated().any():
        raise ValueError("Unique primary candidate schema required")
    if (not primary.gene_id.astype(str).str.fullmatch(r"[1-9][0-9]*").all()
            or not primary.gene_id.map(lambda value: isinstance(value, str)).all()
            or not np.isfinite(primary.score.to_numpy(dtype=float)).all()
            or primary.scored.isna().any()
            or not pd.api.types.is_bool_dtype(primary.scored)):
        raise ValueError("Canonical IDs, finite scores and boolean coverage required")
    if sorted(primary["rank"].tolist()) != list(range(1, len(primary) + 1)):
        raise ValueError("Primary ranks must form a complete permutation")
    if any(name != "hiphive" and name not in evidence for name in channels):
        raise ValueError("Requested evidence channel unavailable; no fallback")
    frame = primary.sort_values("rank", kind="stable").rename(columns={
        "score": "hiphive_score", "rank": "hiphive_rank", "scored": "hiphive_available"}).copy()
    universe = set(frame.gene_id)
    qc = {}
    for name in channels:
        if name == "hiphive":
            values = frame.hiphive_score.where(frame.hiphive_available)
        else:
            table = evidence[name]
            if (not {"gene_id", "evidence_score"} <= set(table) or table.gene_id.duplicated().any()
                    or not set(table.gene_id) <= universe
                    or not np.isfinite(table.evidence_score.to_numpy(dtype=float)).all()):
                raise ValueError("Auxiliary IDs/scores must be unique, mapped, finite and inside candidates")
            values = frame.gene_id.map(table.set_index("gene_id").evidence_score)
            frame[name + "_score"] = values
        ranks = values.rank(method="average", ascending=False)
        frame[name + "_tie_rank"] = ranks
        frame[name + "_available"] = ranks.notna()
        frame[name + "_contribution"] = (1. / (k + ranks)).fillna(0.)
        qc[name] = {"input_candidate_count": len(frame), "supported_genes": int(ranks.notna().sum()),
            "unsupported_genes": int(ranks.isna().sum()), "removed_candidates": 0,
            "unresolved_identifiers": 0, "coverage": float(ranks.notna().mean())}
    frame["score"] = frame[[name + "_contribution" for name in channels]].sum(axis=1)
    frame["support_channel_count"] = frame[[name + "_available" for name in channels]].sum(axis=1)
    frame["scored"] = frame.support_channel_count.gt(0)
    frame = frame.sort_values(["score", "hiphive_rank"], ascending=[False, True], kind="stable").reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    frame["rank_delta_vs_hiphive"] = frame.hiphive_rank - frame["rank"]
    return frame, {"input_candidates": len(primary), "output_candidates": len(frame),
        "removed_candidates": 0, "unresolved_identifiers": 0, "k": k, "channels": channels,
        "channel_counts": qc, "missing_evidence_is_confirmed_negative": False,
        "score_is_disease_probability": False, "independent_validation": False}


def background_adjustment(
    genes: list[str], target: np.ndarray, control_signals: np.ndarray,
) -> pd.DataFrame:
    """Rank fixed per-gene signal against matched-HPO background, diagnostically.

    Empirical tail fractions are neither postselection corrected p values nor
    independent biological validation. Z scores with zero background variance
    remain undefined; they are not forced to a large finite number.
    """
    target, background = np.asarray(target, dtype=float), np.asarray(control_signals, dtype=float)
    if (target.shape != (len(genes),) or background.ndim != 2 or background.shape[1] != len(genes)
            or background.shape[0] < 2 or len(set(genes)) != len(genes)
            or not np.isfinite(target).all() or not np.isfinite(background).all()
            or (target < 0).any() or (background < 0).any()
            or not np.isclose(target.sum(), 1.) or not np.allclose(background.sum(axis=1), 1.)):
        raise ValueError("Unique genes and nonnegative finite L1-normalized target/control signals required")
    mean, std = background.mean(axis=0), background.std(axis=0, ddof=1)
    excess = target - mean
    tail = (1 + (background >= target).sum(axis=0)) / (1 + len(background))
    z = np.divide(excess, std, out=np.full(len(genes), np.nan), where=std > 0)
    status = np.where(std > 0, "defined", np.where(target == mean,
        "zero_background_variance_equal", "zero_background_variance_unequal"))
    frame = pd.DataFrame({"gene_id": genes, "target_gene_signal": target, "background_mean": mean,
        "background_sample_std": std, "signal_excess": excess, "empirical_tail_fraction": tail,
        "z_score": z, "z_status": status, "target_supported": target > 0})
    frame["numeric_gene_id"] = frame.gene_id.astype("int64")
    frame = frame.sort_values(["target_supported", "empirical_tail_fraction", "signal_excess", "numeric_gene_id"],
        ascending=[False, True, False, True], kind="stable").drop(columns="numeric_gene_id").reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    return frame
