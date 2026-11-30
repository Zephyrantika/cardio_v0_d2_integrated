"""Frozen population reference signals for research network input experiments.

These computational proxies are not clinically approved HPO assertions or
diagnostic thresholds. No disease outcomes enter any function in this module.
"""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

FEATURES = ("ldl_c", "uric_acid", "hs_crp")
HPO = ("HP:0003141", "HP:0002149", "HP:0011227")


def weighted_midrank_reference(values: np.ndarray, weights: np.ndarray) -> pd.DataFrame:
    """Fit finite reference observations only, pooling exact measurement ties."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if values.ndim != 1 or values.shape != weights.shape or not len(values):
        raise ValueError("Reference arrays must be nonempty vectors of equal size")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Reference requires complete finite measurements and positive weights")
    source = pd.DataFrame({"value": values, "weight": weights})
    fitted = source.groupby("value", as_index=False, sort=True).agg(weight=("weight", "sum"), tied_n=("weight", "size"))
    total = fitted.weight.sum()
    fitted["cdf"] = (fitted.weight.cumsum() - .5 * fitted.weight) / total
    return fitted


def reference_cdf(values: np.ndarray, reference: pd.DataFrame) -> np.ndarray:
    """Apply a fixed monotone interpolant; preserve missing input as missing."""
    x, p = reference.value.to_numpy(float), reference.cdf.to_numpy(float)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(p).all() or (np.diff(x) <= 0).any() or (np.diff(p) <= 0).any() or not ((p > 0) & (p < 1)).all():
        raise ValueError("Malformed reference knots")
    values = np.asarray(values, float)
    if np.isinf(values).any():
        raise ValueError("Infinite input cannot be encoded")
    return np.interp(values, x, p, left=0., right=1.)


def encode_measurements(
    measurements: pd.DataFrame, reference_cycle: str = "2015-2016", *, epsilon: float = 1e-12,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit reference cycle once and apply it without refitting comparison data."""
    required = {"participant_id", "cycle", "SEQN", "feature", "value_2017_scale", "WTSAF2YR", "SDMVSTRA", "SDMVPSU", "hpo_candidate_id"}
    if not required <= set(measurements.columns):
        raise ValueError("Missing public measurement columns")
    if measurements[["participant_id", "feature"]].duplicated().any():
        raise ValueError("Duplicate participant-feature observations")
    if set(measurements.feature) != set(FEATURES) or not measurements.groupby("participant_id").feature.nunique().eq(3).all():
        raise ValueError("Complete three-feature input required; no imputation")
    if not np.isfinite(measurements.value_2017_scale).all():
        raise ValueError("Missing/nonfinite measurements require upstream exclusion accounting")
    if not np.isfinite(measurements.WTSAF2YR).all() or not measurements.WTSAF2YR.gt(0).all():
        raise ValueError("Positive finite fasting weights required")
    for field in ["cycle", "SEQN", "WTSAF2YR", "SDMVSTRA", "SDMVPSU"]:
        if not measurements.groupby("participant_id")[field].nunique(dropna=False).eq(1).all():
            raise ValueError("Inconsistent participant metadata: " + field)
    reference_tables, encoded = [], []
    for feature, hpo in zip(FEATURES, HPO):
        subset = measurements.loc[measurements.feature.eq(feature)].copy()
        if not subset.hpo_candidate_id.eq(hpo).all():
            raise ValueError("Unexpected candidate HPO mapping")
        training = subset.loc[subset.cycle.eq(reference_cycle)]
        reference = weighted_midrank_reference(training.value_2017_scale.to_numpy(), training.WTSAF2YR.to_numpy())
        reference["feature"], reference["reference_cycle"] = feature, reference_cycle
        reference["reference_n"], reference["reference_weight_sum"] = len(training), float(training.WTSAF2YR.sum())
        reference_tables.append(reference)
        subset["reference_cdf"] = reference_cdf(subset.value_2017_scale.to_numpy(), reference)
        signal = np.maximum(0., 2 * subset.reference_cdf.to_numpy() - 1)
        signal[signal <= epsilon] = 0.
        subset["research_signal"] = signal
        subset["research_reference_encoded"] = True
        subset["research_proxy_used_for_network"] = signal > 0
        subset["clinical_calibration_approved"], subset["hpo_asserted"] = False, False
        # The parent export's clinical model flag remains false; this separate
        # research flag records the new computational use without rewriting it.
        encoded.append(subset)
    long = pd.concat(encoded, ignore_index=True).sort_values(["cycle", "SEQN", "feature"]).reset_index(drop=True)
    meta = long.drop_duplicates("participant_id")[["participant_id", "cycle", "SEQN", "WTSAF2YR", "SDMVSTRA", "SDMVPSU"]].set_index("participant_id")
    wide = long.pivot(index="participant_id", columns="feature", values="research_signal").reindex(columns=FEATURES)
    people = meta.join(wide).reset_index().sort_values(["cycle", "SEQN"]).reset_index(drop=True)
    signals = people[list(FEATURES)].to_numpy(float)
    total = signals.sum(axis=1)
    proportions = np.divide(signals, total[:, None], out=np.zeros_like(signals), where=total[:, None] > 0)
    people["signal_total"] = total
    people["active_pattern"] = ["".join("1" if x > 0 else "0" for x in row) for row in signals]
    people["network_evaluable"] = total > 0
    people["network_status"] = np.where(total > 0, "research_positive_proxy_available", "no_positive_reference_deviation_no_network_run")
    for i, feature in enumerate(FEATURES):
        people[feature + "_proportion"] = proportions[:, i]
    people["clinical_HPO_assertion"] = False
    return long, people, pd.concat(reference_tables, ignore_index=True)


def group_profiles(people: pd.DataFrame, primary_pattern: str = "111") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average individual normalized signals within an observed active pattern."""
    profiles, counts = [], []
    for cycle, cycle_people in people.groupby("cycle", sort=True):
        prefix = {"2015-2016": "I", "2017-2018": "J"}[cycle]
        for bits in product("01", repeat=3):
            pattern = "".join(bits)
            group = cycle_people.loc[cycle_people.active_pattern.eq(pattern)]
            weight = group.WTSAF2YR.to_numpy(float)
            counts.append({"cycle": cycle, "active_pattern": pattern, "n": len(group), "sum_weights": float(weight.sum()),
                "network_evaluable": pattern != "000" and len(group) > 0,
                "scope": "descriptive_conditional_research_group_not_disease_subtype"})
            if group.empty or pattern == "000":
                continue
            matrix = group[[f + "_proportion" for f in FEATURES]].to_numpy(float)
            mean = np.average(matrix, axis=0, weights=weight)
            active = np.array([float(bit) for bit in pattern])
            equal = active / active.sum()
            for encoding, vector in [("continuous", mean), ("equal", equal)]:
                profiles.append({"profile_id": prefix + "_" + pattern + "_" + encoding, "cycle": cycle,
                    "active_pattern": pattern, "encoding": encoding, "n": len(group), "sum_weights": float(weight.sum()),
                    "seed_weights": vector.tolist(), "mean_raw_signal_total": float(np.average(group.signal_total, weights=weight)),
                    "primary": pattern == primary_pattern, "scope": "weighted_group_profile",
                    "source_participant_id": "", "clinical_HPO_assertion": False})
    return pd.DataFrame(profiles), pd.DataFrame(counts)


def representative_profiles(people: pd.DataFrame, reference_cycle: str = "2015-2016") -> pd.DataFrame:
    """Select input extremes by a frozen rule without inspecting gene outcomes."""
    primary = people.loc[people.cycle.eq(reference_cycle) & people.active_pattern.eq("111")]
    records = []
    for feature in FEATURES:
        if primary.empty:
            continue
        row = primary.sort_values([feature + "_proportion", "SEQN"], ascending=[False, True], kind="stable").iloc[0]
        records.append({"profile_id": "example_" + feature, "cycle": reference_cycle, "active_pattern": "111",
            "encoding": "continuous", "n": 1, "sum_weights": float(row.WTSAF2YR),
            "seed_weights": [float(row[f + "_proportion"]) for f in FEATURES],
            "mean_raw_signal_total": float(row.signal_total), "primary": False, "scope": "selected_input_extreme_not_typical_patient",
            "source_participant_id": row.participant_id, "clinical_HPO_assertion": False})
    return pd.DataFrame(records)


def seed_from_profile(weights: np.ndarray, node_indices: list[int], size: int) -> np.ndarray:
    """Place only positive proxy weights on specified graph nodes."""
    weights = np.asarray(weights, float)
    if weights.shape != (len(node_indices),) or not np.isfinite(weights).all() or (weights < 0).any() or not weights.sum() > 0:
        raise ValueError("No positive finite research signal")
    if len(set(node_indices)) != len(node_indices) or min(node_indices) < 0 or max(node_indices) >= size:
        raise ValueError("Invalid graph node mapping")
    vector = np.zeros(size)
    vector[node_indices] = weights
    return vector


def ranking_comparison(a: pd.DataFrame, b: pd.DataFrame, thresholds: list[int]) -> dict[str, Any]:
    """Measure ranking changes without disease outcomes or unlabelled negatives."""
    if a.gene_id.duplicated().any() or b.gene_id.duplicated().any() or set(a.gene_id) != set(b.gene_id):
        raise ValueError("Ranking candidate universe differs")
    left, right = a.set_index("gene_id"), b.set_index("gene_id").reindex(a.gene_id)
    result = {"score_spearman": float(spearmanr(left.score, right.score).statistic),
        "gene_potential_L1_difference": float(np.abs(left.score.to_numpy() - right.score.to_numpy()).sum())}
    for k in thresholds:
        first, second = set(a.sort_values("rank").head(k).gene_id), set(b.sort_values("rank").head(k).gene_id)
        result[f"top{k}_overlap"] = len(first & second)
        result[f"top{k}_jaccard"] = len(first & second) / len(first | second) if first | second else 1.
    return result


def match_modules(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """One-to-one maximum total gene Jaccard matching, retaining unmatched rows."""
    columns = ["left_module_id", "right_module_id", "gene_jaccard", "shared_gene_count", "left_gene_count", "right_gene_count"]
    if a.empty:
        return pd.DataFrame(columns=columns)
    first, second = [set(map(str, g)) for g in a.gene_ids], [set(map(str, g)) for g in b.gene_ids]
    similarity = np.array([[len(x & y) / len(x | y) if x | y else 1. for y in second] for x in first])
    matched = dict(zip(*linear_sum_assignment(-similarity))) if second else {}
    records = []
    for i, x in enumerate(first):
        j = matched.get(i)
        y = second[j] if j is not None else set()
        records.append({"left_module_id": a.iloc[i].module_id, "right_module_id": b.iloc[j].module_id if j is not None else "",
            "gene_jaccard": float(similarity[i, j]) if j is not None else 0., "shared_gene_count": len(x & y),
            "left_gene_count": len(x), "right_gene_count": len(y)})
    return pd.DataFrame(records, columns=columns)
