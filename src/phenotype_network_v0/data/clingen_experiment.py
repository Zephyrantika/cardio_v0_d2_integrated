"""Matched, source-deduplicated inputs for the fixed ClinGen RWR experiment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PAIR = ["disease_id", "gene_id"]
ARMS = ("matched_control", "plus_clingen")
METRICS = ("mrr", "hit_at_10", "hit_at_20", "recall_at_10", "recall_at_20", "recall_at_500")


def assemble_sources(
    base_p: pd.DataFrame, source_p: pd.DataFrame,
    base_g: pd.DataFrame, source_g: pd.DataFrame, decisions: pd.DataFrame,
    benchmark: set[str], train: set[str], allowed: set[str], blocked: set[str],
) -> tuple[dict[str, tuple[pd.DataFrame, pd.DataFrame, set[str]]], pd.DataFrame, dict[str, Any]]:
    """Add only audited new DG identities, without multiplying source votes."""
    if allowed & blocked or train & blocked or not train <= benchmark or (allowed & benchmark) != train:
        raise ValueError("Inconsistent frozen training scope or embargo")
    if decisions.duplicated(PAIR).any() or decisions[PAIR].isna().any().any():
        raise ValueError("Duplicate or unresolved audited DG identity")
    extra = decisions.loc[
        decisions.decision.eq("permitted") & ~decisions.existing_disease_gene_pair
    ].copy()
    if set(extra.disease_id) & (blocked | (benchmark - train)):
        raise ValueError("Forbidden disease in permitted ClinGen evidence")
    arms: dict[str, tuple[pd.DataFrame, pd.DataFrame, set[str]]] = {}
    qc: dict[str, Any] = {}
    for arm in ARMS:
        scope = allowed | (set(extra.disease_id) if arm == "plus_clingen" else set())
        pheno = pd.concat([
            base_p.loc[base_p.disease_id.isin(train)],
            source_p.loc[source_p.disease_id.isin(scope - benchmark)],
        ], ignore_index=True, sort=False)
        genes = pd.concat([
            base_g.loc[base_g.disease_id.isin(train)].assign(evidence_role="frozen_training"),
            source_g.loc[source_g.disease_id.isin(allowed - benchmark)].assign(
                evidence_role="frozen_background"
            ),
        ], ignore_index=True, sort=False)
        if arm == "plus_clingen":
            old_pairs = set(map(tuple, genes[PAIR].to_numpy()))
            if old_pairs & set(map(tuple, extra[PAIR].to_numpy())):
                raise ValueError("Audited new DG is already in the matched background")
            genes = pd.concat([genes, extra.assign(evidence_role="new_clingen")],
                              ignore_index=True, sort=False)
        # Assertion keys and source metadata link back to the immutable parent
        # audit, including the original disease/gene IDs and full raw rows.
        # Existing duplicate assertions remain visible in source tables. The
        # unchanged V0 builder uses one canonical disease-gene pair, not votes.
        if (not set(genes.disease_id) <= scope or set(genes.disease_id) & blocked
                or set(pheno.disease_id) & blocked or not pheno.frequency_weight.gt(0).all()):
            raise ValueError("Unqualified or out-of-scope evidence")
        if not set(extra.disease_id) <= set(pheno.disease_id) and arm == "plus_clingen":
            raise ValueError("Audited new DG has no qualified same-disease phenotype")
        arms[arm] = (pheno, genes, scope)
        qc[arm] = {
            "phenotypes": {
                "input_records": len(base_p) + len(source_p), "output_records": len(pheno),
                "removed_records": len(base_p) + len(source_p) - len(pheno),
                "unresolved_identifiers": 0,
                "removed_reason": "outside_frozen_arm_disease_scope",
            },
            "genes": {
                "input_records": len(base_g) + len(source_g) + (len(extra) if arm == "plus_clingen" else 0),
                "output_records": len(genes),
                "removed_records": len(base_g) + len(source_g) - (
                    len(genes) - (len(extra) if arm == "plus_clingen" else 0)
                ),
                "unresolved_identifiers": 0,
                "canonical_pairs": len(genes[PAIR].drop_duplicates()),
                "source_duplicate_pairs": int(genes.duplicated(PAIR).sum()),
                "removed_reason": "outside_frozen_arm_disease_scope",
            },
            "allowed_diseases": len(scope), "new_clingen_dg_pairs": len(extra) if arm == "plus_clingen" else 0,
        }
    return arms, extra, qc


def aggregate_metrics(rows: pd.DataFrame) -> dict[str, Any]:
    """Disease-macro ranking metrics; rank median excludes unrankable queries."""
    return {
        **{metric: float(rows[metric].mean()) for metric in METRICS},
        "median_first_positive_rank": float(rows.best_positive_rank.median()),
        "diseases": len(rows),
        "candidate_positive_diseases": int(rows.best_positive_rank.notna().sum()),
        "reference_positive_relations": int(rows.reference_positives.sum()),
        "candidate_positive_relations": int(rows.candidate_positives.sum()),
    }


def paired_intervals(rows: pd.DataFrame, *, seed: int, iterations: int) -> dict[str, Any]:
    """Exploratory paired original-family cluster bootstrap, including rank median."""
    if iterations < 1 or rows.duplicated(["arm", "disease_id"]).any():
        raise ValueError("Invalid bootstrap input")
    base = rows.loc[rows.arm.eq(ARMS[0])].set_index("disease_id").sort_index()
    other = rows.loc[rows.arm.eq(ARMS[1])].set_index("disease_id").sort_index()
    if (base.empty or not base.index.equals(other.index)
            or not base.disease_family_id.equals(other.disease_family_id)):
        raise ValueError("Paired diseases/families differ")
    if base.disease_family_id.isna().any():
        raise ValueError("Missing disease family")
    groups = list(base.groupby("disease_family_id").indices.values())
    rng = np.random.default_rng(seed)
    before = base[list(METRICS)].to_numpy()
    after = other[list(METRICS)].to_numpy()
    ranks = [frame.best_positive_rank.to_numpy(dtype=float) for frame in (base, other)]
    # Missing candidate positives remain zero in recovery metrics. Rank median
    # is explicitly conditional on candidate-positive diseases in both arms.
    def median(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        return float(np.median(values)) if len(values) else float("nan")

    draws = np.empty((iterations, len(METRICS) + 1))
    for i in range(iterations):
        indices = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        draws[i, :-1] = (after[indices] - before[indices]).mean(axis=0)
        draws[i, -1] = median(ranks[1][indices]) - median(ranks[0][indices])
    observed = [*(after - before).mean(axis=0), median(ranks[1]) - median(ranks[0])]
    names = (*METRICS, "median_first_positive_rank")
    return {
        "method": "paired_original_anchor_family_cluster_bootstrap",
        "seed": seed, "iterations": iterations, "families": len(groups),
        "limitations": "Exploratory: original anchors may overlap through MONDO multiple inheritance.",
        "delta_95_percentile_ci": {
            name: {
                "delta": float(observed[i]) if np.isfinite(observed[i]) else None,
                "low": float(np.nanquantile(draws[:, i], .025)) if np.isfinite(draws[:, i]).any() else None,
                "high": float(np.nanquantile(draws[:, i], .975)) if np.isfinite(draws[:, i]).any() else None,
            } for i, name in enumerate(names)
        },
    }
