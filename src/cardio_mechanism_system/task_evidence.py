"""Outcome-free task boundaries and matched pathway controls."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


METHODS = ("A_D0_direct", "B_D0_C0", "C_D1_direct", "D_D1_propagated")
CONTRASTS = ((METHODS[2], METHODS[0]), (METHODS[3], METHODS[1]),
             (METHODS[1], METHODS[0]), (METHODS[3], METHODS[2]))
MATCH_COLUMNS = ("log_members", "mean_log_PPI_degree", "mean_expression", "unknown_expression_fraction")


def task_boundary(
    nodes: pd.DataFrame, hpo_ids: Sequence[str], weights: Sequence[float],
    pathway_ids: Sequence[str] = (), *, task_mass: float = 0.5,
) -> np.ndarray:
    """Preserve the HPO channel; divide a fixed second-channel mass equally."""
    if (len(hpo_ids) != len(weights) or not hpo_ids or len(set(hpo_ids)) != len(hpo_ids)
            or len(set(pathway_ids)) != len(pathway_ids) or not 0 < task_mass < 1
            or nodes.node_id.duplicated().any()
            or not np.array_equal(nodes.node_index, np.arange(len(nodes)))):
        raise ValueError("Invalid task boundary identities, mass or dimensions")
    w = np.asarray(weights, float)
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Invalid HPO weights")
    lookup = nodes.set_index("node_id")
    b = np.zeros(len(nodes))
    for hpo, value in zip(hpo_ids, w/w.sum(), strict=True):
        if hpo not in lookup.index or lookup.loc[hpo, "node_type"] != "phenotype":
            raise ValueError("Unknown HPO boundary")
        b[int(lookup.loc[hpo, "node_index"])] = value * (1-task_mass if pathway_ids else 1.)
    for path in pathway_ids:
        if path not in lookup.index or lookup.loc[path, "node_type"] != "pathway":
            raise ValueError("Unknown pathway boundary")
        b[int(lookup.loc[path, "node_index"])] = task_mass/len(pathway_ids)
    return b


def first_step(kernel: csr_matrix, boundary: np.ndarray, *, continuation: float) -> np.ndarray:
    """One normalized incoming step; no iterative network inference."""
    b = np.asarray(boundary, float)
    if (b.ndim not in {1, 2} or b.shape[0] != kernel.shape[0] or kernel.shape[0] != kernel.shape[1]
            or not np.isfinite(b).all() or (b < 0).any() or not 0 < continuation < 1):
        raise ValueError("Invalid first-step inputs")
    return continuation * (kernel @ b)


def related_pathways(hierarchy: pd.DataFrame, selected: Sequence[str]) -> set[str]:
    """Exclude ancestors and descendants, without excluding sibling pathways."""
    related = set(selected)
    for start, finish in [("parent_pathway_id", "child_pathway_id"),
                          ("child_pathway_id", "parent_pathway_id")]:
        mapping = hierarchy.groupby(start)[finish].agg(list).to_dict()
        seen, pending = set(selected), list(selected)
        while pending:
            for value in mapping.get(pending.pop(), []):
                if value not in seen:
                    seen.add(value)
                    pending.append(value)
        related.update(seen)
    return related


def pathway_features(
    memberships: pd.DataFrame, metadata: pd.DataFrame, features: pd.DataFrame,
    graph_pathways: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use only frozen knowledge, degree and expression; never assay outcomes."""
    if features.gene_id.duplicated().any() or metadata.pathway_id.duplicated().any():
        raise ValueError("Nonunique feature or pathway identity")
    audit = memberships.copy()
    audit["duplicate_pair"] = audit.duplicated(["gene_id", "pathway_id"])
    audit["in_graph"] = audit.pathway_id.isin(graph_pathways)
    audit["feature_known"] = audit.gene_id.isin(features.gene_id)
    audit["used"] = ~audit.duplicate_pair & audit.in_graph & audit.feature_known
    audit["decision"] = np.select([audit.duplicate_pair, ~audit.in_graph, ~audit.feature_known],
        ["duplicate_pair", "pathway_outside_graph", "unresolved_gene_feature"], default="used")
    part = audit.loc[audit.used, ["gene_id", "pathway_id"]].merge(features, on="gene_id", validate="many_to_one")
    part["log_PPI_degree"] = np.log1p(part.PPI_degree)
    part["expression_known"] = part.expression_percentile_HuH7.notna()
    summary = part.groupby("pathway_id", sort=True).agg(members=("gene_id", "size"),
        mean_log_PPI_degree=("log_PPI_degree", "mean"), mean_expression=("expression_percentile_HuH7", "mean"),
        expression_coverage=("expression_known", "mean")).reset_index()
    summary["log_members"] = np.log1p(summary.members)
    summary["unknown_expression_fraction"] = 1-summary.expression_coverage
    summary["mean_expression"] = summary.mean_expression.fillna(.5)
    summary = summary.merge(metadata[["pathway_id", "pathway_name"]], on="pathway_id", validate="one_to_one")
    return summary, audit


def matched_pathway_controls(
    features: pd.DataFrame, hierarchy: pd.DataFrame, selected: Sequence[str], *,
    pool_size: int, draws: int, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nearest fixed background pools; independently sampled, unique per draw."""
    if (features.pathway_id.duplicated().any() or len(set(selected)) != len(selected)
            or not set(selected) <= set(features.pathway_id) or pool_size < len(selected) or draws < 1
            or seed < 0 or not np.isfinite(features[list(MATCH_COLUMNS)].to_numpy(float)).all()):
        raise ValueError("Invalid matching features, target IDs or settings")
    table = features.set_index("pathway_id").sort_index()
    excluded = related_pathways(hierarchy, selected)
    allowed = table.loc[~table.index.isin(excluded)]
    if len(allowed) < pool_size:
        raise ValueError("Insufficient unrelated matching candidates")
    scale = table[list(MATCH_COLUMNS)].std(ddof=0).replace(0., 1.)
    pools, rows = {}, []
    for target in selected:
        distance = (((allowed[list(MATCH_COLUMNS)]-table.loc[target, list(MATCH_COLUMNS)])/scale)**2).sum(axis=1)
        pool = distance.rename("distance_squared").reset_index().sort_values(["distance_squared", "pathway_id"]).head(pool_size)
        pool["distance"] = np.sqrt(pool.distance_squared)
        pool["target_pathway_id"] = target
        pools[target] = pool
    rng = np.random.default_rng(seed)
    for draw in range(draws):
        used: set[str] = set()
        for target in selected:
            available = pools[target].loc[~pools[target].pathway_id.isin(used)]
            row = available.iloc[int(rng.integers(len(available)))]
            used.add(row.pathway_id)
            records: dict[str, Any] = dict(draw=draw, target_pathway_id=target,
                control_pathway_id=row.pathway_id, distance=float(row.distance), approximate_matching=True)
            for column in MATCH_COLUMNS:
                records["target_"+column] = float(table.loc[target, column])
                records["control_"+column] = float(table.loc[row.pathway_id, column])
            rows.append(records)
    return pd.DataFrame(rows), pd.concat(pools.values(), ignore_index=True)


def borrowed_positives(facts: pd.DataFrame, heldout_study: str) -> set[str]:
    """Diagnostic only, after prediction freeze; unknowns never become negatives."""
    other = facts.loc[facts.study_id.ne(heldout_study) & facts.binary_defined.fillna(False)]
    hits = other.detected_increase.fillna(False) | other.detected_decrease.fillna(False)
    return set(other.loc[hits, "gene_id"].astype(str))


def paired_contrasts(
    labels: np.ndarray, scores: dict[str, np.ndarray], *, draws: int, seed: int,
) -> pd.DataFrame:
    """Four paired AP differences and a descriptive factorial interaction."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(labels, bool)
    if (set(scores) != set(METHODS) or y.ndim != 1 or not 0 < y.sum() < len(y) or draws < 1
            or any(np.asarray(v).shape != y.shape or not np.isfinite(v).all() for v in scores.values())):
        raise ValueError("Invalid paired contrasts")
    pairs = list(CONTRASTS)
    names = [arm+"__minus__"+base for arm, base in pairs] + ["interaction"]
    point = {m: float(average_precision_score(y, scores[m])) for m in METHODS}
    def differences(ap: dict[str, float]) -> list[float]:
        values = [ap[a]-ap[b] for a, b in pairs]
        return values+[values[3]-values[2]]
    observed = differences(point)
    values = []
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        ix = rng.integers(0, len(y), len(y))
        if 0 < y[ix].sum() < len(ix):
            values.append(differences({m:float(average_precision_score(y[ix], np.asarray(scores[m])[ix])) for m in METHODS}))
    low, high = np.quantile(values, [.025, .975], axis=0)
    return pd.DataFrame(dict(contrast=names, AP_difference=observed, difference_ci_low=low,
        difference_ci_high=high, valid_draws=len(values), requested_draws=draws,
        scope="descriptive_paired_gene_bootstrap_not_independent_study_CI"))
