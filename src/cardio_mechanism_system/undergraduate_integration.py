"""Audited module import and deterministic transfer of the D2 swap heuristic.

Method reference: Zephyrantika/cvd_v1_d2, 09af266, code/60_lam_refine.py.
This implementation does not import upstream grades as validated significance.

本模块只移植了核心邻居交换，属于算法片段。方向二的完整流程（26 候选选点、
100 次扰动共识、A/B/C 分级）已随仓库 v1d2_full/ 一并发布，入口见
scripts/run_v1d2_full.py 与 docs/v1d2_full_integration.md。
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

AUDIT_COLUMNS = ["disease_id", "original_id", "reason", "detail"]


def validate_fold_receipt(qc: dict[str, Any], leakage: dict[str, Any]) -> None:
    """Require the existing explicit fold checks, with no missing-key fallback."""
    required = {"disease_sets_disjoint", "family_sets_disjoint", "hpo_gene_edges_train_only",
        "no_direct_answer_edges", "no_test_contributors", "no_validation_contributors"}
    checks = leakage.get("checks", {})
    if (qc.get("converged") is not True or not required <= checks.keys()
            or any(value is not True for value in checks.values())
            or leakage.get("direct_answer_edge_count") != 0):
        raise ValueError("Explicit passing leakage and convergence receipts required")


def import_modules(
    table: pd.DataFrame, folds: pd.DataFrame, candidate_genes: set[str], *, source: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Retain provenance, quarantine unresolved IDs, and expose fold disagreement."""
    required = {"disease_id", "fold", "n_genes", "gene_ids", "grade"}
    if not required.issubset(table.columns) or table.disease_id.duplicated().any():
        raise ValueError("One source module per disease with required columns is required")
    local = dict(zip(folds.disease_id.astype(str), folds.fold.astype(int)))
    registry, members, audit = [], [], []
    tokens = 0
    for row in table.to_dict("records"):
        disease = str(row["disease_id"])
        values = str(row["gene_ids"]).split(",")
        tokens += len(values)
        if not re.fullmatch(r"MONDO:\d{7}", disease) or disease not in local:
            audit.append(dict(disease_id=disease, original_id=disease,
                reason="disease_outside_local_cohort", detail=str(len(values))))
            continue
        resolved: set[str] = set()
        for original in values:
            gene = original.strip()
            reason = ("malformed_gene" if not re.fullmatch(r"[1-9]\d*", gene)
                else "gene_outside_candidate_catalog" if gene not in candidate_genes
                else "duplicate_member" if gene in resolved else "")
            if reason:
                audit.append(dict(disease_id=disease, original_id=original, reason=reason, detail=""))
            else:
                resolved.add(gene)
        if int(row["n_genes"]) != len(resolved):
            audit.append(dict(disease_id=disease, original_id=str(row["n_genes"]),
                reason="declared_size_mismatch", detail=str(len(resolved))))
        if int(row["fold"]) != local[disease]:
            audit.append(dict(disease_id=disease, original_id=str(row["fold"]),
                reason="fold_disagreement", detail=str(local[disease])))
        key = disease+":d2_external"
        registry.append(dict(module_id=key, disease_id=disease, source=source,
            source_fold=int(row["fold"]), local_fold=local[disease],
            fold_agrees=int(row["fold"]) == local[disease], gene_count=len(resolved),
            author_grade=str(row["grade"]), validation_status="unverified_external_module",
            usable_as_local_cv_prediction=False))
        members.extend(dict(module_id=key, disease_id=disease, gene_id=g,
            original_gene_id=g, source=source) for g in sorted(resolved, key=int))
    issues = pd.DataFrame(audit, columns=AUDIT_COLUMNS)
    counts = dict(input_modules=len(table), output_modules=len(registry),
        removed_modules=len(table)-len(registry), input_member_tokens=tokens,
        output_members=len(members), removed_member_tokens=tokens-len(members),
        unresolved_records=int(issues.reason.isin(["disease_outside_local_cohort",
            "gene_outside_candidate_catalog", "malformed_gene"]).sum()),
        reason_counts={str(k): int(v) for k, v in issues.reason.value_counts().items()})
    return pd.DataFrame(registry), pd.DataFrame(members), issues, counts


def ppi_adjacency(edges: pd.DataFrame) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Build a small-module lookup, auditing invalid, duplicate and self edges."""
    adjacency: dict[str, dict[str, float]] = {}
    audit = []
    for row in edges.itertuples(index=False):
        a, b, weight = str(row.gene_a), str(row.gene_b), float(row.weight)
        reason = ("malformed_edge" if not all(re.fullmatch(r"[1-9]\d*", x) for x in (a,b))
            or not np.isfinite(weight) or weight <= 0 else "self_edge" if a == b
            else "duplicate_edge" if b in adjacency.get(a, {}) else "")
        if reason:
            audit.append(dict(disease_id="", original_id=a+"|"+b, reason=reason, detail=str(weight)))
        if reason not in {"", "duplicate_edge"}:
            continue
        weight = max(weight, adjacency.get(a, {}).get(b, 0.0))
        adjacency.setdefault(a, {})[b] = weight
        adjacency.setdefault(b, {})[a] = weight
    return adjacency, pd.DataFrame(audit, columns=AUDIT_COLUMNS)


def topology(genes: set[str], adjacency: dict[str, dict[str, float]]) -> dict[str, float | int]:
    """Compute topology on exactly the supplied members; count isolated genes."""
    degrees = [sum(w for g,w in adjacency.get(x, {}).items() if g in genes) for x in sorted(genes)]
    edge_ends = sum(sum(g in genes for g in adjacency.get(x, {})) for x in genes)
    remaining, components = set(genes), 0
    while remaining:
        components += 1
        stack = [min(remaining, key=int)]
        remaining.remove(stack[0])
        while stack:
            new = set(adjacency.get(stack.pop(), {})) & remaining
            remaining -= new
            stack.extend(sorted(new, key=int))
    total = sum(degrees)
    return dict(gene_count=len(genes), density=edge_ends/(len(genes)*(len(genes)-1)) if len(genes)>1 else 0.,
        hub=2*max(degrees, default=0.)/total if total else 1.,
        components=components, connected=int(components == 1))


def specificity(own: np.ndarray, background: np.ndarray, columns: list[int]) -> float:
    """Return the author's standardized mean percentile statistic."""
    if len(columns) < 5 or background.ndim != 2 or background.shape[0] < 2:
        raise ValueError("Specificity requires five members and at least two backgrounds")
    means = background[:, columns].mean(axis=1)
    return float((own[columns].mean()-means.mean())/(means.std(ddof=1)+1e-9))


def refine_module(
    initial: set[str], own: np.ndarray, background: np.ndarray, gene_ids: list[str],
    frequency: dict[str, float], adjacency: dict[str, dict[str, float]], *,
    top_k: int = 200, steps: int = 10, lam: float = 1., mu: float = 1.,
) -> tuple[set[str], list[dict[str, Any]]]:
    """Apply a fixed deterministic neighbour-swap rule without disease–gene labels."""
    own, background = np.asarray(own, float), np.asarray(background, float)
    if (len(set(gene_ids)) != len(gene_ids) or own.shape != (len(gene_ids),)
            or background.ndim != 2 or background.shape[1] != len(gene_ids)
            or background.shape[0] < 2 or not np.isfinite(own).all()
            or not np.isfinite(background).all() or steps < 0 or top_k < 1
            or not np.isfinite([lam, mu]).all() or lam < 0 or mu < 0):
        raise ValueError("Finite aligned scores, nonnegative parameters and backgrounds required")
    position = {g: i for i,g in enumerate(gene_ids)}
    if len(initial) < 5 or not initial <= position.keys():
        raise ValueError("Five mapped initial members required")
    if any(not np.isfinite(x) or not 0 <= x <= 1 for x in frequency.values()):
        raise ValueError("Consensus frequencies must be in [0,1]")
    rank_key = lambda g: (-own[position[g]], int(g))
    candidate = set(sorted(gene_ids, key=rank_key)[:top_k])

    def objective(genes: set[str]) -> float:
        cols = [position[g] for g in sorted(genes, key=int)]
        return (specificity(own, background, cols)+lam*np.mean([frequency.get(g,0.) for g in sorted(genes,key=int)])
            -mu*float(topology(genes,adjacency)["hub"]))

    current, trace = set(initial), []
    for step in range(steps):
        pool: set[str] = set()
        for gene in sorted(current, key=int):
            pool.update(adjacency.get(gene, {}))
        pool = (pool & candidate)-current
        weakest = sorted(current, key=lambda g:(own[position[g]],int(g)))[:5]
        best, value = None, objective(current)
        for out_gene in weakest:
            for in_gene in sorted(pool, key=rank_key)[:10]:
                trial = (current-{out_gene}) | {in_gene}
                score = objective(trial)
                if score > value+1e-12:
                    best, value = (out_gene,in_gene), score
        if best is None:
            break
        before = objective(current)
        current = (current-{best[0]}) | {best[1]}
        trace.append(dict(step=step+1, removed_gene=best[0], added_gene=best[1],
            objective_before=before, objective_after=value))
    return current, trace


def background_diseases(
    diseases: list[str], families: dict[str, str], phenotypes: dict[str, set[str]],
    ic: dict[str, float], *, count: int = 20,
) -> dict[str, list[str]]:
    """Use phenotype-only similarity and exclude the full target disease family."""
    if len(set(diseases)) != len(diseases) or any(d not in families for d in diseases) or count < 2:
        raise ValueError("Unique diseases, complete families and at least two backgrounds required")
    mass = {d:sum(ic.get(t,0.) for t in sorted(phenotypes.get(d,set()))) for d in diseases}
    result = {}
    for disease in diseases:
        scores = []
        for other in diseases:
            if families[disease] == families[other]:
                continue
            shared = phenotypes.get(disease,set()) & phenotypes.get(other,set())
            similarity = sum(ic.get(t,0.) for t in sorted(shared))/(np.sqrt(mass[disease]*mass[other])+1e-9)
            scores.append((float(similarity), other))
        result[disease] = [d for _,d in sorted(scores,key=lambda v:(-v[0],v[1]))[:count]]
        if len(result[disease]) < 2:
            raise ValueError("Insufficient nonfamily backgrounds")
    return result


def paired_family_bootstrap(
    paired: pd.DataFrame, *, seed: int, draws: int = 2000,
) -> dict[str, float | int]:
    """Bootstrap macro-recall differences by family, retaining all disease rows."""
    if draws < 1 or paired.empty or paired.disease_id.duplicated().any():
        raise ValueError("Nonempty unique paired diseases required")
    groups = [g.delta.to_numpy(float) for _,g in paired.groupby("disease_family_id",sort=True)]
    if not all(np.isfinite(g).all() for g in groups):
        raise ValueError("Finite paired deltas required")
    sums, sizes = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(groups),size=(draws,len(groups)))
    values = sums[indices].sum(axis=1)/sizes[indices].sum(axis=1)
    return dict(diseases=len(paired),families=len(groups),delta=float(paired.delta.mean()),
        ci_low=float(np.quantile(values,.025)),ci_high=float(np.quantile(values,.975)),draws=draws)
