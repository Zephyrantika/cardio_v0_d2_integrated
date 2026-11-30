"""Descriptive module enrichment and selection-unadjusted degree controls."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom, rankdata

from cardio_mechanism_system.io import audit_frame, file_hash, transformation_counts

ENRICHMENT_COLUMNS = [
    "module_id", "resource", "term_id", "term_name", "background_gene_count",
    "term_background_count", "module_eligible_gene_count", "overlap_gene_count",
    "overlap_gene_ids", "p_value", "q_value", "scope",
]


def benjamini_hochberg(values: Sequence[float]) -> np.ndarray:
    """Adjust the entire declared hypothesis family, including zero overlaps."""
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("P values must be finite and between zero and one")
    if not len(p):
        return p
    order = np.argsort(p, kind="stable")
    sorted_q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(sorted_q, 1)
    return result


def module_enrichment(
    modules: pd.DataFrame, candidates: Sequence[str], processed: Path, *, minimum_genes: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Test Reactome/GO with explicit annotated candidate backgrounds.

    BH is applied across all module-term tests per resource per query.
    Modules are selected using this network: these are descriptive tests,
    not post-selection-calibrated significance or independent disease evidence.
    """
    universe = set(map(str, candidates))
    records, audits, metadata = [], [], {"resources": {}, "independent_validation": False}
    for resource, filename, id_column, names_file, name_column in (
        ("Reactome", "reactome_gene_pathway.parquet", "pathway_id", "reactome_pathways.parquet", "pathway_name"),
        ("GO", "go_gene_annotations.parquet", "go_id", "go_terms.parquet", "go_name"),
    ):
        path = processed / filename
        if not path.exists():
            metadata["resources"][resource] = {"status": "missing"}
            continue
        table = pd.read_parquet(path)
        table["gene_id"] = table.gene_id.astype(str)
        bad = ~table.gene_id.isin(universe)
        for row in table.loc[bad, ["gene_id", id_column]].itertuples(index=False, name=None):
            audits.append(dict(field=resource, original_id="|".join(row), resolved_id="", reason="outside_candidate_universe"))
        clean = table.loc[~bad, ["gene_id", id_column]].copy()
        duplicate = clean.duplicated(["gene_id", id_column])
        for row in clean.loc[duplicate].itertuples(index=False, name=None):
            audits.append(dict(field=resource, original_id="|".join(row), resolved_id="", reason="duplicate_annotation"))
        clean = clean.drop_duplicates()
        names_path = processed / names_file
        names = {}
        if names_path.exists():
            terms = pd.read_parquet(names_path)
            obsolete = "obsolete" if "obsolete" in terms else "is_obsolete"
            if obsolete in terms:
                excluded = set(terms.loc[terms[obsolete], id_column].astype(str))
                obsolete_rows = clean[id_column].isin(excluded)
                for row in clean.loc[obsolete_rows].itertuples(index=False, name=None):
                    audits.append(dict(field=resource, original_id="|".join(row), resolved_id="", reason="obsolete_annotation"))
                clean = clean.loc[~obsolete_rows]
            names = terms.drop_duplicates(id_column).set_index(id_column)[name_column].to_dict()
        background = set(clean.gene_id)
        groups = {str(term): set(group.gene_id) for term, group in clean.groupby(id_column, sort=True)}
        eligible = {term: genes for term, genes in groups.items() if len(genes) >= minimum_genes}
        for term, genes in groups.items():
            if term not in eligible:
                audits.append(dict(field=resource, original_id=term, resolved_id="", reason="term_below_minimum_genes"))
        start = len(records)
        for module in modules.itertuples(index=False):
            genes = set(map(str, module.gene_ids)) & background
            for term, annotated in eligible.items():
                overlap = sorted(genes & annotated, key=int)
                records.append({
                    "module_id": module.module_id, "resource": resource, "term_id": term,
                    "term_name": names.get(term, term), "background_gene_count": len(background),
                    "term_background_count": len(annotated), "module_eligible_gene_count": len(genes),
                    "overlap_gene_count": len(overlap), "overlap_gene_ids": overlap,
                    "p_value": float(hypergeom.sf(len(overlap) - 1, len(background), len(annotated), len(genes))) if genes else 1.,
                    "scope": "descriptive_selection_unadjusted_not_independent_validation",
                })
        resource_records = records[start:]
        adjusted = benjamini_hochberg([record["p_value"] for record in resource_records])
        for record, q in zip(resource_records, adjusted, strict=True):
            record["q_value"] = float(q)
        resource_audit = audit_frame([row for row in audits if row["field"] == resource])
        metadata["resources"][resource] = {
            "status": "descriptive_only", "annotation_sha256": file_hash(path),
            "names_sha256": file_hash(names_path) if names_path.exists() else None,
            "annotated_candidate_background": len(background), "eligible_terms": len(eligible),
            "tested_module_term_pairs": len(resource_records),
            "bh_family": "all_modules_x_all_eligible_terms_per_resource_per_query",
            "counts": transformation_counts(resource, len(table), len(clean), resource_audit),
        }
    return pd.DataFrame(records, columns=ENRICHMENT_COLUMNS), audit_frame(audits), metadata


def degree_controls(
    modules: pd.DataFrame, nodes: pd.DataFrame, adjacency: csr_matrix, scores: np.ndarray,
    *, runs: int, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare module PPI density with size/log-degree-bin-matched random sets.

    These samples do not rerun discovery; empirical tail fractions diagnose
    hub/density bias but are not calibrated post-selection p-values.
    """
    if runs < 1:
        raise ValueError("Degree null runs must be positive")
    indices = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(dtype=int)
    ids = nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str).tolist()
    position = dict(zip(ids, indices, strict=True))
    degree = np.asarray(adjacency.getnnz(axis=1)).ravel()
    bins = np.floor(np.log2(degree[indices] + 1)).astype(int)
    groups = {int(bin_id): indices[bins == bin_id] for bin_id in np.unique(bins)}
    weighted = np.asarray(adjacency.sum(axis=1)).ravel()
    corr = None
    if len(indices) > 1 and np.ptp(weighted[indices]) > 0 and np.ptp(scores[indices]) > 0:
        # Equivalent Spearman correlation without invoking dense BLAS, which
        # is not needed by this CPU sparse pipeline and can fail on embedded Windows runtimes.
        x, y = rankdata(weighted[indices]), rankdata(scores[indices])
        x, y = x - x.mean(), y - y.mean()
        corr = float(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y)))
    rng, records, nulls = np.random.default_rng(seed), [], []
    for module in modules.itertuples(index=False):
        selected = np.asarray([position[str(gene)] for gene in module.gene_ids], dtype=int)
        counts = {int(b): int(n) for b, n in zip(*np.unique(np.floor(np.log2(degree[selected] + 1)).astype(int), return_counts=True))}
        denominator = len(selected) * (len(selected) - 1)
        density = adjacency[selected][:, selected].count_nonzero() / denominator if denominator else 0.
        values = []
        for run in range(runs):
            sampled = np.concatenate([rng.choice(groups[b], n, replace=False) for b, n in sorted(counts.items())])
            value = adjacency[sampled][:, sampled].count_nonzero() / denominator if denominator else 0.
            values.append(value)
            nulls.append({"module_id": module.module_id, "run": run, "ppi_density": value})
        records.append({
            "module_id": module.module_id, "gene_count": len(selected),
            "ppi_density": density, "median_ppi_degree": float(np.median(degree[selected])),
            "max_gene_signal_share": float(scores[selected].max() / scores[selected].sum()) if scores[selected].sum() else 0.,
            "null_mean_density": float(np.mean(values)),
            "matched_null_tail_fraction": (1 + sum(value >= density for value in values)) / (runs + 1),
            "null_runs": runs, "scope": "degree_matched_selection_unadjusted_diagnostic_not_significance",
        })
    return (
        pd.DataFrame(records, columns=[
            "module_id", "gene_count", "ppi_density", "median_ppi_degree", "max_gene_signal_share",
            "null_mean_density", "matched_null_tail_fraction", "null_runs", "scope",
        ]),
        pd.DataFrame(nulls, columns=["module_id", "run", "ppi_density"]),
        {"candidate_count": len(indices), "gene_score_weighted_degree_spearman": corr,
         "matching": "exact_size_and_log2_degree_bins_without_replacement",
         "null_runs_per_module": runs, "seed": seed, "post_selection_adjusted": False},
    )
