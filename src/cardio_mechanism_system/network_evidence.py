"""Keep molecular-background evidence channels distinct from functional labels."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix

METHODS = ("C0_baseline", "G1_experimental700", "G2_novel_experimental400")


def canonical_evidence(source: pd.DataFrame, catalog: pd.DataFrame,
                       mapping: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve every processed source ordinal and aggregate channels by max."""
    required = {"gene_a", "gene_b", "experiments", "experiments_transferred", "combined_score", "weight"}
    if not required <= set(source) or catalog.gene_id.duplicated().any():
        raise ValueError("Complete STRING channels and unique candidate IDs required")
    if mapping.original_gene_id.duplicated().any():
        raise ValueError("Ambiguous frozen gene history")
    known = set(catalog.gene_id.astype(str))
    kept = mapping.loc[mapping.retained & mapping.gene_id.isin(known)]
    lookup = dict(zip(kept.original_gene_id, kept.gene_id, strict=True))
    lookup.update({g:g for g in known})
    audit = source.reset_index(drop=True).copy()
    audit.insert(0, "processed_source_row", np.arange(len(audit)))
    audit = audit.rename(columns={"gene_a":"original_gene_a", "gene_b":"original_gene_b"})
    audit["gene_a"] = audit.original_gene_a.map(lookup)
    audit["gene_b"] = audit.original_gene_b.map(lookup)
    audit["reason"] = "accepted"
    numeric = audit[["experiments", "experiments_transferred", "combined_score", "weight"]].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(numeric).all(axis=1) & numeric.experiments.between(0, 1000) & numeric.experiments_transferred.between(0, 1000) & numeric.combined_score.between(400, 1000) & numeric.weight.between(0, 1)
    audit.loc[~valid, "reason"] = "invalid_channel_value"
    audit.loc[audit.gene_a.isna() | audit.gene_b.isna(), "reason"] = "unresolved_or_outside_catalog"
    audit.loc[audit.reason.eq("accepted") & audit.gene_a.eq(audit.gene_b), "reason"] = "canonical_self_edge"
    ix = audit.reason.eq("accepted")
    a, b = audit.loc[ix, "gene_a"].astype("int64"), audit.loc[ix, "gene_b"].astype("int64")
    audit.loc[ix, "gene_a"] = np.minimum(a, b).astype(str)
    audit.loc[ix, "gene_b"] = np.maximum(a, b).astype(str)
    audit["collapsed_duplicate"] = False
    audit.loc[ix, "collapsed_duplicate"] = audit.loc[ix].duplicated(["gene_a", "gene_b"], keep="first").to_numpy()
    selected = audit.loc[ix, ["gene_a", "gene_b", "processed_source_row"]].join(numeric.loc[ix])
    edges = selected.groupby(["gene_a", "gene_b"], as_index=False, sort=True).agg(
        experiments=("experiments", "max"), experiments_transferred=("experiments_transferred", "max"),
        combined_score=("combined_score", "max"), weight=("weight", "max"),
        source_records=("processed_source_row", "size"))
    return edges, audit


def molecular_matrix(edges: pd.DataFrame, nodes: pd.DataFrame, *, weight_column: str) -> csr_matrix:
    """Expand unique canonical gene pairs into symmetric full-size sparse storage."""
    if (edges.duplicated(["gene_a", "gene_b"]).any() or edges.gene_a.eq(edges.gene_b).any()
            or not np.array_equal(nodes.node_index, np.arange(len(nodes)))):
        raise ValueError("Unique nonself pairs and contiguous node indices required")
    indices = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    a, b = edges.gene_a.map(indices), edges.gene_b.map(indices)
    w = edges[weight_column].to_numpy(float)
    if a.isna().any() or b.isna().any() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Missing gene endpoint or invalid molecular weight")
    return coo_matrix((np.r_[w, w], (np.r_[a.to_numpy(int), b.to_numpy(int)], np.r_[b.to_numpy(int), a.to_numpy(int)])),
        shape=(len(nodes), len(nodes))).tocsr()


def evidence_variants(edges: pd.DataFrame, nodes: pd.DataFrame, baseline: csr_matrix,
                      *, high: int, medium: int) -> tuple[dict[str, csr_matrix], pd.DataFrame]:
    """Change only the PPI layer; transferred evidence cannot qualify an edge."""
    if not 0 < medium <= high <= 1000 or baseline.shape != (len(nodes), len(nodes)):
        raise ValueError("Invalid prespecified thresholds or graph shape")
    if (baseline-baseline.T).nnz or baseline.diagonal().any() or (baseline.data < 0).any():
        raise ValueError("Baseline PPI must be symmetric nonnegative and nonself")
    indices = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    audit = edges.copy()
    a, b = audit.gene_a.map(indices), audit.gene_b.map(indices)
    if a.isna().any() or b.isna().any():
        raise ValueError("Source identity absent from graph")
    audit["original_weight"] = np.asarray(baseline[a.to_numpy(int), b.to_numpy(int)]).ravel()
    audit["existing_pair"] = audit.original_weight.gt(0)
    audit["G1_included"] = audit.experiments.ge(high)
    audit["G2_new_pair"] = audit.experiments.ge(medium) & ~audit.existing_pair
    audit["experiment_weight"] = audit.experiments/1000.
    subset = molecular_matrix(audit.loc[audit.G1_included], nodes, weight_column="experiment_weight")
    addition = molecular_matrix(audit.loc[audit.G2_new_pair], nodes, weight_column="experiment_weight")
    if baseline.multiply(addition).nnz:
        raise ValueError("New evidence would change an existing pair")
    return {METHODS[0]:baseline.copy(), METHODS[1]:subset, METHODS[2]:(baseline+addition).tocsr()}, audit


def graph_coverage(relations: dict[str, csr_matrix], nodes: pd.DataFrame,
                   catalog: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Separate a retained candidate from a gene with usable graph relationships."""
    all_degree = np.zeros(len(nodes), dtype=np.int64)
    for matrix in relations.values():
        all_degree += np.diff(matrix.tocsr().indptr)
    genes = nodes.loc[nodes.node_type.eq("gene"), ["node_id", "node_index"]].rename(columns={"node_id":"gene_id"})
    genes = catalog[["gene_id", "gene_symbol", "type_of_gene"]].merge(genes, on="gene_id", validate="one_to_one")
    if len(genes) != len(catalog):
        raise ValueError("Candidate universe changed")
    ix = genes.node_index.to_numpy(int)
    genes["PPI_degree"] = np.diff(relations["gene_gene"].indptr)[ix]
    genes["pathway_degree"] = np.diff(relations["gene_pathway"].indptr)[ix]
    genes["HPO_degree"] = np.diff(relations["gene_hpo"].indptr)[ix]
    genes["isolated"] = all_degree[ix] == 0
    pc = genes.type_of_gene.eq("protein-coding")
    return genes, dict(candidate_genes=len(genes), protein_coding_genes=int(pc.sum()),
        PPI_genes=int(genes.PPI_degree.gt(0).sum()), PPI_protein_coding=int((genes.PPI_degree.gt(0)&pc).sum()),
        isolated_genes=int(genes.isolated.sum()), isolated_protein_coding=int((genes.isolated&pc).sum()),
        unique_PPI_pairs=relations["gene_gene"].nnz//2)
