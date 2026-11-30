"""Coverage, exact operator masks and relation-mass diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cardio_mechanism_system.joint_model import JointOperator

MASKS = ("mask_PPI", "mask_gene_pathway", "mask_HPO_hierarchy", "mask_pathway_hierarchy", "mask_PPI_without_experiments")


def relation_support(nodes: pd.DataFrame, matrix: csr_matrix) -> dict[str, csr_matrix]:
    """Disjoint type-pair supports with exactly the same sparse entries."""
    if matrix.shape != (len(nodes), len(nodes)) or not np.array_equal(nodes.node_index, np.arange(len(nodes))):
        raise ValueError("Operator/node dimensions differ")
    coo = matrix.tocoo()
    kinds = nodes.node_type.to_numpy()
    a, b = kinds[coo.row], kinds[coo.col]
    codes = np.select([(a=="phenotype")&(b=="phenotype"), (a=="gene")&(b=="gene"),
        ((a=="gene")&(b=="pathway"))|((a=="pathway")&(b=="gene")),
        (a=="pathway")&(b=="pathway"),
        ((a=="phenotype")&(b=="gene"))|((a=="gene")&(b=="phenotype"))],
        ["HPO_hierarchy", "PPI", "gene_pathway", "pathway_hierarchy", "HPO_gene"], default="invalid")
    if (codes=="invalid").any():
        raise ValueError("Unexpected node type relation")
    return {name:csr_matrix((np.ones(int((codes==name).sum())), (coo.row[codes==name], coo.col[codes==name])),
        shape=matrix.shape) for name in ["HPO_hierarchy", "PPI", "gene_pathway", "pathway_hierarchy", "HPO_gene"]}


def mask_operator(operator: JointOperator, support: csr_matrix) -> JointOperator:
    """Delete selected entries without redistributing any other transition mass."""
    if (support.shape != operator.kernel.shape or (support-support.T).nnz
            or not np.isin(support.data, [1.]).all()):
        raise ValueError("Mask must be binary symmetric and dimension matched")
    kernel = (operator.kernel-operator.kernel.multiply(support)).tocsr()
    affinity = (operator.affinity-operator.affinity.multiply(support)).tocsr()
    kernel.eliminate_zeros()
    affinity.eliminate_zeros()
    if (kernel.data < 0).any() or (np.asarray(kernel.sum(axis=1)).ravel()>1+1e-12).any():
        raise ValueError("Masked kernel must be nonnegative substochastic")
    return JointOperator(affinity, kernel, operator.degrees.copy())


def effective_relation_mass(operator: JointOperator, nodes: pd.DataFrame) -> pd.DataFrame:
    """Actual Q row mass after symmetrization, not configured source budgets."""
    supports = relation_support(nodes, operator.kernel)
    table = nodes.copy()
    for name, mask in supports.items():
        table[name+"_mass"] = np.asarray(operator.kernel.multiply(mask).sum(axis=1)).ravel()
    table["total_mass"] = table[[n+"_mass" for n in supports]].sum(axis=1)
    expected = np.asarray(operator.kernel.sum(axis=1)).ravel()
    if not np.allclose(table.total_mass, expected, atol=1e-14):
        raise ValueError("Relation masses fail to reconstruct Q")
    return table


def gene_inflows(
    operator: JointOperator, nodes: pd.DataFrame, scores: np.ndarray, *, continuation: float,
) -> pd.DataFrame:
    """Decompose free-gene fixed-point inflow by neighbor type."""
    if np.asarray(scores).shape != (len(nodes),) or not np.isfinite(scores).all():
        raise ValueError("Invalid inflow scores")
    genes = nodes.loc[nodes.node_type.eq("gene"), ["node_id", "node_index"]].rename(columns={"node_id":"gene_id"}).copy()
    gi = genes.node_index.to_numpy(int)
    for kind in ["phenotype", "gene", "pathway"]:
        values = np.where(nodes.node_type.eq(kind), scores, 0.)
        genes[kind+"_inflow"] = continuation*(operator.kernel@values)[gi]
    genes["total_inflow"] = genes[[k+"_inflow" for k in ["phenotype", "gene", "pathway"]]].sum(axis=1)
    genes["score"] = scores[gi]
    genes["reconstruction_error"] = genes.total_inflow-genes.score
    return genes


def coverage_ledger(
    features: pd.DataFrame, nodes: pd.DataFrame, relations: dict[str, csr_matrix],
    raw_decisions: pd.DataFrame, task_members: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain every candidate and distinguish curation from representation gaps."""
    if features.gene_id.duplicated().any():
        raise ValueError("Duplicate candidate features")
    result = features.copy()
    lookup = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    result["node_index"] = result.gene_id.map(lookup)
    if result.node_index.isna().any():
        raise ValueError("Candidate missing from graph")
    ix = result.node_index.to_numpy(int)
    degree = np.zeros(len(nodes), int)
    for name, matrix in relations.items():
        if matrix.shape != (len(nodes), len(nodes)):
            raise ValueError("Relation dimension mismatch")
        degree += np.diff(matrix.indptr)
    result["isolated"] = degree[ix]==0
    result["HPO_degree"] = np.diff(relations["gene_hpo"].indptr)[ix]
    result["retained_pathway_degree"] = np.diff(relations["gene_pathway"].indptr)[ix]
    audit = raw_decisions.copy()
    audit["candidate_present"] = audit.gene_id.isin(result.gene_id)
    audit["classification_use"] = audit.candidate_present & audit.species.eq("Homo sapiens")
    usable = audit.loc[audit.classification_use]
    annotated = set(usable.gene_id)
    task_ids = set(task_members.pathway_id)
    task_any = set(usable.loc[usable.pathway_id.isin(task_ids), "gene_id"])
    direct_task = set(task_members.loc[task_members.used, "gene_id"])
    result["raw_Reactome_annotation"] = result.gene_id.isin(annotated)
    result["raw_task_annotation"] = result.gene_id.isin(task_any)
    result["direct_task_supported"] = result.gene_id.isin(direct_task)
    result["task_annotation_removed"] = result.raw_task_annotation & ~result.direct_task_supported
    result["curation_gap"] = np.select([result.direct_task_supported, result.task_annotation_removed,
        result.retained_pathway_degree.gt(0), result.raw_Reactome_annotation],
        ["direct_task_member", "task_record_excluded", "retained_other_process_only", "raw_annotations_without_retained_pathway"],
        default="no_resolved_human_Reactome_annotation")
    result["HPO_gap"] = np.where(result.HPO_degree.gt(0), "has_other_or_direct_HPO_knowledge", "no_HPO_gene_relation")
    result["expression_unknown"] = result.expression_percentile_HuH7.isna()
    return result, audit


def ppi_support_audit(
    edges: pd.DataFrame, nodes: pd.DataFrame, ppi: csr_matrix,
) -> tuple[pd.DataFrame, csr_matrix, dict[str, Any]]:
    """Absence of non-transferred experimental scores is a channel fact, not a false-edge label."""
    if edges.duplicated(["gene_a", "gene_b"]).any():
        raise ValueError("Canonical PPI must be unique")
    lookup = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    table = edges.copy()
    a, b = table.gene_a.map(lookup), table.gene_b.map(lookup)
    if a.isna().any() or b.isna().any():
        raise ValueError("Canonical PPI outside graph")
    ai, bi = a.to_numpy(int), b.to_numpy(int)
    table["original_weight"] = np.asarray(ppi[ai, bi]).ravel()
    table["in_default_graph"] = table.original_weight.gt(0)
    retained = table.loc[table.in_default_graph].copy()
    if len(retained)*2 != ppi.nnz or not np.array_equal(retained.weight, retained.original_weight):
        raise ValueError("PPI channel table does not reproduce default graph")
    table["no_nontransferred_experimental_score"] = table.experiments.eq(0)
    table["noise_label_assigned"] = False
    table["row_status"] = np.where(table.in_default_graph, "default_PPI", "below_default_combined_threshold")
    mask = table.in_default_graph & table.no_nontransferred_experimental_score
    x, y = ai[mask], bi[mask]
    support = csr_matrix((np.ones(len(x)*2), (np.r_[x,y], np.r_[y,x])), shape=ppi.shape)
    summary = dict(default_pairs=len(retained), without_nontransferred_experiments=int(mask.sum()),
        with_nontransferred_experiments=int(retained.experiments.gt(0).sum()),
        with_experiments_at_least700=int(retained.experiments.ge(700).sum()),
        with_transferred_experimental_score=int(retained.experiments_transferred.gt(0).sum()),
        false_edge_fraction_identified=False)
    return table, support, summary
