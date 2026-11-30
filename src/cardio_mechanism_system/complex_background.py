"""Outcome-free, sparse ComplexPortal support with an explicit row budget.

K[receiver, sender] reads a neighbour state; a complex node summarizes its
members, without asserting activity, regulation, or causal direction.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import bmat, csr_matrix, diags

from cardio_mechanism_system.typed_graph import validate_kernel


def _memberships(memberships: pd.DataFrame) -> pd.DataFrame:
    if not {"complex_id", "gene_id"} <= set(memberships):
        raise ValueError("Complex memberships require complex_id and gene_id")
    m = memberships.copy()
    m["complex_id"] = m.complex_id.astype("string")
    m["gene_id"] = m.gene_id.astype("string")
    if (not m.complex_id.str.fullmatch(r"CPX-[1-9]\d*").fillna(False).all()
            or not m.gene_id.str.fullmatch(r"[1-9]\d*").fillna(False).all()
            or m.duplicated(["complex_id", "gene_id"]).any()):
        raise ValueError("Malformed or duplicate canonical complex memberships")
    if (m.groupby("complex_id").gene_id.nunique() < 2).any():
        raise ValueError("Every complex needs at least two distinct mapped member genes")
    return m


def select_task_complexes(
    memberships: pd.DataFrame, task_genes: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select whole complexes with a task member, using no assay outcome labels.

    The task list must come from a declared input-independent knowledge layer.
    Keep all mapped members of selected complexes rather than truncating them
    to the task genes. The returned audit retains every complex decision.
    """
    m = _memberships(memberships)
    if any(not isinstance(g, str) or not g.isascii() or not g.isdecimal()
           or g.startswith("0") for g in task_genes):
        raise ValueError("Task genes require canonical NCBI Gene ID strings")
    m["_task_member"] = m.gene_id.isin(task_genes)
    audit = m.groupby("complex_id", as_index=False, sort=True).agg(
        mapped_member_genes=("gene_id", "nunique"), task_member_genes=("_task_member", "sum"))
    audit["selected"] = audit.task_member_genes.gt(0)
    audit["reason"] = np.where(audit.selected, "has_declared_task_member", "no_declared_task_member")
    audit["input_membership_records"] = audit.mapped_member_genes
    audit["output_membership_records"] = np.where(audit.selected, audit.mapped_member_genes, 0)
    audit["removed_membership_records"] = audit.input_membership_records-audit.output_membership_records
    audit["unresolved_identifiers"] = 0
    selected = set(audit.loc[audit.selected, "complex_id"])
    result = m.loc[m.complex_id.isin(selected)].drop(columns="_task_member").reset_index(drop=True)
    return result, audit


def complex_kernel(
    base: csr_matrix,
    nodes: pd.DataFrame,
    memberships: pd.DataFrame,
    *,
    fraction: float = .1,
) -> tuple[csr_matrix, pd.DataFrame, dict[str, Any]]:
    """Append complexes and reserve a fixed receiving-row gene budget for them.

    For a member gene, old entries are multiplied by ``1-fraction`` and new
    gene-to-complex entries share ``fraction`` uniformly. A complex receives
    the mean of its mapped member genes. Unmapped original rows are unchanged;
    an otherwise isolated member row sums to ``fraction``, not one. Unknown,
    duplicate, malformed, singleton or already-appended complexes fail closed.
    """
    if (not np.isfinite(fraction) or not 0 <= fraction <= 1
            or not {"node_index", "node_type", "node_id"} <= set(nodes)
            or len(nodes) != base.shape[0]
            or not np.array_equal(nodes.node_index.to_numpy(), np.arange(len(nodes)))
            or nodes[["node_type", "node_id"]].duplicated().any()):
        raise ValueError("Invalid complex fraction or original node axis")
    a = csr_matrix(base, dtype=float, copy=True)
    a.eliminate_zeros()
    validate_kernel(a)
    m = _memberships(memberships)
    genes = nodes.loc[nodes.node_type.eq("gene"), ["node_id", "node_index"]]
    if (genes.node_id.isna().any() or genes.node_id.astype(str).duplicated().any()
            or not genes.node_id.astype("string").str.fullmatch(r"[1-9]\d*").all()):
        raise ValueError("Invalid original canonical gene nodes")
    lookup = dict(zip(genes.node_id.astype(str), genes.node_index, strict=True))
    if not set(m.gene_id) <= set(lookup):
        raise ValueError("Complex membership contains unknown gene candidates")
    complex_ids = sorted(set(m.complex_id), key=lambda x: int(x.split("-")[1]))
    if set(complex_ids) & set(nodes.node_id.astype(str)) or nodes.node_type.eq("complex").any():
        raise ValueError("Original axis already contains complex nodes")
    n, count = len(nodes), len(complex_ids)
    gene_ix = m.gene_id.map(lookup).to_numpy(int)
    complex_ix = m.complex_id.map(dict(zip(complex_ids, range(count), strict=True))).to_numpy(int)
    gene_degree = m.groupby("gene_id").complex_id.nunique()
    complex_size = m.groupby("complex_id").gene_id.nunique()
    receive_complex = csr_matrix((fraction/m.gene_id.map(gene_degree).to_numpy(float),
        (gene_ix, complex_ix)), shape=(n, count))
    receive_gene = csr_matrix((1./m.complex_id.map(complex_size).to_numpy(float),
        (complex_ix, gene_ix)), shape=(count, n))
    scale = np.ones(n)
    scale[np.unique(gene_ix)] = 1-fraction
    kernel = bmat([[diags(scale)@a, receive_complex],
                   [receive_gene, csr_matrix((count, count))]], format="csr")
    kernel.eliminate_zeros()
    kernel.sort_indices()
    validate_kernel(kernel)
    additions = pd.DataFrame(dict(node_index=range(n, n+count), node_type=["complex"]*count,
        node_id=complex_ids, node_name=["ComplexPortal "+c for c in complex_ids]))
    extended = pd.concat([nodes.copy(), additions], ignore_index=True)
    # Empty selections are an identity operation on the original node schema.
    if not count:
        extended = nodes.copy().reset_index(drop=True)
    row_mass = np.asarray(kernel.sum(axis=1)).ravel()
    base_mass = np.asarray(a.sum(axis=1)).ravel()
    diagnostics: dict[str, Any] = dict(
        algorithm="receiving_complex_membership_budget", original_nodes=n, complex_nodes=count,
        extended_nodes=len(extended), original_gene_nodes=len(genes), genes_with_complex_membership=len(gene_degree),
        input_membership_records=len(memberships), output_membership_records=len(m),
        removed_records=0, unresolved_identifiers=0, fraction=float(fraction),
        added_bidirectional_membership_entries=int(receive_complex.nnz+receive_gene.nnz),
        maximum_row_mass=float(row_mass.max()) if len(row_mass) else 0.,
        originally_isolated_genes_with_membership=int(np.sum(base_mass[np.unique(gene_ix)] == 0)),
        hpo_rows_unchanged=True, assay_outcomes_used=False, causal_direction_claimed=False,
    )
    return kernel, extended, diagnostics
