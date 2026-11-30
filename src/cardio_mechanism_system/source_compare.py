"""Source-group controls and batched harmonic extension for frozen comparisons."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags


def strict_train_diseases(train: set[str], embargo: set[str], removed: set[str]) -> set[str]:
    """Apply both the historical family embargo and the new source holdout to IC."""
    return train - embargo - removed


def explicit_pmids(values: pd.Series) -> set[str]:
    """Extract explicit PMID tokens only; OMIM numeric IDs are not PubMed IDs."""
    return {match for value in values.fillna("").astype(str)
            for match in re.findall(r"\bPMID\s*:\s*(\d+)\b", value, re.IGNORECASE)}


def shared_publication_sources(queries: pd.DataFrame, sources: pd.DataFrame) -> tuple[set[str], dict[str, Any]]:
    """Remove whole disease groups sharing an explicit query publication."""
    query_pmids = explicit_pmids(queries.reference)
    hits = sources.reference.fillna("").astype(str).map(
        lambda value: bool(set(re.findall(r"\bPMID\s*:\s*(\d+)\b", value, re.IGNORECASE)) & query_pmids))
    selected = set(sources.loc[hits, "disease_id"])
    qc = {"query_rows": len(queries), "query_explicit_pmids": len(query_pmids),
          "query_rows_without_explicit_pmid": int(queries.reference.fillna("").astype(str).map(
              lambda value: not bool(re.search(r"\bPMID\s*:\s*\d+\b", value, re.IGNORECASE))).sum()),
          "background_rows": len(sources), "shared_reference_rows": int(hits.sum()),
          "output_blocked_diseases": len(selected), "unresolved_identifiers": 0,
          "missing_publication_metadata_is_not_source_independence": True}
    return selected, qc


def ontology_closure(seeds: set[str], edges: pd.DataFrame) -> set[str]:
    """Return seeds plus their ancestors and descendants, not siblings."""
    parents: dict[str, set[str]] = defaultdict(set)
    children: dict[str, set[str]] = defaultdict(set)
    for row in edges.itertuples(index=False):
        parents[row.child].add(row.parent)
        children[row.parent].add(row.child)
    result = set(seeds)
    for mapping in (parents, children):
        visited, pending = set(seeds), list(seeds)
        while pending:
            node = pending.pop()
            for adjacent in mapping.get(node, set()) - visited:
                visited.add(adjacent)
                pending.append(adjacent)
        result |= visited
    return result


def mondo_is_a(path: Path) -> pd.DataFrame:
    """Read named is_a relations from the frozen OBO without loading new resources."""
    child, obsolete, parents = "", False, []
    records: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines() + ["[End]"]:
        if line.startswith("["):
            if child and not obsolete:
                records.extend({"child": child, "parent": parent} for parent in parents)
            child, obsolete, parents = "", False, []
        elif line.startswith("id: "):
            child = line[4:].strip()
        elif line.startswith("is_a: "):
            parents.append(line[6:].split()[0])
        elif line == "is_obsolete: true":
            obsolete = True
    return pd.DataFrame(records, columns=["child", "parent"])


def association_relations(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[csr_matrix, csr_matrix]:
    """Map complete audited phenotype/gene edge endpoints or fail closed."""
    hpo = nodes[nodes.node_type.eq("phenotype")].set_index("node_id").node_index
    gene = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
    rows, cols = edges.hpo_id.map(hpo), edges.gene_id.map(gene)
    if rows.isna().any() or cols.isna().any() or edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Unmapped or duplicate association endpoint")
    matrix = csr_matrix((edges.weight.to_numpy(float), (rows.to_numpy(int), cols.to_numpy(int))),
                        shape=(len(nodes), len(nodes)))
    matrix.eliminate_zeros()
    return matrix, matrix.T.tocsr()


def harmonic_kernel(transition: csr_matrix) -> csr_matrix:
    """Reproduce the current symmetrized row-normalized clamped operator."""
    affinity = ((transition + transition.T) * .5).tocsr()
    affinity.setdiag(0)
    affinity.eliminate_zeros()
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    inverse = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
    return (diags(inverse) @ affinity).tocsr()


def batched_clamped(kernel: csr_matrix, seeds: np.ndarray, *, continuation: float,
                    tolerance: float, max_iterations: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve each positive-boundary problem with a separate per-column anchor mask."""
    values = np.asarray(seeds, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if (values.ndim != 2 or values.shape[0] != kernel.shape[0] or not values.shape[1]
            or not np.isfinite(values).all() or (values < 0).any() or (values.sum(axis=0) <= 0).any()
            or not 0 < continuation < 1 or tolerance <= 0 or max_iterations < 1):
        raise ValueError("Invalid harmonic boundary inputs")
    boundary = values / values.sum(axis=0)
    anchors = boundary > 0
    scores = boundary.copy()
    for iteration in range(1, max_iterations + 1):
        updated = continuation * (kernel @ scores)
        updated[anchors] = boundary[anchors]
        difference = float(np.max(np.abs(updated - scores)))
        scores = updated
        if difference <= tolerance:
            break
    else:
        raise ValueError("Batched clamped propagation failed to converge")
    residual = scores - continuation * (kernel @ scores)
    residual[anchors] = 0
    return scores, {"iterations": iteration, "maximum_iteration_difference": difference,
                    "free_equation_max_residual": float(np.max(np.abs(residual))),
                    "boundary_error": float(np.max(np.abs(scores[anchors] - boundary[anchors]))),
                    "converged": True}
