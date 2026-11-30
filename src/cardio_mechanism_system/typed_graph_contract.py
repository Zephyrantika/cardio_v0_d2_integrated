"""Validate the existing three-node/seven-relation schema without changing it.

This lightweight contract borrows explicit schema and provenance checks from
typed biomedical graph practice. It does not implement BioCypher or Hetionet,
choose evidence, alter weights, or infer biological edge directions.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import issparse, spmatrix

from phenotype_network_v0.graph.graph_builder import RELATION_BUDGET_KEYS

RELATION_TYPES: dict[str, tuple[str, str]] = {
    "hpo_hpo": ("phenotype", "phenotype"),
    "hpo_gene": ("phenotype", "gene"),
    "gene_hpo": ("gene", "phenotype"),
    "gene_gene": ("gene", "gene"),
    "gene_pathway": ("gene", "pathway"),
    "pathway_gene": ("pathway", "gene"),
    "pathway_pathway": ("pathway", "pathway"),
}
CANONICAL_PATTERNS = {
    "phenotype": r"HP:\d{7}", "gene": r"[1-9]\d*", "pathway": r"R-HSA-[1-9]\d*",
}
_COMPILED_PATTERNS = {kind: re.compile(pattern) for kind, pattern in CANONICAL_PATTERNS.items()}
_MONDO_PATTERN = re.compile(r"MONDO:\d{7}")
AUDIT_COLUMNS = ["scope", "relation", "input_row", "source_id", "target_id", "reason", "detail"]


@dataclass(frozen=True)
class TypedRelationInputs:
    """Optional provenance context for the same unmodified relation matrices.

    ``projection_provenance`` is the saved HPO-gene edge table, including
    ``contributing_disease_ids``. Supplying it requires explicit allowed and
    embargo sets. ``node_allowlists`` can bind nodes to external frozen ID
    sets; an absent allowlist never creates new identifiers. A source allowlist
    is checked only when explicitly supplied and requires its declared column.
    """

    matrices: Mapping[str, spmatrix]
    projection_provenance: pd.DataFrame | None = None
    allowed_diseases: frozenset[str] | None = None
    embargo_diseases: frozenset[str] | None = None
    node_allowlists: Mapping[str, frozenset[str]] = field(default_factory=dict)
    source_allowlist: frozenset[str] | None = None
    provenance_source_column: str = "source"


class TypedGraphContractError(ValueError):
    """Invalid graph with complete audit and partial summary for caller storage."""

    def __init__(self, summary: pd.DataFrame, audit: pd.DataFrame) -> None:
        self.summary, self.audit = summary.copy(), audit.copy()
        reasons = ", ".join(sorted(set(audit.reason.astype(str))))
        super().__init__(f"Typed graph contract rejected {len(audit)} records/checks: {reasons}")


def validate_typed_relations(
    nodes: pd.DataFrame,
    relations: Mapping[str, spmatrix] | TypedRelationInputs,
    budget: Mapping[str, Mapping[str, float]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check canonical nodes, sparse typed edges, directions, budgets and lineage.

    Successful calls return seven summary rows and a schema-stable empty audit.
    Invalid input raises ``TypedGraphContractError`` carrying ``summary`` and
    ``audit``; callers may persist both before propagating the error. No input
    is edited, silently filtered, normalized or reclassified. Full graph
    operations use sparse matrices and O(nodes/edges) vectors only.
    """
    context = relations if isinstance(relations, TypedRelationInputs) else TypedRelationInputs(relations)
    rejected: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    def reject(scope: str, reason: str, *, relation: str = "", row: int = -1,
               source: str = "", target: str = "", detail: str = "") -> None:
        rejected.append(dict(scope=scope, relation=relation, input_row=row,
            source_id=source, target_id=target, reason=reason, detail=detail))

    def finish() -> tuple[pd.DataFrame, pd.DataFrame]:
        summary = pd.DataFrame(summaries)
        audit = pd.DataFrame(rejected, columns=AUDIT_COLUMNS)
        if not summary.empty:
            checks = audit.groupby("relation").size() if not audit.empty else pd.Series(dtype="int64")
            summary["rejected_checks"] = summary.relation.map(checks).fillna(0).astype("int64")
            summary["validation_passed"] = audit.empty
        if not audit.empty:
            raise TypedGraphContractError(summary, audit)
        return summary, audit

    required_node_columns = {"node_index", "node_type", "node_id"}
    if not isinstance(nodes, pd.DataFrame) or not required_node_columns <= set(nodes.columns):
        reject("nodes", "missing_node_columns", detail=",".join(sorted(required_node_columns)))
        return finish()
    table = nodes.reset_index(drop=True).copy()
    count = len(table)
    numeric = pd.to_numeric(table.node_index, errors="coerce")
    if np.iscomplexobj(numeric.to_numpy()):
        reject("nodes", "invalid_node_index", detail="complex indices are not permitted")
        return finish()
    valid_index = numeric.notna() & np.isfinite(numeric) & numeric.eq(np.floor(numeric))
    valid_index &= ~table.node_index.map(lambda x: isinstance(x, (bool, np.bool_)))
    valid_index &= numeric.ge(0) & numeric.lt(count)
    for row in np.flatnonzero(~valid_index.to_numpy()):
        reject("nodes", "invalid_node_index", row=int(row), detail=str(table.node_index.iloc[row]))
    duplicate_index = numeric.duplicated(keep=False) & valid_index
    for row in np.flatnonzero(duplicate_index.to_numpy()):
        reject("nodes", "duplicate_node_index", row=int(row), detail=str(table.node_index.iloc[row]))
    original_ids = table.node_id.map(repr)
    table["node_id"] = table.node_id.map(lambda value: value if isinstance(value, str) else "")
    for row in table.itertuples():
        kind, identifier = str(row.node_type), row.node_id
        if kind not in CANONICAL_PATTERNS:
            reject("nodes", "unknown_node_type", row=int(row.Index), source=identifier, detail=kind)
            continue
        if not _COMPILED_PATTERNS[kind].fullmatch(identifier):
            reject("nodes", "noncanonical_node_identifier", row=int(row.Index), source=identifier,
                detail=kind+"; original="+original_ids.iloc[row.Index])
        if kind in context.node_allowlists and identifier not in context.node_allowlists[kind]:
            reject("nodes", "node_outside_registered_allowlist", row=int(row.Index), source=identifier, detail=kind)
    for kind in set(context.node_allowlists)-set(CANONICAL_PATTERNS):
        reject("nodes", "unknown_node_allowlist_type", detail=str(kind))
    duplicates = table.duplicated(["node_type", "node_id"], keep=False)
    for row in np.flatnonzero(duplicates.to_numpy()):
        reject("nodes", "duplicate_typed_node_identifier", row=int(row), source=table.node_id.iloc[row])
    index_ok = bool(valid_index.all() and not duplicate_index.any())
    if index_ok:
        table["node_index"] = numeric.astype(np.int64)
        table = table.sort_values("node_index", kind="stable")
    kinds = table.node_type.astype(str).to_numpy()
    identifiers = table.node_id.astype(str).to_numpy()

    matrices = context.matrices
    if not isinstance(matrices, Mapping):
        reject("relations", "relation_collection_is_not_mapping")
        return finish()
    for name in set(matrices)-set(RELATION_TYPES):
        reject("relations", "unknown_relation", relation=str(name))
    for name in set(RELATION_TYPES)-set(matrices):
        reject("relations", "missing_relation", relation=name)

    # Keep the existing per-source-type budget schema and reject unknown keys.
    weights: dict[str, float] = {}
    if not isinstance(budget, Mapping):
        reject("budget", "budget_is_not_mapping")
        budget = {}
    for source_type in set(budget)-set(CANONICAL_PATTERNS):
        reject("budget", "unknown_budget_source_type", detail=str(source_type))
    for kind in CANONICAL_PATTERNS:
        expected = {key for owner, key in RELATION_BUDGET_KEYS.values() if owner == kind}
        supplied = budget.get(kind, {})
        if not isinstance(supplied, Mapping):
            reject("budget", "invalid_source_budget_mapping", detail=kind)
            supplied = {}
        for key in set(supplied)-expected:
            reject("budget", "unknown_relation_budget", detail=kind+"/"+str(key))
        for relation, (owner, key) in RELATION_BUDGET_KEYS.items():
            if owner != kind:
                continue
            try:
                value = float(supplied[key])
                if isinstance(supplied[key], (bool, np.bool_)) or not np.isfinite(value) or value < 0:
                    raise ValueError("not finite nonnegative numeric")
                weights[relation] = value
            except (KeyError, TypeError, ValueError, OverflowError):
                reject("budget", "missing_or_invalid_relation_budget", relation=relation, detail=kind+"/"+key)
        values = [weights[r] for r, (owner, _) in RELATION_BUDGET_KEYS.items() if owner == kind and r in weights]
        if len(values) == len(expected) and not np.isclose(sum(values), 1., atol=1e-12, rtol=1e-12):
            reject("budget", "source_budget_does_not_sum_to_one", detail=f"{kind}:{sum(values)}")

    valid_matrices: dict[str, spmatrix] = {}
    row_summaries: dict[str, dict[str, Any]] = {}
    for name, (source_type, target_type) in RELATION_TYPES.items():
        matrix = matrices.get(name)
        shape = getattr(matrix, "shape", ())
        dimension_valid = bool(issparse(matrix) and shape == (count, count))
        record = dict(relation=name, source_node_type=source_type, target_node_type=target_type,
            node_count=count, rows=int(shape[0]) if len(shape) > 0 else -1,
            columns=int(shape[1]) if len(shape) > 1 else -1, dimensions_valid=dimension_valid,
            nnz=int(matrix.nnz) if issparse(matrix) else 0, nonnegative=False, finite=False,
            direction_valid=False, reverse_consistent=False, self_loops=0,
            budget=weights.get(name, float("nan")), provenance_rows=0,
            direction_role="symmetric_adjacency_not_causal" if source_type == target_type else "paired_transpose_not_causal")
        summaries.append(record)
        row_summaries[name] = record
        if matrix is None:
            continue
        if not issparse(matrix):
            reject("relations", "relation_matrix_is_not_sparse", relation=name)
            continue
        if not dimension_valid:
            reject("relations", "invalid_matrix_dimensions", relation=name, detail=str(shape)+" expected "+str((count, count)))
            continue
        try:
            if hasattr(matrix, "check_format"):
                matrix.check_format(full_check=True)
            coo = matrix.tocoo(copy=False)
            data = np.asarray(coo.data)
            if data.dtype.kind not in "buif":
                raise TypeError("real numeric weights required")
            finite = np.isfinite(data)
            nonnegative = data >= 0
        except (TypeError, ValueError):
            reject("relations", "nonnumeric_or_complex_relation_weights", relation=name)
            continue
        record["finite"], record["nonnegative"] = bool(finite.all()), bool(nonnegative.all())
        record["self_loops"] = int(np.count_nonzero(coo.row == coo.col))
        for edge in np.flatnonzero(~finite | ~nonnegative):
            reject("relations", "nonfinite_or_negative_weight", relation=name, row=int(edge),
                source=str(coo.row[edge]), target=str(coo.col[edge]), detail=str(data[edge]))
        if index_ok:
            mismatch = (kinds[coo.row] != source_type) | (kinds[coo.col] != target_type)
            record["direction_valid"] = bool(not mismatch.any())
            for edge in np.flatnonzero(mismatch):
                reject("relations", "relation_endpoint_type_mismatch", relation=name, row=int(edge),
                    source=identifiers[coo.row[edge]], target=identifiers[coo.col[edge]],
                    detail=kinds[coo.row[edge]]+"->"+kinds[coo.col[edge]])
        valid_matrices[name] = matrix.tocsr(copy=False)

    for forward, reverse in (("hpo_hpo", "hpo_hpo"), ("gene_gene", "gene_gene"),
                             ("pathway_pathway", "pathway_pathway"), ("hpo_gene", "gene_hpo"),
                             ("gene_pathway", "pathway_gene")):
        if forward not in valid_matrices or reverse not in valid_matrices:
            continue
        difference = valid_matrices[forward]-valid_matrices[reverse].T
        difference.eliminate_zeros()
        consistent = not difference.nnz or bool(np.isfinite(difference.data).all() and np.max(np.abs(difference.data)) <= 1e-12)
        row_summaries[forward]["reverse_consistent"] = consistent
        row_summaries[reverse]["reverse_consistent"] = consistent
        if not consistent:
            reject("relations", "reverse_relation_weight_mismatch", relation=forward, detail="transpose of "+reverse)

    provenance = context.projection_provenance
    if provenance is not None:
        required = {"hpo_id", "gene_id", "weight", "contributing_disease_ids"}
        if not isinstance(provenance, pd.DataFrame) or not required <= set(provenance.columns):
            reject("provenance", "missing_projection_provenance_columns", relation="hpo_gene", detail=",".join(sorted(required)))
            return finish()
        for name in ("hpo_gene", "gene_hpo"):
            row_summaries[name]["provenance_rows"] = len(provenance)
        if context.allowed_diseases is None or context.embargo_diseases is None:
            reject("provenance", "missing_explicit_allowed_or_embargo_scope", relation="hpo_gene")
        allowed = context.allowed_diseases or frozenset()
        embargo = context.embargo_diseases or frozenset()
        if not isinstance(allowed, (set, frozenset)) or not isinstance(embargo, (set, frozenset)):
            reject("provenance", "malformed_allowed_or_embargo_scope", relation="hpo_gene")
            allowed, embargo = frozenset(), frozenset()
        for scope_name, values in (("allowed", allowed), ("embargo", embargo)):
            for disease in values:
                if not isinstance(disease, str) or not _MONDO_PATTERN.fullmatch(disease):
                    reject("provenance", "noncanonical_scope_disease", detail=scope_name+":"+str(disease))
        if allowed & embargo:
            reject("provenance", "allowed_embargo_overlap", detail=",".join(sorted(map(str, allowed & embargo))))
        source_column_present = context.provenance_source_column in provenance.columns
        if context.source_allowlist is not None and not source_column_present:
            reject("provenance", "declared_source_allowlist_without_source_column", detail=context.provenance_source_column)
        node_lookup = {(str(row.node_type), str(row.node_id)): int(row.node_index)
            for row in table.itertuples(index=False)} if index_ok else {}
        seen: set[tuple[str, str]] = set()
        supported_coordinates: set[tuple[int, int]] = set()
        hg = valid_matrices.get("hpo_gene")
        for number, row in enumerate(provenance.to_dict(orient="records")):
            hpo, gene = str(row["hpo_id"]), str(row["gene_id"])
            pair = (hpo, gene)
            if pair in seen:
                reject("provenance", "duplicate_projection_provenance_pair", relation="hpo_gene", row=number, source=hpo, target=gene)
            seen.add(pair)
            a, b = node_lookup.get(("phenotype", hpo)), node_lookup.get(("gene", gene))
            if a is None or b is None:
                reject("provenance", "unknown_projection_node_identifier", relation="hpo_gene", row=number, source=hpo, target=gene)
            else:
                try:
                    value = float(row["weight"])
                    if not np.isfinite(value) or value < 0:
                        raise ValueError("invalid weight")
                    if hg is not None and not np.isclose(float(hg[a, b]), value, atol=1e-12, rtol=1e-12):
                        reject("provenance", "projection_matrix_weight_mismatch", relation="hpo_gene", row=number, source=hpo, target=gene)
                    if value > 0:
                        supported_coordinates.add((a, b))
                except (TypeError, ValueError, OverflowError):
                    reject("provenance", "invalid_projection_provenance_weight", relation="hpo_gene", row=number, source=hpo, target=gene)
            diseases = row["contributing_disease_ids"]
            if not isinstance(diseases, (list, tuple, np.ndarray)) or not len(diseases):
                reject("provenance", "malformed_or_empty_contributing_diseases", relation="hpo_gene", row=number, source=hpo, target=gene)
                continue
            values = [str(d) for d in diseases]
            if len(set(values)) != len(values):
                reject("provenance", "duplicate_contributing_disease", relation="hpo_gene", row=number, source=hpo, target=gene)
            if "contributing_disease_count" in row:
                try:
                    if float(row["contributing_disease_count"]) != len(set(values)):
                        raise ValueError("count mismatch")
                except (TypeError, ValueError, OverflowError):
                    reject("provenance", "contributing_disease_count_mismatch", relation="hpo_gene", row=number, source=hpo, target=gene)
            for disease in values:
                if not _MONDO_PATTERN.fullmatch(disease):
                    reject("provenance", "noncanonical_contributing_disease", relation="hpo_gene", row=number, source=hpo, target=gene, detail=disease)
                if disease not in allowed:
                    reject("provenance", "contributor_outside_allowed", relation="hpo_gene", row=number, source=hpo, target=gene, detail=disease)
                if disease in embargo:
                    reject("provenance", "embargoed_contributor", relation="hpo_gene", row=number, source=hpo, target=gene, detail=disease)
            if context.source_allowlist is not None and source_column_present:
                declared = row[context.provenance_source_column]
                source_values = list(declared) if isinstance(declared, (list, tuple, np.ndarray)) else [declared]
                if not source_values:
                    reject("provenance", "empty_provenance_sources", relation="hpo_gene", row=number, source=hpo, target=gene)
                for source in source_values:
                    if not isinstance(source, str) or source not in context.source_allowlist:
                        reject("provenance", "source_outside_registered_allowlist", relation="hpo_gene", row=number, source=hpo, target=gene, detail=str(source))
        if hg is not None and index_ok:
            coo = hg.tocoo(copy=False)
            for a, b, value in zip(coo.row, coo.col, coo.data, strict=True):
                if value > 0 and (int(a), int(b)) not in supported_coordinates:
                    reject("provenance", "positive_matrix_edge_without_provenance", relation="hpo_gene", source=identifiers[a], target=identifiers[b])
    elif context.source_allowlist is not None:
        reject("provenance", "source_allowlist_requires_projection_provenance")
    return finish()
