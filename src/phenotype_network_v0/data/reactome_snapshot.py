"""Strict, identity-aware Reactome cleaning isolated from historical graph builds."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import pandas as pd

from phenotype_network_v0.data.gene_catalog import build_gene_catalogue
from phenotype_network_v0.data.reactome_parser import CATEGORY_RULES

SOURCE_COLUMNS = {
    "gene_pathway": ["original_gene_id", "pathway_id", "url", "source_pathway_name", "evidence_code", "species"],
    "metadata": ["pathway_id", "pathway_name", "species"],
    "hierarchy": ["parent_pathway_id", "child_pathway_id"],
}
UNRESOLVED_REASONS = {
    "invalid_gene_identifier", "unresolved_gene_identity", "missing_human_pathway_metadata",
    "invalid_human_pathway_identifier", "empty_pathway_name", "ambiguous_pathway_metadata",
    "unknown_hierarchy_endpoint",
}


@dataclass(frozen=True)
class SourceTable:
    """Every correctly shaped row, plus separately preserved malformed lines."""

    rows: pd.DataFrame
    audit: pd.DataFrame
    qc: dict[str, Any]


@dataclass(frozen=True)
class ReactomeSnapshot:
    """Canonical tables and complete source-row decisions, without evaluation labels."""

    tables: dict[str, pd.DataFrame]
    qc: dict[str, Any]


def read_reactome_source(path: Path, kind: str) -> SourceTable:
    """Read literal TSV fields; do not let missing columns become silent empty cells."""
    columns = SOURCE_COLUMNS[kind]
    rows, malformed = [], []
    count = 0
    with path.open(encoding="utf-8", newline="") as stream:
        for count, line in enumerate(stream, start=1):
            text = line.rstrip("\r\n")
            fields = text.split("\t")
            if len(fields) != len(columns):
                malformed.append((count, "malformed_field_count", text, len(fields)))
            else:
                rows.append((count, *fields))
    with path.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        if size:
            stream.seek(-1, 2)
        ends_with_newline = bool(size and stream.read(1) == b"\n")
    return SourceTable(
        pd.DataFrame(rows, columns=["source_row", *columns]),
        pd.DataFrame(malformed, columns=["source_row", "reason", "original_fields", "field_count"]),
        {
            "input_records": count, "output_records": len(rows), "removed_records": len(malformed),
            "unresolved_identifiers": len(malformed), "malformed_records": len(malformed),
            "ends_with_newline": ends_with_newline,
        },
    )


def _reject(frame: pd.DataFrame, mask: pd.Series, reason: str) -> None:
    frame.loc[frame.decision.eq("pending") & mask, "decision"] = reason


def _counts(frame: pd.DataFrame, source: SourceTable) -> dict[str, Any]:
    included = int(frame.decision.eq("included").sum())
    return {
        "input_records": source.qc["input_records"], "output_records": included,
        "removed_records": source.qc["input_records"] - included,
        "malformed_records": source.qc["malformed_records"],
        "unresolved_identifiers": int(frame.decision.isin(UNRESOLVED_REASONS).sum()) + len(source.audit),
        "decision_counts": {str(k): int(v) for k, v in frame.decision.value_counts().items()},
        "ends_with_newline": source.qc["ends_with_newline"],
    }


def clean_reactome_snapshot(
    gene_pathway_path: Path, metadata_path: Path, hierarchy_path: Path,
    catalogue: pd.DataFrame, candidates: pd.DataFrame, history: pd.DataFrame,
    known_nonhuman_ids: set[str], *, minimum_genes: int = 5, maximum_genes: int = 500,
    version: str = "97",
) -> ReactomeSnapshot:
    """Check both pathway species and human entity identity; audit every exclusion."""
    if minimum_genes < 1 or maximum_genes < minimum_genes:
        raise ValueError("Invalid pathway size bounds")
    if candidates.gene_id.duplicated().any() or not set(candidates.gene_id) <= set(catalogue.gene_id):
        raise ValueError("Candidate scope must be a unique subset of the current human catalogue")
    if not candidates.tax_id.eq("9606").all() or set(candidates.gene_id) & known_nonhuman_ids:
        raise ValueError("Candidate species conflict")
    sources = {
        "gene_pathway": read_reactome_source(gene_pathway_path, "gene_pathway"),
        "metadata": read_reactome_source(metadata_path, "metadata"),
        "hierarchy": read_reactome_source(hierarchy_path, "hierarchy"),
    }
    metadata = sources["metadata"].rows.copy()
    metadata["decision"] = "pending"
    _reject(metadata, metadata.species.ne("Homo sapiens"), "not_human_pathway")
    _reject(metadata, ~metadata.pathway_id.str.fullmatch(r"R-HSA-[1-9]\d*"), "invalid_human_pathway_identifier")
    _reject(metadata, metadata.pathway_name.str.strip().eq(""), "empty_pathway_name")
    eligible = metadata.loc[metadata.decision.eq("pending")]
    names_per_id = eligible.groupby("pathway_id").pathway_name.nunique()
    ambiguous = set(names_per_id[names_per_id > 1].index)
    _reject(metadata, metadata.pathway_id.isin(ambiguous), "ambiguous_pathway_metadata")
    _reject(metadata, metadata.loc[metadata.decision.eq("pending")].duplicated("pathway_id").reindex(
        metadata.index, fill_value=False,
    ), "duplicate_pathway_metadata")
    metadata.loc[metadata.decision.eq("pending"), "decision"] = "included"
    pathways = metadata.loc[metadata.decision.eq("included"), ["pathway_id", "pathway_name", "species"]].copy()
    names = pathways.set_index("pathway_id").pathway_name.to_dict()

    genes = sources["gene_pathway"].rows.copy()
    genes["decision"] = "pending"
    _reject(genes, genes.species.ne("Homo sapiens"), "not_human_pathway")
    _reject(genes, ~genes.original_gene_id.str.fullmatch(r"[1-9]\d*"), "invalid_gene_identifier")
    _reject(genes, ~genes.pathway_id.isin(names), "missing_human_pathway_metadata")
    identity_ids = sorted(set(genes.loc[genes.decision.eq("pending"), "original_gene_id"]), key=int)
    identity = build_gene_catalogue(
        # Upstream candidate flags are not identity evidence and must not leak
        # into the schema of empty gene_info audit rows.
        catalogue[["gene_id", "gene_symbol", "type_of_gene", "tax_id", "source_row"]].rename(
            columns={"gene_id": "GeneID", "gene_symbol": "Symbol"},
        ),
        history, identity_ids,
    )
    mapping = identity.legacy_mapping.set_index("original_gene_id")
    genes["gene_id"] = genes.original_gene_id.map(mapping.gene_id)
    _reject(genes, genes.original_gene_id.isin(known_nonhuman_ids), "confirmed_nonhuman_entity")
    _reject(genes, genes.gene_id.isna(), "unresolved_gene_identity")
    _reject(genes, ~genes.gene_id.isin(set(candidates.gene_id)), "excluded_candidate_type")
    valid = genes.loc[genes.decision.eq("pending")].copy()
    sizes = valid.groupby("pathway_id").gene_id.nunique()
    included_pathways = set(sizes[sizes.between(minimum_genes, maximum_genes)].index)
    _reject(genes, ~genes.pathway_id.isin(included_pathways), "excluded_pathway_size")
    duplicates = genes.loc[genes.decision.eq("pending")].duplicated(["gene_id", "pathway_id"]).reindex(
        genes.index, fill_value=False,
    )
    _reject(genes, duplicates, "duplicate_canonical_edge")
    genes.loc[genes.decision.eq("pending"), "decision"] = "included"
    # All source rows/evidence codes survive aggregation, including history merges.
    edge_sources = genes.loc[genes.decision.isin({"included", "duplicate_canonical_edge"})]
    edges = edge_sources.groupby(["gene_id", "pathway_id"], sort=True).agg(
        evidence_codes=("evidence_code", lambda values: sorted(set(values))),
        source_rows=("source_row", lambda values: sorted(map(int, values))),
        original_gene_ids=("original_gene_id", lambda values: sorted(set(values), key=int)),
    ).reset_index()
    edges["pathway_name"] = edges.pathway_id.map(names)
    edges["evidence_code"] = edges.evidence_codes.map("|".join)
    edges["weight"] = edges.pathway_id.map(lambda value: 1.0 / math.sqrt(int(sizes[value])))
    edges["source"], edges["source_version"] = "Reactome", version
    pathways["gene_count"] = pathways.pathway_id.map(sizes).fillna(0).astype(int)
    pathways["included_in_primary_graph"] = pathways.pathway_id.isin(included_pathways)
    pathways["exclusion_reason"] = pathways.gene_count.map(
        lambda size: "below_minimum_genes" if size < minimum_genes else (
            "above_maximum_genes" if size > maximum_genes else ""
        )
    )
    pathways["source_version"] = version
    pathways = pathways.sort_values("pathway_id").reset_index(drop=True)

    hierarchy = sources["hierarchy"].rows.copy()
    hierarchy["decision"] = "pending"
    human_endpoint = hierarchy.parent_pathway_id.str.startswith("R-HSA-") | hierarchy.child_pathway_id.str.startswith("R-HSA-")
    _reject(hierarchy, ~human_endpoint, "not_human_pathway")
    _reject(hierarchy, ~hierarchy.parent_pathway_id.isin(names) | ~hierarchy.child_pathway_id.isin(names),
            "unknown_hierarchy_endpoint")
    _reject(hierarchy, hierarchy.parent_pathway_id.eq(hierarchy.child_pathway_id), "self_relation")
    _reject(hierarchy, ~hierarchy.parent_pathway_id.isin(included_pathways)
            | ~hierarchy.child_pathway_id.isin(included_pathways), "excluded_pathway_size")
    _reject(hierarchy, hierarchy.loc[hierarchy.decision.eq("pending")].duplicated(
        ["parent_pathway_id", "child_pathway_id"],
    ).reindex(hierarchy.index, fill_value=False), "duplicate_hierarchy_relation")
    hierarchy.loc[hierarchy.decision.eq("pending"), "decision"] = "included"
    hierarchy_edges = hierarchy.loc[hierarchy.decision.eq("included"), [
        "parent_pathway_id", "child_pathway_id",
    ]].sort_values(["parent_pathway_id", "child_pathway_id"]).reset_index(drop=True)
    hierarchy_edges["relation_type"] = "has_event"
    hierarchy_edges["source"], hierarchy_edges["source_version"] = "Reactome", version

    registry_rows = []
    for category, pattern in CATEGORY_RULES.items():
        for row in pathways.loc[pathways.pathway_name.str.contains(pattern, case=False, regex=True)].itertuples(index=False):
            registry_rows.append({
                "pathway_id": row.pathway_id, "pathway_name": row.pathway_name, "category": category,
                "rule_pattern": pattern, "included_in_primary_graph": row.included_in_primary_graph,
                "source_version": version,
            })
    registry = pd.DataFrame(registry_rows, columns=[
        "pathway_id", "pathway_name", "category", "rule_pattern", "included_in_primary_graph", "source_version",
    ]).sort_values(["category", "pathway_id"]).reset_index(drop=True)
    identity_audit = identity.audit.copy()
    # Concatenating history and unresolved-ID audits may turn booleans into
    # object columns. Explicit nullable types preserve their schema in Parquet.
    for column in ("retained", "legacy_candidate"):
        if column in identity_audit:
            identity_audit[column] = identity_audit[column].astype("boolean")
    tables = {
        "gene_pathway": edges, "pathways": pathways, "hierarchy": hierarchy_edges,
        "immunometabolic_registry": registry,
        "gene_identity_decisions": identity.legacy_mapping, "gene_identity_audit": identity_audit,
    }
    qc: dict[str, Any] = {}
    for kind, frame in (("gene_pathway", genes), ("metadata", metadata), ("hierarchy", hierarchy)):
        tables[f"{kind}_decisions"] = frame.reset_index(drop=True)
        tables[f"{kind}_format_audit"] = sources[kind].audit
        qc[kind] = _counts(frame, sources[kind])
        if frame.decision.eq("pending").any():
            raise ValueError("Incomplete source row accounting")
    # Unidentified participants remain quarantined; no guess about their taxonomy.
    qc["identity_resolution"] = identity.qc
    participant_decisions = identity.legacy_mapping
    confirmed_nonhuman = participant_decisions.original_gene_id.isin(known_nonhuman_ids)
    confirmed_human = participant_decisions.retained & ~confirmed_nonhuman
    qc["participant_identity"] = {
        "input_unique_original_ids": len(participant_decisions),
        "confirmed_human_original_ids": int(confirmed_human.sum()),
        "confirmed_nonhuman_original_ids": int(confirmed_nonhuman.sum()),
        "unresolved_original_ids": int((~confirmed_human & ~confirmed_nonhuman).sum()),
        "confirmed_human_outside_candidate_scope": int((
            confirmed_human & ~participant_decisions.gene_id.isin(set(candidates.gene_id))
        ).sum()),
        "catalogue_resolution_note": (
            "identity_resolution reports catalogue/history lookup only; "
            "lookup failures include independently confirmed nonhuman entities"
        ),
    }
    qc["pathways_included"] = len(included_pathways)
    qc["genes_with_edges"] = int(edges.gene_id.nunique())
    qc["canonical_edges_unique"] = not edges.duplicated(["gene_id", "pathway_id"]).any()
    qc["all_retained_genes_in_candidate_scope"] = set(edges.gene_id) <= set(candidates.gene_id)
    qc["schema_gate_passed"] = all(
        source.qc["input_records"] > 0 and source.qc["malformed_records"] == 0
        and source.qc["ends_with_newline"] for source in sources.values()
    )
    return ReactomeSnapshot(tables, qc)


def compare_pathway_edges(
    historical: pd.DataFrame, legacy_recleaned: pd.DataFrame, complete: pd.DataFrame,
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Separate cleaning-policy effects from completion effects, without labels."""
    def pairs(frame: pd.DataFrame) -> set[tuple[str, str]]:
        return set(frame[["gene_id", "pathway_id"]].itertuples(index=False, name=None))

    old, fixed_old, fixed_new = pairs(historical), pairs(legacy_recleaned), pairs(complete)
    rows = []
    summary: dict[str, Any] = {}
    for name, before, after in (
        ("historical_to_legacy_recleaned", old, fixed_old),
        ("legacy_recleaned_to_complete", fixed_old, fixed_new),
    ):
        changes = {"retained": before & after, "added": after - before, "removed": before - after}
        summary[name] = {"before_edges": len(before), "after_edges": len(after),
                         **{kind: len(values) for kind, values in changes.items()}}
        rows.extend((name, kind, gene, pathway)
                    for kind, values in changes.items() for gene, pathway in sorted(values))
    change_table = pd.DataFrame(rows, columns=["comparison", "change", "gene_id", "pathway_id"])
    coverage = candidates[["gene_id", "type_of_gene", "in_matched_legacy_scope"]].copy().reset_index(drop=True)
    for name, frame in (("legacy_recleaned", legacy_recleaned), ("complete", complete)):
        count = frame.groupby("gene_id").pathway_id.nunique()
        coverage[f"{name}_pathways"] = coverage.gene_id.map(count).fillna(0).astype(int)
    for scope, mask in (
        ("main_scope", pd.Series(True, index=coverage.index)),
        ("matched_legacy_scope", coverage.in_matched_legacy_scope),
    ):
        selected = coverage.loc[mask]
        old_support, new_support = selected.legacy_recleaned_pathways.gt(0), selected.complete_pathways.gt(0)
        summary[scope] = {
            "candidates": len(selected), "legacy_recleaned_with_pathways": int(old_support.sum()),
            "complete_with_pathways": int(new_support.sum()),
            "newly_supported": int((~old_support & new_support).sum()),
            "lost_support": int((old_support & ~new_support).sum()),
            "complete_without_pathways": int((~new_support).sum()),
        }
    return change_table, coverage, summary
