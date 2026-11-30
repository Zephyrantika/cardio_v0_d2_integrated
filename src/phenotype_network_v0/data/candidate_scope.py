"""Resolve entity scope without disease-gene labels or ranking-driven filtering."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

METADATA_COLUMNS = [
    "original_gene_id", "gene_symbol", "tax_id", "scientific_name", "status",
    "current_id", "source_file", "json_pointer",
]
METADATA_AUDIT_COLUMNS = ["original_gene_id", "reason", "source_file", "detail"]


@dataclass(frozen=True)
class CandidateScope:
    """Complete directory decisions, legacy identity accounting and candidate sets."""

    candidates: pd.DataFrame
    protein_coding: pd.DataFrame
    catalogue_decisions: pd.DataFrame
    legacy_decisions: pd.DataFrame
    qc: dict[str, Any]


def parse_gene_summaries(
    batches: list[tuple[str, list[str], dict[str, Any]]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Read only identity/taxonomy fields; never extract disease/function summaries."""
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, str]] = []
    all_requested: set[str] = set()
    for source, requested, payload in batches:
        if not isinstance(payload, dict):
            raise ValueError("Malformed NCBI response object")
        if len(set(requested)) != len(requested) or all_requested & set(requested):
            raise ValueError("Duplicate requested Gene IDs")
        all_requested.update(requested)
        result = payload.get("result", {})
        if not isinstance(result, dict):
            result = {}
        uids = result.get("uids", [])
        if not isinstance(uids, list) or any(not isinstance(uid, str) for uid in uids):
            raise ValueError("Malformed NCBI response UID list")
        if len(set(uids)) != len(uids) or set(uids) - set(requested):
            raise ValueError("Unexpected or duplicate NCBI response UID")
        for gene in requested:
            record = result.get(gene)
            reason, detail = "", ""
            if gene not in uids or not isinstance(record, dict):
                reason, detail = "missing_response_record", str(payload.get("error", ""))
            elif record.get("error"):
                reason, detail = "response_record_error", str(record["error"])
            elif str(record.get("uid", "")) != gene:
                reason = "response_uid_mismatch"
            else:
                organism = record.get("organism", {})
                taxon = organism.get("taxid") if isinstance(organism, dict) else None
                scientific_name = organism.get("scientificname", "") if isinstance(organism, dict) else ""
                if (isinstance(taxon, bool) or not str(taxon).isdecimal()
                        or int(taxon) < 1 or not isinstance(scientific_name, str) or not scientific_name):
                    reason = "missing_or_invalid_taxonomy"
            if reason:
                audit.append({
                    "original_gene_id": gene, "reason": reason, "source_file": source,
                    "detail": detail,
                })
                continue
            rows.append({
                "original_gene_id": gene, "gene_symbol": str(record.get("name", "")),
                "tax_id": str(int(taxon)), "scientific_name": scientific_name,
                "status": str(record.get("status", "")), "current_id": str(record.get("currentid", "")),
                "source_file": source, "json_pointer": f"/result/{gene}",
            })
    return (
        pd.DataFrame(rows, columns=METADATA_COLUMNS),
        pd.DataFrame(audit, columns=METADATA_AUDIT_COLUMNS),
        {
            "input_records": len(all_requested), "output_records": len(rows),
            "removed_records": len(audit), "unresolved_identifiers": len(audit),
        },
    )


def define_candidate_scope(
    catalogue: pd.DataFrame, parent_mapping: pd.DataFrame, metadata: pd.DataFrame,
    *, included_types: set[str], excluded_types: set[str],
) -> CandidateScope:
    """Retain approved human gene types; quarantine unknown identities, not labels."""
    if not {"gene_id", "gene_symbol", "type_of_gene", "tax_id"} <= set(catalogue):
        raise ValueError("Missing catalogue identity fields")
    if not {"original_gene_id", "gene_id", "decision", "retained", "legacy_candidate"} <= set(parent_mapping):
        raise ValueError("Missing parent identifier decisions")
    if included_types & excluded_types or not included_types:
        raise ValueError("Overlapping or empty gene-type policy")
    if (catalogue.gene_id.duplicated().any() or not catalogue.tax_id.eq("9606").all()
            or not catalogue.gene_id.str.fullmatch(r"[1-9]\d*").all()):
        raise ValueError("Invalid current human catalogue")
    unknown_types = set(catalogue.type_of_gene) - (included_types | excluded_types)
    if unknown_types:
        raise ValueError(f"Unspecified gene types; freeze a revised policy first: {sorted(unknown_types)}")
    if metadata.original_gene_id.duplicated().any():
        raise ValueError("Duplicate taxonomy metadata")
    legacy = parent_mapping.loc[parent_mapping.legacy_candidate].copy()
    if legacy.original_gene_id.duplicated().any():
        raise ValueError("Duplicate legacy decisions")
    unresolved_ids = set(legacy.loc[~legacy.retained, "original_gene_id"])
    if set(metadata.original_gene_id) - unresolved_ids:
        raise ValueError("Taxonomy lookup outside unresolved legacy entity scope")
    if not metadata.tax_id.str.fullmatch(r"[1-9]\d*").all():
        raise ValueError("Invalid metadata taxonomy")
    by_metadata = metadata.set_index("original_gene_id").to_dict("index")
    by_catalogue = catalogue.set_index("gene_id").to_dict("index")
    catalogue_decisions = catalogue[["gene_id", "gene_symbol", "type_of_gene", "tax_id"]].copy()
    catalogue_decisions["included"] = catalogue_decisions.type_of_gene.isin(included_types)
    catalogue_decisions["reason"] = catalogue_decisions.included.map({
        True: "included_current_human_gene", False: "excluded_non_gene_entity_type",
    })
    rows = []
    for record in legacy.to_dict("records"):
        gene = record["original_gene_id"]
        canonical = record["gene_id"] if record["retained"] else None
        taxon = name = gene_type = symbol = ""
        included = False
        if record["retained"]:
            if canonical not in by_catalogue:
                raise ValueError("Retained legacy Gene ID missing from parent catalogue")
            entry = by_catalogue[canonical]
            taxon, name = "9606", "Homo sapiens"
            gene_type, symbol = entry["type_of_gene"], entry["gene_symbol"]
            included = gene_type in included_types
            reason = (
                "included_unique_history_replacement" if included and canonical != gene
                else "included_current_human_gene" if included else "excluded_non_gene_entity_type"
            )
        elif gene in by_metadata:
            entry = by_metadata[gene]
            taxon, name, symbol = entry["tax_id"], entry["scientific_name"], entry["gene_symbol"]
            # A live lookup never adds/replaces a human ID absent from the frozen catalogue.
            reason = "excluded_confirmed_nonhuman" if taxon != "9606" else "unresolved_human_catalogue_conflict"
        else:
            reason = "unresolved_identity_metadata"
        rows.append({
            "original_gene_id": gene, "gene_id": canonical, "gene_symbol": symbol,
            "tax_id": taxon, "scientific_name": name, "type_of_gene": gene_type,
            "parent_decision": record["decision"], "included": included, "reason": reason,
        })
    decisions = pd.DataFrame(rows, columns=[
        "original_gene_id", "gene_id", "gene_symbol", "tax_id", "scientific_name",
        "type_of_gene", "parent_decision", "included", "reason",
    ]).astype({"included": bool})
    decisions["canonical_duplicate"] = (
        decisions.gene_id.notna() & decisions.gene_id.duplicated(keep=False)
    )
    candidates = catalogue.loc[catalogue.type_of_gene.isin(included_types)].reset_index(drop=True)
    candidates["in_matched_legacy_scope"] = candidates.gene_id.isin(
        decisions.loc[decisions.included, "gene_id"],
    )
    protein = candidates.loc[candidates.type_of_gene.eq("protein-coding")].reset_index(drop=True)
    unresolved = int(decisions.reason.str.startswith("unresolved_").sum())
    return CandidateScope(candidates, protein, catalogue_decisions, decisions, {
        "catalogue": {
            "input_records": len(catalogue), "output_records": len(candidates),
            "removed_records": len(catalogue) - len(candidates), "unresolved_identifiers": 0,
            "protein_coding_candidates": len(protein),
            "included_type_counts": {str(k): int(v) for k, v in candidates.type_of_gene.value_counts().items()},
        },
        "legacy": {
            "input_records": len(decisions), "output_records": int(decisions.included.sum()),
            "removed_records": int((~decisions.included).sum()), "unresolved_identifiers": unresolved,
            "canonical_unique_candidates": int(decisions.loc[decisions.included, "gene_id"].nunique()),
            "collapsed_duplicate_records": int(decisions.included.sum()) - int(
                decisions.loc[decisions.included, "gene_id"].nunique()
            ),
            "decision_counts": {str(k): int(v) for k, v in decisions.reason.value_counts().items()},
            "nonhuman_taxon_counts": {str(k): int(v) for k, v in decisions.loc[
                decisions.reason.eq("excluded_confirmed_nonhuman"), "tax_id"
            ].value_counts().items()},
        },
        "identity_gate_passed": unresolved == 0,
        "new_candidates": int((~candidates.in_matched_legacy_scope).sum()),
        "labels_read": False, "default_modified": False, "ranking_computed": False,
    })


def trace_reactome_entities(
    raw_path: Path, processed: pd.DataFrame, requested: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Trace pathway participation independently from the entity's actual species."""
    required = {"gene_id", "pathway_id", "evidence_code"}
    if not required <= set(processed):
        raise ValueError("Missing processed Reactome provenance")
    retained = set(map(tuple, processed[list(sorted(required))].itertuples(index=False, name=None)))
    rows, malformed, count = [], [], 0
    with raw_path.open(encoding="utf-8", newline="") as stream:
        for source_row, fields in enumerate(csv.reader(stream, delimiter="\t"), start=1):
            count += 1
            if len(fields) != 6:
                malformed.append({
                    "source_row": source_row, "reason": "malformed_field_count",
                    "original_fields": "\t".join(fields),
                    "in_requested_scope": bool(fields and fields[0] in requested),
                })
                continue
            gene, pathway, _, name, evidence, species = fields
            if gene in requested:
                rows.append({
                    "original_gene_id": gene, "source_row": source_row, "pathway_id": pathway,
                    "pathway_name": name, "pathway_species_label": species, "evidence_code": evidence,
                    "retained_in_legacy_processed": (evidence, gene, pathway) in retained,
                    "interpretation": "pathway_species_is_not_entity_taxonomy",
                })
    trace = pd.DataFrame(rows, columns=[
        "original_gene_id", "source_row", "pathway_id", "pathway_name", "pathway_species_label",
        "evidence_code", "retained_in_legacy_processed", "interpretation",
    ])
    audit = pd.DataFrame(malformed, columns=[
        "source_row", "reason", "original_fields", "in_requested_scope",
    ])
    return trace, audit, {
        "input_records": count, "output_records": len(trace), "removed_records": count - len(trace),
        "malformed_records": len(audit),
        "malformed_requested_records": sum(row["in_requested_scope"] for row in malformed),
        "outside_requested_scope_records": count - len(trace) - len(audit),
        "unresolved_identifiers": len(requested - set(trace.original_gene_id)),
        "requested_identifiers": len(requested),
        "human_pathway_label_records": int(trace.pathway_species_label.eq("Homo sapiens").sum()),
        "legacy_processed_records": int(trace.retained_in_legacy_processed.sum()),
    }
