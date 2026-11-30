"""Define candidates from a global human gene catalogue, never evaluation labels."""

from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class GeneCatalogue:
    """Valid candidates, legacy-ID decisions and complete count accounting."""

    candidates: pd.DataFrame
    legacy_mapping: pd.DataFrame
    audit: pd.DataFrame
    qc: dict[str, Any]


def read_human_gene_table(
    path: Path, *, required: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Stream NCBI tables; audit other species by taxon and all malformed rows."""
    opener = gzip.open if path.suffix == ".gz" else Path.open
    records: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    taxa: dict[str, dict[str, int]] = {}
    count = 0
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        header = next(reader)
        header[0] = header[0].lstrip("#")
        if len(set(header)) != len(header) or not required <= set(header):
            raise ValueError(f"Invalid NCBI table header: {path}")
        tax_index = header.index("tax_id")
        for row in reader:
            count += 1
            if len(row) != len(header):
                malformed.append({
                    "source_row": reader.line_num, "reason": "malformed_field_count",
                    "original_fields": "\t".join(row), "record_count": 1,
                })
            elif row[tax_index] != "9606":
                taxon = row[tax_index]
                entry = taxa.setdefault(taxon, {
                    "record_count": 0, "first_source_row": reader.line_num,
                    "last_source_row": reader.line_num,
                })
                entry["record_count"] += 1
                entry["last_source_row"] = reader.line_num
            else:
                records.append({"source_row": reader.line_num, **dict(zip(header, row, strict=True))})
    exclusions = pd.DataFrame([
        *malformed,
        *[{"tax_id": taxon, "reason": "not_human_taxon", **entry} for taxon, entry in sorted(taxa.items())],
    ], columns=[
        "source_row", "reason", "original_fields", "record_count", "tax_id",
        "first_source_row", "last_source_row",
    ])
    removed = len(malformed) + sum(entry["record_count"] for entry in taxa.values())
    if count != len(records) + removed:
        raise ValueError("NCBI stream count imbalance")
    return pd.DataFrame(records, columns=["source_row", *header]), exclusions, {
        "input_records": count, "output_records": len(records), "removed_records": removed,
        "malformed_records": len(malformed), "other_species_records": removed - len(malformed),
        "unresolved_identifiers": len(malformed),
        "other_species_audit": "taxon counts plus first/last physical source rows; raw is retained",
    }


def build_gene_catalogue(
    info: pd.DataFrame, history: pd.DataFrame, legacy_ids: list[str],
    *, additional_ids: list[str] | None = None,
) -> GeneCatalogue:
    """Keep every valid current human Gene ID; resolve only unique history chains."""
    if not {"tax_id", "GeneID", "Symbol", "type_of_gene", "source_row"} <= set(info):
        raise ValueError("Missing gene_info fields")
    if not {"tax_id", "GeneID", "Discontinued_GeneID", "source_row"} <= set(history):
        raise ValueError("Missing gene_history fields")
    if not info.tax_id.eq("9606").all() or not history.tax_id.eq("9606").all():
        raise ValueError("Catalogue builder accepts human rows only")
    valid = info.GeneID.str.fullmatch(r"[1-9]\d*")
    duplicate = info.loc[valid].duplicated("GeneID", keep=False)
    if duplicate.any():
        raise ValueError("Duplicate current human Gene IDs")
    active = info.loc[valid].copy()
    active_ids = set(active.GeneID)
    audit = info.loc[~valid].copy()
    audit["source"] = "gene_info"
    audit["reason"] = "invalid_current_gene_identifier"
    transitions: dict[str, set[str]] = {}
    history_audits: list[dict[str, Any]] = []
    seen_history: set[tuple[str, str]] = set()
    for row in history.itertuples(index=False):
        old, new = str(row.Discontinued_GeneID), str(row.GeneID)
        if not old.isdecimal() or int(old) < 1 or (new != "-" and (not new.isdecimal() or int(new) < 1)):
            history_audits.append({
                **row._asdict(), "source": "gene_history", "reason": "invalid_history_identifier",
            })
            continue
        if (old, new) in seen_history:
            history_audits.append({
                **row._asdict(), "source": "gene_history", "reason": "duplicate_history_transition",
            })
            continue
        seen_history.add((old, new))
        transitions.setdefault(old, set()).add(new)
    if active_ids & set(transitions):
        raise ValueError("A Gene ID cannot be both current and discontinued in frozen snapshots")

    def resolve(gene: str) -> tuple[str | None, str, list[str]]:
        current, chain = gene, []
        while current not in active_ids:
            if not current.isdecimal() or int(current) < 1:
                return None, "invalid_legacy_identifier", chain
            if current in chain:
                return None, "cyclic_gene_history", chain
            chain.append(current)
            options = transitions.get(current, set())
            if not options:
                return None, "absent_from_human_catalogue_and_history", chain
            if len(options) != 1:
                return None, "ambiguous_gene_history", chain
            current = next(iter(options))
            if current == "-":
                return None, "discontinued_without_replacement", chain
        return current, "current_identifier" if current == gene else "unique_history_replacement", chain

    decisions = []
    legacy_set = set(legacy_ids)
    if len(legacy_set) != len(legacy_ids):
        raise ValueError("Duplicate legacy candidate identifiers")
    for gene in sorted(legacy_set | set(additional_ids or []), key=str):
        canonical, reason, chain = resolve(str(gene))
        decisions.append({
            "original_gene_id": str(gene), "gene_id": canonical, "decision": reason,
            "history_chain": chain, "retained": canonical is not None,
            "legacy_candidate": str(gene) in legacy_set,
        })
    mapping = pd.DataFrame(decisions, columns=[
        "original_gene_id", "gene_id", "decision", "history_chain", "retained", "legacy_candidate",
    ])
    mapping = mapping.astype({"retained": bool, "legacy_candidate": bool})
    legacy = mapping.loc[mapping.legacy_candidate]
    active = active.rename(columns={"GeneID": "gene_id", "Symbol": "gene_symbol"})
    active["in_legacy_candidates"] = active.gene_id.isin(legacy.loc[legacy.retained, "gene_id"])
    active["candidate_source"] = "NCBI_gene_info_taxon_9606_all_valid_gene_types"
    active = active.iloc[active.gene_id.astype("int64").argsort()].reset_index(drop=True)
    history_audit = pd.DataFrame(history_audits)
    audits = pd.concat([audit, history_audit], ignore_index=True, sort=False)
    unresolved = mapping.loc[~mapping.retained].copy()
    unresolved["source"], unresolved["reason"] = "legacy_candidates", unresolved.decision
    audits = pd.concat([audits, unresolved], ignore_index=True, sort=False)
    return GeneCatalogue(active, mapping, audits, {
        "gene_info": {
            "input_records": len(info), "output_records": len(active),
            "removed_records": int((~valid).sum()), "unresolved_identifiers": int((~valid).sum()),
        },
        "gene_history": {
            "input_records": len(history), "output_records": len(history) - len(history_audits),
            "removed_records": len(history_audits), "unresolved_identifiers": sum(
                row["reason"] != "duplicate_history_transition" for row in history_audits
            ),
        },
        "legacy_candidates": len(legacy_ids), "canonical_legacy_candidates": int(legacy.gene_id.nunique()),
        "unresolved_legacy_candidates": int((~legacy.retained).sum()),
        "expanded_candidates": len(active),
        "new_candidates": int((~active.in_legacy_candidates).sum()),
        "gene_type_counts": {str(k): int(v) for k, v in active.type_of_gene.value_counts().items()},
        "evaluation_labels_used": False, "candidate_definition": "all valid human gene_info IDs",
        "no_evidence_policy": "retain candidate; report no evidence, never invent a score",
    })
