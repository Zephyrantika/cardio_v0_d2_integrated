"""Conservative, auditable IMPC -> one-to-one human ortholog -> HPO evidence."""

from __future__ import annotations

import csv
import gzip
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ORTHOLOG_COLUMNS = [
    "mouse_id", "mouse_symbol", "mouse_ncbi_id", "human_hgnc_id",
    "human_symbol", "gene_id",
]
ASSERTION_COLUMNS = {
    "marker_accession_id", "mp_term_id", "p_value", "statistical_method",
    "resource_name", "allele_accession_id", "sex", "zygosity",
}
ALIGNMENT_COLUMNS = {
    "subject_id", "object_id", "predicate_id", "confidence", "mapping_justification",
}
CURATED_ALIGNMENT_HEADER = [
    "object_id", "object_label", "predicate_id", "confidence", "subject_id",
    "subject_label", "mapping_justification", "author_id", "mapping_date", "comment", "other",
]


def _recoverable_alignment(row: list[str], header: list[str]) -> bool:
    """Recognize only the known schema with its final optional `other` cell absent."""
    if header != CURATED_ALIGNMENT_HEADER or len(row) != len(header) - 1:
        return False
    try:
        date.fromisoformat(row[8])
        confidence = float(row[3])
    except (ValueError, TypeError):
        return False
    return bool(
        re.fullmatch(r"HP:\d{7}", row[0]) and re.fullmatch(r"MP:\d{7}", row[4])
        and row[2] in {
            "skos:exactMatch", "skos:broadMatch", "skos:narrowMatch",
            "skos:closeMatch", "skos:relatedMatch",
        }
        and np.isfinite(confidence) and 0 <= confidence <= 1
        and row[6] == "semapv:ManualMappingCuration"
        and re.fullmatch(r"orcid:\d{4}-\d{4}-\d{4}-\d{3}[\dX]", row[7])
        and row[1].strip() and row[5].strip()
    )


@dataclass(frozen=True)
class MouseEvidence:
    """All retained evidence, rejected source rows and transformation counts."""

    edges: pd.DataFrame
    evidence: pd.DataFrame
    orthologs: pd.DataFrame
    alignments: pd.DataFrame
    audit: pd.DataFrame
    qc: dict[str, Any]


def read_source_table(
    path: Path, *, source: str, columns: list[str] | None = None,
    repair_trailing_optional: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Read strictly; optionally repair a verified absent final optional mapping cell.

    Repaired rows are returned AND logged with action=repaired. Rejected rows have
    action=removed. Callers must not count the former as removed source records.
    """
    if repair_trailing_optional and source != "alignments":
        raise ValueError("Optional-cell repair is restricted to curated alignments")
    opener = gzip.open if path.suffix == ".gz" else Path.open
    delimiter = "," if source == "assertions" else "\t"
    records, removed = [], []
    header = columns
    count = 0
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        for row in reader:
            line = reader.line_num
            if source == "alignments" and row and row[0].startswith("#"):
                continue
            if header is None:
                header = row
                if len(set(header)) != len(header):
                    raise ValueError(f"Duplicate source columns: {path}")
                continue
            count += 1
            original = json.dumps(row)
            repaired = repair_trailing_optional and _recoverable_alignment(row, header)
            if repaired:
                removed.append({
                    "source": source, "source_row": line, "action": "repaired",
                    "reason": "missing_final_optional_other_field",
                    "original_fields": original, "repair": "append one empty optional other cell",
                })
                row = [*row, ""]
            if len(row) != len(header) or not row:
                removed.append({"source": source, "source_row": line,
                                "reason": "malformed_field_count",
                                "original_fields": original, "action": "removed"})
            else:
                record = {"source_row": line, **dict(zip(header, row, strict=True))}
                if repair_trailing_optional:
                    record.update(source_row_repaired=bool(repaired), source_original_fields=original)
                records.append(record)
    if header is None:
        raise ValueError(f"Missing source header: {path}")
    return (
        pd.DataFrame(records, columns=["source_row", *header, *(
            ["source_row_repaired", "source_original_fields"] if repair_trailing_optional else []
        )]),
        pd.DataFrame(removed, columns=[
            "source", "source_row", "reason", "original_fields", "action", "repair",
        ]),
        count,
    )


def _require(frame: pd.DataFrame, columns: set[str]) -> None:
    if missing := columns - set(frame):
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def _partition(
    frame: pd.DataFrame, reason: pd.Series, source: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    kept = frame.loc[reason.eq("")].copy()
    audit = frame.loc[reason.ne("")].copy()
    audit["source"], audit["reason"] = source, reason.loc[audit.index]
    return kept, audit


def clean_orthologs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require valid identifiers and a unique mapping in both directions."""
    _require(frame, set(ORTHOLOG_COLUMNS) | {"source_row"})
    frame = frame.copy().reset_index(drop=True)
    reason = pd.Series("", index=frame.index)
    valid = (
        frame.mouse_id.str.fullmatch(r"MGI:\d+")
        & frame.mouse_ncbi_id.str.fullmatch(r"[1-9]\d*")
        & frame.gene_id.str.fullmatch(r"[1-9]\d*")
    )
    reason.loc[~valid] = "invalid_ortholog_identifier"
    good = frame.loc[valid]
    ambiguous_mouse = set(good.groupby("mouse_id").gene_id.nunique().loc[lambda s: s > 1].index)
    ambiguous_human = set(good.groupby("gene_id").mouse_id.nunique().loc[lambda s: s > 1].index)
    ambiguous_ncbi = set(good.groupby("mouse_id").mouse_ncbi_id.nunique().loc[lambda s: s > 1].index)
    reason.loc[valid & (
        frame.mouse_id.isin(ambiguous_mouse | ambiguous_ncbi) | frame.gene_id.isin(ambiguous_human)
    )] = "not_unique_one_to_one_ortholog"
    eligible = frame.loc[reason.eq("")]
    duplicates = eligible.duplicated(["mouse_id", "gene_id"])
    reason.loc[eligible.index[duplicates]] = "duplicate_ortholog"
    return _partition(frame, reason, "orthologs")


def clean_alignments(
    frame: pd.DataFrame, active_hpo_ids: set[str], obsolete_mapping: pd.DataFrame,
    *, minimum_confidence: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accept manual MP->HP exact matches only, resolving unique replaced_by IDs."""
    _require(frame, ALIGNMENT_COLUMNS | {"source_row"})
    if not 0 <= minimum_confidence <= 1:
        raise ValueError("Mapping confidence threshold must be in [0, 1]")
    frame = frame.copy().reset_index(drop=True)
    reason = pd.Series("", index=frame.index)
    replacement_rows = obsolete_mapping.loc[
        obsolete_mapping.mapping_method.eq("unique_replaced_by")
    ]
    if replacement_rows.original_hpo_id.duplicated().any():
        raise ValueError("Ambiguous obsolete HPO replacement table")
    replacements = dict(zip(
        replacement_rows.original_hpo_id, replacement_rows.replacement_hpo_id, strict=True,
    ))
    frame["original_hpo_id"] = frame.object_id
    frame["hpo_id"] = frame.object_id.map(lambda value: replacements.get(value, value))
    frame["mapping_confidence"] = pd.to_numeric(frame.confidence, errors="coerce")
    tests = [
        (~frame.subject_id.str.fullmatch(r"MP:\d{7}") |
         ~frame.object_id.str.fullmatch(r"HP:\d{7}"), "invalid_mapping_direction_or_identifier"),
        (~frame.predicate_id.eq("skos:exactMatch"), "not_exact_match"),
        (~frame.mapping_justification.eq("semapv:ManualMappingCuration"), "not_manual_mapping"),
        (~np.isfinite(frame.mapping_confidence) |
         ~frame.mapping_confidence.between(minimum_confidence, 1), "insufficient_mapping_confidence"),
        (~frame.hpo_id.isin(active_hpo_ids), "unresolved_hpo_identifier"),
    ]
    for mask, label in tests:
        reason.loc[reason.eq("") & mask] = label
    eligible = frame.loc[reason.eq("")]
    # Prefer the highest confidence while preserving the losing source rows in audit.
    order = eligible.sort_values(["mapping_confidence", "source_row"], ascending=[False, True])
    reason.loc[order.index[order.duplicated(["subject_id", "hpo_id"])]] = "duplicate_alignment"
    return _partition(frame, reason, "alignments")


def build_mouse_evidence(
    assertions: pd.DataFrame, orthologs: pd.DataFrame, alignments: pd.DataFrame,
    active_hpo_ids: set[str], obsolete_mapping: pd.DataFrame, candidate_ids: set[str],
    *, maximum_p_value: float = 1e-4, minimum_mapping_confidence: float = .9,
    supplied_policy: str = "exclude",
) -> MouseEvidence:
    """Apply uniform rules to all candidates, without any human disease labels."""
    _require(assertions, ASSERTION_COLUMNS | {"source_row"})
    forbidden = [column for column in assertions
                 if re.search(r"disease|omim|phenodigm|human.*score", column, re.IGNORECASE)]
    if forbidden:
        raise ValueError(f"Human disease/model-match inputs are forbidden: {forbidden}")
    if not 0 < maximum_p_value <= 1:
        raise ValueError("Invalid p-value threshold")
    if supplied_policy not in {"exclude", "upstream_assertion_binary"}:
        raise ValueError("Unknown supplied evidence policy")
    if supplied_policy != "exclude":
        _require(assertions, {
            "colony_id", "procedure_stable_id", "parameter_stable_id",
        })
    orth, orth_audit = clean_orthologs(orthologs)
    align, align_audit = clean_alignments(
        alignments, active_hpo_ids, obsolete_mapping,
        minimum_confidence=minimum_mapping_confidence,
    )
    frame = assertions.copy().reset_index(drop=True)
    reason = pd.Series("", index=frame.index)
    frame["numeric_p_value"] = pd.to_numeric(frame.p_value, errors="coerce")
    supplied = frame.statistical_method.eq("Supplied as data")
    allowed_supplied = supplied & (supplied_policy == "upstream_assertion_binary")
    missing_supplied_p = allowed_supplied & frame.p_value.eq("")
    if supplied_policy != "exclude":
        frame["evidence_class"] = np.where(
            supplied, "upstream_supplied_assertion", "statistical_association",
        )
        # Supplied zero/empty values are NOT a measured p-value or significance score.
        frame["statistical_p_value"] = frame.numeric_p_value.where(~supplied)
        frame["supplied_zero_or_missing_p"] = supplied & (
            frame.p_value.eq("") | frame.numeric_p_value.eq(0)
        )
        frame["upstream_positive_export"] = "IMPC_release_24.0_genotype_phenotype_assertions"
    orth_map = orth.set_index("mouse_id").gene_id.to_dict()
    frame["gene_id"] = frame.marker_accession_id.map(orth_map)
    tests = [
        (~frame.marker_accession_id.str.fullmatch(r"MGI:\d+") |
         ~frame.mp_term_id.str.fullmatch(r"MP:\d{7}"), "invalid_assertion_identifier"),
        (~frame.resource_name.eq("IMPC"), "not_impc_experimental_source"),
        ((supplied & ~allowed_supplied) |
         frame.statistical_method.eq(""), "non_statistical_supplied_assertion"),
        ((~np.isfinite(frame.numeric_p_value) |
          ~frame.numeric_p_value.between(0, 1)) & ~missing_supplied_p, "invalid_p_value"),
        (frame.numeric_p_value.gt(maximum_p_value), "above_p_value_threshold"),
        (frame.gene_id.isna(), "no_unique_one_to_one_ortholog"),
        (frame.gene_id.notna() & ~frame.gene_id.isin(candidate_ids), "outside_fixed_candidate_universe"),
        (~frame.mp_term_id.isin(align.subject_id), "no_accepted_mp_hpo_exact_mapping"),
    ]
    if supplied_policy != "exclude":
        provenance = (
            frame.allele_accession_id.str.fullmatch(r"MGI:\d+")
            & frame.colony_id.str.strip().ne("")
            & frame.procedure_stable_id.str.fullmatch(r"[A-Z0-9]+_[A-Z]+_\d{3}")
            & frame.parameter_stable_id.str.fullmatch(r"[A-Z0-9]+_[A-Z]+_\d{3}_\d{3}")
            & frame.sex.isin(["male", "female", "both"])
            & frame.zygosity.isin(["homozygote", "heterozygote", "hemizygote"])
        )
        tests.insert(3, (allowed_supplied & ~provenance, "incomplete_supplied_experimental_provenance"))
    for mask, label in tests:
        reason.loc[reason.eq("") & mask] = label
    retained, assertion_audit = _partition(frame, reason, "assertions")
    mapped = retained.merge(
        align[["subject_id", "hpo_id", "original_hpo_id", "source_row", "mapping_confidence"]].rename(
            columns={"source_row": "mapping_source_row"}),
        left_on="mp_term_id", right_on="subject_id", validate="m:m",
    )
    mapped["source"] = "IMPC_release_24.0_experimental_mouse"
    if "source_row_repaired" in align:
        repair_fields = align[[
            "subject_id", "hpo_id", "source_row", "source_row_repaired", "source_original_fields",
        ]].rename(columns={"source_row": "mapping_source_row"})
        mapped = mapped.merge(
            repair_fields, on=["subject_id", "hpo_id", "mapping_source_row"], validate="m:1",
        )
    # Repeated alleles, sexes, centres and parameters never increase edge weight.
    edges = mapped.groupby(["hpo_id", "gene_id"], as_index=False, sort=True).agg(
        assertion_count=("source_row", "nunique"),
        source_rows=("source_row", lambda values: sorted(set(int(v) for v in values))),
        mouse_ids=("marker_accession_id", lambda values: sorted(set(values))),
        mp_term_ids=("mp_term_id", lambda values: sorted(set(values))),
    )
    edges["weight"] = 1.0
    edges["source"] = "IMPC_release_24.0_experimental_mouse"
    audit = pd.concat([orth_audit, align_audit, assertion_audit], ignore_index=True, sort=False)
    qc: dict[str, Any] = {
        "orthologs": {"input_records": len(orthologs), "output_records": len(orth),
                      "removed_records": len(orth_audit)},
        "alignments": {"input_records": len(alignments), "output_records": len(align),
                       "removed_records": len(align_audit)},
        "assertions": {"input_records": len(assertions), "output_records": len(retained),
                       "removed_records": len(assertion_audit)},
        "mapped_evidence_records": len(mapped), "output_unique_edges": len(edges),
        "duplicate_mapped_edge_records": len(mapped) - len(edges),
        "duplicate_aggregation_audit": "evidence.parquet retains every contributing source row",
        "connected_candidate_genes": int(edges.gene_id.nunique()),
        "mapped_hpo_terms": int(edges.hpo_id.nunique()),
        "retained_zero_p_values": int(retained.numeric_p_value.eq(0).sum()),
        "zero_p_value_policy": "binary evidence, no -log(p) or infinite weight",
        "maximum_p_value": maximum_p_value,
        "minimum_mapping_confidence": minimum_mapping_confidence,
        "human_disease_labels_used": False, "external_validation_used": False,
        "candidate_policy": "uniform filtering across the entire fixed universe",
        "unresolved_identifiers": int(audit.reason.isin([
            "invalid_ortholog_identifier", "not_unique_one_to_one_ortholog",
            "invalid_mapping_direction_or_identifier", "unresolved_hpo_identifier",
            "invalid_assertion_identifier", "no_unique_one_to_one_ortholog",
            "no_accepted_mp_hpo_exact_mapping",
        ]).sum()),
        "removal_reasons": {
            str(source): {str(key): int(value) for key, value in group.reason.value_counts().items()}
            for source, group in audit.groupby("source")
        },
    }
    if supplied_policy != "exclude":
        qc["supplied_policy"] = supplied_policy
        qc["retained_evidence_classes"] = {
            str(key): int(value) for key, value in retained.evidence_class.value_counts().items()
        }
        qc["supplied_zero_or_missing_p_not_statistical"] = int(
            retained.supplied_zero_or_missing_p.sum()
        )
        qc["supplied_interpretation"] = (
            "Upstream experimental assertions, not independently verified quantitative tests; "
            "binary deduplicated edges. Explicit nonzero p-values must still meet the fixed threshold."
        )
    for source in ("orthologs", "alignments", "assertions"):
        counts = qc[source]
        if counts["input_records"] != counts["output_records"] + counts["removed_records"]:
            raise ValueError(f"Unaccounted source rows: {source}")
    if edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Duplicate mouse edges")
    return MouseEvidence(edges, mapped, orth, align, audit, qc)
