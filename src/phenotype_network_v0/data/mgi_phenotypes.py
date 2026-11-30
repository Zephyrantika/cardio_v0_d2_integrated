"""Conservative, label-free extraction of experimental MGI phenotype assertions."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology

MGI_COLUMNS = (
    "allelic_composition", "allele_symbols", "allele_ids", "genetic_background",
    "original_mp_id", "pubmed_ids", "marker_ids", "genotype_id",
)
MGI_ID = re.compile(r"MGI:[1-9]\d*")
PUBMED_ID = re.compile(r"[1-9]\d*")


@dataclass(frozen=True)
class MGIEvidence:
    """Binary edges retain all source assertions instead of counting them as weight."""

    evidence: pd.DataFrame
    edges: pd.DataFrame
    audit: pd.DataFrame
    qc: dict[str, Any]


def read_mgi_report(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Read the official eight-column, headerless report; keep malformed raw lines."""
    records, rejected = [], []
    count = 0
    with path.open(encoding="utf-8", newline="") as stream:
        for count, line in enumerate(stream, 1):
            fields = next(csv.reader([line], delimiter="\t", quoting=csv.QUOTE_NONE))
            if len(fields) != len(MGI_COLUMNS):
                rejected.append({
                    "source_row": count, "reason": "invalid_column_count",
                    "field_count": len(fields), "raw_line": line.rstrip("\r\n"),
                })
                continue
            records.append(dict(zip(MGI_COLUMNS, fields, strict=True), source_row=count))
    if count == 0:
        raise ValueError("Empty MGI report")
    return (
        pd.DataFrame(records, columns=[*MGI_COLUMNS, "source_row"]),
        pd.DataFrame(rejected, columns=["source_row", "reason", "field_count", "raw_line"]), count,
    )


def _tokens(value: str) -> list[str]:
    return value.split("|") if value else []


def _all_ids(value: str, pattern: re.Pattern[str]) -> bool:
    tokens = _tokens(value)
    return bool(tokens) and all(pattern.fullmatch(token) for token in tokens)


def nonpositive_mp_terms(mp: PhenotypeOntology) -> set[str]:
    """Exclude the MP root plus normal/no-abnormal-phenotype subtrees."""
    excluded = {"MP:0000001", "MP:0002873", "MP:0002169"} & set(mp.nodes.term_id)
    # The universal root alone is excluded, not its abnormal-phenotype descendants.
    negative = excluded - {"MP:0000001"}
    children = mp.edges.loc[mp.edges.relation.eq("is_a"), ["child_id", "parent_id"]]
    while True:
        expanded = negative | set(children.loc[children.parent_id.isin(negative), "child_id"])
        if expanded == negative:
            break
        negative = expanded
    return excluded | negative


def build_mgi_evidence(
    assertions: pd.DataFrame, orthologs: pd.DataFrame, mp: PhenotypeOntology,
    candidate_ids: set[str],
) -> MGIEvidence:
    """Accept single-gene, reference-backed mutant profiles with frozen orthology."""
    if set(assertions) != {*MGI_COLUMNS, "source_row"}:
        raise ValueError("Unexpected MGI schema; human disease/model fields are forbidden")
    if assertions.source_row.duplicated().any():
        raise ValueError("Duplicate MGI source rows")
    if orthologs.mouse_id.duplicated().any() or orthologs.gene_id.duplicated().any():
        raise ValueError("MGI expansion requires frozen one-to-one orthologs")
    if (not orthologs.mouse_id.str.fullmatch(r"MGI:[1-9]\d*").all()
            or not orthologs.gene_id.str.fullmatch(r"[1-9]\d*").all()):
        raise ValueError("Invalid frozen ortholog identifiers")
    frame = assertions.copy().reset_index(drop=True)
    markers = frame.marker_ids.map(_tokens)
    frame["mouse_id"] = markers.map(lambda values: values[0] if len(set(values)) == 1 else None)
    frame["gene_id"] = frame.mouse_id.map(orthologs.set_index("mouse_id").gene_id)
    frame["ortholog_source_row"] = frame.mouse_id.map(orthologs.set_index("mouse_id").source_row)
    frame["mp_id"] = frame.original_mp_id.map(lambda value: mp.replacements.get(value, value))
    frame["source"] = "MGI_GenePheno_experimental_curated"
    frame["evidence_class"] = "curated_genotype_phenotype_assertion_not_statistical_p"
    frame["statistical_p_value"] = pd.Series(float("nan"), index=frame.index, dtype=float)
    reason = pd.Series("", index=frame.index)
    valid_mgi = frame.marker_ids.map(lambda value: _all_ids(value, MGI_ID))
    checks = [
        (~valid_mgi, "invalid_mouse_marker_identifier"),
        (valid_mgi & markers.map(lambda values: len(set(values)) != 1), "multiple_gene_genotype"),
        (~frame.allele_ids.map(lambda value: _all_ids(value, MGI_ID)), "invalid_or_missing_allele_identifier"),
        (~frame.genotype_id.str.fullmatch(r"MGI:[1-9]\d*"), "invalid_genotype_identifier"),
        (frame.allelic_composition.str.strip().eq("") | frame.allele_symbols.str.strip().eq("")
         | frame.genetic_background.str.strip().eq(""), "incomplete_genotype_provenance"),
        (frame.allelic_composition.str.strip().eq("+/+"), "wild_type_genotype"),
        (~frame.pubmed_ids.map(lambda value: _all_ids(value, PUBMED_ID)),
         "missing_or_invalid_pubmed_reference"),
        (~frame.original_mp_id.str.fullmatch(r"MP:\d{7}"), "invalid_mp_identifier"),
        (~frame.mp_id.isin(mp.nodes.term_id), "unresolved_mp_identifier"),
        (frame.mp_id.isin(nonpositive_mp_terms(mp)), "normal_or_root_phenotype_not_positive"),
        (frame.gene_id.isna(), "no_frozen_one_to_one_ortholog"),
        (frame.gene_id.notna() & ~frame.gene_id.isin(candidate_ids), "outside_fixed_candidate_pool"),
    ]
    for failed, label in checks:
        reason.loc[reason.eq("") & failed.fillna(True)] = label
    # Preserve all causes, including downstream unknowns, not just first-failure counts.
    failures: list[list[str]] = [[] for _ in range(len(frame))]
    for failed, label in checks:
        for index in np.flatnonzero(failed.fillna(True).to_numpy(dtype=bool)):
            failures[index].append(label)
    frame["failed_checks"] = failures
    frame["decision"] = reason.where(reason.ne(""), "retained")
    kept = frame.loc[reason.eq("")].reset_index(drop=True)
    removed = frame.loc[reason.ne("")].copy()
    removed["reason"] = reason.loc[removed.index]
    edges = kept.groupby(["mp_id", "gene_id"], sort=True, as_index=False).agg(
        assertion_count=("source_row", "nunique"),
        source_rows=("source_row", lambda values: sorted(set(int(v) for v in values))),
        mouse_ids=("mouse_id", lambda values: sorted(set(values))),
        genotype_ids=("genotype_id", lambda values: sorted(set(values))),
        original_mp_ids=("original_mp_id", lambda values: sorted(set(values))),
        pubmed_ids=("pubmed_ids", lambda values: sorted(set(
            identifier for value in values for identifier in _tokens(value)
        ))),
    )
    edges["weight"] = 1.
    edges["source"] = "MGI_GenePheno_experimental_curated"
    # Missing identities remain explicit even if another gate fails earlier.
    unresolved_reasons = {
        "invalid_mouse_marker_identifier", "invalid_or_missing_allele_identifier",
        "invalid_genotype_identifier", "invalid_mp_identifier", "unresolved_mp_identifier",
        "no_frozen_one_to_one_ortholog", "outside_fixed_candidate_pool",
    }
    qc = {
        "input_records": len(frame), "output_records": len(kept), "removed_records": len(removed),
        "unresolved_identifiers": int(removed.failed_checks.map(
            lambda values: bool(set(values) & unresolved_reasons)
        ).sum()),
        "output_unique_edges": len(edges), "connected_genes": int(edges.gene_id.nunique()),
        "mp_terms": int(edges.mp_id.nunique()), "duplicate_edge_records": len(kept) - len(edges),
        "replaced_mp_records": int(kept.original_mp_id.ne(kept.mp_id).sum()),
        "removal_reasons": {str(k): int(v) for k, v in removed.reason.value_counts().items()},
        "all_failed_checks": {
            label: int(failed.fillna(True).sum()) for failed, label in checks
        },
        "disease_labels_read": False, "multi_gene_attribution": "reject_not_split",
        "edge_weight": "binary_not_assertion_or_paper_count",
    }
    if qc["input_records"] != qc["output_records"] + qc["removed_records"]:
        raise ValueError("MGI count imbalance")
    return MGIEvidence(kept, edges, removed.reset_index(drop=True), qc)
