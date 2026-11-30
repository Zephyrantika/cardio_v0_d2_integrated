"""Native MP experimental evidence, without requiring an exact MP-to-HPO map."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.data.mouse_phenotypes import ASSERTION_COLUMNS, clean_orthologs
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology


@dataclass(frozen=True)
class NativeMouseEvidence:
    """Independent source assertions, binary edges and all rejected rows."""

    evidence: pd.DataFrame
    edges: pd.DataFrame
    orthologs: pd.DataFrame
    audit: pd.DataFrame
    qc: dict[str, Any]


def build_native_mouse_evidence(
    assertions: pd.DataFrame, orthologs: pd.DataFrame, gene_mapping: pd.DataFrame,
    mp: PhenotypeOntology, candidate_ids: set[str], *, maximum_p_value: float = 1e-4,
    supplied_policy: str = "upstream_assertion_binary",
) -> NativeMouseEvidence:
    """Preserve valid MP after uniform experimental and one-to-one orthology gates."""
    required = ASSERTION_COLUMNS | {"source_row"}
    if supplied_policy == "upstream_assertion_binary":
        required |= {"colony_id", "procedure_stable_id", "parameter_stable_id"}
    if not required <= set(assertions):
        raise ValueError(f"Missing assertion columns: {required - set(assertions)}")
    if any(re.search(r"disease|omim|phenodigm|human.*score", key, re.I) for key in assertions):
        raise ValueError("Human disease/model match columns are forbidden")
    if supplied_policy not in {"exclude", "upstream_assertion_binary"} or not 0 < maximum_p_value <= 1:
        raise ValueError("Invalid experimental evidence policy")
    if gene_mapping.original_gene_id.duplicated().any():
        raise ValueError("Nonunique canonical gene mapping")
    remap = gene_mapping.set_index("original_gene_id").gene_id.to_dict()
    orth_input = orthologs.copy()
    orth_input["original_gene_id"] = orth_input.gene_id
    orth_input["gene_id"] = orth_input.gene_id.map(remap)
    unknown = orth_input.gene_id.isna()
    missing = orth_input.loc[unknown].copy()
    missing["source"], missing["reason"] = "orthologs", "unresolved_human_gene_id"
    orth, orth_audit = clean_orthologs(orth_input.loc[~unknown])
    frame = assertions.copy().reset_index(drop=True)
    frame["original_mp_id"] = frame.mp_term_id
    frame["mp_id"] = frame.mp_term_id.map(lambda key: mp.replacements.get(key, key))
    frame["gene_id"] = frame.marker_accession_id.map(orth.set_index("mouse_id").gene_id)
    frame["ortholog_source_row"] = frame.marker_accession_id.map(orth.set_index("mouse_id").source_row)
    frame["original_human_gene_id"] = frame.marker_accession_id.map(orth.set_index("mouse_id").original_gene_id)
    frame["numeric_p_value"] = pd.to_numeric(frame.p_value, errors="coerce")
    supplied = frame.statistical_method.eq("Supplied as data")
    allowed_supplied = supplied & (supplied_policy == "upstream_assertion_binary")
    frame["evidence_class"] = np.where(supplied, "upstream_supplied_assertion", "statistical_association")
    frame["statistical_p_value"] = frame.numeric_p_value.where(~supplied)
    frame["source"] = "IMPC_release_24.0_experimental_mouse"
    reason = pd.Series("", index=frame.index)
    tests = [
        (~frame.marker_accession_id.str.fullmatch(r"MGI:\d+") |
         ~frame.mp_term_id.str.fullmatch(r"MP:\d{7}"), "invalid_assertion_identifier"),
        (~frame.resource_name.eq("IMPC"), "not_impc_experimental_source"),
        ((supplied & ~allowed_supplied) | frame.statistical_method.str.strip().eq(""),
         "unsupported_assertion_method"),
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
        tests.append((allowed_supplied & ~provenance, "incomplete_supplied_experimental_provenance"))
    tests += [
        ((~np.isfinite(frame.numeric_p_value) | ~frame.numeric_p_value.between(0, 1))
         & ~(allowed_supplied & frame.p_value.eq("")), "invalid_p_value"),
        (~supplied & frame.numeric_p_value.eq(0), "unverified_zero_statistical_p_value"),
        (frame.numeric_p_value.gt(maximum_p_value), "above_p_value_threshold"),
        (frame.gene_id.isna(), "no_unique_one_to_one_ortholog"),
        (frame.gene_id.notna() & ~frame.gene_id.isin(candidate_ids), "outside_global_gene_catalogue"),
        (~frame.mp_id.isin(mp.nodes.term_id), "unresolved_mp_identifier"),
    ]
    for mask, label in tests:
        reason.loc[reason.eq("") & mask.fillna(True)] = label
    retained = frame.loc[reason.eq("")].copy()
    removed = frame.loc[reason.ne("")].copy()
    removed["reason"] = reason.loc[removed.index]
    removed["source"] = "assertions"
    edges = retained.groupby(["mp_id", "gene_id"], as_index=False, sort=True).agg(
        assertion_count=("source_row", "nunique"),
        source_rows=("source_row", lambda values: sorted(set(int(v) for v in values))),
        original_mp_ids=("original_mp_id", lambda values: sorted(set(values))),
        mouse_ids=("marker_accession_id", lambda values: sorted(set(values))),
    )
    edges["weight"] = 1.0
    edges["source"] = "IMPC_release_24.0_experimental_mouse"
    audit = pd.concat([missing, orth_audit, removed], ignore_index=True, sort=False)
    qc: dict[str, Any] = {
        "orthologs": {
            "input_records": len(orthologs), "output_records": len(orth),
            "removed_records": len(missing) + len(orth_audit),
            "unresolved_identifiers": len(missing) + len(orth_audit),
        },
        "assertions": {
            "input_records": len(assertions), "output_records": len(retained),
            "removed_records": len(removed),
            "unresolved_identifiers": int(removed.reason.isin([
                "unresolved_mp_identifier", "no_unique_one_to_one_ortholog",
                "invalid_assertion_identifier", "outside_global_gene_catalogue",
            ]).sum()),
        },
        "output_unique_edges": len(edges), "connected_genes": int(edges.gene_id.nunique()),
        "mp_terms": int(edges.mp_id.nunique()), "duplicate_edge_records": len(retained) - len(edges),
        "duplicate_audit": "evidence.parquet retains each contributing source row",
        "retained_evidence_classes": retained.evidence_class.value_counts().to_dict(),
        "replaced_mp_records": int(retained.original_mp_id.ne(retained.mp_id).sum()),
        "supplied_policy": supplied_policy, "maximum_p_value": maximum_p_value,
        "human_disease_labels_used": False, "exact_mapping_required": False,
        "removal_reasons": {
            str(source): group.reason.value_counts().to_dict() for source, group in audit.groupby("source")
        },
    }
    for counts in (qc["orthologs"], qc["assertions"]):
        if counts["input_records"] != counts["output_records"] + counts["removed_records"]:
            raise ValueError("Native mouse source count imbalance")
    return NativeMouseEvidence(retained, edges, orth, audit, qc)
