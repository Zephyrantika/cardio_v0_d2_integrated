"""Conservative same-identity Orphadata import and non-ranking evidence audit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

PAIR = ["disease_id", "gene_id"]
PHENO = ["disease_id", "hpo_id"]
TRIPLE = ["disease_id", "gene_id", "hpo_id"]
# These are interval-midpoint *weights*, not measured disease prevalences.
FREQUENCIES = {
    "28405": ("Obligate (100%)", 1.0),
    "28412": ("Very frequent (99-80%)", .895),
    "28419": ("Frequent (79-30%)", .545),
    "28426": ("Occasional (29-5%)", .17),
    "28433": ("Very rare (<4-1%)", .025),
    "28440": ("Excluded (0%)", 0.0),
}
GERMLINE_TYPES = {
    "17949": "Disease-causing germline mutation(s) in",
    "25972": "Disease-causing germline mutation(s) (loss of function) in",
    "25979": "Disease-causing germline mutation(s) (gain of function) in",
}


def accounting(frame: pd.DataFrame, eligible: str = "eligible") -> dict[str, Any]:
    """Count every input row, including unknown fields and unresolved identifiers."""
    count = int(frame.decision.eq(eligible).sum())
    return {
        "input_records": len(frame), "output_records": count,
        "removed_records": len(frame) - count,
        "unresolved_identifiers": int(frame.decision.str.contains("unresolved|ambiguous").sum()),
        "decisions": {str(k): int(v) for k, v in frame.decision.value_counts().items()},
        "unaccounted_records": 0,
    }


def _text(node: ET.Element, path: str) -> str:
    return (node.findtext(path) or "").strip()


def parse_product(path: Path, kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve every association, parent status and full source references.

    An unparseable XML fails the whole import. An empty association list produces
    an explicit disease-level audit row rather than silently dropping a disorder.
    """
    if kind not in {"phenotypes", "genes"}:
        raise ValueError("Unknown Orphadata product")
    rows, parents = [], []
    end_tag = "HPODisorderSetStatus" if kind == "phenotypes" else "Disorder"
    for _, parent in ET.iterparse(path, events=("end",)):
        if parent.tag != end_tag:
            continue
        disorder = parent.find("Disorder") if kind == "phenotypes" else parent
        if disorder is None:
            raise ValueError("Missing Orphadata Disorder element")
        code = _text(disorder, "OrphaCode") or _text(disorder, "OrphaNumber")
        disease = "ORPHA:" + code
        base = {
            "original_disease_id": disease, "original_disease_name": _text(disorder, "Name"),
            "disorder_type": _text(disorder, "DisorderType/Name"),
            "expert_link": _text(disorder, "ExpertLink"), "source_table": path.name,
            "source_database": "Orphadata", "source_family": "orphanet",
        }
        association_path = (
            "HPODisorderAssociationList/HPODisorderAssociation" if kind == "phenotypes"
            else "DisorderGeneAssociationList/DisorderGeneAssociation"
        )
        associations = disorder.findall(association_path)
        list_node = disorder.find(association_path.split("/")[0])
        if list_node is None or int(list_node.attrib.get("count", "-1")) != len(associations):
            raise ValueError(f"Incorrect declared association count: {disease}")
        parents.append({**base, "associations": len(associations),
                        "decision": "parsed" if associations else "empty_association_list"})
        for ordinal, association in enumerate(associations):
            row: dict[str, Any] = {
                **base, "assertion_key": f"{path.name}:{code}:{ordinal}",
                "source_association_id": association.attrib.get("id", ""),
                "source_row": len(rows) + 1,
                "raw_association_xml": ET.tostring(association, encoding="unicode"),
            }
            if kind == "phenotypes":
                frequency = association.find("HPOFrequency")
                row.update({
                    "original_hpo_id": _text(association, "HPO/HPOId"),
                    "hpo_name": _text(association, "HPO/HPOTerm"),
                    "frequency_id": frequency.attrib.get("id", "") if frequency is not None else "",
                    "frequency_raw": _text(association, "HPOFrequency/Name"),
                    "diagnostic_criteria": _text(association, "DiagnosticCriteria"),
                    "validation_status": _text(parent, "ValidationStatus"),
                    "validation_date": _text(parent, "ValidationDate"),
                    "online": _text(parent, "Online"), "source": _text(parent, "Source"),
                })
            else:
                references = [{
                    "source": _text(ref, "Source"), "reference": _text(ref, "Reference"),
                } for ref in association.findall("Gene/ExternalReferenceList/ExternalReference")]
                type_node = association.find("DisorderGeneAssociationType")
                status = association.find("DisorderGeneAssociationStatus")
                row.update({
                    "original_gene_id": _text(association, "Gene").strip(),
                    "orpha_gene_id": association.find("Gene").attrib.get("id", "")
                    if association.find("Gene") is not None else "",
                    "gene_symbol": _text(association, "Gene/Symbol"),
                    "external_references": json.dumps(references, sort_keys=True),
                    "association_type_id": type_node.attrib.get("id", "") if type_node is not None else "",
                    "association_type": _text(association, "DisorderGeneAssociationType/Name"),
                    "association_status_id": status.attrib.get("id", "") if status is not None else "",
                    "association_status": _text(association, "DisorderGeneAssociationStatus/Name"),
                    "source_of_validation": _text(association, "SourceOfValidation"),
                })
            rows.append(row)
        parent.clear()
    if not rows:
        raise ValueError("No Orphadata associations parsed")
    return pd.DataFrame(rows), pd.DataFrame(parents)


def canonicalize_phenotypes(
    rows: pd.DataFrame, mapping: pd.DataFrame, hpo_nodes: pd.DataFrame,
    obsolete: pd.DataFrame, phenotype_ids: set[str], existing_parents: pd.DataFrame,
) -> pd.DataFrame:
    """Require a validated positive, reliable identity and a phenotype-abnormality HPO."""
    frame = rows.merge(mapping, on="original_disease_id", how="left", validate="m:1")
    replacements = dict(zip(obsolete.original_hpo_id, obsolete.replacement_hpo_id))
    frame["hpo_id"] = frame.original_hpo_id.map(replacements).fillna(frame.original_hpo_id)
    frame["hpo_mapping"] = np.where(
        frame.hpo_id.eq(frame.original_hpo_id), "active_identifier", "unique_obsolete_replacement",
    )
    frame["frequency_weight"] = frame.frequency_id.map({k: v[1] for k, v in FREQUENCIES.items()})
    expected = frame.frequency_id.map({k: v[0] for k, v in FREQUENCIES.items()})
    frame["decision"] = np.select([
        frame.disease_id.isna(),
        ~frame.hpo_id.isin(set(hpo_nodes.hpo_id)),
        ~frame.hpo_id.isin(phenotype_ids),
        frame.validation_status.ne("y") | frame.online.ne("y"),
        expected.isna() | expected.ne(frame.frequency_raw),
        frame.frequency_weight.le(0),
    ], [
        "unresolved_or_ambiguous_disease", "unresolved_hpo", "not_phenotypic_abnormality",
        "unvalidated_or_offline", "unresolved_frequency", "negative_or_zero_frequency",
    ], default="eligible")
    # Any negative/unresolved assertion in this Orpha identity vetoes its positives.
    good_or_negative = frame.loc[frame.disease_id.notna() & frame.hpo_id.notna()]
    veto = good_or_negative.loc[good_or_negative.decision.ne("eligible"),
                                ["original_disease_id", "hpo_id"]].drop_duplicates()
    veto_keys = set(map(tuple, veto.to_numpy()))
    mask = frame.decision.eq("eligible") & pd.Series([
        key in veto_keys for key in zip(frame.original_disease_id, frame.hpo_id)
    ], index=frame.index)
    frame.loc[mask, "decision"] = "conflicting_original_parent"
    # Do not revive an HPOA NOT/unknown assertion through another source or alias.
    old_veto = set(map(tuple, existing_parents.loc[
        existing_parents.assertion_status.ne("positive_phenotype")
        & existing_parents.disease_id.notna(), PHENO,
    ].drop_duplicates().to_numpy()))
    frame.loc[frame.decision.eq("eligible") & pd.Series([
        key in old_veto for key in zip(frame.disease_id, frame.hpo_id)
    ], index=frame.index), "decision"] = "conflicting_frozen_hpoa_parent"
    eligible = frame.loc[frame.decision.eq("eligible")]
    duplicate = eligible.duplicated(["original_disease_id", "hpo_id", "frequency_id"])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_source_assertion"
    return frame


def canonicalize_genes(
    rows: pd.DataFrame, mapping: pd.DataFrame, hgnc: pd.DataFrame,
    adverse_pairs: set[tuple[str, str]],
) -> pd.DataFrame:
    """Accept assessed germline disease-causing associations; never match by symbol."""
    frame = rows.merge(mapping, on="original_disease_id", how="left", validate="m:1")
    lookup = hgnc.set_index("hgnc_id").gene_id.to_dict()
    gene_ids, identifiers, reasons = [], [], []
    for value in frame.external_references:
        refs = json.loads(value)
        raw_hgnc = sorted({ref["reference"] for ref in refs if ref["source"] == "HGNC"})
        keys = {ref if ref.startswith("HGNC:") else "HGNC:" + ref for ref in raw_hgnc}
        valid_keys = {key for key in keys if re.fullmatch(r"HGNC:[1-9]\d*", key)}
        mapped = {lookup[key] for key in valid_keys if key in lookup}
        reason = (
            "unresolved_gene" if not keys or keys != valid_keys or not mapped else
            "unresolved_gene" if not keys <= lookup.keys() else
            "ambiguous_gene" if len(mapped) != 1 else ""
        )
        gene_ids.append(next(iter(mapped)) if not reason else None)
        identifiers.append("|".join(sorted(keys)))
        reasons.append(reason)
    frame["original_gene_id"] = identifiers
    frame["gene_id"] = gene_ids
    frame["gene_mapping_reason"] = reasons
    expected = frame.association_type_id.map(GERMLINE_TYPES)
    frame["decision"] = np.select([
        frame.disease_id.isna(), frame.gene_mapping_reason.ne(""),
        frame.association_status_id.ne("17991") | frame.association_status.ne("Assessed"),
        expected.isna() | expected.ne(frame.association_type),
    ], [
        "unresolved_or_ambiguous_disease", frame.gene_mapping_reason,
        "association_not_assessed", "not_prespecified_germline_disease_causing",
    ], default="eligible")
    frame.loc[frame.decision.eq("eligible") & pd.Series([
        key in adverse_pairs for key in zip(frame.disease_id, frame.gene_id)
    ], index=frame.index), "decision"] = "conflicting_clingen_adverse_pair"
    duplicate = frame.loc[frame.decision.eq("eligible")].duplicated([
        "original_disease_id", "gene_id", "association_type_id",
    ])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_source_assertion"
    return frame


def fold_scope(
    rows: pd.DataFrame, blocked: set[str], benchmark: set[str], train: set[str],
) -> pd.DataFrame:
    """Record a decision for every canonical eligible assertion, including embargoes."""
    if train & blocked or not train <= benchmark:
        raise ValueError("Invalid strict training scope")
    frame = rows.copy()
    frame["scope_decision"] = np.select([
        frame.disease_id.isin(blocked), frame.disease_id.isin(benchmark - train),
    ], ["embargoed_disease_or_family", "benchmark_not_training"], default="permitted")
    return frame


def project_increment(
    old_p: pd.DataFrame, old_g: pd.DataFrame, clingen: pd.DataFrame,
    new_p: pd.DataFrame, new_g: pd.DataFrame, ic: pd.DataFrame,
    candidates: set[str], control_edges: pd.DataFrame, clingen_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Project audited evidence only; do not construct a graph or read held-out labels.

    Orphadata's own P/G join is by original Orpha identity *before* MONDO.
    Cross-source joins require the same reliable canonical disease, not relatives.
    Counts are support/coverage diagnostics, not weighted-graph or ranking results.
    """
    records = []
    existing_genes = pd.concat([old_g[PAIR], clingen[PAIR]], ignore_index=True).drop_duplicates()
    for origin, p, g, join in (
        ("orphadata_p_existing_dg", new_p, existing_genes, ["disease_id"]),
        ("orphadata_dg_existing_p", old_p, new_g, ["disease_id"]),
        ("orphadata_same_orpha", new_p, new_g, ["original_disease_id", "disease_id"]),
        ("clingen_dg_existing_p", old_p, clingen, ["disease_id"]),
    ):
        p_columns = list(dict.fromkeys([*join, "hpo_id"]))
        g_columns = list(dict.fromkeys([*join, "gene_id"]))
        joined = p[p_columns].drop_duplicates().merge(g[g_columns].drop_duplicates(), on=join)
        records.append(joined[TRIPLE].drop_duplicates().assign(origin=origin))
    projected = pd.concat(records, ignore_index=True).drop_duplicates([*TRIPLE, "origin"])
    projected["training_ic"] = projected.hpo_id.map(ic.set_index("hpo_id").ic)
    projected["decision"] = np.select([
        ~projected.gene_id.isin(candidates), ~projected.training_ic.gt(0),
    ], ["outside_fixed_candidates", "nonpositive_or_missing_training_ic"], default="eligible")
    # Full control support is materialized for canonical triple overlap only.
    old_triples = old_p[PHENO].drop_duplicates().merge(old_g[PAIR].drop_duplicates(), on="disease_id")
    old_keys = pd.MultiIndex.from_frame(old_triples[TRIPLE])
    projected["existing_control_triple"] = pd.MultiIndex.from_frame(projected[TRIPLE]).isin(old_keys)
    for name, edges in (("control", control_edges), ("clingen", clingen_edges)):
        keys = pd.MultiIndex.from_frame(edges.loc[edges.weight.gt(0), ["hpo_id", "gene_id"]])
        projected[f"existing_{name}_edge"] = pd.MultiIndex.from_frame(
            projected[["hpo_id", "gene_id"]],
        ).isin(keys)
    usable = projected.loc[projected.decision.eq("eligible")]
    novel = usable.loc[~usable.existing_control_edge, ["hpo_id", "gene_id"]].drop_duplicates()
    beyond = usable.loc[
        ~usable.existing_clingen_edge & usable.origin.ne("clingen_dg_existing_p"),
        ["hpo_id", "gene_id"],
    ].drop_duplicates()
    control_genes = set(control_edges.loc[control_edges.weight.gt(0), "gene_id"])
    clingen_genes = set(clingen_edges.loc[clingen_edges.weight.gt(0), "gene_id"])
    qc = accounting(projected)
    qc.update({
        "unique_positive_projection_triples": len(usable[TRIPLE].drop_duplicates()),
        "new_control_canonical_triples": len(usable.loc[
            ~usable.existing_control_triple, TRIPLE,
        ].drop_duplicates()),
        "new_hpo_gene_support_pairs_vs_control": len(novel),
        "new_hpo_gene_support_pairs_beyond_clingen": len(beyond),
        "newly_annotated_candidates_vs_control": len(set(novel.gene_id) - control_genes),
        "newly_annotated_candidates_beyond_clingen": len(set(beyond.gene_id) - clingen_genes),
        "interpretation": "Unweighted evidence support only; no ranking or performance claim",
    })
    return projected, qc
