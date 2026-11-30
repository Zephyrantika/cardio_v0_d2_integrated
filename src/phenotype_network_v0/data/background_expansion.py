"""Auditable all-disease background data and conservative fold embargoes."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pronto

from phenotype_network_v0.data.disease_benchmark import parse_frequency
from phenotype_network_v0.data.fold_builder import build_train_phenotype_gene_edges


@dataclass(frozen=True)
class BackgroundData:
    """Canonical annotations, source-level audit, mappings, and source counts."""

    phenotypes: pd.DataFrame
    genes: pd.DataFrame
    mapping: pd.DataFrame
    audit: pd.DataFrame
    qc: dict[str, Any]


def source_fingerprint(path: Path) -> dict[str, Any]:
    """Record a portable source identity without changing raw files."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _normalize_disease(value: str) -> str:
    normalized = str(value).strip().upper()
    if normalized.startswith("ORPHA:"):
        return "ORPHANET:" + normalized.split(":", 1)[1]
    return normalized


def _read_source(path: Path, required: set[str]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    records, audit = [], []
    header: list[str] | None = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream, delimiter="\t"), start=1):
            if not row or not any(row):
                continue
            if row[0].startswith("#"):
                potential_header = [row[0].lstrip("#"), *row[1:]]
                if header is None and required <= set(potential_header):
                    header = potential_header
                continue
            if header is None:
                header = row
                if not required <= set(header) or len(header) != len(set(header)):
                    raise ValueError(f"Invalid {path.name} header; required columns: {sorted(required)}")
                continue
            if len(row) != len(header):
                audit.append({"source_table": path.name, "source_row": line_number,
                              "reason": "malformed_column_count", "raw_record": "\t".join(row)})
                continue
            records.append({**dict(zip(header, row)), "source_row": line_number,
                            "source_table": path.name})
    if header is None:
        raise ValueError(f"No header found: {path}")
    return pd.DataFrame(records, columns=[*header, "source_row", "source_table"]), audit


def _mondo_mapping(source_ids: set[str], ontology: pronto.Ontology) -> pd.DataFrame:
    active = {term.id: term for term in ontology.terms()
              if term.id.startswith("MONDO:") and not term.obsolete}
    aliases: dict[str, set[str]] = {}
    for term in active.values():
        for alias in [term.id, *term.alternate_ids, *(xref.id for xref in term.xrefs)]:
            aliases.setdefault(_normalize_disease(str(alias)), set()).add(term.id)
    # Obsolete identifiers are usable only with one unambiguous active replacement.
    for term in ontology.terms():
        if not term.id.startswith("MONDO:") or not term.obsolete:
            continue
        current, visited = term, set()
        while current.obsolete and current.id not in visited:
            visited.add(current.id)
            try:
                replacements = list(current.replaced_by)
            except KeyError:
                # Some MONDO obsolete entries refer to absent external terms.
                # They must remain unmapped, never become implicit aliases.
                break
            if len(replacements) != 1:
                break
            current = replacements[0]
        if not current.obsolete and current.id in active:
            for alias in [term.id, *term.alternate_ids, *(xref.id for xref in term.xrefs)]:
                aliases.setdefault(_normalize_disease(str(alias)), set()).add(current.id)
    records = []
    for original in sorted(source_ids):
        candidates = sorted(aliases.get(_normalize_disease(original), set()))
        canonical = candidates[0] if len(candidates) == 1 else None
        records.append({"original_disease_id": original, "disease_id": canonical,
                        "mapping_candidates": candidates,
                        "mapping_method": "unique_mondo_identifier_or_xref" if canonical else "unresolved",
                        "reason": "" if canonical else (
                            "ambiguous_mondo_mapping" if candidates else "unmapped_to_mondo")})
    return pd.DataFrame(records, columns=["original_disease_id", "disease_id", "mapping_candidates",
                                         "mapping_method", "reason"])


def load_all_disease_background(
    hpoa_path: Path,
    gene_disease_path: Path,
    ontology: pronto.Ontology,
    hpo_nodes: pd.DataFrame,
    obsolete_mapping: pd.DataFrame,
) -> BackgroundData:
    """Resolve all diseases conservatively; retain every rejected source row."""
    phenotype, malformed_p = _read_source(hpoa_path, {
        "database_id", "hpo_id", "qualifier", "frequency", "reference", "evidence",
    })
    gene, malformed_g = _read_source(gene_disease_path, {
        "disease_id", "ncbi_gene_id", "gene_symbol", "association_type", "source",
    })
    gene = gene.rename(columns={"disease_id": "original_disease_id"})
    phenotype = phenotype.rename(columns={"database_id": "original_disease_id", "hpo_id": "original_hpo_id"})
    mapping = _mondo_mapping(set(phenotype.original_disease_id) | set(gene.original_disease_id), ontology)
    lookup = mapping.set_index("original_disease_id")
    audit: list[pd.DataFrame] = [pd.DataFrame([*malformed_p, *malformed_g])]

    def reject(frame: pd.DataFrame, mask: pd.Series, reason: str) -> pd.DataFrame:
        removed = frame.loc[mask].copy()
        removed["reason"] = reason
        if not removed.empty:
            audit.append(removed)
        return frame.loc[~mask].copy()

    for frame in (phenotype, gene):
        frame["disease_id"] = frame.original_disease_id.map(lookup.disease_id)
        frame["mapping_method"] = frame.original_disease_id.map(lookup.mapping_method)
        frame["source_database"] = frame.original_disease_id.str.split(":").str[0]
    phenotype = reject(phenotype, phenotype.disease_id.isna(), "unresolved_disease")
    gene = reject(gene, gene.disease_id.isna(), "unresolved_disease")
    phenotype["hpo_id"] = phenotype.original_hpo_id.map(
        dict(zip(obsolete_mapping.original_hpo_id, obsolete_mapping.replacement_hpo_id))
    ).fillna(phenotype.original_hpo_id)
    phenotype = reject(phenotype, ~phenotype.hpo_id.isin(set(hpo_nodes.hpo_id)), "unresolved_hpo")
    phenotype = reject(phenotype, phenotype.qualifier.str.strip().str.upper().eq("NOT"), "negative_phenotype")
    phenotype = reject(phenotype, phenotype.qualifier.str.strip().ne(""), "unsupported_qualifier")
    # Invalid non-empty frequencies are audited and excluded, rather than guessed.
    frequency = phenotype.frequency.map(parse_frequency)
    phenotype["frequency_weight"] = frequency.map(lambda item: item[0])
    phenotype = reject(phenotype, frequency.map(lambda item: item[2] is not None), "unresolved_frequency")
    phenotype = reject(phenotype, phenotype.frequency_weight.le(0), "zero_frequency")
    gene["original_gene_id"] = gene.ncbi_gene_id
    gene["gene_id"] = gene.ncbi_gene_id.str.extract(r"(?i)^(?:NCBIGene:)?([1-9]\d*)$", expand=False)
    gene = reject(gene, gene.gene_id.isna(), "invalid_ncbi_gene_id")
    # Preserve all retained source-level evidence; remove exact duplicates only.
    phenotype = reject(phenotype, phenotype.drop(columns=["source_row"]).duplicated(), "duplicate_phenotype")
    gene = reject(gene, gene.drop(columns=["source_row"]).duplicated(), "duplicate_gene")
    audit_frame = pd.concat([frame for frame in audit if not frame.empty], ignore_index=True, sort=False) if any(
        not frame.empty for frame in audit
    ) else pd.DataFrame(columns=["source_table", "source_row", "reason"])
    qc = {
        "input_counts": {"phenotypes": len(phenotype) + sum(
            int((frame.source_table == hpoa_path.name).sum()) for frame in audit if not frame.empty),
            "genes": len(gene) + sum(int((frame.source_table == gene_disease_path.name).sum())
                                    for frame in audit if not frame.empty)},
        "output_counts": {"phenotypes": len(phenotype), "genes": len(gene), "source_diseases": len(mapping)},
        "removed_records": len(audit_frame),
        "removed_by_reason": {str(key): int(value) for key, value in audit_frame.reason.value_counts().items()},
        "unresolved_identifiers": int(audit_frame.reason.isin(
            ["unresolved_disease", "unresolved_hpo", "invalid_ncbi_gene_id"]).sum()),
    }
    return BackgroundData(phenotype.reset_index(drop=True), gene.reset_index(drop=True),
                          mapping, audit_frame, qc)


def build_disease_embargo(
    heldout: set[str], assignments: pd.DataFrame, ontology: pronto.Ontology,
) -> pd.DataFrame:
    """Exclude all held-out anchors, their descendants, and held-out ancestors.

    Use every recorded anchor candidate, not just the lexicographic selection.
    This intentionally also removes some historical training diseases.
    """
    rows: dict[str, set[str]] = {}

    def add(disease: str, reason: str) -> None:
        if disease not in ontology:
            raise ValueError(f"Embargo disease absent from MONDO: {disease}")
        rows.setdefault(disease, set()).add(reason)

    selected = assignments.loc[assignments.disease_id.isin(heldout)]
    if set(selected.disease_id) != heldout:
        raise ValueError("Held-out diseases absent from fold assignments")
    anchors = set(selected.disease_family_id.astype(str))
    if "family_anchor_candidates" in selected:
        anchors.update(str(anchor) for values in selected.family_anchor_candidates for anchor in values)
    for anchor in sorted(anchors | heldout):
        add(anchor, "heldout_or_family_anchor")
        for term in ontology[anchor].subclasses(with_self=False):
            add(term.id, "heldout_family_descendant")
    for disease in sorted(heldout):
        add(disease, "heldout_disease")
        for term in ontology[disease].superclasses(with_self=False):
            add(term.id, "heldout_ancestor")
    return pd.DataFrame([{"disease_id": disease, "exclusion_reasons": sorted(reasons)}
                         for disease, reasons in sorted(rows.items())])


def build_background_edges(
    phenotypes: pd.DataFrame, genes: pd.DataFrame, allowed_diseases: set[str],
    hpo_ic: pd.DataFrame, candidate_ids: set[str], clip_quantile: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply the unchanged V0 weighting formula, auditing out-of-universe genes."""
    selected_genes = genes.loc[genes.disease_id.isin(allowed_diseases)].copy()
    outside = selected_genes.loc[~selected_genes.gene_id.isin(candidate_ids)].copy()
    outside["reason"] = "outside_fixed_candidate_universe"
    # Retain outside-universe genes in the weight denominator, just as V0 does.
    edges = build_train_phenotype_gene_edges(
        allowed_diseases, phenotypes, selected_genes, hpo_ic, clip_quantile,
    )
    removed_edges = edges.loc[~edges.gene_id.isin(candidate_ids)].copy()
    edges = edges.loc[edges.gene_id.isin(candidate_ids)].reset_index(drop=True)
    if edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Duplicate aggregated background edges")
    contributors = {str(disease) for values in edges.contributing_disease_ids for disease in values}
    if not contributors <= allowed_diseases:
        raise ValueError("Unexpected disease contributor in background graph")
    qc = {"allowed_diseases": len(allowed_diseases), "contributing_diseases": len(contributors),
          "input_phenotype_records": int(phenotypes.disease_id.isin(allowed_diseases).sum()),
          "input_gene_records": len(selected_genes), "output_edges": len(edges),
          "removed_edges_outside_candidates": len(removed_edges),
          "outside_candidate_gene_records": len(outside),
          "unresolved_identifiers": 0,
          "output_connected_genes": int(edges.loc[edges.weight.gt(0), "gene_id"].nunique())}
    return edges, outside, qc
