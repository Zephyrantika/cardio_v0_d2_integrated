"""Typed joins and source-aware graph extension for the public evidence chain."""
from __future__ import annotations

from typing import Any
import re

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix


def current_candidate_keys(modules: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Retain every current query/gene, including candidates lacking any evidence."""
    if catalog.gene_id.duplicated().any() or modules.module_key.duplicated().any():
        raise ValueError("Nonunique catalogue or module key")
    selected = modules.loc[modules.method.eq("C0_clamped_Leiden")]
    long = selected[["query", "module_key", "gene_ids"]].explode("gene_ids").rename(columns={"gene_ids": "gene_id"})
    keys = long.groupby(["query", "gene_id"], sort=True).module_key.agg(list).reset_index()
    result = keys.merge(catalog[["gene_id", "gene_symbol"]], how="left", on="gene_id", validate="many_to_one")
    if result.gene_symbol.isna().any():
        raise ValueError("Current candidate absent from canonical catalogue")
    return result


def curate_genetic_sources(
    facts: pd.DataFrame, catalog: pd.DataFrame, *, blocked_pmids: set[str], minimum_l2g: float,
) -> pd.DataFrame:
    """Keep every fact and its rejection reason, without consulting functional hits."""
    if not 0 <= minimum_l2g <= 1 or facts.fact_id.duplicated().any():
        raise ValueError("Invalid threshold or duplicate source fact")
    result = facts.copy()
    catalog_ids = set(catalog.gene_id.astype(str))
    score = pd.to_numeric(result.l2g_score, errors="coerce")
    result["l2g_score"] = score
    reasons: list[str] = []
    for ix, row in result.iterrows():
        reason = []
        if pd.isna(row.gene_id) or str(row.gene_id) not in catalog_ids:
            reason.append("unmapped_or_outside_catalog")
        if not np.isfinite(score.loc[ix]) or not 0 <= score.loc[ix] <= 1:
            reason.append("invalid_l2g")
        for flag in ("prioritization_eligible_source", "included_as_gene_evidence", "exact_mapped_id_verified"):
            if pd.isna(row[flag]) or not bool(row[flag]):
                reason.append("source_reject_" + flag)
        if bool(row.missing_summary_statistics):
            reason.append("missing_summary_statistics")
        if str(row.pmid) in blocked_pmids:
            reason.append("functional_evaluation_source_overlap")
        if row.trait not in {"lipid", "urate", "inflammation"}:
            reason.append("unmatched_trait")
        reasons.append(";".join(reason))
    result["source_rejection_reason"] = reasons
    result["source_eligible"] = result.source_rejection_reason.eq("")
    result["graph_priority_eligible"] = result.source_eligible & score.ge(minimum_l2g)
    result["graph_priority_reason"] = np.where(~result.source_eligible, result.source_rejection_reason,
        np.where(score.ge(minimum_l2g), "eligible_fixed_prior_threshold", "below_fixed_l2g_threshold"))
    return result


def add_genetic_relations(
    relations: dict[str, csr_matrix], nodes: pd.DataFrame, facts: pd.DataFrame, trait_hpo: dict[str, str],
) -> tuple[dict[str, csr_matrix], pd.DataFrame]:
    """Add only novel pairs with max-per-gene evidence and preserve all old bytes."""
    n = len(nodes)
    if nodes.node_index.tolist() != list(range(n)):
        raise ValueError("Canonical node order required")
    if any(a.shape != (n, n) for a in relations.values()):
        raise ValueError("Relation dimensions differ")
    gene_map = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index.to_dict()
    hpo_map = nodes.loc[nodes.node_type.eq("phenotype")].set_index("node_id").node_index.to_dict()
    base = relations["hpo_gene"].tocsr()
    rows, cols, values, records = [], [], [], []
    for trait, hpo in trait_hpo.items():
        h = hpo_map[hpo]
        old = base.getrow(h)
        positive = old.data[old.data > 0]
        if not len(positive):
            raise ValueError("No source scale for genetic extension: " + hpo)
        scale = float(np.median(positive))
        part = facts.loc[facts.trait.eq(trait) & facts.graph_priority_eligible]
        for gene, group in part.groupby("gene_id", sort=True):
            confidence = float(group.l2g_score.max())
            if str(gene) not in gene_map:
                records.append(dict(trait=trait, hpo_id=hpo, gene_id=gene, included=False,
                    reason="outside_graph", l2g_score=confidence, added_weight=0., scale=scale,
                    source_fact_ids=sorted(group.fact_id.tolist())))
                continue
            g = int(gene_map[str(gene)])
            present = float(base[h, g]) > 0
            weight = 0. if present else scale * confidence
            records.append(dict(trait=trait, hpo_id=hpo, gene_id=gene, included=not present,
                reason="existing_pair_preserved_no_duplicate_support" if present else "novel_genetic_priority_pair",
                l2g_score=confidence, added_weight=weight, scale=scale,
                source_fact_ids=sorted(group.fact_id.tolist())))
            if weight:
                rows.append(h); cols.append(g); values.append(weight)
    extra = coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
    result = dict(relations)
    result["hpo_gene"] = (base + extra).tocsr()
    result["gene_hpo"] = (relations["gene_hpo"] + extra.T).tocsr()
    columns = ["trait", "hpo_id", "gene_id", "included", "reason", "l2g_score", "added_weight", "scale", "source_fact_ids"]
    return result, pd.DataFrame(records, columns=columns)


def _condition_token(value: Any) -> str:
    tokens = re.split(r"[\W_]+", str(value).upper())
    found = [token for token in tokens if token in {"SER", "SS"}]
    return found[0] if len(set(found)) == 1 else ""


def program_endpoint_links(
    programs: pd.DataFrame, facts: pd.DataFrame, registry: pd.DataFrame,
) -> pd.DataFrame:
    """Link all programs, retaining absent endpoints and distinguishing parallel assays."""
    if facts.duplicated(["assay_id", "gene_id"]).any() or registry.assay_id.duplicated().any():
        raise ValueError("Duplicate functional identity")
    endpoints = facts.merge(registry, on="assay_id", validate="many_to_one")
    records = []
    for program in programs.itertuples(index=False):
        available = endpoints.loc[endpoints.gene_id.eq(program.gene_id)]
        if available.empty:
            records.append(dict(target=program.target, gene_id=program.gene_id,
                program_id=program.pathway_id, program_condition=program.condition,
                program_evaluable=bool(program.evaluable), program_delta=program.mean_log2_expression_delta,
                assay_id=None, endpoint_measured=False, matching_cell=False, matching_perturbation=False,
                condition_match=False, same_study=False, link_grade="no_measured_functional_endpoint",
                same_measured_sample=False, independent_replication=False, mediation_proven=False))
            continue
        for endpoint in available.itertuples(index=False):
            cell = endpoint.cell_context == program.cell_context
            perturbation = endpoint.perturbation == program.perturbation
            condition = _condition_token(endpoint.condition) == _condition_token(program.condition) != ""
            study = endpoint.study_id == "Hamilton2023"
            grade = "same_study_parallel_assays_condition_labels_match_not_mediation" if (
                cell and perturbation and condition and study and program.evaluable) else (
                "program_not_evaluable" if not program.evaluable else "different_context_or_condition_partial_support")
            records.append(dict(target=program.target, gene_id=program.gene_id,
                program_id=program.pathway_id, program_condition=program.condition,
                program_evaluable=bool(program.evaluable), program_delta=program.mean_log2_expression_delta,
                assay_id=endpoint.assay_id, study_id=endpoint.study_id, endpoint=endpoint.endpoint,
                endpoint_condition=endpoint.condition, endpoint_cell=endpoint.cell_context,
                endpoint_effect=endpoint.effect, endpoint_measured=True,
                detected_increase=endpoint.detected_increase, detected_decrease=endpoint.detected_decrease,
                matching_cell=cell, matching_perturbation=perturbation, condition_match=condition,
                same_study=study, link_grade=grade, same_measured_sample=False,
                independent_replication=False, mediation_proven=False))
    return pd.DataFrame(records)


def assert_evidence_roles(roles: pd.DataFrame) -> None:
    """Reject any evaluation source family reused to build the extension."""
    needed = {"source_family", "used_to_extend_graph", "evaluation_outcome"}
    if not needed <= set(roles):
        raise ValueError("Missing source roles")
    if not roles[["used_to_extend_graph", "evaluation_outcome"]].isin([True, False]).all().all() or roles.source_family.isna().any():
        raise ValueError("Explicit source identity and boolean roles required")
    grouped = roles.groupby("source_family")[["used_to_extend_graph", "evaluation_outcome"]].any()
    if (grouped.used_to_extend_graph & grouped.evaluation_outcome).any():
        raise ValueError("Equivalent source family leaks evaluation into graph")


def geo_sample_characteristics(text: str, accession: str) -> pd.DataFrame:
    """Preserve public sample-level fields; never infer cross-series person identity."""
    rows = []
    sample = None
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("^SAMPLE = "):
            sample = line.split(" = ", 1)[1].strip()
        elif line.startswith("!Sample_characteristics_ch1 = "):
            value = line.split(" = ", 1)[1].strip()
            key, separator, content = value.partition(":")
            rows.append(dict(accession=accession, sample_id=sample, source_line=number,
                source_text=value, field=key.strip().lower() if separator else "unparsed_characteristic",
                value=content.strip() if separator else value,
                parsed=bool(sample and separator), person_identity_verified=False))
    return pd.DataFrame(rows, columns=["accession", "sample_id", "source_line", "source_text", "field", "value", "parsed", "person_identity_verified"])
