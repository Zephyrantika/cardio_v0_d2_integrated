"""Source-qualified condition records and targeted evidence-gap queues.

These tables describe evidence availability; they never change author outcomes,
fit a prediction model, or turn an unmeasured gene into a negative example.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


_QC_FIELDS = ("valid_cell_counts", "final_toxicity_exclusion_flags")


def _text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _doi(value: Any) -> str:
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", _text(value), flags=re.I).lower()


def condition_registry(registry: pd.DataFrame) -> pd.DataFrame:
    """Retain assays and group shared DOI/PMID/study identities conservatively.

    Transitive identity links matter: an accession or a study alias must not
    become a second independent training source. Conflicting bibliography is
    retained as a flag rather than resolved by the functional results.
    """
    required = {"assay_id", "study_id", "cell_context", "perturbation", "endpoint",
                "binary_kind", "study_role", "verified_culture"}
    if not required <= set(registry) or registry.assay_id.isna().any() or registry.assay_id.duplicated().any():
        raise ValueError("A complete unique assay registry is required")
    if registry.study_id.map(_text).eq("").any():
        raise ValueError("An explicit study identity is required")
    result = registry.copy().reset_index(drop=True)
    result["canonical_doi"] = result.get("doi", pd.Series("", index=result.index)).map(_doi)
    result["canonical_pmid"] = result.get("pmid", pd.Series("", index=result.index)).map(_text)
    # Shared stable identifiers and study labels form whole-publication families.
    parents = list(range(len(result)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen: dict[str, int] = {}
    for index, row in result.iterrows():
        tokens = ["study:" + _text(row.study_id)]
        if row.canonical_doi:
            tokens.append("doi:" + row.canonical_doi)
        if row.canonical_pmid:
            tokens.append("pmid:" + row.canonical_pmid)
        for token in tokens:
            if token in seen:
                parents[find(index)] = find(seen[token])
            else:
                seen[token] = index
    groups: dict[int, list[int]] = {}
    for index in result.index:
        groups.setdefault(find(index), []).append(index)
    result["source_family"] = ""
    result["source_family_multiple_DOIs"] = False
    result["source_family_multiple_PMIDs"] = False
    result["source_family_assay_count"] = 0
    for indices in groups.values():
        part = result.loc[indices]
        dois = sorted(set(part.canonical_doi) - {""})
        pmids = sorted(set(part.canonical_pmid) - {""})
        family = "doi:" + dois[0] if dois else "pmid:" + pmids[0] if pmids else "study:" + sorted(part.study_id)[0]
        result.loc[indices, "source_family"] = family
        result.loc[indices, "source_family_multiple_DOIs"] = len(dois) > 1
        result.loc[indices, "source_family_multiple_PMIDs"] = len(pmids) > 1
        result.loc[indices, "source_family_assay_count"] = len(indices)
    result["culture_known"] = result.verified_culture.map(_text).str.lower().isin(["", "unknown"]).eq(False)
    result["cell_known"] = ~result.cell_context.map(_text).str.lower().isin(["", "unknown"])
    result["perturbation_known"] = ~result.perturbation.map(_text).str.lower().isin(["", "unknown"])
    result["qualification_role"] = "development_metadata_not_new_independent_study"
    return result


def source_pair_eligibility(registry: pd.DataFrame) -> pd.DataFrame:
    """Show all ordered condition pairs, forbidding same-publication donors."""
    rows = []
    for target in registry.to_dict("records"):
        for source in registry.to_dict("records"):
            other = target["source_family"] != source["source_family"]
            cell = target["cell_known"] and source["cell_known"] and target["cell_context"] == source["cell_context"]
            perturbation = (target["perturbation_known"] and source["perturbation_known"]
                            and target["perturbation"] == source["perturbation"])
            endpoint = target["endpoint"] == source["endpoint"]
            culture = (target["culture_known"] and source["culture_known"]
                       and target["verified_culture"] == source["verified_culture"])
            core = target["study_role"] == source["study_role"] == "core_hepatic"
            binary = source["binary_kind"] != "none"
            reasons = [name for name, passed in [
                ("same_publication_family", other), ("cell_mismatch_or_unknown", cell),
                ("perturbation_mismatch_or_unknown", perturbation), ("endpoint_mismatch", endpoint),
                ("culture_mismatch_or_unknown", culture), ("not_core_genomewide", core),
                ("no_author_binary_source", binary)] if not passed]
            rows.append(dict(target_assay=target["assay_id"], source_assay=source["assay_id"],
                target_study=target["study_id"], source_study=source["study_id"],
                target_source_family=target["source_family"], source_family=source["source_family"],
                different_publication_family=other, same_cell=cell, same_perturbation=perturbation,
                same_endpoint=endpoint, same_known_culture=culture,
                strict_transfer_eligible=bool(not reasons), failure_reasons=reasons,
                eligibility_uses_target_outcomes=False, transfer_performed=False))
    return pd.DataFrame(rows)


def qualified_functional_records(facts: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    """Preserve every canonical functional fact and its original source fields."""
    required = {"assay_id", "gene_id", "binary_defined", "detected_increase", "detected_decrease"}
    if not required <= set(facts) or facts.gene_id.isna().any() or facts.duplicated(["assay_id", "gene_id"]).any():
        raise ValueError("Unique canonical assay-gene facts are required")
    if not set(facts.assay_id) <= set(registry.assay_id):
        raise ValueError("Every fact must have a registered source assay")
    result = facts.copy()
    by_assay = registry.set_index("assay_id")
    # Existing values stay intact; explicit qualified columns avoid collision.
    for name in ["source_family", "verified_culture", "culture_known", "cell_known", "perturbation_known"]:
        result["qualified_" + name] = result.assay_id.map(by_assay[name])
    if "study_id" in result and not result.study_id.eq(result.assay_id.map(by_assay.study_id)).all():
        raise ValueError("Fact and registry study identities disagree")
    if "study_id" not in result:
        result["study_id"] = result.assay_id.map(by_assay.study_id)
    result["evidence_role"] = "functional_outcome_development_only"
    result["entered_background_graph"] = False
    result["new_independent_experiment"] = False
    result["unlisted_gene_is_confirmed_negative"] = False
    return result


def _qc_status(qc_fields: pd.DataFrame, study_id: str, field: str) -> str:
    if qc_fields.empty:
        return "not_assessed"
    if not {"field", "available"} <= set(qc_fields):
        raise ValueError("QC table requires field and available columns")
    studies = qc_fields.study_id if "study_id" in qc_fields else pd.Series("Goedeke2021", index=qc_fields.index)
    selected = qc_fields.loc[studies.eq(study_id) & qc_fields.field.eq(field), "available"]
    if selected.empty:
        return "not_assessed"
    values = selected.dropna()
    if values.empty:
        return "unknown"
    if not values.isin([True, False]).all() or values.nunique() != 1:
        raise ValueError("Contradictory or invalid QC availability")
    return "available" if bool(values.iloc[0]) else "unavailable"


def primary_gap_queue(
    facts: pd.DataFrame, gene_ledger: pd.DataFrame, registry: pd.DataFrame,
    qc_fields: pd.DataFrame, endpoints: list[dict[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify each author hit without ranking sources using its effect size.

    Selecting author hits is explicitly a retrospective gap audit. The returned
    queue is not passed to a prediction model or a source-selection algorithm.
    """
    required = {"gene_id", "gene_symbol", "type_of_gene", "graph_isolated", "direct_LDL_HPO",
                "selected_task_Reactome_member"}
    if (not required <= set(gene_ledger) or gene_ledger.gene_id.duplicated().any()
            or gene_ledger[list(required)].isna().any().any()):
        raise ValueError("A unique, complete gene evidence ledger is required")
    if not set(facts.gene_id) <= set(gene_ledger.gene_id):
        raise ValueError("Functional identities outside the candidate ledger")
    if not endpoints or len({(e["assay"], e["direction"]) for e in endpoints}) != len(endpoints):
        raise ValueError("Duplicate endpoint request")
    queues, counts = [], []
    ledger = gene_ledger.set_index("gene_id")
    by_assay = registry.set_index("assay_id")
    for endpoint in endpoints:
        assay, direction = endpoint["assay"], endpoint["direction"]
        if assay not in by_assay.index or direction not in {"any", "increase", "decrease"}:
            raise ValueError("Unknown assay or direction")
        measured = facts.loc[facts.assay_id.eq(assay)].copy()
        if measured.empty or not measured.binary_defined.eq(True).all():
            raise ValueError("The gap audit requires existing author binary outcomes")
        if measured[["detected_increase", "detected_decrease"]].isna().any().any():
            raise ValueError("Author directions must be explicit")
        hits = (measured.detected_increase | measured.detected_decrease) if direction == "any" else measured["detected_" + direction]
        selected = measured.loc[hits.astype(bool)].copy()
        selected["endpoint_id"] = assay + "/" + direction
        selected["audit_direction"] = direction
        selected["source_family"] = by_assay.loc[assay, "source_family"]
        for name in required - {"gene_id"}:
            selected["ledger_" + name] = selected.gene_id.map(ledger[name])
        selected["gap_full_graph_isolated"] = selected.ledger_graph_isolated.astype(bool)
        selected["gap_no_direct_LDL_HPO"] = ~selected.ledger_direct_LDL_HPO.astype(bool)
        selected["gap_no_selected_task_support"] = ~selected.ledger_selected_task_Reactome_member.astype(bool)
        for field in _QC_FIELDS:
            selected["QC_" + field] = _qc_status(qc_fields, str(by_assay.loc[assay, "study_id"]), field)
        selected["gap_QC_unresolved"] = (selected["QC_valid_cell_counts"].ne("available")
                                          | selected["QC_final_toxicity_exclusion_flags"].ne("available"))
        selected["gap_QC_known_unavailable"] = (selected["QC_valid_cell_counts"].eq("unavailable")
                                                | selected["QC_final_toxicity_exclusion_flags"].eq("unavailable"))
        selected["gap_categories"] = pd.Series([[name for name, value in [
            ("isolated_candidate", row.gap_full_graph_isolated),
            ("no_direct_LDL_HPO_association", row.gap_no_direct_LDL_HPO),
            ("no_selected_task_Reactome_membership", row.gap_no_selected_task_support),
            ("QC_unresolved", row.gap_QC_unresolved)] if value] for row in selected.itertuples()],
            index=selected.index, dtype=object)
        selected["review_bucket"] = np.where(selected.gap_full_graph_isolated,
            np.where(selected.ledger_type_of_gene.eq("protein-coding"), "isolated_protein_coding", "isolated_noncoding_or_other"),
            "connected_task_evidence_review")
        selected["queue_role"] = "retrospective_gap_audit_not_prediction_input"
        selected["author_labels_rewritten"] = False
        selected["source_priority_uses_effect_or_rank"] = False
        queues.append(selected)
        counts.append(dict(transformation="primary_author_hit_gap_queue", scope=assay + "/" + direction,
            input_count=len(measured), output_count=len(selected), removed_count=int((~hits.astype(bool)).sum()),
            unresolved_identifiers=0, exclusion_reason="author_nonhit_retained_in_functional_evidence_not_confirmed_negative"))
    return pd.concat(queues, ignore_index=True), pd.DataFrame(counts)


def rna_target_evidence(programs: pd.DataFrame, registry: pd.DataFrame, *, study_id: str = "Hamilton2023") -> pd.DataFrame:
    """Keep direct KO targets separate from their measured pathway responses."""
    required = {"gene_id", "target", "pathway_id", "evaluable", "target_excluded", "culture_condition_verified"}
    if not required <= set(programs):
        raise ValueError("Complete RNA target/program qualification is required")
    families = registry.loc[registry.study_id.eq(study_id), "source_family"].unique()
    if len(families) != 1:
        raise ValueError("RNA source must resolve to exactly one publication family")
    result = programs.copy()
    result["source_study_id"] = study_id
    result["source_family"] = families[0]
    result["gene_id_role"] = "direct_intervention_target_not_response_gene"
    result["pathway_id_role"] = "measured_transcriptional_response_not_uptake_outcome"
    result["qualified_descriptive_response"] = (result.evaluable.eq(True) & result.target_excluded.eq(True)
                                                & result.culture_condition_verified.eq(True))
    result["same_publication_as_functional_screen"] = True
    result["new_independent_experiment"] = False
    result["accepted_as_LDL_uptake_label"] = False
    result["entered_background_graph"] = False
    return result


def build_condition_evidence_tables(
    registry: pd.DataFrame, facts: pd.DataFrame, gene_ledger: pd.DataFrame,
    qc_fields: pd.DataFrame, endpoints: list[dict[str, str]], programs: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Build auditable condition, source-family and primary-hit gap tables."""
    qualified = condition_registry(registry)
    functional = qualified_functional_records(facts, qualified)
    queue, counts = primary_gap_queue(functional, gene_ledger, qualified, qc_fields, endpoints)
    pairs = source_pair_eligibility(qualified)
    tables = {"assay_registry": qualified, "functional_evidence": functional,
              "primary_gap_queue": queue, "source_pair_eligibility": pairs}
    generic_counts = [dict(transformation=name, scope="all", input_count=input_count,
        output_count=len(table), removed_count=0, unresolved_identifiers=0,
        exclusion_reason="none_all_source_rows_retained") for name, table, input_count in [
            ("assay_registry", qualified, len(registry)), ("functional_evidence", functional, len(facts)),
            ("source_pair_eligibility", pairs, len(registry) ** 2)]]
    if programs is not None:
        tables["rna_target_evidence"] = rna_target_evidence(programs, qualified)
        generic_counts.append(dict(transformation="rna_target_evidence", scope="all", input_count=len(programs),
            output_count=len(programs), removed_count=0, unresolved_identifiers=0,
            exclusion_reason="none_qualification_is_a_flag_not_a_row_filter"))
    tables["transformation_counts"] = pd.concat([pd.DataFrame(generic_counts), counts], ignore_index=True)
    return tables
