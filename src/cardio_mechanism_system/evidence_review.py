"""Evidence independence and candidate screening without refitting rankings."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def canonical_pmid(value: Any) -> str:
    """Return a PMID only for an unambiguous positive integer identifier."""
    text = str(value).strip()
    return text if text.isdigit() and int(text) > 0 else ""


def publication_role(pmid: Any, used_pmids: set[str], inventory_pmids: set[str]) -> str:
    """Unknown provenance never establishes an independent validation source."""
    key = canonical_pmid(pmid)
    if not key:
        return "pending_missing_publication_identifier"
    if key == "36474045" or key in used_pmids:
        return "blocked_same_publication_as_prediction_evidence"
    if key in inventory_pmids:
        return "pending_in_inventory_not_retained_training_and_cohorts_unknown"
    return "pending_cohort_and_pretrained_source_overlap_unknown"


def audit_publications(
    validation: pd.DataFrame, studies: pd.DataFrame, lineage: pd.DataFrame,
) -> pd.DataFrame:
    """Preserve all proposed validation papers and mark exact publication reuse."""
    result = validation.copy()
    used = {canonical_pmid(x) for x in lineage.pmid} - {""}
    inventory = {canonical_pmid(x) for x in studies.pubmedId} - {""}
    counts = lineage.pmid.map(canonical_pmid).value_counts()
    result["pubmed_id"] = result.pubmed_id.map(canonical_pmid)
    result["prediction_lineage_rows_same_pmid"] = result.pubmed_id.map(counts).fillna(0).astype(int)
    result["in_l2g_full_study_inventory"] = result.pubmed_id.isin(inventory)
    result["shares_pops_publication"] = result.pubmed_id.eq("36474045")
    result["independence_decision"] = [publication_role(x, used, inventory) for x in result.pubmed_id]
    result["usable_as_independent_evidence"] = False
    result["cohort_disjointness_established"] = False
    result["pretrained_source_disjointness_established"] = False
    result["gene_truth_status"] = "GWAS_mapped_or_nearest_genes_are_not_functional_causal_labels"
    return result


def module_membership(modules: pd.DataFrame, solver: str) -> pd.DataFrame:
    """Expose stable membership and core membership separately for each solver."""
    records = []
    seen: set[str] = set()
    for row in modules.itertuples(index=False):
        core = set(map(str, row.stable_core_gene_ids))
        for gene in map(str, row.gene_ids):
            if gene in seen:
                raise ValueError("Gene is assigned to multiple modules within a solver")
            seen.add(gene)
            records.append({"gene_id": gene, solver + "_module": row.module_id,
                solver + "_stable_module": bool(row.passes_stability_gate),
                solver + "_stable_core": bool(row.passes_stability_gate and gene in core),
                solver + "_minimum_mode_jaccard": float(row.minimum_mode_jaccard)})
    return pd.DataFrame(records)


def screen_groups(frame: pd.DataFrame) -> pd.Series:
    """Apply declared mechanism gates without labels or a new numerical ranking."""
    result = pd.Series("evidence_gap", index=frame.index, dtype=str)
    path = frame.has_model_path.fillna(False).astype(bool)
    excess = frame.clamped_signal_excess.gt(0)
    module = frame.clamped_stable_module.fillna(False).astype(bool)
    core = frame.clamped_stable_core.fillna(False).astype(bool)
    result.loc[path & excess] = "C_path_and_positive_excess"
    result.loc[path & excess & module] = "B_stable_module_path_positive_excess"
    result.loc[path & excess & core] = "A_stable_core_path_positive_excess"
    return result


def hiphive_evidence(response: dict, candidate_ids: set[str], query_hpo: str) -> pd.DataFrame:
    """Retain returned model anchors; these are not causal or score attributions."""
    records = []
    for item in response["results"]:
        gene = str(item["geneId"])
        if gene not in candidate_ids:
            continue
        for channel in ("phenotypeEvidence", "ppiEvidence"):
            for number, evidence in enumerate(item.get(channel, [])):
                model = evidence.get("model", {})
                disease = model.get("disease", {})
                matches = evidence.get("bestPhenotypeMatches", [])
                exact = any(m.get("query", {}).get("id") == query_hpo and
                            m.get("match", {}).get("id") == query_hpo for m in matches)
                records.append({"gene_id": gene, "evidence_channel": channel,
                    "source_evidence_index": number, "model_id": model.get("modelId", ""),
                    "organism": model.get("organism", ""),
                    "disease_id": disease.get("diseaseId", ""),
                    "disease_name": disease.get("diseaseName", ""),
                    "associated_gene_id": str(disease.get("associatedGeneId", model.get("entrezGeneId", ""))),
                    "query_exact_phenotype_match": exact, "evidence_score": evidence.get("score"),
                    "source_pmids_status": "not_exposed_by_response_not_independently_cleared",
                    "scope": "returned_model_anchor_not_score_decomposition_or_new_validation"})
    return pd.DataFrame(records)


def numeric_field(values: pd.Series) -> pd.Series:
    """Parse scientific source values while rejecting unexpected malformed cells."""
    # Published error markers remain visible in the original source columns.
    cleaned = values.astype(str).str.strip().replace({"": np.nan, "NA": np.nan,
                                                     "NaN": np.nan, "#N/A": np.nan})
    return pd.to_numeric(cleaned, errors="raise")


def significant_programs(programs: str, fdrs: str, single_target: bool) -> list[str]:
    """Keep paired program/FDR values aligned; ambiguous perturbations give no gene attribution."""
    names, values = programs.split("|"), fdrs.split("|")
    if len(names) != len(values):
        raise ValueError("Program and FDR cardinalities disagree")
    numbers = numeric_field(pd.Series(values)).tolist()
    if any(not np.isfinite(x) or not 0 <= x <= 1 for x in numbers):
        raise ValueError("Invalid program FDR")
    return [name for name, fdr in zip(names, numbers) if single_target and fdr < .05]


def table_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Encode list fields deterministically for machine-readable UTF-8 CSV."""
    result = frame.copy()
    for name in result.columns:
        result[name] = result[name].map(lambda x: json.dumps(x.tolist() if isinstance(x, np.ndarray) else x,
            ensure_ascii=False) if isinstance(x, (list, dict, np.ndarray)) else x)
    return result
