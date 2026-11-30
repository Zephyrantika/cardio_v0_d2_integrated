"""Map precomputed L2G predictions with study/credible-set lineage preserved."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.evaluation.cardio_optimization import gene_lookups, resolve_published_gene


def map_l2g_records(
    credible_sets: list[dict[str, Any]], studies: list[dict[str, Any]], candidates: pd.DataFrame,
    *, minimum_score: float = .05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Use maximum supporting locus score as a ranking feature, never probability.

    Repeated correlated studies do not add their scores. Identical duplicate
    locus-gene records are audited; conflicting duplicate scores fail closed.
    An unresolved supplied Ensembl identifier cannot fall back to symbol only.
    """
    if not 0 <= minimum_score <= 1:
        raise ValueError("L2G threshold must be in [0,1]")
    ensembl, symbols = gene_lookups(candidates)
    study_map = {row["id"]: row for row in studies}
    if len(study_map) != len(studies):
        raise ValueError("Duplicated study identifiers")
    lineage, rejected, seen = [], [], {}
    input_rows = 0
    for locus in credible_sets:
        study_id, locus_id = str(locus["studyId"]), str(locus["studyLocusId"])
        if study_id not in study_map:
            raise ValueError("L2G locus lacks source study metadata")
        study = study_map[study_id]
        group = locus["l2GPredictions"]
        if int(group["count"]) != len(group["rows"]):
            raise ValueError("Incomplete L2G nested page")
        for source in group["rows"]:
            input_rows += 1
            target = source.get("target") or {}
            ens, symbol = str(target.get("id") or ""), str(target.get("approvedSymbol") or "")
            gene, reason = resolve_published_gene(ens, symbol, ensembl, symbols)
            key = ens.split(".", 1)[0]
            if key not in ensembl:
                gene, reason = None, "unresolved_ensembl_identifier"
            try:
                score = float(source["score"])
                if not np.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("invalid")
            except (TypeError, ValueError, KeyError):
                score, gene, reason = None, None, "invalid_l2g_score"
            if str(source.get("studyLocusId")) != locus_id:
                gene, reason = None, "prediction_credible_set_mismatch"
            if score is not None and score < minimum_score:
                gene, reason = None, "below_published_l2g_threshold"
            row = {"source_record_number": input_rows, "gene_id": gene or "", "ensembl_id": ens,
                "published_symbol": symbol, "evidence_score": score, "study_id": study_id,
                "study_locus_id": locus_id, "pmid": str(study.get("pubmedId") or ""),
                "source_trait": str(study.get("traitFromSource") or ""),
                "cohorts": list(study.get("cohorts") or []), "finemapping_method": locus.get("finemappingMethod"),
                "locus_quality_controls": list(locus.get("qualityControls") or []),
                "study_quality_controls": list(study.get("qualityControls") or []),
                "scope": "direct_broader_CAD_parent_auxiliary_not_exact_target_equivalence",
                "independent_validation": False, "mapping_status": reason}
            mapped_traits = set(study.get("traitFromSourceMappedIds") or [])
            allowed_traits = {"EFO_0001645", "MONDO_0005010", "MONDO_0021661"}
            if not mapped_traits or not mapped_traits <= allowed_traits:
                gene, reason = None, "mixed_or_missing_trait_mapping_excluded"
                row["gene_id"], row["mapping_status"] = "", reason
            severe_flags = {"Palindrome alleles - cannot harmonize", "Variant not found in LD reference"}
            if severe_flags & set(locus.get("qualityControls") or []):
                gene, reason = None, "locus_harmonization_or_ld_reference_failure"
                row["gene_id"], row["mapping_status"] = "", reason
            if not gene:
                rejected.append({**row, "reason": reason}); continue
            pair = locus_id, gene
            if pair in seen:
                if seen[pair] != score:
                    raise ValueError("Conflicting repeated locus-gene scores")
                rejected.append({**row, "reason": "duplicate_locus_gene_prediction"}); continue
            seen[pair] = score
            lineage.append(row)
    line = pd.DataFrame(lineage)
    evidence = []
    if not line.empty:
        for gene, frame in line.groupby("gene_id", sort=True):
            evidence.append({"gene_id": gene, "evidence_score": float(frame.evidence_score.max()),
                "study_ids": sorted(set(frame.study_id)), "study_locus_ids": sorted(set(frame.study_locus_id)),
                "pmids": sorted(set(frame.pmid) - {""}), "supporting_study_count": frame.study_id.nunique(),
                "supporting_credible_set_count": frame.study_locus_id.nunique(),
                "aggregation": "maximum_not_sum_not_global_causal_probability", "independent_validation": False})
    out = pd.DataFrame(evidence, columns=["gene_id", "evidence_score", "study_ids", "study_locus_ids", "pmids",
        "supporting_study_count", "supporting_credible_set_count", "aggregation", "independent_validation"])
    audit = pd.DataFrame(rejected)
    return out, line, audit, {"input_studies": len(studies), "input_credible_sets": len(credible_sets),
        "input_prediction_rows": input_rows, "output_lineage_rows": len(line), "output_unique_genes": len(out),
        "excluded_prediction_rows": len(audit), "collapsed_supporting_locus_rows": len(line) - len(out),
        "unresolved_identifiers": sum("identifier" in row["reason"] for row in rejected),
        "row_accounting_passed": input_rows == len(line) + len(audit),
        "quality_flags_preserved_not_independently_adjudicated": True,
        "maximum_l2g_is_global_disease_probability": False, "independent_validation": False}
