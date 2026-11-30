"""Strict author-defined cellular endpoint rules with explicit numeric exclusions."""
from __future__ import annotations

import numpy as np
import pandas as pd



def lovastatin_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply published beta cutoffs, rejecting missing or inconsistent values."""
    result = frame.copy()
    for original, target in [("Vehicle", "vehicle_beta"), ("Lovastatin", "lovastatin_beta"),
                             ("Lovastatin - Vehicle", "delta_beta")]:
        result[target] = pd.to_numeric(result[original], errors="coerce")
    finite = np.isfinite(result[["vehicle_beta", "lovastatin_beta", "delta_beta"]]).all(axis=1)
    consistent = np.isclose(result.delta_beta, result.lovastatin_beta - result.vehicle_beta,
                            rtol=0, atol=1e-8)
    result["numeric_valid"] = finite & consistent
    result["numeric_exclusion"] = np.select([~finite, ~consistent],
        ["nonfinite_or_malformed_beta", "inconsistent_beta_difference"], default="")
    result["assay_hit"] = (result.lovastatin_beta.le(-0.3) &
                           result.delta_beta.le(-0.2)).astype("boolean")
    result.loc[~result.numeric_valid, "assay_hit"] = pd.NA
    return result


def lpa_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    """Require valid two-direction MAGeCK FDRs; do not convert missing to a nonhit."""
    result = frame.copy()
    for direction in ("neg", "pos"):
        result[direction + "_fdr"] = pd.to_numeric(result[direction + "|fdr"], errors="coerce")
    finite = np.isfinite(result[["neg_fdr", "pos_fdr"]]).all(axis=1)
    in_range = result.neg_fdr.between(0, 1) & result.pos_fdr.between(0, 1)
    result["numeric_valid"] = finite & in_range
    result["numeric_exclusion"] = np.select([~finite, ~in_range],
        ["nonfinite_or_malformed_fdr", "fdr_outside_zero_one"], default="")
    result["assay_hit"] = (result.neg_fdr.lt(0.05) | result.pos_fdr.lt(0.05)).astype("boolean")
    result.loc[~result.numeric_valid, "assay_hit"] = pd.NA
    return result


def eligible_assay(
    frame: pd.DataFrame, candidates: pd.DataFrame, symbol_column: str,
    *, mapping_policy: str = "strict_current_symbols",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Keep strict primary mapping; allow a separately reported synonym sensitivity."""
    if mapping_policy not in {"strict_current_symbols", "unique_ncbi_synonym_sensitivity"}:
        raise ValueError("Unknown mapping policy")
    if candidates.gene_id.astype(str).duplicated().any() or not candidates.tax_id.astype(str).eq("9606").all():
        raise ValueError("Canonical human candidate catalogue required")
    exact: dict[str, set[str]] = {}
    aliases: dict[str, set[str]] = {}
    for row in candidates.itertuples(index=False):
        gene = str(row.gene_id)
        exact.setdefault(str(row.gene_symbol).strip(), set()).add(gene)
        for alias in str(getattr(row, "Synonyms", "-")).split("|"):
            if alias.strip() and alias.strip() != "-":
                aliases.setdefault(alias.strip(), set()).add(gene)
    full = frame.copy()
    mapped, status = [], []
    for value in full[symbol_column].astype(str):
        symbol = value.strip()
        direct = exact.get(symbol, set())
        possible = direct if direct else (aliases.get(symbol, set())
            if mapping_policy == "unique_ncbi_synonym_sensitivity" else set())
        if len(possible) == 1:
            mapped.append(next(iter(possible)))
            status.append("exact_current_official_symbol" if direct else "unique_NCBI_gene_info_synonym")
        else:
            mapped.append(None)
            status.append("ambiguous_current_identifier" if possible else "unresolved_current_identifier")
    full["gene_id"], full["mapping_status"] = mapped, status
    duplicate = full.gene_id.notna() & full.gene_id.duplicated(keep=False)
    full["eligible_unique_mapping"] = full.gene_id.notna() & ~duplicate
    full["exclusion_reason"] = np.where(duplicate, "multiple_source_rows_for_current_gene",
        np.where(full.gene_id.isna(), full.mapping_status, ""))
    mapping = {"mapping_policy": mapping_policy, "input_rows": len(full), "output_unique_mapped_rows": int(full.eligible_unique_mapping.sum()),
        "excluded_rows": int((~full.eligible_unique_mapping).sum()),
        "unresolved_identifier_rows": int(full.gene_id.isna().sum()),
        "duplicate_canonical_rows_excluded": int(duplicate.sum()),
        "unresolved_source_identifiers": full.loc[full.gene_id.isna(), symbol_column].tolist(),
        "mapping_status_counts": full.mapping_status.value_counts().to_dict(),
        "exclusion_reasons": full.loc[~full.eligible_unique_mapping, "exclusion_reason"].value_counts().to_dict(),
        "row_accounting_passed": len(full) == int(full.eligible_unique_mapping.sum()) + int((~full.eligible_unique_mapping).sum())}
    full["eligible_assay"] = full.eligible_unique_mapping & full.numeric_valid
    invalid_numeric = full.eligible_unique_mapping & ~full.numeric_valid
    full.loc[invalid_numeric, "exclusion_reason"] = full.loc[invalid_numeric, "numeric_exclusion"]
    selected = full.loc[full.eligible_assay].copy()
    selected["assay_hit"] = selected.assay_hit.astype(bool)
    counts = {"mapping": mapping, "input_rows": len(full), "output_measured_genes": len(selected),
        "excluded_rows": int((~full.eligible_assay).sum()),
        "invalid_numeric_rows": int((~full.numeric_valid).sum()),
        "unresolved_identifier_rows": int(full.gene_id.isna().sum()),
        "output_assay_hits": int(selected.assay_hit.sum()),
        "input_assay_hits": int(full.assay_hit.fillna(False).sum()),
        "excluded_assay_hits": int(full.loc[~full.eligible_assay, "assay_hit"].fillna(False).sum()),
        "exclusion_reasons": full.loc[~full.eligible_assay, "exclusion_reason"].value_counts().to_dict(),
        "row_accounting_passed": len(full) == len(selected) + int((~full.eligible_assay).sum())}
    return full, selected, counts
