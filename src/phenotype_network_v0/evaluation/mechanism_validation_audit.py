"""Post-freeze GWAS provenance and module-boundary diagnostics, never validation."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import re
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd


RAW_REQUIRED = {
    "PUBMEDID", "DISEASE/TRAIT", "SNPS", "P-VALUE", "MAPPED_GENE",
    "UPSTREAM_GENE_ID", "DOWNSTREAM_GENE_ID", "SNP_GENE_IDS",
    "INITIAL SAMPLE SIZE", "REPLICATION SAMPLE SIZE", "STUDY", "CONTEXT",
}
AUDIT_COLUMNS = ["table", "record_id", "reason", "record_count", "detail"]
BLOCKERS = [
    "trait_equivalence_not_approved", "variant_to_gene_not_functionally_reviewed",
    "ranker_knowledge_overlap_not_reviewed", "sample_overlap_not_reviewed",
    "already_exposed_not_new_blind_holdout",
]


def _p_value(value: object) -> float | None:
    try:
        # Reproduce the original GWAS importer's string-to-number conversion.
        # Python float("7E-25") and pandas.to_numeric("7E-25") can differ by 1 ULP.
        number = float(pd.to_numeric(value, errors="coerce"))
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) and 0 < number <= 1 else None


def _symbols(value: str) -> list[str]:
    return sorted({
        token.strip() for token in re.split(r",\s*|\s+-\s+", value)
        if token.strip() not in {"", "-", "NA", "NR", "nan"}
    })


def read_target_gwas(
    path: Path, traits: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Stream all raw rows; keep every selected field and audit all exclusions."""
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    outside = Counter()
    count = 0
    with ZipFile(path) as archive:
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
        if len(files) != 1:
            raise ValueError("Expected exactly one raw GWAS table in ZIP")
        with archive.open(files[0]) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
            # Catalog TSV contains literal, unescaped quotes in paper titles.
            # Quotes are content, not CSV syntax; column-count errors stay audited.
            reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
            header = next(reader)
            if len(set(header)) != len(header) or not RAW_REQUIRED <= set(header):
                raise ValueError("Missing or duplicate raw GWAS fields")
            for values in reader:
                count += 1
                record_id = f"gwas_row_{count + 1}"
                if len(values) != len(header):
                    audit.append({
                        "table": "raw_gwas", "record_id": record_id,
                        "reason": "malformed_field_count", "record_count": 1,
                        "detail": json.dumps(values, ensure_ascii=False),
                    })
                    continue
                raw = dict(zip(header, values, strict=True))
                if raw["DISEASE/TRAIT"] not in traits:
                    outside[raw["DISEASE/TRAIT"]] += 1
                    continue
                rows.append({
                    "record_id": record_id, "source_row": count + 1, "zip_member": files[0].filename,
                    "trait": raw["DISEASE/TRAIT"], "pubmed_id": raw["PUBMEDID"],
                    "snps": raw["SNPS"], "p_value": _p_value(raw["P-VALUE"]),
                    "original_mapped_gene": raw["MAPPED_GENE"],
                    "original_ensembl_gene_ids": ";".join(
                        raw[name] for name in ("UPSTREAM_GENE_ID", "DOWNSTREAM_GENE_ID", "SNP_GENE_IDS")
                        if raw[name]
                    ),
                    "initial_sample": raw["INITIAL SAMPLE SIZE"],
                    "replication_sample": raw["REPLICATION SAMPLE SIZE"],
                    "study": raw["STUDY"], "variant_context": raw["CONTEXT"],
                    "raw_fields_json": json.dumps(raw, sort_keys=True, ensure_ascii=False),
                })
    audit.extend({
        "table": "raw_gwas", "record_id": "", "reason": "outside_predefined_traits",
        "record_count": size, "detail": trait,
    } for trait, size in sorted(outside.items()))
    columns = [
        "record_id", "source_row", "zip_member", "trait", "pubmed_id", "snps", "p_value",
        "original_mapped_gene", "original_ensembl_gene_ids", "initial_sample",
        "replication_sample", "study", "variant_context", "raw_fields_json",
    ]
    table = pd.DataFrame(rows, columns=columns)
    excluded = sum(row["record_count"] for row in audit)
    if count != len(table) + excluded:
        raise ValueError("Raw GWAS record accounting differs")
    return table, pd.DataFrame(audit, columns=AUDIT_COLUMNS), {
        "input_count": count, "output_count": len(table), "removed_count": excluded,
        "unresolved_identifiers": sum(row["reason"] == "malformed_field_count" for row in audit),
    }


def _record_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(str(row[name]) for name in (
        "trait", "pubmed_id", "snps", "original_mapped_gene", "original_ensembl_gene_ids",
    )) + (_p_value(row["p_value"]),)


def audit_gwas_candidates(
    raw: pd.DataFrame, legacy: pd.DataFrame, catalogue: pd.DataFrame,
    ranking: pd.DataFrame, proposals: pd.DataFrame, sources: pd.DataFrame,
    *, p_threshold: float, legacy_symbols: pd.DataFrame | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Resolve current official symbols without aliases or functional assertions."""
    if not 0 < p_threshold <= 1:
        raise ValueError("Invalid GWAS p threshold")
    if (
        catalogue.gene_id.duplicated().any()
        or not catalogue.tax_id.eq("9606").all()
        or not catalogue.gene_id.str.fullmatch(r"[1-9][0-9]*").all()
        or ranking.gene_id.duplicated().any()
        or proposals.trait.duplicated().any()
    ):
        raise ValueError("Invalid frozen catalogue, ranking or trait proposals")
    if (
        not proposals.review_status.eq("pending").all()
        or not proposals.usable_as_independent_evidence.eq(False).all()
        or not legacy.usable_as_independent_evidence.eq(False).all()
        or not legacy.review_status.eq("quarantined_not_active_evidence").all()
    ):
        raise ValueError("This audit accepts only quarantined, unapproved evidence")
    scopes = proposals.set_index("trait").scope.to_dict()
    if set(raw.trait) - set(scopes) or set(legacy.trait) - set(scopes):
        raise ValueError("Evidence outside frozen trait scope")
    # Exact current NCBI Symbol only; no aliases, substring or proximity mapping.
    lookup: dict[str, set[str]] = defaultdict(set)
    for row in catalogue.itertuples(index=False):
        if row.gene_symbol:
            lookup[str(row.gene_symbol)].add(str(row.gene_id))
    rank_ids = set(ranking.gene_id)
    old_by_key: dict[tuple[Any, ...], list[tuple[int, str, str]]] = defaultdict(list)
    for index, row in enumerate(legacy.to_dict("records")):
        old_by_key[_record_key(row)].append((index, str(row["gene_id"]), str(row["gene_symbol"])))
    known_pmids = {str(value) for value in sources.pmid.dropna()}
    old_lookup = {}
    if legacy_symbols is not None:
        unique = legacy_symbols.loc[~legacy_symbols.ambiguous_symbol]
        if unique.gene_symbol.duplicated().any():
            raise ValueError("Duplicate legacy symbols marked unambiguous")
        old_lookup = dict(zip(unique.gene_symbol, unique.gene_id, strict=True))
    links, mapped, audit, coverage = [], [], [], []
    raw_records = raw.to_dict("records")
    for row in raw_records:
        tokens = _symbols(row["original_mapped_gene"])
        old = old_by_key.get(_record_key(row), [])
        for index, gene, symbol in old:
            links.append({
                "record_id": row["record_id"], "legacy_row": index, "gene_id": gene,
                "gene_symbol": symbol, "symbol_token_present": symbol in tokens,
            })
        eligible_old = {(symbol, str(old_lookup[symbol])) for symbol in tokens
                        if symbol in old_lookup and str(old_lookup[symbol]) in rank_ids}
        old_pairs = {(symbol, gene) for _, gene, symbol in old}
        if legacy_symbols is not None and old_pairs != eligible_old:
            audit.append({
                "table": "legacy_mapping_replay", "record_id": row["record_id"],
                "reason": "legacy_symbol_replay_differs", "record_count": 1,
                "detail": json.dumps({
                    "expected": sorted(eligible_old), "observed": sorted(old_pairs),
                }),
            })
        status = (
            "retained_in_legacy" if old else "legacy_symbol_lookup_not_supplied"
            if legacy_symbols is None else "no_mapped_gene_symbol_in_raw" if not tokens
            else "no_unambiguous_symbol_in_legacy_lookup"
            if not any(symbol in old_lookup for symbol in tokens)
            else "legacy_mapped_genes_outside_frozen_candidates" if not eligible_old
            else "legacy_replay_disagreement"
        )
        current_ids = {gene for token in tokens for gene in lookup.get(token, set())
                       if len(lookup.get(token, set())) == 1}
        coverage.append({
            "record_id": row["record_id"], "trait": row["trait"], "pubmed_id": row["pubmed_id"],
            "legacy_retained": bool(old), "legacy_loss_reason": status,
            "legacy_symbol_mapping_replayed": legacy_symbols is not None,
            "legacy_replay_matches": old_pairs == eligible_old if legacy_symbols is not None else None,
            "current_unique_gene_ids": sorted(current_ids, key=int),
            "current_in_ranking_gene_ids": sorted(current_ids & rank_ids, key=int),
            "current_symbol_has_rankable_gene_but_legacy_dropped": bool(current_ids & rank_ids) and not old,
            "usable_as_independent_evidence": False,
        })
        if _p_value(row["p_value"]) is None:
            audit.append({
                "table": "raw_gwas", "record_id": row["record_id"],
                "reason": "invalid_or_missing_p_value", "record_count": 1, "detail": "",
            })
        for symbol in tokens or [""]:
            options = sorted(lookup.get(symbol, set()), key=int)
            gene = options[0] if len(options) == 1 else None
            status = (
                "unique_current_human_official_symbol" if gene
                else "ambiguous_current_symbol" if len(options) > 1
                else "no_mapped_gene_symbol" if not symbol else "unresolved_current_symbol"
            )
            significant = _p_value(row["p_value"]) is not None and float(row["p_value"]) <= p_threshold
            mapped.append({
                "record_id": row["record_id"], "trait": row["trait"], "scope": scopes[row["trait"]],
                "pubmed_id": row["pubmed_id"], "snps": row["snps"], "p_value": row["p_value"],
                "gene_symbol": symbol, "gene_id": gene, "mapping_status": status,
                "candidate_gene_ids": options, "in_frozen_ranking": gene in rank_ids if gene else False,
                "present_in_legacy_same_raw_record": bool(gene and any(g == gene for _, g, _ in old)),
                "significant": significant, "multi_symbol_locus": len(tokens) > 1,
                "publication_in_case_registry": str(row["pubmed_id"]) in known_pmids,
                "variant_to_gene_status": "catalog_mapped_symbol_not_functional_assignment",
                "ranker_overlap_status": "not_reviewed",
                "sample_overlap_status": "not_reviewed",
                "blind_holdout_status": "postfreeze_exposed_exploratory_only",
                "review_blockers": BLOCKERS.copy(), "usable_as_independent_evidence": False,
            })
            if gene is None or gene not in rank_ids:
                audit.append({
                    "table": "gwas_symbol_resolution", "record_id": row["record_id"],
                    "reason": status if gene is None else "outside_frozen_ranking",
                    "record_count": 1, "detail": symbol,
                })
    links_df = pd.DataFrame(links, columns=[
        "record_id", "legacy_row", "gene_id", "gene_symbol", "symbol_token_present",
    ])
    linked = set(links_df.legacy_row)
    for index in sorted(set(range(len(legacy))) - linked):
        audit.append({
            "table": "legacy_links", "record_id": str(index),
            "reason": "legacy_row_not_retraced", "record_count": 1,
            "detail": json.dumps(legacy.iloc[index].to_dict(), default=str, ensure_ascii=False),
        })
    resolved = pd.DataFrame(mapped, columns=[
        "record_id", "trait", "scope", "pubmed_id", "snps", "p_value", "gene_symbol",
        "gene_id", "mapping_status", "candidate_gene_ids", "in_frozen_ranking",
        "present_in_legacy_same_raw_record", "significant", "multi_symbol_locus",
        "publication_in_case_registry", "variant_to_gene_status", "ranker_overlap_status",
        "sample_overlap_status", "blind_holdout_status", "review_blockers",
        "usable_as_independent_evidence",
    ])
    # Duplicates remain traceable; publication/variant equality does not imply LD independence.
    resolved["duplicate_gene_variant"] = resolved.duplicated(
        ["trait", "pubmed_id", "snps", "gene_id", "gene_symbol"], keep=False,
    )
    studies = []
    for (trait, pmid), group in raw.groupby(["trait", "pubmed_id"], sort=True):
        selected = resolved.loc[resolved.trait.eq(trait) & resolved.pubmed_id.eq(pmid)]
        old = legacy.loc[legacy.trait.eq(trait) & legacy.pubmed_id.eq(pmid)]
        studies.append({
            "trait": trait, "pubmed_id": pmid, "raw_rows": len(group), "legacy_gene_rows": len(old),
            "resolved_gene_rows": int(selected.gene_id.notna().sum()),
            "resolved_unique_genes": int(selected.gene_id.nunique()),
            "significant_raw_rows": int(group.p_value.map(_p_value).map(
                lambda value: value is not None and value <= p_threshold,
            ).sum()),
            "distinct_snp_strings": int(group.snps.nunique()),
            "initial_sample_descriptions": sorted(set(group.initial_sample)),
            "replication_sample_descriptions": sorted(set(group.replication_sample)),
            "study_titles": sorted(set(group.study)),
            "sample_overlap_status": "not_reviewed",
            "publication_in_case_registry": str(pmid) in known_pmids,
            "usable_as_independent_evidence": False,
        })
    qc = {
        "legacy_retrace": {
            "input_count": len(legacy), "output_count": len(linked),
            "removed_count": len(legacy) - len(linked), "link_rows": len(links_df),
            "unresolved_identifiers": len(legacy) - len(linked),
        },
        "legacy_symbol_replay": {
            "input_count": len(raw), "output_count": len(coverage), "removed_count": 0,
            "unresolved_identifiers": sum(row["reason"] == "legacy_symbol_replay_differs" for row in audit),
            "original_lookup_supplied": legacy_symbols is not None,
        },
        "symbol_resolution": {
            "input_count": len(resolved), "output_count": int(resolved.gene_id.notna().sum()),
            "removed_count": int(resolved.gene_id.isna().sum()),
            "unresolved_identifiers": int(resolved.gene_id.isna().sum()),
            "raw_input_records": len(raw), "resolved_unique_genes": int(resolved.gene_id.nunique()),
            "outside_frozen_ranking_rows": int((resolved.gene_id.notna() & ~resolved.in_frozen_ranking).sum()),
        },
        "study_grouping": {
            "input_count": len(raw), "output_count": len(studies), "removed_count": 0,
            "unresolved_identifiers": 0, "operation": "group_preserving_all_raw_record_ids",
        },
        "approved_independent_evidence_count": 0,
        "independent_gene_or_locus_units_certified": False,
    }
    return {
        "gwas_gene_candidates": resolved, "legacy_record_links": links_df,
        "raw_record_coverage": pd.DataFrame(coverage),
        "study_inventory": pd.DataFrame(studies),
        "gwas_review_audit": pd.DataFrame(audit, columns=AUDIT_COLUMNS),
    }, qc


def diagnose_stability(
    modules: pd.DataFrame, runs: pd.DataFrame, *, core_frequency: float,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Recompute Jaccard and separate retention, entrants and perturbation modes."""
    if not 0 < core_frequency <= 1:
        raise ValueError("Invalid descriptive core threshold")
    if (
        modules.module_id.duplicated().any()
        or runs.duplicated(["module_id", "mode", "run"]).any()
        or set(runs.module_id) != set(modules.module_id)
        or not pd.api.types.is_bool_dtype(runs.effective_perturbation)
        or runs.effective_perturbation.isna().any()
    ):
        raise ValueError("Invalid module/run identifiers or effective-run flags")
    diagnostics, retention, summary, core_review = [], [], [], []
    for module in modules.itertuples(index=False):
        base = set(map(str, module.gene_ids))
        if len(base) != module.gene_count or not base:
            raise ValueError("Module gene count differs")
        selected = runs.loc[runs.module_id.eq(module.module_id)]
        effective = selected.loc[selected.effective_perturbation]
        if len(effective) != module.effective_stability_runs:
            raise ValueError("Effective stability count differs")
        if len(effective) and not np.isclose(
            effective.matched_gene_jaccard.mean(), module.stability_mean_jaccard, rtol=0, atol=1e-12,
        ):
            raise ValueError("Frozen stability summary differs")
        all_genes = base | {str(gene) for values in effective.matched_gene_ids for gene in values}
        groups = [("all_effective", effective)] + list(effective.groupby("mode", sort=True))
        for mode, group in groups:
            overlaps, recalls, precisions, additions = [], [], [], []
            for row in group.itertuples(index=False):
                matched = set(map(str, row.matched_gene_ids))
                intersection = len(base & matched)
                jaccard = intersection / len(base | matched)
                if not np.isclose(jaccard, row.matched_gene_jaccard, rtol=0, atol=1e-12):
                    raise ValueError("Saved matched genes disagree with Jaccard")
                overlaps.append(jaccard)
                recalls.append(intersection / len(base))
                precisions.append(intersection / len(matched) if matched else 0.)
                additions.append(len(matched - base))
                if mode != "all_effective":
                    diagnostics.append({
                        "module_id": module.module_id, "mode": mode, "run": row.run,
                        "base_gene_count": len(base), "matched_gene_count": len(matched),
                        "retained_gene_count": intersection, "lost_gene_count": len(base - matched),
                        "entrant_gene_count": len(matched - base), "jaccard": jaccard,
                        "base_retention": recalls[-1], "matched_precision": precisions[-1],
                    })
            core, base_core, stable_ids = 0, 0, []
            for gene in sorted(all_genes, key=int):
                retained = sum(gene in set(map(str, values)) for values in group.matched_gene_ids)
                frequency = retained / len(group) if len(group) else None
                is_core = frequency is not None and frequency >= core_frequency
                core += int(is_core)
                base_core += int(is_core and gene in base)
                if is_core and gene in base:
                    stable_ids.append(gene)
                retention.append({
                    "module_id": module.module_id, "mode": mode, "gene_id": gene,
                    "base_member": gene in base, "effective_runs": len(group),
                    "retained_runs": retained, "frequency": frequency,
                    "descriptive_core": is_core,
                    "scope": "best_match_membership_not_biological_probability",
                })
            summary.append({
                "module_id": module.module_id, "mode": mode, "base_gene_count": len(base),
                "effective_runs": len(group), "ignored_ineffective_runs": (
                    len(selected) - len(effective) if mode == "all_effective" else 0
                ),
                "mean_jaccard": float(np.mean(overlaps)) if overlaps else None,
                "mean_base_retention": float(np.mean(recalls)) if recalls else None,
                "mean_matched_precision": float(np.mean(precisions)) if precisions else None,
                "mean_entrant_count": float(np.mean(additions)) if additions else None,
                "base_core_gene_count": base_core, "core_including_entrants": core,
                "base_core_gene_ids": stable_ids,
            })
        # Recheck ineffective runs too, although they never enter core frequencies.
        for row in selected.loc[~selected.effective_perturbation].itertuples(index=False):
            matched = set(map(str, row.matched_gene_ids))
            if not np.isclose(len(base & matched) / len(base | matched), row.matched_gene_jaccard, rtol=0, atol=1e-12):
                raise ValueError("Ineffective run saved genes disagree with Jaccard")
        by_gene: dict[str, dict[str, Any]] = defaultdict(dict)
        for record in retention:
            if record["module_id"] == module.module_id and record["base_member"]:
                by_gene[record["gene_id"]][record["mode"]] = record["frequency"]
        for gene in sorted(base, key=int):
            frequencies = by_gene[gene]
            available = {key: value for key, value in frequencies.items() if key != "all_effective"}
            pooled = frequencies.get("all_effective")
            robust = bool(available) and all(value >= core_frequency for value in available.values())
            core_review.append({
                "module_id": module.module_id, "gene_id": gene,
                "all_effective_frequency": pooled,
                **{f"{mode}_frequency": frequencies.get(mode) for mode in (
                    "edge_noise", "network_subsample", "leiden_seed",
                )},
                "pooled_core": pooled is not None and pooled >= core_frequency,
                "all_available_modes_core": robust, "available_modes": sorted(available),
                "review_group": "descriptive_persistent_core" if robust else "perturbation_sensitive_boundary",
                "changes_frozen_membership": False,
            })
    return {
        "stability_by_mode": pd.DataFrame(summary),
        "module_gene_retention": pd.DataFrame(retention),
        "stability_run_diagnostics": pd.DataFrame(diagnostics),
        "module_core_review": pd.DataFrame(core_review),
    }, {
        "input_count": len(runs), "output_count": len(diagnostics),
        "removed_count": int((~runs.effective_perturbation).sum()), "unresolved_identifiers": 0,
    }


def exploratory_module_overlap(
    modules: pd.DataFrame, ranking: pd.DataFrame, candidates: pd.DataFrame,
) -> pd.DataFrame:
    """Report all modules and both scopes, never performance or significance."""
    rows = []
    groups = [(f"module:{row.module_id}", set(map(str, row.gene_ids))) for row in modules.itertuples(index=False)]
    groups.append(("hiphive_top10", set(ranking.sort_values("rank", kind="stable").head(10).gene_id)))
    for trait in sorted(set(candidates.trait)):
        significant = candidates.loc[
            candidates.trait.eq(trait) & candidates.significant & candidates.gene_id.notna()
        ]
        all_genes = set(significant.gene_id)
        for group_id, genes in groups:
            found = significant.loc[significant.gene_id.isin(genes)]
            rows.append({
                "group_id": group_id, "trait": trait, "group_gene_count": len(genes),
                "significant_gene_count_in_full_catalogue": len(all_genes),
                "overlap_gene_count": int(found.gene_id.nunique()),
                "overlap_gene_ids": sorted(set(found.gene_id), key=int),
                "overlap_raw_record_count": int(found.record_id.nunique()),
                "overlap_publication_count": int(found.pubmed_id.nunique()),
                "independent_validation_count": 0,
                "interpretation": "exploratory_postfreeze_catalog_overlap_not_validation",
            })
    return pd.DataFrame(rows)
