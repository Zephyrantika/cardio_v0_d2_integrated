"""Post-freeze biological context and explicitly mapped external evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import re

import pandas as pd

from cardio_mechanism_system.io import file_hash

EVIDENCE_COLUMNS = ["gene_id", "kind", "source_database", "source_version", "evidence_id",
                    "detail", "interpretation"]


def module_annotations(
    modules: pd.DataFrame, processed: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Annotate discovered modules; graph Reactome is not independent validation."""
    gene_pathway = pd.read_parquet(processed / "reactome_gene_pathway.parquet")
    registry_path = processed / "immunometabolic_pathway_registry.parquet"
    columns = ["module_id", "pathway_id", "pathway_name", "category", "overlap_gene_count",
               "module_gene_count", "scope"]
    if not registry_path.exists():
        return pd.DataFrame(columns=columns), {"status": "missing_immunometabolic_registry"}
    registry = pd.read_parquet(registry_path).drop_duplicates(["pathway_id", "category"])
    records = []
    for module in modules.itertuples(index=False):
        overlaps = gene_pathway.loc[gene_pathway.gene_id.astype(str).isin(module.gene_ids)]
        counts = overlaps.groupby("pathway_id").gene_id.nunique()
        for row in registry.itertuples(index=False):
            overlap = int(counts.get(row.pathway_id, 0))
            if overlap >= 2:
                records.append({
                    "module_id": module.module_id, "pathway_id": row.pathway_id,
                    "pathway_name": row.pathway_name, "category": row.category,
                    "overlap_gene_count": overlap, "module_gene_count": module.gene_count,
                    "scope": "reused_graph_annotation_not_independent_validation",
                })
    return pd.DataFrame(records, columns=columns), {
        "status": "annotation_only", "statistical_enrichment_claimed": False,
        "input_annotation_count": len(gene_pathway), "output_overlap_count": len(records),
        "registry_sha256": file_hash(registry_path),
    }


def external_evidence(
    processed: Path, disease_id: str | None, genes: Sequence[str],
    settings: dict[str, Any], graph_sources: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Never create disease mappings from free-text guesses or reuse graph evidence."""
    records, audit, metadata = [], [], {
        "used_in_training": False, "input_sha256": {}, "independent_table_status": "not_configured",
    }
    selected_genes = set(genes)
    independent_path = settings.get("independent_table")
    if independent_path:
        path = Path(independent_path)
        table = pd.read_parquet(path)
        required = {
            "disease_id", "gene_id", "source_database", "source_version", "evidence_id",
            "used_in_graph", "used_in_ranking",
        }
        if required - set(table.columns):
            raise ValueError(f"Independent evidence missing fields: {sorted(required - set(table.columns))}")
        if not all(pd.api.types.is_bool_dtype(table[field]) for field in ("used_in_graph", "used_in_ranking")):
            raise ValueError("Independence attestations must be nonnullable boolean columns")
        if table[["used_in_graph", "used_in_ranking"]].isna().any().any():
            raise ValueError("Independence attestations cannot be missing")
        if settings.get("strict_independence"):
            extra = {"used_in_tuning", "overlap_review_status", "review_reference"}
            if extra - set(table.columns):
                raise ValueError(f"Strict evidence review missing fields: {sorted(extra - set(table.columns))}")
            if (
                not pd.api.types.is_bool_dtype(table.used_in_tuning) or table.used_in_tuning.isna().any()
                or table.used_in_tuning.any()
                or not table.overlap_review_status.eq("no_overlap_verified").all()
                or table.review_reference.isna().any() or table.review_reference.astype(str).str.strip().eq("").any()
            ):
                raise ValueError("Independent evidence must be unused in tuning and have documented overlap review")
            used_sources = {str(s).lower() for s in graph_sources} | {
                str(s).lower() for s in settings.get("ranker_sources", [])
            }
            if table.source_database.astype(str).str.lower().isin(used_sources).any():
                raise ValueError("Ranking/graph source reused as strictly independent evidence")
        if table[["source_database", "source_version", "evidence_id"]].isna().any().any():
            raise ValueError("Independent evidence provenance cannot be missing")
        if any(table[field].astype(str).str.strip().eq("").any() for field in (
            "source_database", "source_version", "evidence_id",
        )):
            raise ValueError("Independent evidence provenance cannot be empty")
        metadata["input_sha256"]["independent_table"] = file_hash(path)
        for i, row in enumerate(table.itertuples(index=False)):
            if row.used_in_graph is not False and row.used_in_graph != False:
                raise ValueError("Evidence used in graph cannot be declared independent")
            if row.used_in_ranking is not False and row.used_in_ranking != False:
                raise ValueError("Evidence used in ranking cannot be declared independent")
            if str(row.source_database).lower() in {str(s).lower() for s in graph_sources}:
                raise ValueError("Graph source reused as independent evidence")
            if not re.fullmatch(r"MONDO:[0-9]{7}", str(row.disease_id)) or not re.fullmatch(r"[1-9][0-9]*", str(row.gene_id)):
                audit.append({"source": "independent_table", "row": i, "original_id": str(row.gene_id), "reason": "malformed"})
                continue
            if str(row.disease_id) != disease_id or str(row.gene_id) not in selected_genes:
                audit.append({"source": "independent_table", "row": i, "original_id": str(row.gene_id), "reason": "outside_report_scope"})
                continue
            records.append({
                "gene_id": str(row.gene_id), "kind": "independent_disease_support",
                "source_database": str(row.source_database), "source_version": str(row.source_version),
                "evidence_id": str(row.evidence_id), "detail": str(row.disease_id),
                "interpretation": "operator_attested_independent_not_causal",
            })
        metadata["independent_table_input_count"] = len(table)
        metadata["independent_table_output_count"] = len(records)
        metadata["independent_table_removed_count"] = len(table) - len(records)
        metadata["independent_table_unresolved_count"] = sum(row["reason"] == "malformed" for row in audit)
        metadata["independent_table_status"] = "operator_attested_support_not_causal"
    gwas_path = processed / "gwas_gene_support.parquet"
    mapping_path = settings.get("gwas_disease_map")
    if gwas_path.exists() and mapping_path and disease_id:
        mapping_path = Path(mapping_path)
        mapping = pd.read_parquet(mapping_path)
        if not {"disease_id", "trait", "mapping_method"} <= set(mapping.columns):
            raise ValueError("GWAS mapping needs disease_id, trait, mapping_method")
        if "review_status" in mapping and not mapping.review_status.eq("approved").all():
            raise ValueError("Unreviewed GWAS mapping proposals cannot become active evidence")
        if (
            mapping.duplicated(["disease_id", "trait"]).any()
            or not mapping.disease_id.astype(str).str.fullmatch(r"MONDO:[0-9]{7}").all()
            or mapping.mapping_method.isna().any() or mapping.mapping_method.eq("").any()
        ):
            raise ValueError("GWAS mapping must be canonical, unique, and have mapping provenance")
        table = pd.read_parquet(gwas_path)
        metadata["input_sha256"]["gwas"] = file_hash(gwas_path)
        metadata["input_sha256"]["gwas_disease_map"] = file_hash(mapping_path)
        traits = set(mapping.loc[mapping.disease_id.eq(disease_id), "trait"])
        eligible = table.trait.isin(traits) & table.gene_id.astype(str).isin(selected_genes)
        significant = table.p_value.le(float(settings.get("gwas_p_threshold", 5e-8)))
        for row in table.loc[eligible & significant].itertuples(index=False):
            records.append({
                "gene_id": str(row.gene_id), "kind": "mapped_gwas_support",
                "source_database": "GWAS Catalog", "source_version": str(settings["gwas_version"]),
                "evidence_id": str(row.pubmed_id), "detail": f"{row.trait}; p={row.p_value}; {row.snps}",
                "interpretation": "independent_of_mechanism_graph_ranker_overlap_not_certified",
            })
        # Group nonmatching records by exact trait without losing their counts.
        excluded = table.loc[~(eligible & significant)].groupby("trait", dropna=False).size()
        for trait, count in excluded.items():
            audit.append({"source": "gwas", "row": -1, "original_id": str(trait),
                          "reason": "unmapped_trait_or_outside_scope_or_p_threshold", "record_count": int(count)})
        metadata.update({
            "gwas_status": "exact_curated_trait_mapping", "gwas_input_count": len(table),
            "gwas_output_count": int((eligible & significant).sum()),
            "gwas_removed_count": int((~(eligible & significant)).sum()),
            "gwas_unmapped_count": int((~table.trait.isin(set(mapping.trait))).sum()),
        })
    else:
        metadata["gwas_status"] = "not_evaluable_without_curated_MONDO_trait_mapping"
    gtex_path = processed / "gtex_cardiovascular_expression.parquet"
    if gtex_path.exists():
        table = pd.read_parquet(gtex_path)
        metadata["input_sha256"]["gtex"] = file_hash(gtex_path)
        selected = table.loc[table.gene_id.astype(str).isin(selected_genes)]
        for row in selected.itertuples(index=False):
            records.append({
                "gene_id": str(row.gene_id), "kind": "tissue_context",
                "source_database": "GTEx", "source_version": str(settings["gtex_version"]),
                "evidence_id": str(row.original_ensembl_gene_id),
                "detail": f"{row.tissue}: median TPM={row.median_tpm}",
                "interpretation": "expression_context_not_disease_validation",
            })
        excluded = table.loc[~table.gene_id.astype(str).isin(selected_genes)].groupby("gene_id").size()
        for gene, count in excluded.items():
            audit.append({"source": "gtex", "row": -1, "original_id": str(gene),
                          "reason": "outside_report_scope", "record_count": int(count)})
        metadata.update({
            "gtex_status": "context_only", "gtex_input_count": len(table), "gtex_output_count": len(selected),
            "gtex_removed_count": len(table) - len(selected), "gtex_unresolved_count": 0,
        })
    else:
        metadata["gtex_status"] = "missing"
    return (
        pd.DataFrame(records, columns=EVIDENCE_COLUMNS),
        pd.DataFrame(audit, columns=["source", "row", "original_id", "reason", "record_count"]), metadata,
    )
