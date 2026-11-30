"""Post-freeze display labels; never features for ranking or module discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from cardio_mechanism_system.io import audit_frame, file_hash, transformation_counts


def display_labels(
    nodes: pd.DataFrame, processed: Path, disease_id: str | None,
) -> tuple[pd.DataFrame, str, pd.DataFrame, dict[str, Any]]:
    """Use only unique, unambiguous symbols, retaining canonical IDs everywhere."""
    labels = nodes[["node_index", "node_id", "node_type", "node_name"]].copy()
    metadata: dict[str, Any] = {"used_by_models": False, "input_sha256": {}}
    audit: list[dict[str, Any]] = []
    mapping_path = processed / "external_gene_symbol_mapping.parquet"
    if mapping_path.exists():
        mapping = pd.read_parquet(mapping_path)
        if not {"gene_id", "gene_symbol", "ambiguous_symbol"} <= set(mapping.columns):
            raise ValueError("Display mapping needs gene_id, gene_symbol, ambiguous_symbol")
        mapping["gene_id"] = mapping.gene_id.astype(str)
        candidates = set(labels.loc[labels.node_type.eq("gene"), "node_id"])
        usable: dict[str, str] = {}
        for gene, group in mapping.groupby("gene_id", dropna=False, sort=True):
            symbols = set(group.gene_symbol.dropna().astype(str)) - {""}
            reason = None
            if gene not in candidates:
                reason = "outside_graph_universe"
            elif group.ambiguous_symbol.ne(False).any() or len(symbols) != 1:
                reason = "ambiguous_or_missing_display_symbol"
            if reason:
                audit.extend(
                    dict(field="gene_symbol", original_id=f"{gene}|{row.gene_symbol}",
                         resolved_id=gene, reason=reason)
                    for row in group.itertuples(index=False)
                )
            else:
                usable[gene] = next(iter(symbols))
                for row in group.iloc[1:].itertuples(index=False):
                    audit.append(dict(
                        field="gene_symbol", original_id=f"{gene}|{row.gene_symbol}",
                        resolved_id=gene, reason="duplicate_display_record",
                    ))
        gene_mask = labels.node_type.eq("gene")
        labels.loc[gene_mask, "node_name"] = labels.loc[gene_mask, "node_id"].map(usable).fillna("")
        mapping_audit = audit_frame(audit)
        metadata["gene_symbol_counts"] = transformation_counts(
            "display_symbol_mapping", len(mapping), len(usable), mapping_audit,
        )
        metadata["input_sha256"]["gene_symbol_mapping"] = file_hash(mapping_path)
    disease_name = ""
    samples_path = processed / "cardiovascular_disease_samples.parquet"
    if samples_path.exists() and disease_id:
        samples = pd.read_parquet(samples_path, columns=["disease_id", "disease_name"])
        selected = samples.loc[samples.disease_id.eq(disease_id), "disease_name"].dropna()
        if len(selected) == 1:
            disease_name = str(selected.iloc[0])
        metadata["input_sha256"]["disease_display_names"] = file_hash(samples_path)
    labels["node_name"] = labels.node_name.fillna("").astype(str)
    return labels, disease_name, audit_frame(audit), metadata
