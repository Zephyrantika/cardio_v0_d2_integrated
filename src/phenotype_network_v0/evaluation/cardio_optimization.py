"""Auditable CAD evidence adapters and matched-phenotype development controls."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
import posixpath
import re
from typing import Any
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def read_xlsx_sheet(path: Path, sheet_name: str) -> list[dict[str, Any]]:
    """Read cached cells of one published data sheet, retaining Excel row numbers.

    No formulas are evaluated and no workbook is modified. Rich text is joined
    only from text elements; phonetic metadata is excluded. Formula cells with
    no cached value fail rather than silently becoming missing evidence.
    """
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        relationships = {element.attrib["Id"]: element.attrib["Target"] for element in
                         ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        sheets = ET.fromstring(archive.read("xl/workbook.xml")).findall("m:sheets/m:sheet", ns)
        matching = [sheet for sheet in sheets if sheet.attrib["name"] == sheet_name]
        if len(matching) != 1:
            raise ValueError(f"Missing or duplicated sheet: {sheet_name}")
        relation = matching[0].attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = relationships[relation]
        member = posixpath.normpath("xl/" + target) if not target.startswith("/") else target.lstrip("/")
        if not member.startswith("xl/") or ".." in member.split("/"):
            raise ValueError("Escaping workbook relationship")
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(t.text or "" for t in element.findall(".//m:t", ns)) for element in
                       ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        records = []
        for row in ET.fromstring(archive.read(member)).findall("m:sheetData/m:row", ns):
            values = {}
            for cell in row.findall("m:c", ns):
                address = cell.attrib["r"]
                column = re.fullmatch(r"([A-Z]+)[0-9]+", address)
                if column is None:
                    raise ValueError("Malformed cell reference")
                cached = cell.find("m:v", ns)
                if cell.find("m:f", ns) is not None and cached is None:
                    raise ValueError(f"Uncached formula in {sheet_name}/{address}")
                value = cached.text if cached is not None else "".join(
                    t.text or "" for t in cell.findall(".//m:is/m:t", ns))
                if cell.attrib.get("t") == "s":
                    value = strings[int(value)]
                values[column.group(1)] = value or ""
            records.append({"excel_row": int(row.attrib["r"]), "cells": values})
        return records


def sheet_table(rows: list[dict[str, Any]], required: set[str]) -> pd.DataFrame:
    """Locate an explicit header without guessing biological column semantics."""
    matching = [(index, row) for index, row in enumerate(rows) if required <= set(row["cells"].values())]
    if len(matching) != 1:
        raise ValueError(f"Expected one explicit table header containing {sorted(required)}")
    index, header = matching[0]
    names = {column: value.strip() for column, value in header["cells"].items() if value.strip()}
    if len(names.values()) != len(set(names.values())):
        raise ValueError("Duplicated table headers")
    records = [{"source_excel_row": row["excel_row"],
                **{name: row["cells"].get(column, "") for column, name in names.items()}}
               for row in rows[index + 1:] if any(row["cells"].get(column, "") for column in names)]
    return pd.DataFrame(records, columns=["source_excel_row", *names.values()])


def gene_lookups(candidates: pd.DataFrame) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Use exact current human Ensembl xrefs and official symbols, never aliases."""
    if candidates.gene_id.astype(str).duplicated().any() or not candidates.tax_id.astype(str).eq("9606").all():
        raise ValueError("Canonical human candidate catalogue required")
    ensembl, symbols = defaultdict(set), defaultdict(set)
    for row in candidates.itertuples(index=False):
        gene = str(row.gene_id)
        if not re.fullmatch(r"[1-9][0-9]*", gene):
            raise ValueError("Invalid NCBI GeneID")
        symbols[str(row.gene_symbol)].add(gene)
        for token in str(row.dbXrefs).split("|"):
            if re.fullmatch(r"Ensembl:ENSG[0-9]+(?:\.[0-9]+)?", token):
                ensembl[token.split(":", 1)[1].split(".", 1)[0]].add(gene)
    return dict(ensembl), dict(symbols)


def resolve_published_gene(
    ensembl_id: str, symbol: str, ensembl: dict[str, set[str]], symbols: dict[str, set[str]],
) -> tuple[str | None, str]:
    """Reject ambiguous xrefs and disagreements instead of selecting convenient IDs."""
    key = ensembl_id.strip().split(".", 1)[0]
    by_id = ensembl.get(key, set()) if re.fullmatch(r"ENSG[0-9]+", key) else set()
    by_symbol = symbols.get(symbol.strip(), set())
    if len(by_id) > 1 or len(by_symbol) > 1:
        return None, "ambiguous_current_identifier"
    if by_id and by_symbol and by_id != by_symbol:
        return None, "ensembl_official_symbol_conflict"
    if by_id:
        return next(iter(by_id)), "unique_current_ensembl"
    if by_symbol:
        return next(iter(by_symbol)), "unique_current_official_symbol_fallback"
    return None, "unresolved_current_identifier"


def map_published_pops(
    table: pd.DataFrame, candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Collapse equal genome-wide scores repeated across 500kb locus windows."""
    required = {"Gene", "ENSGID", "Score", "Association_ID", "rsID", "source_excel_row"}
    if not required <= set(table):
        raise ValueError("Published PoPS table schema differs")
    ensembl, symbols = gene_lookups(candidates)
    mapped, excluded = [], []
    for source in table.to_dict("records"):
        gene, status = resolve_published_gene(str(source["ENSGID"]), str(source["Gene"]), ensembl, symbols)
        try:
            score = float(source["Score"])
            if not np.isfinite(score):
                raise ValueError("Nonfinite")
        except (TypeError, ValueError):
            gene, score, status = None, 0., "invalid_pops_score"
        row = {**source, "gene_id": gene or "", "mapping_status": status, "pops_score": score}
        (mapped if gene else excluded).append(row)
    rows = pd.DataFrame(mapped)
    unique, conflict_rows, duplicate_count = [], [], 0
    if not rows.empty:
        for gene, group in rows.groupby("gene_id", sort=True):
            if float(group.pops_score.max() - group.pops_score.min()) > 1e-8:
                conflict_rows.extend(group.assign(reason="conflicting_published_global_score").to_dict("records"))
                continue
            duplicate_count += len(group) - 1
            unique.append({"gene_id": gene, "pops_score": float(group.iloc[0].pops_score),
                "source_excel_rows": group.source_excel_row.astype(int).tolist(),
                "association_ids": sorted(set(group.Association_ID.astype(str))),
                "sentinel_variants": sorted(set(group.rsID.astype(str))),
                "published_symbols": sorted(set(group.Gene.astype(str))),
                "evidence_scope": "published_CAD2022_PoPS_500kb_windows_not_all_genes",
                "used_as_independent_validation": False})
    rejected = [{**row, "reason": row["mapping_status"]} for row in excluded] + conflict_rows
    audit = pd.DataFrame(rejected, columns=[*table.columns, "gene_id", "mapping_status", "pops_score", "reason"])
    evidence = pd.DataFrame(unique, columns=["gene_id", "pops_score", "source_excel_rows", "association_ids",
        "sentinel_variants", "published_symbols", "evidence_scope", "used_as_independent_validation"])
    conflict_ordinals = {int(row["source_excel_row"]) for row in conflict_rows}
    lineage = pd.DataFrame([row for row in mapped if int(row["source_excel_row"]) not in conflict_ordinals] + rejected)
    return evidence, audit, lineage, {
        "input_rows": len(table), "output_unique_genes": len(evidence), "excluded_rows": len(audit),
        "collapsed_duplicate_locus_rows": duplicate_count,
        "unresolved_identifiers": sum(row.get("reason", "").endswith("identifier") or
            row.get("reason", "") in {"ambiguous_current_identifier", "ensembl_official_symbol_conflict"} for row in rejected),
        "row_accounting_passed": len(table) == len(evidence) + duplicate_count + len(audit),
        "missing_pops_evidence_means_negative": False,
    }


def rerank_exact_ties(primary: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """Preserve every original HiPhive score and scored/unscored score band."""
    if primary.gene_id.duplicated().any() or evidence.gene_id.duplicated().any():
        raise ValueError("Duplicate gene scores")
    if not np.isfinite(primary.score.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite primary scores")
    frame = primary.rename(columns={"rank": "hiphive_rank"}).merge(
        evidence[["gene_id", "pops_score"]], on="gene_id", how="left", validate="one_to_one")
    frame["has_pops_evidence"] = frame.pops_score.notna()
    frame["numeric_gene_id"] = frame.gene_id.astype("int64")
    frame = frame.sort_values(["scored", "score", "has_pops_evidence", "pops_score", "numeric_gene_id"],
        ascending=[False, False, False, False, True], kind="stable", na_position="last").drop(columns="numeric_gene_id")
    frame["rank"] = np.arange(1, len(frame) + 1)
    frame["rank_delta"] = frame.hiphive_rank - frame["rank"]
    return frame.reset_index(drop=True)


def ontology_neighborhood(edges: pd.DataFrame, source: str, *, descendants: bool) -> set[str]:
    """Traverse directed is-a records, never the undirected full HPO graph."""
    adjacency = defaultdict(list)
    for child, parent in edges[["child_hpo_id", "parent_hpo_id"]].itertuples(index=False, name=None):
        adjacency[parent if descendants else child].append(child if descendants else parent)
    found, pending = {source}, deque([source])
    while pending:
        for item in adjacency[pending.popleft()]:
            if item not in found:
                found.add(item)
                pending.append(item)
    return found


def matched_hpo_controls(
    nodes: pd.DataFrame, hpo: pd.DataFrame, ic: pd.DataFrame, hpo_edges: pd.DataFrame,
    hpo_gene: csr_matrix, target: str, settings: dict[str, Any], *, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Select controls by predeclared ontology/IC/annotation-degree criteria only."""
    phenotypes = nodes.loc[nodes.node_type.eq("phenotype"), ["node_index", "node_id"]]
    frame = phenotypes.merge(ic[["hpo_id", "ic"]], left_on="node_id", right_on="hpo_id", validate="one_to_one")
    frame = frame.merge(hpo[["hpo_id", "hpo_name", "is_obsolete"]], on="hpo_id", validate="one_to_one")
    degrees = hpo_gene.getnnz(axis=1)
    frame["direct_gene_degree"] = degrees[frame.node_index.to_numpy(dtype=int)]
    target_rows = frame.loc[frame.hpo_id.eq(target)]
    if len(target_rows) != 1 or int(target_rows.iloc[0].direct_gene_degree) <= 0:
        raise ValueError("Control matching target missing or unannotated")
    query = target_rows.iloc[0]
    excluded = ontology_neighborhood(hpo_edges, target, descendants=True) | ontology_neighborhood(hpo_edges, target, descendants=False)
    excluded |= ontology_neighborhood(hpo_edges, settings["cardiac_branch_root"], descendants=True)
    frame["ic_distance"] = frame.ic.sub(float(query.ic)).abs()
    frame["degree_ratio"] = frame.direct_gene_degree / float(query.direct_gene_degree)
    frame["reason"] = "eligible"
    frame.loc[frame.ic_distance.gt(float(settings["maximum_ic_difference"])), "reason"] = "outside_ic_caliper"
    ratio = float(settings["maximum_degree_ratio"])
    frame.loc[~frame.degree_ratio.between(1 / ratio, ratio), "reason"] = "outside_degree_caliper"
    frame.loc[frame.hpo_id.isin(excluded), "reason"] = "target_ontology_or_cardiovascular_branch"
    frame.loc[frame.is_obsolete.astype(bool), "reason"] = "obsolete_hpo"
    pool = frame.loc[frame.reason.eq("eligible")].sort_values("hpo_id", kind="stable")
    if len(pool) < int(settings["minimum_controls"]):
        raise ValueError(f"Only {len(pool)} matched controls; no adaptive caliper relaxation allowed")
    count = min(int(settings["requested_controls"]), len(pool))
    indices = np.random.default_rng(seed).choice(len(pool), count, replace=False)
    selected = pool.iloc[indices].sort_values("hpo_id", kind="stable").copy()
    selected["selection_order"] = np.arange(count)
    frame.loc[frame.reason.eq("eligible") & ~frame.hpo_id.isin(selected.hpo_id), "reason"] = "eligible_not_sampled"
    frame.loc[frame.hpo_id.isin(selected.hpo_id), "reason"] = "selected_control"
    return selected, frame, {"input_hpo_nodes": len(frame), "eligible_pool": len(pool), "output_controls": count,
        "excluded_or_not_sampled": len(frame) - count, "unresolved_identifiers": 0,
        "target_hpo": target, "target_ic": float(query.ic), "target_direct_gene_degree": int(query.direct_gene_degree),
        "control_selection_used_prediction_scores": False, "ontological_controls_are_proven_biological_negatives": False}


def module_connectivity(modules: pd.DataFrame, relations: dict[str, csr_matrix], nodes: pd.DataFrame) -> pd.DataFrame:
    """Distinguish module connectivity with pathways from core PPI connectivity."""
    adjacency = sum((relations[name] for name in ("gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")),
                    csr_matrix(relations["gene_gene"].shape))
    gene_index = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    records = []
    for row in modules.itertuples(index=False):
        selected = list(map(int, row.node_indices))
        count = connected_components(adjacency[selected][:, selected], directed=False, return_labels=False)
        core = list(map(int, gene_index.loc[list(row.stable_core_gene_ids)].tolist()))
        core_count = connected_components(relations["gene_gene"][core][:, core], directed=False,
                                         return_labels=False) if core else 0
        records.append({"module_id": row.module_id, "module_components_with_pathways": int(count),
            "core_gene_ppi_components": int(core_count), "stable_core_gene_count": len(core),
            "passes_stability_gate": bool(row.passes_stability_gate),
            "core_is_independently_connected_ppi_module": bool(len(core) and core_count == 1)})
    return pd.DataFrame(records)
