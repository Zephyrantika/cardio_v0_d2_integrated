"""Qualification and batch-safe reconstruction of functional evidence."""
from __future__ import annotations

from pathlib import Path
import re
import zipfile
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.bridge_cycle import program_responses


def content_qualification(path: Path) -> dict[str, Any]:
    """Validate payload content rather than interpreting HTTP 200 as usable data."""
    with path.open("rb") as stream:
        head = stream.read(16384).lstrip()
    text = head.decode("utf-8", errors="replace").lower()
    html = text.startswith(("<!doctype html", "<html"))
    challenge = html and any(t in text for t in ("pow_challenge", "captcha", "oh noes", "checking your browser", "cloudflare"))
    expected = path.suffix.lower()
    if html:
        kind = "verification_html" if challenge else "html"
    elif head.startswith(b"%PDF"):
        kind = "pdf"
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            kind = "xlsx" if "xl/workbook.xml" in z.namelist() else "docx" if "word/document.xml" in z.namelist() else "zip"
    elif text.startswith(("<?xml", "<pmc-articleset", "<article", "<oa")):
        kind = "xml"
    elif text.startswith(("{", "[")):
        kind = "json"
    else:
        kind = "text"
    wanted = {".csv": "text", ".xlsx": "xlsx", ".docx": "docx", ".pdf": "pdf", ".xml": "xml", ".json": "json"}.get(expected)
    return dict(path=path.name, bytes=path.stat().st_size, actual_kind=kind,
        verification_page=challenge, expected_content_matches=(kind == wanted if wanted else True),
        usable_full_functional_benchmark=False)


def batch_program_responses(
    expression: pd.DataFrame, columns: pd.DataFrame, targets: pd.DataFrame,
    membership: pd.DataFrame, pathways: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use same-batch controls; unknown culture never becomes a matched endpoint."""
    designs, programs, contributions = [], [], []
    expected_controls = {"1": "CTRL", "2": "uCd8", "3": "UCD8"}
    for batch in ("1", "2", "3"):
        selected = columns.loc[columns.batch.eq(batch)].copy()
        selected["original_target"] = selected.target
        selected["control_selected"] = selected.target.eq(expected_controls[batch]) & selected.target_role.eq("control")
        selected["included_program_column"] = (
            selected.column_role.eq("expression") & selected.replicate.isin(["1", "2"])
            & (selected.target_role.eq("gene") | selected.control_selected)
        )
        selected["exclusion_reason"] = np.where(selected.included_program_column, "",
            np.where(selected.column_role.eq("author_excluded_stress_RNA"), "author_excluded_stress_RNA",
            np.where(selected.replicate.eq("1_2"), "merged_replicates_not_two_independent_measurements",
            np.where(selected.target_role.eq("compound"), "compound_not_gene_KO",
            np.where(selected.target_role.eq("control"), "different_intervention_control", "not_separate_expression_measurement")))))
        selected.loc[selected.control_selected, "target"] = "CTRL"
        # The tested baseline scorer gets only one batch at a time.
        values, members = program_responses(expression, selected, targets, membership, pathways)
        if not values.empty:
            values["batch"] = batch
            values["culture_condition_verified"] = values.condition.isin(["SER", "SS"])
            values["control_source_target"] = expected_controls[batch]
            values["source_id"] = "GSE229650"
            values["role"] = "development_response"
            values["used_to_train_graph"] = False
            values["independent_validation"] = False
            programs.append(values)
        if not members.empty:
            members["batch"] = batch
            contributions.append(members)
        designs.append(selected)
    annotations = columns.loc[~columns.batch.isin(["1", "2", "3"])].copy()
    if not annotations.empty:
        annotations["original_target"] = annotations.target
        annotations["control_selected"] = False
        annotations["included_program_column"] = False
        annotations["exclusion_reason"] = "source_annotation_not_expression_measurement"
        designs.append(annotations)
    return (pd.concat(programs, ignore_index=True), pd.concat(contributions, ignore_index=True),
        pd.concat(designs, ignore_index=True))


def supplemental_hit_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Retain hit-only source rows without assigning unlisted genes a label."""
    records = []
    for row in rows:
        cells = row["cells"]
        identity = str(cells.get("C", "")).strip()
        if not re.fullmatch(r"[1-9]\d*", identity):
            continue
        effects = pd.to_numeric(pd.Series([cells.get(k, "") for k in ("F", "G", "H")]), errors="coerce").to_numpy(float)
        records.append(dict(source_excel_row=int(row["excel_row"]), original_gene_id=identity,
            original_symbol=str(cells.get("B", "")).strip(), original_name=str(cells.get("A", "")),
            source_plate_well=str(cells.get("E", "")).strip(),
            z1=effects[0], z2=effects[1], z3=effects[2], numeric_valid=bool(np.isfinite(effects).all()),
            author_paper_listed_hit=True, unlisted_gene_state="unknown_not_in_hit_list"))
    result = pd.DataFrame(records)
    if not result.empty:
        result["duplicate_source_gene"] = result.original_gene_id.duplicated(keep=False)
        valid = result.numeric_valid
        result["literal_two_replicate_hit"] = valid & ((result[["z1", "z2", "z3"]].ge(2).sum(axis=1) >= 2)
            | (result[["z1", "z2", "z3"]].le(-2).sum(axis=1) >= 2))
    return result
