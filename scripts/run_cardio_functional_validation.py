"""Evaluate frozen CAD rankings against complete public primary assay screens."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.evidence_review import publication_role
from cardio_mechanism_system.functional_validation import (
    assay_recovery, benjamini_hochberg, map_assay_genes,
)
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet, sheet_table

ROOT = Path(__file__).resolve().parents[1]
NINE = ["338", "335", "348", "336", "2053", "341", "116519", "345", "1071"]


def read_source(raw: Path, filename: str, sheet: str, required: set[str]) -> pd.DataFrame:
    """Preserve source workbook, sheet, row, and unmodified original cells."""
    frame = sheet_table(read_xlsx_sheet(raw / filename, sheet), required)
    frame["source_file"] = filename
    frame["source_sheet"] = sheet
    return frame


def extract_neutral(raw: Path, catalogue: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Apply the frozen analyst BH threshold across all original tested genes."""
    frame = read_source(raw, "neutral_lipid_primary.xlsx", "1) Huh7_Genomic_Basal",
                        {"#GeneID", "Symbol", "casTLE p-value", "casTLE Effect"})
    if not frame["#GeneID"].str.fullmatch(r"ENSG[0-9]+").all() or frame["#GeneID"].duplicated().any():
        raise ValueError("Expected one row per original gene and no synthetic controls")
    p = pd.to_numeric(frame["casTLE p-value"], errors="coerce").to_numpy(dtype=float)
    frame["assay_q"] = benjamini_hochberg(p)
    frame["assay_effect"] = pd.to_numeric(frame["casTLE Effect"], errors="coerce")
    frame["assay_hit"] = frame.assay_q.lt(0.05)
    frame["assay_endpoint"] = "neutral_lipid_basal"
    frame["effect_direction"] = np.select(
        [frame.assay_effect.gt(0), frame.assay_effect.lt(0)],
        ["KO_increases_neutral_lipid", "KO_decreases_neutral_lipid"], default="zero_effect")
    full, selected, qc = map_assay_genes(frame, catalogue, "Symbol", "#GeneID")
    valid = np.isfinite(selected.assay_q) & np.isfinite(selected.assay_effect)
    full.loc[full.eligible_unique_mapping & ~np.isfinite(full.assay_q),
             "exclusion_reason"] = "missing_assay_probability"
    selected = selected.loc[valid].copy()
    qc.update(input_significant_rows=int(frame.assay_hit.sum()),
        output_measured_genes=len(selected), output_assay_hits=int(selected.assay_hit.sum()),
        missing_assay_numeric_rows=int((~np.isfinite(p)).sum()),
        invalid_numeric_mapped_rows_excluded=int((~valid).sum()),
        statistical_family="all_20491_published_primary_gene_rows_before_identifier_mapping",
        threshold_role="analyst_fixed_BH_not_an_author_reported_hit_list",
        direction_scope="cellular_neutral_lipid_not_plasma_LDL_or_CAD_risk",
        targeted_retests_included=False)
    return full, selected, qc


def extract_ldl(
    raw: Path, catalogue: pd.DataFrame, number: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Use published MAGeCK FDR per direction under each prespecified condition."""
    with zipfile.ZipFile(raw / f"ldl_primary_table_S{number}.xlsx") as archive:
        names = [s.attrib["name"] for s in ET.fromstring(archive.read("xl/workbook.xml"))
                 .findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet")]
    genes = [name for name in names if name.endswith("_gene")]
    if len(genes) != 1:
        raise ValueError("Expected one explicitly named gene-level MAGeCK sheet")
    sheet = genes[0]
    frame = read_source(raw, f"ldl_primary_table_S{number}.xlsx", sheet,
                        {"id", "neg|fdr", "pos|fdr"})
    for direction in ("neg", "pos"):
        values = pd.to_numeric(frame[direction + "|fdr"], errors="coerce")
        finite = values[np.isfinite(values)]
        if not finite.between(0, 1).all():
            raise ValueError("Invalid author FDR")
        frame[direction + "_fdr"] = values
    frame["assay_q"] = frame[["neg_fdr", "pos_fdr"]].min(axis=1)
    frame["assay_hit"] = frame.neg_fdr.lt(0.05) | frame.pos_fdr.lt(0.05)
    frame["assay_endpoint"] = "LDL_rich" if number == 1 else "LDL_depleted"
    frame["effect_direction"] = np.select(
        [frame.neg_fdr.lt(0.05) & frame.pos_fdr.lt(0.05), frame.neg_fdr.lt(0.05),
         frame.pos_fdr.lt(0.05)],
        ["both_directions", "KO_reduces_LDL_uptake", "KO_increases_LDL_uptake"],
        default="not_significant_in_either_direction")
    frame["assay_effect"] = np.nan
    # The custom GeCKO non-targeting controls are retained in the audit, never
    # counted in a human gene denominator or silently assigned gene identifiers.
    full, selected, qc = map_assay_genes(frame, catalogue, "id")
    valid = np.isfinite(selected.neg_fdr) & np.isfinite(selected.pos_fdr)
    full.loc[full.eligible_unique_mapping & ~(np.isfinite(full.neg_fdr) & np.isfinite(full.pos_fdr)),
             "exclusion_reason"] = "missing_assay_probability"
    selected = selected.loc[valid].copy()
    qc.update(input_significant_rows=int(frame.assay_hit.sum()),
        output_measured_genes=len(selected), output_assay_hits=int(selected.assay_hit.sum()),
        invalid_numeric_mapped_rows_excluded=int((~valid).sum()),
        threshold_role="author_MAGeCK_FDR_in_either_direction_not_joint_5pct_error_guarantee",
        direction_scope="cellular_LDL_uptake_not_plasma_LDL_or_CAD_risk",
        targeted_retests_included=False)
    return full, selected, qc


def registry(raw: Path, config: dict, review: Path) -> pd.DataFrame:
    """Audit exact publication reuse without declaring unknown sources independent."""
    lineage = pd.read_parquet(review / "candidate_l2g_source_lineage.parquet")
    inventory = pd.read_parquet(review / "all_l2g_study_roles.parquet")
    used = set(lineage.pmid.dropna().astype(str))
    inventory_column = "pubmedId" if "pubmedId" in inventory else "pmid"
    all_pmids = set(inventory[inventory_column].dropna().astype(str))
    records = []
    for source in config["sources"]:
        meta = json.loads((raw / (source["key"] + "_metadata.json")).read_text(encoding="utf-8"))
        matches = [x for x in meta["resultList"]["result"] if
                   x.get("pmid") == source["pmid"] and x.get("doi") == source["doi"]]
        if len(matches) != 1:
            raise ValueError("Assay source DOI/PMID identity mismatch")
        meta = matches[0]
        records.append({**source, "title": meta["title"],
            "first_publication_date": meta["firstPublicationDate"],
            "doi_pmid_verified": True, "exact_publication_overlap":
                publication_role(source["pmid"], used, all_pmids),
            "functional_outcome_added_to_prediction_graph": False,
            "frozen_ranking_unchanged": True, "is_new_prospective_blind_test": False,
            "pretrained_knowledge_disjointness": "not_fully_audited",
            "disease_gene_validation_approved": False,
            "usable_scope": "retrospective_cellular_functional_endpoint_check"})
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_functional_validation.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw, out, data = [ROOT / config[k] for k in ("raw", "output", "processed")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed functional validation run is immutable")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    if file_hash(args.config) != protocol["config_sha256"]:
        raise ValueError("Frozen protocol/config mismatch")
    for item in protocol["frozen_rankings"].values():
        if file_hash(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Frozen prediction changed")
    data.mkdir(parents=True, exist_ok=True)
    catalogue = pd.read_parquet(ROOT / config["candidates"])
    registry(raw, config, ROOT / config["review"]).to_parquet(data / "source_registry.parquet", index=False)
    fulls, assays, qc = [], [], {}
    for name, extraction in [("neutral_lipid_basal", lambda: extract_neutral(raw, catalogue)),
                             ("LDL_rich", lambda: extract_ldl(raw, catalogue, 1)),
                             ("LDL_depleted", lambda: extract_ldl(raw, catalogue, 2))]:
        full, selected, counts = extraction()
        full.to_parquet(data / (name + "_all_source_rows.parquet"), index=False)
        full.loc[full.exclusion_reason.ne("")].to_parquet(data / (name + "_identifier_audit.parquet"), index=False)
        selected.to_parquet(data / (name + "_measured_universe.parquet"), index=False)
        fulls.append(full)
        assays.append(selected)
        qc[name] = counts
    all_assays = pd.concat(assays, ignore_index=True)
    all_assays.to_parquet(data / "measured_gene_observations.parquet", index=False)
    metric_frames, scope_frames = [], []
    for method, path in config["rankings"].items():
        ranking = pd.read_parquet(ROOT / path)
        for assay in assays:
            name = str(assay.assay_endpoint.iloc[0])
            metrics, scoped = assay_recovery(ranking, assay, method,
                config["evaluation"]["global_top_k"], config["evaluation"]["assayed_top_k"])
            metrics["assay_endpoint"], scoped["assay_endpoint"] = name, name
            metric_frames.append(metrics)
            scope_frames.append(scoped)
    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics["enrichment_q_all_reported_tests"] = benjamini_hochberg(metrics.enrichment_p_nominal.to_numpy())
    metrics.to_parquet(data / "assay_recovery_metrics.parquet", index=False)
    scoped = pd.concat(scope_frames, ignore_index=True)
    scoped.to_parquet(data / "frozen_rankings_in_measured_scope.parquet", index=False)
    review = pd.read_parquet(ROOT / config["review"] / "candidate_screening_union.parquet")
    observations = []
    fields = ["gene_id", "assay_endpoint", "assay_hit", "assay_q", "effect_direction",
              "source_file", "source_sheet", "source_excel_row"]
    for assay in assays:
        frame = review.merge(assay[fields], how="left", on="gene_id", validate="one_to_one")
        frame["assay_endpoint"] = str(assay.assay_endpoint.iloc[0])
        frame["measured_in_this_assay"] = frame.assay_hit.notna()
        frame["functional_status"] = np.where(~frame.measured_in_this_assay, "not_measured_or_unresolved",
            np.where(frame.assay_hit.eq(True), "significant_functional_readout", "measured_no_significant_readout"))
        frame["disease_negative"] = False
        observations.append(frame)
    candidate = pd.concat(observations, ignore_index=True)
    flags = pd.read_parquet(ROOT / config["source_review"] / "module_source_review_flags.parquet")
    flags = flags.loc[flags.method.eq("clamped"), ["original_module", "module_interpretation",
        "relative_raw_signal_drop", "matched_jaccard"]].rename(columns={"original_module": "clamped_module"})
    candidate = candidate.merge(flags, on="clamped_module", how="left", validate="many_to_one")
    candidate.to_parquet(data / "top100_union_functional_evidence.parquet", index=False)
    nine = candidate.loc[candidate.gene_id.isin(NINE)].copy()
    nine.to_parquet(data / "nine_candidate_functional_evidence.parquet", index=False)
    supported = candidate.loc[candidate.rrf_hiphive_cad2022_rank.le(100) &
                              candidate.assay_hit.eq(True)].copy()
    supported["followup_status"] = "existing_top100_with_cellular_functional_readout_not_causal_validation"
    supported.to_parquet(data / "assay_supported_main_top100.parquet", index=False)
    original_modules = pd.read_parquet(ROOT / config["source_review"] / "original_modules.parquet")
    module_rows, module_observations = [], []
    for module in original_modules.itertuples(index=False):
        members = set(map(str, module.gene_ids))
        core = set(map(str, module.stable_core_gene_ids))
        for assay in assays:
            endpoint = str(assay.assay_endpoint.iloc[0])
            selected = assay.loc[assay.gene_id.isin(members)].copy()
            selected["module_id"], selected["in_stable_core"] = module.module_id, selected.gene_id.isin(core)
            module_observations.append(selected)
            module_rows.append({"module_id": module.module_id, "assay_endpoint": endpoint,
                "module_gene_count": len(members), "measured_members": len(selected),
                "unmeasured_or_unresolved_members": len(members) - len(selected),
                "significant_member_count": int(selected.assay_hit.sum()),
                "significant_gene_ids": selected.loc[selected.assay_hit, "gene_id"].tolist(),
                "measured_stable_core_members": int(selected.in_stable_core.sum()),
                "significant_stable_core_members": int((selected.in_stable_core & selected.assay_hit).sum()),
                "scope": "descriptive_member_overlap_not_module_causality_or_enrichment_test"})
    module_summary = pd.DataFrame(module_rows)
    module_summary.to_parquet(data / "original_module_functional_summary.parquet", index=False)
    pd.concat(module_observations, ignore_index=True).to_parquet(data / "original_module_measured_members.parquet", index=False)
    hits = all_assays.loc[all_assays.assay_hit].merge(catalogue[["gene_id", "gene_symbol"]],
                                                  how="left", on="gene_id", validate="many_to_one")
    main = pd.read_parquet(ROOT / config["rankings"]["hiphive_pops"])[["gene_id", "rank"]]
    hits = hits.merge(main.rename(columns={"rank": "main_global_rank"}), on="gene_id", validate="many_to_one")
    hits.sort_values(["assay_endpoint", "main_global_rank"]).to_parquet(data / "all_assay_hits_with_frozen_rank.parquet", index=False)
    for name, frame in [("算法比较", metrics), ("九个候选的功能证据", nine),
                        ("候选并集功能证据", candidate), ("显著功能基因与原排名", hits),
                        ("已有排名中的实验支持候选", supported), ("原稳定模块的功能读数", module_summary)]:
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    write_json(out / "transformation_qc.json", qc)
    write_json(out / "analysis_status.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "independent_CAD_gene_labels": 0, "frozen_rankings_changed": False,
        "assay_observation_rows": len(all_assays), "assays": len(assays),
        "methods": len(config["rankings"]), "metric_rows": len(metrics),
        "candidate_observation_rows": len(candidate), "nine_observation_rows": len(nine),
        "pretrained_knowledge_disjointness_established": False,
        "missing_assay_result_used_as_disease_negative": False,
        "extraction_rule": "exclude_all_nonunique_current_mappings_BH_before_mapping_no_alias_guessing",
        "full_tests_and_final_hash_verification": "pending"})
    configure_logger().info("stage=functional_validation assays=%s methods=%s metrics=%s", len(assays), len(config["rankings"]), len(metrics))


if __name__ == "__main__":
    main()
