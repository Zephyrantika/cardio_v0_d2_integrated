"""Evaluate frozen rankings against bounded, endpoint-specific new source tables."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd
import yaml

from freeze_cardio_new_sources import main as check_freeze
from cardio_mechanism_system.functional_validation import assay_recovery, benjamini_hochberg
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.new_source_evaluation import (
    eligible_assay, lovastatin_outcomes, lpa_outcomes,
)
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet, sheet_table

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/cardio_new_sources.yaml"


def source_registry(config: dict, raw: Path) -> pd.DataFrame:
    """Record exact publication checks separately from unknown pretrained overlap."""
    lineage = pd.read_parquet(ROOT / config["review"] / "candidate_l2g_source_lineage.parquet")
    inventory = pd.read_parquet(ROOT / config["review"] / "all_l2g_study_roles.parquet")
    records = []
    for source in config["sources"]:
        meta = json.loads((raw / (source["key"] + "_metadata.json")).read_text(encoding="utf-8"))
        exact = [r for r in meta["resultList"]["result"]
                 if r.get("pmid") == source["pmid"] and r.get("doi") == source["doi"]]
        if len(exact) != 1:
            raise ValueError("DOI and PMID do not match")
        aliases = {source["pmid"]} | ({"38766193"} if source["key"] == "lpa" else set())
        records.append({"key": source["key"], "doi": source["doi"], "pmid": source["pmid"],
            "title": exact[0]["title"], "author_string": exact[0]["authorString"],
            "metadata_first_publication_date": exact[0]["firstPublicationDate"],
            "exact_l2g_prediction_pmid_overlap": bool(lineage.pmid.astype(str).isin(aliases).any()),
            "exact_l2g_inventory_pmid_overlap": bool(inventory.pubmedId.astype(str).isin(aliases).any()),
            "pretrained_knowledge_disjointness": "unknown_not_proven_by_absent_PMID",
            "data_version": "2024_preprint_not_verified_identical_to_2025_final" if source["key"] == "lpa" else "2025_published_supplement",
            "preprint_doi": "10.1101/2024.05.11.593568" if source["key"] == "lpa" else "",
            "related_prior_source": "2021_LDL_screen_same_team_HuH7_GeCKOv2_different_endpoint" if source["key"] == "lpa" else "none_identified_in_bounded_audit",
            "research_unit": source["key"], "clinical_CAD_truth": False,
            "outcomes_in_prediction_graph": False, "prospective_blind_validation": False})
    return pd.DataFrame(records)


def main() -> None:
    """Preserve full mapping audits, recoveries, and a bounded promotion decision."""
    check_freeze()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw, data, out = [ROOT / config[k] for k in ("raw", "processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed run is immutable")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    if file_hash(ROOT / config["candidates"]) != protocol["candidate_sha256"]:
        raise ValueError("Frozen candidate catalogue changed")
    data.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_parquet(ROOT / config["candidates"])
    source_registry(config, raw).to_parquet(data / "source_registry.parquet", index=False)
    assays, qc = [], {}
    for number, endpoint in [(1, "HepG2_lovastatin_GI"), (2, "HeLa_lovastatin_GI")]:
        sheet = f"Screen {number}_all"
        original = sheet_table(read_xlsx_sheet(raw / "cholesterol_screen.xlsx", sheet),
                               {"Gene", "Vehicle", "Lovastatin", "Lovastatin - Vehicle"})
        frame = lovastatin_outcomes(original)
        # The independently provided author hit sheet must match the threshold
        # reapplied to the full library; it is never used as the background.
        published = sheet_table(read_xlsx_sheet(raw / "cholesterol_screen.xlsx", f"Screen {number}_hits"), {"Gene"})
        if set(frame.loc[frame.assay_hit.fillna(False), "Gene"]) != set(published.Gene):
            raise ValueError("Full-library threshold disagrees with author hit sheet")
        frame["assay_endpoint"] = endpoint
        frame["source_file"], frame["source_sheet"] = "cholesterol_screen.xlsx", sheet
        frame["source_version"] = "published_2025"
        full, selected, counts = eligible_assay(frame, candidates, "Gene")
        counts.update(author_hit_sheet_matches=True, published_hit_rows=len(published),
                      author_hit_rule_is_FDR=False, biological_replicates_in_table="not_separately_exposed",
                      threshold="delta_beta<=-0.2 AND lovastatin_beta<=-0.3")
        for suffix, part in [("all_source_rows", full), ("identifier_numeric_audit", full.loc[~full.eligible_assay]),
                             ("measured_universe", selected)]:
            part.to_parquet(data / f"{endpoint}_{suffix}.parquet", index=False)
        qc[endpoint] = counts
        assays.append(selected)
    lpa_path = raw / "lpa_preprint_supplements.zip"
    if lpa_path.exists() and zipfile.is_zipfile(lpa_path):
        with zipfile.ZipFile(lpa_path) as archive, tempfile.TemporaryDirectory(prefix="cardio_lpa_") as temp:
            # Supplement 1 is explicitly cited as the gene-level pooled result;
            # supplement 2 is gRNA counts, not a second independent gene screen.
            workbook = Path(temp) / "media-1.xlsx"
            workbook.write_bytes(archive.read("media-1.xlsx"))
            original = sheet_table(read_xlsx_sheet(workbook, "mageck_gene"), {"id", "neg|fdr", "pos|fdr"})
        frame = lpa_outcomes(original)
        frame["assay_endpoint"] = "Huh7_Lpa_uptake"
        frame["source_file"], frame["source_sheet"] = "lpa_preprint_supplements.zip::media-1.xlsx", "mageck_gene"
        frame["source_version"] = "preprint_2024_v1_not_final_version_verified"
        full, selected, counts = eligible_assay(frame, candidates, "id")
        counts.update(biological_replicates=3, analysis="author_pooled_MAGeCK_no_replicate_level_gene_inference",
            threshold="neg_fdr<0.05 OR pos_fdr<0.05_not_joint_5pct_error_guarantee",
            final_version_equivalence_verified=False)
        for suffix, part in [("all_source_rows", full), ("identifier_numeric_audit", full.loc[~full.eligible_assay]),
                             ("measured_universe", selected)]:
            part.to_parquet(data / f"Huh7_Lpa_uptake_{suffix}.parquet", index=False)
        qc["Huh7_Lpa_uptake"] = counts
        assays.append(selected)
    else:
        qc["Huh7_Lpa_uptake"] = {"status": "not_evaluable_complete_outcomes_unavailable"}
    all_assays = pd.concat(assays, ignore_index=True)
    all_assays.to_parquet(data / "measured_gene_observations.parquet", index=False)
    metric_frames, ranked_frames, coverage = [], [], []
    for method, path in config["rankings"].items():
        ranking = pd.read_parquet(ROOT / path)
        coverage.append({"method": method, "candidate_rows": len(ranking),
                         "nonzero_scores": int(ranking.score.ne(0).sum()),
                         "unique_scores": int(ranking.score.nunique())})
        for assay in assays:
            endpoint = str(assay.assay_endpoint.iloc[0])
            metrics, measured = assay_recovery(ranking, assay, method,
                config["evaluation"]["global_top_k"], config["evaluation"]["assayed_top_k"])
            metrics["assay_endpoint"], measured["assay_endpoint"] = endpoint, endpoint
            metric_frames.append(metrics)
            ranked_frames.append(measured)
    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics["enrichment_q_all_reported_tests"] = benjamini_hochberg(metrics.enrichment_p_nominal.to_numpy())
    metrics.to_parquet(data / "assay_recovery_metrics.parquet", index=False)
    ranked = pd.concat(ranked_frames, ignore_index=True)
    ranked.to_parquet(data / "frozen_rankings_in_measured_scope.parquet", index=False)
    pd.DataFrame(coverage).to_parquet(data / "score_coverage.parquet", index=False)
    main = metrics.loc[metrics.method.eq("hiphive_pops"), ["assay_endpoint", "scope", "k", "assay_hits_selected", "assay_recall"]]
    changes = metrics.merge(main.rename(columns={"assay_hits_selected": "fusion_hits", "assay_recall": "fusion_recall"}),
                            on=["assay_endpoint", "scope", "k"], validate="many_to_one")
    changes["hit_difference_vs_fusion"] = changes.assay_hits_selected - changes.fusion_hits
    changes["recall_difference_vs_fusion"] = changes.assay_recall - changes.fusion_recall
    changes["comparison_inference"] = "descriptive_no_independent_study_confidence_interval"
    changes.to_parquet(data / "descriptive_algorithm_comparisons.parquet", index=False)
    hits = all_assays.loc[all_assays.assay_hit].merge(candidates[["gene_id", "gene_symbol"]], on="gene_id", validate="many_to_one")
    for method, path in config["rankings"].items():
        ranks = pd.read_parquet(ROOT / path)[["gene_id", "rank"]].rename(columns={"rank": method + "_rank"})
        hits = hits.merge(ranks, on="gene_id", validate="many_to_one")
    hits.sort_values(["assay_endpoint", "hiphive_pops_rank"]).to_parquet(data / "all_assay_hits_with_frozen_ranks.parquet", index=False)
    top = hits.loc[hits.hiphive_pops_rank.le(100)].copy()
    top["interpretation"] = "existing_top100_cellular_functional_support_not_CAD_causal_validation"
    top.to_parquet(data / "existing_main_top100_functional_support.parquet", index=False)
    for name, frame in [("算法终点比较", metrics), ("算法差异描述", changes),
                        ("新增实验命中与冻结排名", hits), ("现有前100功能支持", top)]:
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    write_json(out / "transformation_qc.json", qc)
    write_json(out / "decision.json", {"default_algorithm_replaced": False,
        "supervised_few_sample_model_fitted": False, "outcomes_used_for_retuning": False,
        "reason": "different_endpoints_or_same_study_contexts_no_independent_same_endpoint_training_holdout",
        "new_source_significant_enrichment_is_algorithm_superiority": False,
        "clinical_efficacy_demonstrated": False, "independent_CAD_truth_labels": 0,
        "hiPhive_retained": True, "current_experimental_primary_ranking": "hiphive_pops_equal_RRF60",
        "historical_default_entry_unification": "not_changed_in_this_evaluation"})
    write_json(out / "analysis_status.json", {"utc": datetime.now(timezone.utc).isoformat(),
        "methods": len(config["rankings"]), "endpoints": len(assays), "metric_rows": len(metrics),
        "measured_observations": len(all_assays), "significant_enrichment_tests": int(metrics.enrichment_q_all_reported_tests.lt(.05).sum()),
        "min_enrichment_q": float(metrics.enrichment_q_all_reported_tests.min()),
        "public_source_audit_completed": True, "predictions_unchanged": True})
    write_json(out / "execution_status.json", {"phase": "analysis_completed",
        "completed": ["autonomous_plan", "methods_audit", "protocol_freeze", "acquisition", "mapping_and_evaluation"],
        "remaining": ["independent_verification", "full_pytest", "report_seal_package"],
        "routine_continue_from_user_required": False})
    configure_logger().info("stage=new_sources_evaluation endpoints=%s metrics=%s", len(assays), len(metrics))


if __name__ == "__main__":
    main()
