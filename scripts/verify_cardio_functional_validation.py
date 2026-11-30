"""Independently recount functional recovery, original thresholds, and provenance."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet, sheet_table

ROOT = Path(__file__).resolve().parents[1]


def verify(config_path: Path, sealed: bool = False) -> dict:
    """Use SciPy BH/Fisher calculations independently of the evaluation helpers."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw, data, out = [ROOT / config[k] for k in ("raw", "processed", "output")]
    checks: list[dict] = []

    def check(name: str, condition: bool) -> None:
        if not bool(condition):
            raise AssertionError(name)
        checks.append({"name": name, "passed": True})

    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    check("frozen_configuration", file_hash(config_path) == protocol["config_sha256"])
    article_ids = {a.attrib.get("pub-id-type"): a.text for a in
                   ET.parse(raw / "neutral_lipid_fulltext.xml").findall(".//article-id")}
    check("neutral_article_identity", article_ids.get("doi") == "10.1038/s41586-025-10064-4" and
          article_ids.get("pmid") == "41741636")
    crossref = json.loads((raw / "neutral_lipid_crossref.json").read_text(encoding="utf-8"))["message"]
    check("independent_Crossref_DOI", crossref["DOI"].lower() == "10.1038/s41586-025-10064-4")
    for method, item in protocol["frozen_rankings"].items():
        check("frozen_prediction_" + method, file_hash(ROOT / item["path"]) == item["sha256"])
    raw_records = []
    for receipt_file in sorted(raw.glob("*.receipt.json")):
        receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
        path = raw / receipt_file.name.removesuffix(".receipt.json")
        check("raw_hash_" + path.name, path.exists() and file_hash(path) == receipt["sha256"])
        raw_records.append({"file": path.name, "bytes": path.stat().st_size,
            "is_xlsx": zipfile.is_zipfile(path) if path.suffix == ".xlsx" else None,
            "used_as_assay_data": path.name in {"neutral_lipid_primary.xlsx",
                "ldl_primary_table_S1.xlsx", "ldl_primary_table_S2.xlsx"}})
    for name in ("neutral_lipid_primary.xlsx", "ldl_primary_table_S1.xlsx", "ldl_primary_table_S2.xlsx"):
        receipt = json.loads((raw / (name + ".receipt.json")).read_text(encoding="utf-8"))
        check("outcomes_acquired_after_protocol_" + name,
            datetime.fromisoformat(receipt["acquired_utc"]) > datetime.fromisoformat(protocol["created_utc"]))
    metrics = pd.read_parquet(data / "assay_recovery_metrics.parquet")
    all_assays = pd.read_parquet(data / "measured_gene_observations.parquet")
    check("metric_count", len(metrics) == 63 and not metrics[["method", "assay_endpoint", "scope", "k"]].duplicated().any())
    check("assay_gene_pairs_unique", not all_assays[["gene_id", "assay_endpoint"]].duplicated().any())
    qc = json.loads((out / "transformation_qc.json").read_text(encoding="utf-8"))
    for endpoint, filename, sheet in [
        ("neutral_lipid_basal", "neutral_lipid_primary.xlsx", "1) Huh7_Genomic_Basal"),
        ("LDL_rich", "ldl_primary_table_S1.xlsx", "LP-rich_gene"),
        ("LDL_depleted", "ldl_primary_table_S2.xlsx", "LP-depl_gene")]:
        required = {"#GeneID", "casTLE p-value"} if endpoint == "neutral_lipid_basal" else {"id", "neg|fdr", "pos|fdr"}
        source = sheet_table(read_xlsx_sheet(raw / filename, sheet), required)
        full = pd.read_parquet(data / (endpoint + "_all_source_rows.parquet"))
        selected = pd.read_parquet(data / (endpoint + "_measured_universe.parquet"))
        audit = pd.read_parquet(data / (endpoint + "_identifier_audit.parquet"))
        check("source_row_identity_" + endpoint, source.source_excel_row.tolist() == full.source_excel_row.tolist())
        check("source_original_cells_" + endpoint,
              source.astype(str).equals(full[source.columns].astype(str)))
        if endpoint == "neutral_lipid_basal":
            expected_q = false_discovery_control(pd.to_numeric(source["casTLE p-value"]).to_numpy())
            expected_hit = expected_q < 0.05
            check("independent_BH_" + endpoint, np.allclose(expected_q, full.assay_q))
        else:
            expected_hit = (pd.to_numeric(source["neg|fdr"]) < 0.05) | (pd.to_numeric(source["pos|fdr"]) < 0.05)
        check("independent_assay_hits_" + endpoint, np.array_equal(expected_hit, full.assay_hit.to_numpy()))
        check("all_source_rows_accounted_" + endpoint, len(source) == len(selected) + len(audit))
        check("QC_row_counts_" + endpoint, qc[endpoint]["input_rows"] == len(source) and
              qc[endpoint]["output_measured_genes"] == len(selected))
        check("measured_genes_canonical_" + endpoint, selected.gene_id.notna().all() and not selected.gene_id.duplicated().any())
        check("excluded_rows_never_scored_" + endpoint,
              not set(audit.source_excel_row).intersection(set(selected.source_excel_row)))
        for method, path in config["rankings"].items():
            ranking = pd.read_parquet(ROOT / path).sort_values("rank")
            scoped = ranking.merge(selected[["gene_id", "assay_hit"]], on="gene_id", how="inner", validate="one_to_one").sort_values("rank")
            subset = metrics.loc[metrics.assay_endpoint.eq(endpoint) & metrics.method.eq(method)]
            ok = True
            for row in subset.itertuples(index=False):
                top = ranking.head(row.k).merge(selected[["gene_id", "assay_hit"]], on="gene_id", how="inner") if row.scope == "global_top" else scoped.head(row.k)
                n, h = len(top), int(top.assay_hit.sum())
                N, H = len(selected), int(selected.assay_hit.sum())
                table = [[h, n - h], [H - h, N - H - n + h]]
                _, p = fisher_exact(table, alternative="greater")
                ok = ok and (n == row.measured_selected and h == row.assay_hits_selected and
                    N == row.measured_universe and H == row.assay_hits_in_universe and
                    np.isclose(p, row.enrichment_p_nominal) and
                    np.isclose(row.random_expected_hits, n * H / N))
            check("independent_recovery_and_Fisher_" + endpoint + "_" + method, ok)
    check("all_reported_test_multiplicity", np.allclose(
        false_discovery_control(metrics.enrichment_p_nominal.to_numpy()), metrics.enrichment_q_all_reported_tests))
    candidates = pd.read_parquet(data / "top100_union_functional_evidence.parquet")
    nine = pd.read_parquet(data / "nine_candidate_functional_evidence.parquet")
    check("candidate_observation_counts", len(candidates) == 134 * 3 and len(nine) == 9 * 3)
    check("no_disease_negative_labels", not candidates.disease_negative.any())
    check("assay_nonmeasurement_preserved", candidates.loc[~candidates.measured_in_this_assay, "assay_hit"].isna().all())
    registry = pd.read_parquet(data / "source_registry.parquet")
    check("no_independent_disease_truth_claim", not registry.disease_gene_validation_approved.any())
    status = json.loads((out / "analysis_status.json").read_text(encoding="utf-8"))
    check("clinical_independent_labels_zero", status["independent_CAD_gene_labels"] == 0)
    summary = pd.read_parquet(data / "original_module_functional_summary.parquet")
    original = pd.read_parquet(ROOT / config["source_review"] / "original_modules.parquet")
    for module in original.itertuples(index=False):
        for endpoint, assay in all_assays.groupby("assay_endpoint"):
            actual = assay.loc[assay.gene_id.isin(set(map(str, module.gene_ids)))]
            recorded = summary.loc[summary.module_id.eq(module.module_id) & summary.assay_endpoint.eq(endpoint)].iloc[0]
            check("module_recount_" + module.module_id + "_" + str(endpoint),
                int(actual.assay_hit.sum()) == recorded.significant_member_count and len(actual) == recorded.measured_members)
    if sealed:
        manifest = json.loads((out / "completion_manifest.json").read_text(encoding="utf-8"))
        for item in manifest["files"]:
            check("sealed_" + item["path"], file_hash(ROOT / item["path"]) == item["sha256"])
    return {"status": "passed", "checks_passed": len(checks), "checks": checks,
        "raw_file_roles": raw_records,
        "excluded_acquisition_files": "ldl_primary_S1.xlsx_and_S2.xlsx_are_misnamed_TIFF_supplementary_figures_preserved_unused",
        "verification_basis": "raw_original_cells_SciPy_BH_Fisher_fixed_ranks_and_file_hashes",
        "sealed": sealed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_functional_validation.yaml")
    parser.add_argument("--sealed", action="store_true")
    parser.add_argument("--receipt-name", default="")
    args = parser.parse_args()
    result = verify(args.config, args.sealed)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    filename = args.receipt_name or ("final_verification.json" if args.sealed else "verification.json")
    path = ROOT / config["output"] / filename
    if path.exists():
        raise FileExistsError("Verification receipt already exists")
    write_json(path, result)
    configure_logger().info("stage=verify_functional status=passed checks=%s sealed=%s", result["checks_passed"], args.sealed)


if __name__ == "__main__":
    main()
