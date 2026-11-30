"""Post-outcome NCBI synonym mapping sensitivity; never replace frozen primary data."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import yaml

from cardio_mechanism_system.functional_validation import assay_recovery, benjamini_hochberg
from cardio_mechanism_system.new_source_evaluation import eligible_assay
from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Retain old decisions and annotate all additional inference as post hoc."""
    config = yaml.safe_load((ROOT / "configs/cardio_new_sources.yaml").read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed run preserved")
    target = data / "identifier_sensitivity"
    target.mkdir(parents=True, exist_ok=True)
    catalogue = pd.read_parquet(ROOT / config["candidates"])
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "primary_gene_outcomes_previously_exposed": True,
        "role": "post_hoc_data_processing_sensitivity_not_new_holdout_or_algorithm_gain",
        "policy": "exact_official_symbol_priority_then_unique_NCBI_gene_info_synonym_no_casefold_no_guess",
        "ambiguous_and_multiple_source_rows_for_same_gene": "exclude_all_conflicting_rows",
        "catalogue_sha256": file_hash(ROOT / config["candidates"]),
        "primary_metrics_sha256": file_hash(data / "assay_recovery_metrics.parquet"),
        "primary_tables_and_decision_unchanged": True,
        "statistical_family": "additional_45_tests_BH_joint_with_45_primary_tests_for_sensitivity_claims"}
    write_json(out / "identifier_sensitivity_protocol.json", protocol)
    metrics, counts, changes = [], {}, []
    for primary_path in sorted(data.glob("*_all_source_rows.parquet")):
        original = pd.read_parquet(primary_path)
        endpoint = str(original.assay_endpoint.iloc[0])
        symbol = "id" if endpoint == "Huh7_Lpa_uptake" else "Gene"
        full, selected, qc = eligible_assay(original, catalogue, symbol,
                                           mapping_policy="unique_ncbi_synonym_sensitivity")
        full.to_parquet(target / f"{endpoint}_all_source_rows.parquet", index=False)
        full.loc[~full.eligible_assay].to_parquet(target / f"{endpoint}_identifier_numeric_audit.parquet", index=False)
        selected.to_parquet(target / f"{endpoint}_measured_universe.parquet", index=False)
        before = original.loc[original.eligible_assay]
        added = selected.loc[~selected.gene_id.isin(before.gene_id)]
        lost = before.loc[~before.gene_id.isin(selected.gene_id)]
        qc.update(primary_measured_genes=len(before), net_measured_change=len(selected)-len(before),
                  newly_measured_genes=len(added), newly_measured_hits=int(added.assay_hit.sum()),
                  lost_due_to_new_duplicate_conflicts=len(lost), lost_hits=int(lost.assay_hit.sum()))
        counts[endpoint] = qc
        for kind, frame in [("newly_resolved", added), ("excluded_after_duplicate_detection", lost)]:
            z = frame.copy(); z["change"] = kind; changes.append(z)
        for method, path in config["rankings"].items():
            m, _ = assay_recovery(pd.read_parquet(ROOT / path), selected, method,
                config["evaluation"]["global_top_k"], config["evaluation"]["assayed_top_k"])
            m["assay_endpoint"], m["analysis_role"] = endpoint, "post_hoc_identifier_sensitivity"
            metrics.append(m)
    result = pd.concat(metrics, ignore_index=True)
    primary = pd.read_parquet(data / "assay_recovery_metrics.parquet")
    all_p = pd.concat([primary.enrichment_p_nominal, result.enrichment_p_nominal], ignore_index=True)
    adjusted = benjamini_hochberg(all_p.to_numpy())
    result["enrichment_q_joint90_sensitivity"] = adjusted[len(primary):]
    primary["enrichment_q_joint90_sensitivity"] = adjusted[:len(primary)]
    primary["analysis_role"] = "frozen_primary_repeated_for_joint90_reference"
    pd.concat([primary, result], ignore_index=True).to_parquet(target / "joint90_metrics.parquet", index=False)
    result.to_parquet(target / "assay_recovery_metrics.parquet", index=False)
    pd.concat(changes, ignore_index=True).to_parquet(target / "all_changed_identifier_records.parquet", index=False)
    result.to_csv(out / "标识修复敏感性比较.csv", index=False, encoding="utf-8-sig")
    write_json(out / "identifier_sensitivity_qc.json", counts)
    if file_hash(data / "assay_recovery_metrics.parquet") != protocol["primary_metrics_sha256"]:
        raise ValueError("Primary metrics changed")
    configure_logger().info("stage=identifier_sensitivity status=complete extra_metrics=%s", len(result))


if __name__ == "__main__":
    main()
