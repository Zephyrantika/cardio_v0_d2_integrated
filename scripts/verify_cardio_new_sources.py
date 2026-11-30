"""Read-only independent re-extraction, mapping, statistics, and provenance checks."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet, sheet_table

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/cardio_new_sources.yaml"


def verify(write_receipt: bool = True) -> dict:
    """Recompute from immutable bytes without calling production outcome/metric code."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw, data, out = [ROOT / config[k] for k in ("raw", "processed", "output")]
    checks = []

    def check(name: str, condition: bool) -> None:
        if not bool(condition):
            raise AssertionError(name)
        checks.append(name)

    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    check("configuration_unchanged", protocol["config_sha256"] == file_hash(CONFIG))
    for method, item in protocol["frozen_rankings"].items():
        check("prediction_unchanged_" + method, file_hash(ROOT / item["path"]) == item["sha256"])
    check("candidate_catalogue_unchanged", file_hash(ROOT / config["candidates"]) == protocol["candidate_sha256"])
    for receipt_file in raw.glob("*.receipt.json"):
        original = Path(str(receipt_file).removesuffix(".receipt.json"))
        receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
        check("raw_hash_" + original.name, file_hash(original) == receipt["sha256"])
        check("raw_size_" + original.name, original.stat().st_size == receipt["bytes"])
        if original.name in {"cholesterol_screen.xlsx", "lpa_preprint_supplements.zip"}:
            check("freeze_before_acquisition_" + original.name, protocol["frozen_utc"] < receipt["acquired_utc"])
    catalogue = pd.read_parquet(ROOT / config["candidates"])
    # Independent exact official-symbol lookup, excluding all ambiguous symbols.
    lookup = catalogue.groupby("gene_symbol").gene_id.agg(lambda values: sorted(set(map(str, values))))
    metrics = pd.read_parquet(data / "assay_recovery_metrics.parquet")
    qc = json.loads((out / "transformation_qc.json").read_text(encoding="utf-8"))
    for endpoint, counts in qc.items():
        if counts.get("status"):
            continue
        full = pd.read_parquet(data / f"{endpoint}_all_source_rows.parquet")
        measured = pd.read_parquet(data / f"{endpoint}_measured_universe.parquet")
        audit = pd.read_parquet(data / f"{endpoint}_identifier_numeric_audit.parquet")
        if endpoint.endswith("lovastatin_GI"):
            number = 1 if endpoint.startswith("HepG2") else 2
            original = sheet_table(read_xlsx_sheet(raw / "cholesterol_screen.xlsx", f"Screen {number}_all"),
                                   {"Gene", "Vehicle", "Lovastatin", "Lovastatin - Vehicle"})
            symbols = original.Gene
            beta = original[["Vehicle", "Lovastatin", "Lovastatin - Vehicle"]].apply(pd.to_numeric)
            expected = (beta["Lovastatin"] <= -.3) & (beta["Lovastatin - Vehicle"] <= -.2)
            check(endpoint + "_difference_arithmetic", np.allclose(beta["Lovastatin"] - beta["Vehicle"], beta["Lovastatin - Vehicle"], rtol=0, atol=1e-8))
        else:
            with zipfile.ZipFile(raw / "lpa_preprint_supplements.zip") as archive, tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "screen.xlsx"
                path.write_bytes(archive.read("media-1.xlsx"))
                original = sheet_table(read_xlsx_sheet(path, "mageck_gene"), {"id", "neg|fdr", "pos|fdr"})
            symbols = original.id
            negative, positive = pd.to_numeric(original["neg|fdr"]), pd.to_numeric(original["pos|fdr"])
            check(endpoint + "_FDR_valid", negative.between(0, 1).all() and positive.between(0, 1).all())
            expected = (negative < .05) | (positive < .05)
            check(endpoint + "_preprint_version_visible", full.source_version.str.startswith("preprint_2024").all())
        check(endpoint + "_source_rows", full.source_excel_row.tolist() == original.source_excel_row.tolist())
        check(endpoint + "_raw_rule_hits", full.assay_hit.astype(bool).tolist() == expected.tolist())
        expected_ids = symbols.map(lambda s: lookup.get(str(s).strip(), []))
        expected_ids = expected_ids.map(lambda ids: ids[0] if len(ids) == 1 else None)
        valid = expected_ids.notna() & ~expected_ids.duplicated(keep=False)
        check(endpoint + "_mapped_IDs", measured.gene_id.tolist() == expected_ids.loc[valid].tolist())
        check(endpoint + "_mapped_hits", measured.assay_hit.tolist() == expected.loc[valid].tolist())
        check(endpoint + "_row_accounting", len(full) == len(audit) + len(measured) == counts["input_rows"])
        check(endpoint + "_audit_partition", set(audit.source_excel_row).isdisjoint(set(measured.source_excel_row)))
        check(endpoint + "_unique_genes", measured.gene_id.is_unique and measured.gene_id.notna().all())
        truth = measured.set_index("gene_id").assay_hit.to_dict()
        n, total = len(truth), sum(truth.values())
        check(endpoint + "_counts", n == counts["output_measured_genes"] and total == counts["output_assay_hits"])
        for method, path in config["rankings"].items():
            rank = pd.read_parquet(ROOT / path).sort_values("rank")
            check(endpoint + method + "_rank_order", rank["rank"].tolist() == list(range(1, len(rank) + 1)))
            matched = rank.loc[rank.gene_id.isin(truth)].copy()
            subset = metrics.loc[metrics.assay_endpoint.eq(endpoint) & metrics.method.eq(method)]
            for row in subset.itertuples(index=False):
                source = rank if row.scope == "global_top" else matched
                picked = source.head(row.k)
                observed = picked.loc[picked.gene_id.isin(truth)]
                number = len(observed)
                hits = sum(truth[g] for g in observed.gene_id)
                label = f"{endpoint}_{method}_{row.scope}_{row.k}"
                check(label + "_counts", row.measured_universe == n and row.assay_hits_in_universe == total and
                      row.measured_selected == number and row.assay_hits_selected == hits)
                check(label + "_recall", np.isclose(row.assay_recall, hits / total))
                table = [[hits, number - hits], [total - hits, n - number - total + hits]]
                p = fisher_exact(table, alternative="greater").pvalue
                check(label + "_p_Fisher", np.isclose(p, row.enrichment_p_nominal, rtol=1e-10, atol=1e-14))
                cutoff = picked.iloc[-1].score
                above, tied = source.loc[source.score.gt(cutoff)], source.loc[source.score.eq(cutoff)]
                remaining = len(picked) - len(above)
                expected_hits = sum(truth.get(g, False) for g in above.gene_id) + remaining / len(tied) * sum(truth.get(g, False) for g in tied.gene_id)
                check(label + "_tie_expected", np.isclose(row.tie_expected_hits, expected_hits))
    q = false_discovery_control(metrics.enrichment_p_nominal.to_numpy(), method="bh")
    check("joint_BH_independent_scipy", np.allclose(q, metrics.enrichment_q_all_reported_tests, rtol=1e-12, atol=1e-14))
    check("complete_metric_family", len(metrics) == 5 * (len(qc) - sum(bool(x.get("status")) for x in qc.values())) * 3)
    check("no_disease_accuracy_claim", not metrics.disease_accuracy.any())
    decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    check("no_model_promotion", not decision["default_algorithm_replaced"] and not decision["supervised_few_sample_model_fitted"])
    sensitivity = data / "identifier_sensitivity"
    if sensitivity.exists():
        sensitivity_protocol = json.loads((out / "identifier_sensitivity_protocol.json").read_text(encoding="utf-8"))
        check("posthoc_explicit", sensitivity_protocol["primary_gene_outcomes_previously_exposed"])
        check("posthoc_primary_preserved", sensitivity_protocol["primary_metrics_sha256"] == file_hash(data / "assay_recovery_metrics.parquet"))
        aliases = catalogue[["gene_id", "Synonyms"]].copy()
        aliases["alias"] = aliases.Synonyms.str.split("|")
        aliases = aliases.explode("alias")
        alias_lookup = aliases.loc[aliases.alias.ne("-")].groupby("alias").gene_id.agg(lambda values: sorted(set(map(str, values))))
        extra = pd.read_parquet(sensitivity / "assay_recovery_metrics.parquet")
        for path in sorted(sensitivity.glob("*_measured_universe.parquet")):
            endpoint = path.name.removesuffix("_measured_universe.parquet")
            original = pd.read_parquet(data / f"{endpoint}_all_source_rows.parquet")
            symbol_column = "id" if endpoint == "Huh7_Lpa_uptake" else "Gene"
            ids = original[symbol_column].map(lambda s: lookup.get(str(s).strip(), alias_lookup.get(str(s).strip(), [])))
            ids = ids.map(lambda entries: entries[0] if len(entries) == 1 else None)
            valid = ids.notna() & ~ids.duplicated(keep=False)
            measured = pd.read_parquet(path)
            check(endpoint + "_posthoc_mapping", measured.gene_id.tolist() == ids.loc[valid].tolist())
            check(endpoint + "_posthoc_hits", measured.assay_hit.tolist() == original.loc[valid, "assay_hit"].tolist())
            truth = measured.set_index("gene_id").assay_hit.to_dict()
            n, total = len(truth), sum(truth.values())
            for method, path_rank in config["rankings"].items():
                rank = pd.read_parquet(ROOT / path_rank).sort_values("rank")
                matched = rank.loc[rank.gene_id.isin(truth)]
                rows = extra.loc[extra.assay_endpoint.eq(endpoint) & extra.method.eq(method)]
                for row in rows.itertuples(index=False):
                    picked = (rank if row.scope == "global_top" else matched).head(row.k)
                    observed = picked.loc[picked.gene_id.isin(truth)]
                    count, hits = len(observed), sum(truth[g] for g in observed.gene_id)
                    label = f"posthoc_{endpoint}_{method}_{row.scope}_{row.k}"
                    check(label + "_counts", row.measured_universe == n and row.assay_hits_in_universe == total and
                        row.measured_selected == count and row.assay_hits_selected == hits)
                    p = fisher_exact([[hits, count-hits], [total-hits, n-count-total+hits]], alternative="greater").pvalue
                    check(label + "_Fisher", np.isclose(row.enrichment_p_nominal, p, rtol=1e-10, atol=1e-14))
        joint = pd.read_parquet(sensitivity / "joint90_metrics.parquet")
        check("posthoc_joint90_BH", np.allclose(false_discovery_control(joint.enrichment_p_nominal.to_numpy()), joint.enrichment_q_joint90_sensitivity))
        check("posthoc_full_family90", len(joint) == 90)
    manifest = out / "completion_manifest.json"
    if manifest.exists():
        for item in json.loads(manifest.read_text(encoding="utf-8"))["files"]:
            check("sealed_hash_" + item["path"], file_hash(ROOT / item["path"]) == item["sha256"])
    receipt = {"verified_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "independent_checks": len(checks), "checks": checks,
        "production_outcome_and_metric_functions_called": False}
    if write_receipt and not manifest.exists():
        write_json(out / "verification_analysis.json", receipt)
    configure_logger().info("stage=new_sources_verify status=passed checks=%s", len(checks))
    return receipt


if __name__ == "__main__":
    verify()
