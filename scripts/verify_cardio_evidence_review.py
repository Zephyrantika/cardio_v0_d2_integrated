"""Independently verify frozen ranks, screening gates, source accounting and approvals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def verify() -> dict:
    """Recompute joins and gates without calling the production screening functions."""
    settings = yaml.safe_load((ROOT / "configs/cardio_evidence_review.yaml").read_text(encoding="utf-8"))
    out, data = (ROOT / settings[x] for x in ("output", "processed"))
    checks: dict[str, bool] = {}
    freeze = json.loads((out / "screening_freeze.json").read_text(encoding="utf-8"))
    for section in ("code_sha256", "input_sha256", "artifact_sha256"):
        checks["screening_" + section] = all(file_hash(Path(p)) == d for p, d in freeze[section].items())
    long = pd.read_parquet(data / "candidate_screening_long.parquet")
    wide = pd.read_parquet(data / "candidate_screening_union.parquet")
    expected_union = set()
    for method in settings["candidate_methods"]:
        expected = pd.read_parquet(ROOT / settings["fusion_run"] / "rankings" / (method + "_top100.parquet"))
        found = long[long.method.eq(method)]
        expected_union.update(expected.gene_id)
        # Combining methods makes the optional L2G bool column nullable/object.
        # Require exact values while allowing that storage dtype difference.
        try:
            pd.testing.assert_frame_equal(expected.sort_values("rank").reset_index(drop=True),
                found[expected.columns].sort_values("rank").reset_index(drop=True),
                check_dtype=False, check_exact=True)
            unchanged = True
        except AssertionError:
            unchanged = False
        checks[method + "_all_original_columns_and_values_preserved"] = unchanged
        checks[method + "_exactly_100_unique_candidates"] = len(found) == 100 and found.gene_id.nunique() == 100
    checks["candidate_union_complete"] = set(wide.gene_id) == expected_union and len(wide) == len(expected_union)
    checks["long_and_union_features_match"] = long.groupby("gene_id").screen_group.nunique().eq(1).all()
    # Independent boolean recomputation; missingness fails a gate without implying a negative label.
    baseline = ROOT / settings["baseline_run"]
    stable = pd.read_parquet(baseline / "all_candidate_modules.parquet")
    passed = stable[stable.passes_stability_gate]
    stable_genes = {str(g) for genes in passed.gene_ids for g in genes}
    stable_core = {str(g) for genes in passed.stable_core_gene_ids for g in genes}
    paths = pd.read_parquet(ROOT / settings["fusion_run"] / "fusion_mechanism_paths.parquet")
    path_genes = set(paths.gene_id)
    bg = pd.read_parquet(ROOT / settings["fusion_run"] / "clamped_background_adjusted.parquet").set_index("gene_id")
    groups = {}
    for row in wide.itertuples(index=False):
        positive = float(bg.loc[row.gene_id, "signal_excess"]) > 0
        if row.gene_id in path_genes and positive:
            groups[row.gene_id] = ("A_stable_core_path_positive_excess" if row.gene_id in stable_core
                else "B_stable_module_path_positive_excess" if row.gene_id in stable_genes
                else "C_path_and_positive_excess")
        else:
            groups[row.gene_id] = "evidence_gap"
    checks["all_gates_independently_recomputed"] = all(groups[r.gene_id] == r.screen_group for r in wide.itertuples(index=False))
    checks["path_presence_exact"] = wide.has_model_path.tolist() == wide.gene_id.isin(path_genes).tolist()
    checks["no_new_independent_candidate_approvals"] = not wide.independent_validation_approved.any()
    sensitivity = pd.read_parquet(baseline / "node_sensitivity.parquet")
    checks["node_sensitivity_measured_only_for_real_records"] = wide.node_sensitivity_measured.tolist() == wide.gene_id.isin(sensitivity.gene_id).tolist()
    checks["unmeasured_sensitivity_remains_missing"] = wide.loc[~wide.node_sensitivity_measured, "relative_support_delta"].isna().all()
    lineage = pd.read_parquet(ROOT / settings["fusion_data"] / "l2g_record_lineage.parquet")
    used_pmids = set(lineage.pmid.astype(str))
    audit = pd.read_parquet(data / "publication_audit_by_method.parquet")
    checks["nineteen_papers_per_method"] = audit.groupby("method").size().eq(19).all()
    checks["method_specific_used_publications"] = all(
        r.decision.startswith("blocked") == (r.pubmed_id == "36474045" or
            (r.method.endswith("_l2g") and r.pubmed_id in used_pmids))
        for r in audit.itertuples(index=False))
    checks["no_pending_study_automatically_approved"] = not audit.independent_validation_approved.any()
    study_roles = pd.read_parquet(data / "all_l2g_study_roles.parquet")
    checks["all_212_study_roles_preserved"] = len(study_roles) == 212
    checks["all_61_consumed_studies_identified"] = int(study_roles.prediction_lineage_rows.gt(0).sum()) == 61
    candidate_sources = pd.read_parquet(data / "candidate_l2g_source_lineage.parquet")
    expected_lineage = lineage[lineage.gene_id.isin(expected_union)]
    checks["candidate_genetic_lineage_complete"] = len(candidate_sources) == len(expected_lineage)
    checks["l2g_not_used_by_two_channel"] = not candidate_sources.used_in_two_channel_ranking.any()
    checks["l2g_maximum_source_rows_correct"] = candidate_sources.is_maximum_l2g_support_for_gene.equals(
        candidate_sources.evidence_score.eq(candidate_sources.groupby("gene_id").evidence_score.transform("max")))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for key, name in [("endothelial", "endothelial_perturbation_universe.parquet"),
        ("vascular_ppi", "vascular_ppi_detected_universe.parquet"),
        ("smc2026", "smc2026_reused_genetic_context.parquet")]:
        frame = pd.read_parquet(data / name)
        qc = summary["assay_qc"][key]
        checks[key + "_no_source_rows_discarded"] = len(frame) == qc["input_rows"] == qc["output_rows"]
        checks[key + "_unresolved_ids_preserved"] = int(frame.gene_id.isna().sum()) == qc["unresolved_rows"]
    programs = pd.read_parquet(data / "endothelial_program_readouts.parquet")
    valid = True
    for row in programs.itertuples(index=False):
        names, fdrs = row.ProgramsRegulated.split("|"), row.ExperimentWideFDR.split("|")
        expected = [name for name, fdr in zip(names, fdrs) if row.IsMultiTarget.lower() == "false" and float(fdr) < .05]
        valid &= len(names) == len(fdrs) and list(row.significant_program_ids) == expected
    checks["program_fdr_alignment_and_multi_target_exclusion"] = valid
    endo = pd.read_parquet(data / "endothelial_perturbation_universe.parquet")
    for row in wide.itertuples(index=False):
        target = endo[endo.gene_id.eq(row.gene_id)]
        if target.empty:
            valid &= pd.isna(row.endothelial_assayed) and pd.isna(row.endothelial_TPM)
        else:
            valid &= bool(row.endothelial_assayed) and len(target) == 1
    checks["unassayed_candidates_remain_missing"] = valid
    registry = pd.read_parquet(data / "functional_source_registry.parquet")
    checks["three_sources_verified_but_not_promoted_to_truth"] = len(registry) == 3 and registry.doi_pmid_metadata_verified.all() and not registry.disease_gene_validation_approved.any()
    checks["no_rank_or_independent_accuracy_claim"] = not summary["rankings_modified"] and not summary["new_recall_or_accuracy_claim"] and summary["approved_independent_validation_records"] == 0
    complete = out / "completion_manifest.json"
    if complete.exists():
        manifest = json.loads(complete.read_text(encoding="utf-8"))
        for key in ("code_sha256", "artifact_sha256"):
            checks["completion_" + key] = all(file_hash(Path(p)) == digest for p, digest in manifest[key].items())
    result = {"all_passed": bool(all(checks.values())), "check_count": len(checks),
        "checks": {name: bool(value) for name, value in checks.items()},
        "scope": "software_provenance_and_arithmetic_not_independent_biomedical_validation"}
    if not result["all_passed"]:
        raise AssertionError({name: value for name, value in result["checks"].items() if not value})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        write_json(args.output, result)
    configure_logger().info("stage=evidence_review_verification passed=%s checks=%s", result["all_passed"], result["check_count"])


if __name__ == "__main__":
    main()
