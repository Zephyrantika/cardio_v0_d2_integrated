"""Diagnose frozen background-scope predictions without training or modifying graphs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import runpy
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.evaluation.failure_diagnostics import (
    EvidenceIndex, diagnose_query, paired_diseases, retain_reference_pairs,
)
from phenotype_network_v0.models.rwr import build_seed_matrix
from cardio_mechanism_system.io import configure_logger

ROOT = Path(__file__).resolve().parents[1]
SCOPE = runpy.run_path(str(ROOT / "scripts/run_background_scope_comparison.py"))
ARMS = ("cohort_only", "all_disease")


def destination(root: Path, run_id: str) -> Path:
    """Limit all writes to a new independent diagnostic run."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe diagnostic run ID")
    path = root.resolve() / "outputs/background_scope_diagnostics" / run_id
    if path.exists():
        raise FileExistsError("Diagnostic destination exists; use a new run ID")
    return path


def code_identity() -> dict[str, Any]:
    """Freeze this analysis and reused metric/seed implementations."""
    return {
        name: source_fingerprint(ROOT / name) for name in (
            "scripts/diagnose_background_scope_failures.py",
            "src/phenotype_network_v0/evaluation/failure_diagnostics.py",
            "src/phenotype_network_v0/evaluation/ranking_metrics.py",
            "src/phenotype_network_v0/models/rwr.py",
        )
    }


def verify_source(settings: dict[str, Any], source_run: str) -> dict[str, Any]:
    """Rebuild/check the frozen source first, before parsing evaluation labels."""
    _, _, output = SCOPE["roots"](settings, source_run)
    manifest = SCOPE["read_json"](output / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Source experiment incomplete")
    SCOPE["check_artifacts"](output, manifest["artifacts"])
    checked = SCOPE["verify_predictions"](settings, source_run)
    if checked["status"] != "passed":
        raise ValueError("Source verification failed")
    return checked


def aggregate(frame: pd.DataFrame) -> dict[str, Any]:
    """Preserve macro metrics and disjoint disease/relationship cross-tabulations."""
    return {
        "diseases": len(frame),
        **{key: float(frame[key].mean()) for key in ("mrr", "hit_at_20", "hit_at_500", "recall_at_500")},
        "first_positive_bands": {str(k): int(v) for k, v in frame.first_positive_band.value_counts().items()},
        "failure_stages": {str(k): int(v) for k, v in frame.failure_stage.value_counts().items()},
        "no_annotated_candidate_positive": int((frame.candidate_positives.gt(0) & frame.annotated_positives.eq(0)).sum()),
        "no_exact_query_positive": int((frame.candidate_positives.gt(0) & frame.exact_query_positives.eq(0)).sum()),
        "no_seed_reachable_positive": int((frame.candidate_positives.gt(0) & frame.reachable_positives.eq(0)).sum()),
    }


def analyze(
    settings: dict[str, Any], source_run: str, run_id: str, logger: logging.Logger,
) -> Path:
    """Produce auditable post-hoc tables from one complete frozen matched experiment."""
    root = settings["data_root"]
    output = destination(root, run_id)
    _, source_graphs, source_out = SCOPE["roots"](settings, source_run)
    verified = verify_source(settings, source_run)
    paths = SCOPE["inputs"](settings)
    initial_code = code_identity()
    parent_contract = SCOPE["assert_contract"](settings, source_run)
    frozen_source_manifest = source_fingerprint(source_out / "manifest.json")
    graph_files = {
        p.relative_to(root).as_posix(): source_fingerprint(p)
        for fold in range(settings["fold_count"]) for arm in ARMS
        for name in ("node_map.parquet", "transition_matrix.npz",
                     "A_hpo_gene.npz", "A_gene_gene.npz", "A_gene_pathway.npz")
        for p in [source_graphs / f"fold_{fold}" / arm / name]
    }
    output.mkdir(parents=True)
    SCOPE["write_json"](output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_run": source_run,
        "source_manifest": frozen_source_manifest, "source_contract": parent_contract,
        "graph_inputs": graph_files,
        "code": initial_code, "policy": {
            "posthoc_development_diagnosis": True, "no_training_or_parameter_selection": True,
            "source_verified_before_label_parse": True, "external_validation_read": False,
            "case_labels_read": False, "default_system_modified": False,
            "active_query": "exact_positive_weight_seeds_from_frozen_build_seed_matrix",
            "reachability": "directed_positive_transition_topology_not_score_or_biological_evidence",
            "one_step_seed_mass": "T_transpose_times_seed_before_restart_scaling_not_final_contribution",
            "failure_stage_precedence": [
                "outside_candidates", "top20_hit", "no_seed_reachable_positive",
                "no_annotated_positive", "annotated_outside_top500", "annotated_rank21_to500",
            ],
        },
    })
    assignments = pd.read_parquet(paths["assignments"])
    queries = pd.read_parquet(paths["queries"])
    source_metrics = pd.read_parquet(source_out / "per_disease_metrics.parquet")
    diseases = set(source_metrics.disease_id)
    query_rows = queries.assign(source_row=np.arange(len(queries)))
    selected = query_rows.loc[query_rows.disease_id.isin(diseases)].sort_values(
        ["disease_id", "hpo_id", "frequency_weight", "source_row"],
        ascending=[True, True, False, True], kind="stable",
    )
    duplicate_query = selected.duplicated(["disease_id", "hpo_id"])
    query_audit = pd.concat([
        query_rows.loc[~query_rows.disease_id.isin(diseases)].assign(reason="outside_evaluation_diseases"),
        selected.loc[duplicate_query].assign(reason="duplicate_query_hpo_keep_max_frequency"),
    ], ignore_index=True)
    query_audit.to_parquet(output / "query_audit.parquet", index=False)
    query_qc = {
        "input_records": len(queries), "output_records": int((~duplicate_query).sum()),
        "removed_records": len(query_audit), "unresolved_identifiers": 0,
        "zero_seed_weight_hpos": "retained_in_query_seed_trace_not_dropped",
    }
    if query_qc["input_records"] != query_qc["output_records"] + query_qc["removed_records"]:
        raise ValueError("Query source row accounting mismatch")
    logger.info("source_verified=true parsing_development_labels_for_posthoc_diagnosis=true")
    labels, reference_audit, label_qc = retain_reference_pairs(
        pd.read_parquet(paths["labels_evaluation_only"]), diseases,
    )
    labels.to_parquet(output / "reference_pairs.parquet", index=False)
    reference_audit.to_parquet(output / "reference_audit.parquet", index=False)
    known = {d: set(f.gene_id.astype(str)) for d, f in labels.groupby("disease_id")}
    gene_names = labels.groupby("gene_id").gene_symbol.first().to_dict() if "gene_symbol" in labels else {}
    names = labels.groupby("disease_id").disease_name.first().to_dict() if "disease_name" in labels else {}
    disease_tables, positive_tables, seed_tables, qc_rows = [], [], [], []
    for fold in range(settings["fold_count"]):
        key = f"fold_{fold}"
        test = tuple(sorted(paths[f"{key}_test"].read_text().split()))
        ic = pd.read_parquet(paths[f"{key}_ic"])
        for arm in ARMS:
            logger.info("diagnosing fold=%d arm=%s n=%d", fold, arm, len(test))
            graph = source_graphs / key / arm
            nodes = pd.read_parquet(graph / "node_map.parquet")
            seeds, seed_qc = build_seed_matrix(test, queries, ic, nodes)
            index = EvidenceIndex(nodes, load_npz(graph / "transition_matrix.npz"), **{
                name: load_npz(graph / f"A_{name}.npz")
                for name in ("hpo_gene", "gene_gene", "gene_pathway")
            })
            ranks = pd.read_parquet(source_out / key / arm / "benchmark_rankings.parquet")
            if set(ranks.disease_id) != set(test):
                raise ValueError("Prediction/query set mismatch")
            groups = {d: f for d, f in ranks.groupby("disease_id", sort=False)}
            rows, positive_rows = [], []
            for col, disease in enumerate(test):
                features, seed_features = index.query(seeds[:, col])
                row, detail = diagnose_query(groups[disease], known[disease], features, seed_features)
                expected = source_metrics.loc[
                    source_metrics.disease_id.eq(disease) & source_metrics.arm.eq(arm)
                    & source_metrics.fold.eq(fold)
                ].iloc[0]
                for metric in ("mrr", "hit_at_20", "recall_at_500"):
                    if not np.isclose(row[metric], expected[metric], atol=1e-14, rtol=0):
                        raise ValueError(f"Recomputed source metric differs: {metric}")
                rows.append({"disease_id": disease, "disease_name": names.get(disease, ""),
                             "fold": fold, "arm": arm, **row})
                detail = detail.assign(disease_id=disease, fold=fold, arm=arm)
                detail["gene_symbol"] = detail.gene_id.map(gene_names).fillna("")
                positive_rows.append(detail)
                selected = queries.loc[queries.disease_id.eq(disease)].groupby("hpo_id").size()
                for n in nodes.loc[nodes.node_type.eq("phenotype")].itertuples(index=False):
                    if str(n.node_id) in selected.index:
                        seed_tables.append({
                            "fold": fold, "arm": arm, "disease_id": disease, "hpo_id": n.node_id,
                            "source_records": int(selected.loc[n.node_id]),
                            "seed_weight": float(seeds[n.node_index, col]),
                            "active_seed": bool(seeds[n.node_index, col] > 0),
                        })
            disease_tables.append(pd.DataFrame(rows))
            positive_tables.append(pd.concat(positive_rows, ignore_index=True))
            qc_rows.append({
                "fold": fold, "arm": arm, "input_predictions": len(ranks),
                "output_disease_rows": len(rows), "output_positive_rows": sum(map(len, positive_rows)),
                "nonreference_candidate_rows_summarized_not_labelled_negative": len(ranks) - sum(
                    len(known[d].intersection(index.gene_ids)) for d in test
                ),
                "removed_records": 0, "unresolved_identifiers": 0, "seed_qc": seed_qc,
            })
    disease_frame = pd.concat(disease_tables, ignore_index=True).merge(
        assignments[["disease_id", "disease_family_id"]], on="disease_id", validate="m:1",
    )
    positive_frame = pd.concat(positive_tables, ignore_index=True)
    positive_keys = ["disease_id", "fold", "gene_id"]
    paired_positive = positive_frame.loc[positive_frame.arm.eq("cohort_only")].drop(columns="arm").merge(
        positive_frame.loc[positive_frame.arm.eq("all_disease")].drop(columns="arm"),
        on=positive_keys, suffixes=("_cohort", "_all"), validate="1:1", how="outer", indicator=True,
    )
    if not paired_positive["_merge"].eq("both").all():
        raise ValueError("Reference positive pairs changed between arms")
    paired_positive = paired_positive.drop(columns="_merge")
    paired_positive["rank_delta"] = paired_positive["rank_all"] - paired_positive["rank_cohort"]
    paired = paired_diseases(disease_frame)
    if len(disease_frame) != 2 * len(diseases) or len(positive_frame) != 2 * len(labels):
        raise ValueError("Diagnostic row accounting mismatch")
    lower = paired.loc[paired.direction.eq("lower")]
    summary = {
        "source_run": source_run, "verification": verified,
        "absolute": {arm: aggregate(disease_frame.loc[disease_frame.arm.eq(arm)]) for arm in ARMS},
        "regressions": {
            "higher_mrr": int(paired.direction.eq("higher").sum()), "lower_mrr": len(lower),
            "equal_mrr": int(paired.direction.eq("equal").sum()),
            "lower_with_annotation_gain": int(lower.annotation_gain.gt(0).sum()),
            "lower_with_exact_query_gain": int(lower.exact_query_gain.gt(0).sum()),
            "lower_with_no_annotated_positive_after": int(lower.annotated_positives_all.eq(0).sum()),
            "lower_with_positive_one_step_mass_decrease": int(lower.positive_one_step_mass_delta.lt(0).sum()),
            "lower_with_positive_final_score_mass_decrease": int(lower.positive_final_score_mass_delta.lt(0).sum()),
        },
        "reference_counts": label_qc, "query_counts": query_qc, "transformation_counts": qc_rows,
        "limitations": [
            "Post-hoc repeatedly used development folds; not independent validation.",
            "Annotation absence is not absence of all evidence; network propagation can still reach a gene.",
            "Exact query overlap is not semantic similarity; other HPO annotations may be relevant.",
            "Reachability and positive score are not accurate rank, evidence quality or causality.",
            "Mass/rank changes are descriptive, not causal attribution to edge dilution.",
            "Top500 oracle ceiling assumes perfect reranking with reference labels and is not a model result.",
        ],
    }
    tables = {
        "disease_diagnostics": disease_frame, "positive_diagnostics": positive_frame,
        "paired_diseases": paired, "paired_positives": paired_positive, "regressions": lower,
        "query_seed_trace": pd.DataFrame(seed_tables),
        "rank_evidence_crosstab": positive_frame.groupby(
            ["arm", "rank_band", "evidence_layer"], dropna=False,
        ).size().rename("reference_relations").reset_index(),
        "disease_evidence_crosstab": disease_frame.assign(
            annotation_layer=np.select(
                [disease_frame.candidate_positives.eq(0), disease_frame.annotated_positives.eq(0)],
                ["outside_candidates", "no_annotated_positive"], default="some_annotated_positive",
            ),
        ).groupby(["arm", "first_positive_band", "annotation_layer"]).size().rename("diseases").reset_index(),
    }
    for name, frame in tables.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
    SCOPE["write_json"](output / "summary.json", summary)
    lines = ["# Frozen background-scope failure diagnosis", "",
             "Post-hoc development diagnosis only; default system unchanged.", "",
             "| First positive band | Cohort only | All disease |", "|---|---:|---:|"]
    for band in ("1-20", "21-100", "101-500", "501-1000", ">1000", "outside_candidates"):
        lines.append(f"| {band} | " + " | ".join(
            str(summary["absolute"][arm]["first_positive_bands"].get(band, 0)) for arm in ARMS
        ) + " |")
    lines += ["", "## Regressions", "", "```json",
              json.dumps(summary["regressions"], indent=2), "```", "",
              *[f"- {s}" for s in summary["limitations"]], ""]
    with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    # Detect changes during analysis; never edit/repair old manifests.
    SCOPE["assert_contract"](settings, source_run)
    SCOPE["check_artifacts"](root, graph_files)
    if source_fingerprint(source_out / "manifest.json") != frozen_source_manifest or code_identity() != initial_code:
        raise ValueError("Source manifest or analysis code drifted during diagnosis")
    SCOPE["write_json"](output / "manifest.json", {
        "status": "complete",
        "artifacts": {p.relative_to(output).as_posix(): source_fingerprint(p)
                      for p in sorted(output.rglob("*")) if p.is_file()},
    })
    logger.info("diagnosis_complete output=%s regressions=%s", output, summary["regressions"])
    return output


def verify(settings: dict[str, Any], source_run: str, run_id: str) -> dict[str, Any]:
    """Check all diagnostic digests and their immutable source/code identity."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe diagnostic run ID")
    output = settings["data_root"] / "outputs/background_scope_diagnostics" / run_id
    manifest = SCOPE["read_json"](output / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Diagnostic run incomplete")
    SCOPE["check_artifacts"](output, manifest["artifacts"])
    contract = SCOPE["read_json"](output / "contract.json")
    source = SCOPE["roots"](settings, source_run)[2]
    if (contract["source_run"] != source_run or contract["code"] != code_identity()
            or contract["source_manifest"] != source_fingerprint(source / "manifest.json")
            or contract["source_contract"] != SCOPE["assert_contract"](settings, source_run)):
        raise ValueError("Diagnostic source/code drift")
    SCOPE["check_artifacts"](source, SCOPE["read_json"](source / "manifest.json")["artifacts"])
    SCOPE["check_artifacts"](settings["data_root"], contract["graph_inputs"])
    return {"status": "passed", "source_run": source_run, "run_id": run_id}


def main() -> None:
    """Expose portable, isolated post-hoc analysis and read-only digest verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--source-run", default="scope_20261022_final")
    parser.add_argument("--parent-run", default="clingen_rwr_20261020")
    parser.add_argument("--trace-run", default="coronary_trace_20261022_final")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    settings = SCOPE["configuration"](args.data_root, args.parent_run, args.trace_run)
    logger = configure_logger()
    if args.verify:
        logger.info("diagnostic_verification=%s", verify(settings, args.source_run, args.run_id))
    else:
        analyze(settings, args.source_run, args.run_id, logger)


if __name__ == "__main__":
    main()
