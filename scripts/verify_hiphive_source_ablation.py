"""Independently verify completed source ablations and audit score saturation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash
from cardio_mechanism_system.ranking import FrozenHiPhiveStore


def direct_metrics(genes: list[str], positives: set[str]) -> dict[str, float | int | None]:
    """Calculate reference-normalized metrics without the production evaluator."""
    if len(set(genes)) != len(genes) or not positives:
        raise ValueError("Expected unique ranked candidates and nonempty reference positives")
    positions = np.asarray([index for index, gene in enumerate(genes, 1) if gene in positives])
    count = len(positives)
    result: dict[str, float | int | None] = {
        "candidate_gene_count": len(genes), "reference_positive_count": count,
        "covered_positive_count": len(positions), "candidate_coverage": len(positions) / count,
        "best_positive_rank": int(positions[0]) if len(positions) else None,
        "mrr": 1. / positions[0] if len(positions) else 0.,
    }
    for cutoff in (1, 5, 10, 20, 500):
        found = int((positions <= cutoff).sum())
        result[f"recall_at_{cutoff}"] = found / count
        result[f"hit_at_{cutoff}"] = float(found > 0)
    precision = [(index + 1) / rank for index, rank in enumerate(positions)]
    preceding = [index / (rank - 1) if rank > 1 else 1. for index, rank in enumerate(positions)]
    result["average_precision"] = sum(precision) / count
    result["auprc"] = sum((left + right) / 2 for left, right in zip(precision, preceding, strict=True)) / count
    return result


def score_diagnostics(
    genes: list[str], scores: np.ndarray, scored: np.ndarray, ranks: np.ndarray,
) -> dict[str, float | int | None]:
    """Check numeric-ID tie policy and describe ties without using any labels."""
    values, available, actual = np.asarray(scores), np.asarray(scored), np.asarray(ranks)
    if (
        len(set(genes)) != len(genes) or values.shape != (len(genes),)
        or available.shape != values.shape or actual.shape != values.shape
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid score dimensions or candidates")
    expected_order = sorted(
        range(len(genes)), key=lambda index: (
            not bool(available[index]), -float(values[index]), int(genes[index]),
        ),
    )
    expected_ranks = np.empty(len(genes), dtype=int)
    expected_ranks[expected_order] = np.arange(1, len(genes) + 1)
    if not np.array_equal(actual, expected_ranks):
        raise ValueError("Stored rank differs from descending score and numeric-ID tie policy")
    top = float(values[expected_order[0]]) if len(genes) else None
    return {
        "candidate_count": len(genes), "scored_count": int(available.sum()),
        "unscored_count": int((~available).sum()), "top_score": top,
        "top_score_tie_count": int(((values == top) & available).sum()) if available.any() else 0,
        "score_exactly_one_count": int(((values == 1.) & available).sum()),
        "positive_score_count": int(((values > 0.) & available).sum()),
        "distinct_scored_scores": int(len(np.unique(values[available]))),
    }


def _assert_value(actual: Any, expected: Any, context: str) -> None:
    if pd.isna(actual) and pd.isna(expected):
        return
    if pd.isna(actual) or pd.isna(expected) or not np.isclose(actual, expected, rtol=0, atol=1e-12):
        raise ValueError(f"Independent metric mismatch: {context}: {actual} != {expected}")


def verify(ablation: Path, benchmark: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Verify every query, score, reference metric, absolute summary and delta."""
    manifest = json.loads((ablation / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "complete" or manifest.get("strict_discovery_allowed") is not False
        or manifest.get("source_selection_on_test") is not False
        or set(manifest.get("reproduced_reference_methods", [])) != {"hiphive", "rwr"}
    ):
        raise ValueError("Source ablation is incomplete or its evaluation boundary is invalid")
    for filename, expected in manifest["output_sha256"].items():
        if file_hash(ablation / filename) != expected:
            raise ValueError(f"Evaluation output checksum mismatch: {filename}")
    specification = ablation.parent / "source_specification.yaml"
    if file_hash(specification) != manifest["specification_sha256"]:
        raise ValueError("Source specification checksum mismatch")
    sources = yaml.safe_load(specification.read_text(encoding="utf-8"))["sources"]
    if set(sources) != {"all", "human_only", "no_human", "no_ppi"}:
        raise ValueError("All four prespecified sources must be present")
    stores = {}
    for name, settings in sources.items():
        folder = Path(settings["store"])
        ready = next(row for row in manifest["sources"] if row["source"] == name)
        if any(file_hash(folder / filename) != ready[key] for filename, key in (
            ("manifest.json", "manifest_sha256"), ("scores.parquet", "scores_sha256"),
        )):
            raise ValueError(f"Source store changed: {name}")
        stores[name] = FrozenHiPhiveStore(folder, expected_params=settings["prioritiser_params"])
        if name != "all":
            counts = json.loads((folder / "preparation_counts.json").read_text(encoding="utf-8"))
            if (
                counts["labels_used"] is not False or counts["old_store_reused_queries"] != 0
                or counts["recomputed_queries"] != manifest["completed_test_diseases"]
            ):
                raise ValueError(f"Source was not independently recomputed for every query: {name}")
    contract = json.loads((benchmark / "contract.json").read_text(encoding="utf-8"))
    if contract["sha256"] != manifest["benchmark_contract_sha256"]:
        raise ValueError("Reference benchmark contract differs")
    for filename, expected in contract["contract"]["input_sha256"].items():
        if file_hash(Path(filename)) != expected:
            raise ValueError(f"Reference input changed: {filename}")
    label_path = next(
        Path(filename) for filename in contract["contract"]["input_sha256"]
        if Path(filename).name == "cardiovascular_disease_genes.parquet"
    )
    labels = pd.read_parquet(label_path, columns=["disease_id", "gene_id"])
    known = {str(disease): set(group.gene_id.astype(str)) for disease, group in labels.groupby("disease_id")}
    metrics = pd.read_parquet(ablation / "disease_metrics.parquet")
    if metrics.duplicated(["fold", "disease_id", "method"]).any():
        raise ValueError("Duplicated metric rows")
    expected_methods = {"rwr", *(f"hiphive_source_{name}" for name in sources)}
    if set(metrics.method) != expected_methods:
        raise ValueError("Unexpected methods")
    reference_manifest = json.loads((benchmark / "manifest.json").read_text(encoding="utf-8"))
    reference_path = benchmark / "disease_metrics.parquet"
    if file_hash(reference_path) != reference_manifest["output_sha256"]["disease_metrics.parquet"]:
        raise ValueError("Reference metrics changed")
    reference = pd.read_parquet(reference_path)
    cohort = reference.loc[reference.method.eq("rwr"), ["fold", "disease_id", "disease_family_id"]]
    if len(cohort) != manifest["completed_test_diseases"] or cohort.disease_id.duplicated().any():
        raise ValueError("Incomplete or duplicated reference cohort")
    diagnostics, metric_checks = [], 0
    for case in cohort.itertuples(index=False):
        relative = Path(f"fold_{case.fold}/test") / case.disease_id.replace(":", "_")
        folder, original = ablation / relative, benchmark / relative
        freeze = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
        if freeze["labels_used"] is not False or file_hash(folder / "predictions.parquet") != freeze["sha256"]:
            raise ValueError("Prediction freeze or checksum differs")
        if file_hash(original / "predictions.parquet") != freeze["reference_prediction_sha256"]:
            raise ValueError("Original predictions changed")
        pd.testing.assert_frame_equal(
            pd.read_parquet(folder / "query_phenotypes.parquet"),
            pd.read_parquet(original / "query_phenotypes.parquet"),
        )
        query_hpo = tuple(sorted(
            pd.read_parquet(folder / "query_phenotypes.parquet").hpo_id.astype(str).unique(),
        ))
        wide = pd.read_parquet(folder / "predictions.parquet")
        base = pd.read_parquet(original / "predictions.parquet")
        pd.testing.assert_frame_equal(wide[["gene_id", "rwr_rank", "rwr_score"]], base[["gene_id", "rwr_rank", "rwr_score"]])
        genes = wide.gene_id.astype(str).tolist()
        for name, store in stores.items():
            if genes != store.manifest["gene_ids"]:
                raise ValueError("Candidate order differs from source store")
            row = store.table.loc[case.disease_id]
            if tuple(row.hpo_ids) != query_hpo:
                raise ValueError("HPO query differs from source store")
            method = f"hiphive_source_{name}"
            if (
                not np.array_equal(row.hiphive_scores, wide[f"{method}_score"])
                or not np.array_equal(row.scored, wide[f"{method}_scored"])
            ):
                raise ValueError("Evaluation scores differ from independently frozen store")
        for method in sorted(expected_methods):
            detail = score_diagnostics(
                genes, wide[f"{method}_score"].to_numpy(), wide[f"{method}_scored"].to_numpy(),
                wide[f"{method}_rank"].to_numpy(),
            )
            diagnostics.append({"fold": int(case.fold), "disease_id": case.disease_id, "method": method, **detail})
            ordered = wide.sort_values(f"{method}_rank").gene_id.astype(str).tolist()
            actual = direct_metrics(ordered, known[case.disease_id])
            saved = metrics.loc[
                metrics.fold.eq(case.fold) & metrics.disease_id.eq(case.disease_id) & metrics.method.eq(method)
            ]
            if len(saved) != 1 or str(saved.iloc[0].disease_family_id) != case.disease_family_id:
                raise ValueError("Metric row or family membership differs")
            for key, value in actual.items():
                _assert_value(value, saved.iloc[0][key], f"{case.disease_id}/{method}/{key}")
                metric_checks += 1
            if method in {"rwr", "hiphive_source_all"}:
                old_method = "rwr" if method == "rwr" else "hiphive"
                old = reference.loc[reference.disease_id.eq(case.disease_id) & reference.method.eq(old_method)].iloc[0]
                for key in actual:
                    if key in old:
                        _assert_value(saved.iloc[0][key], old[key], f"reference/{case.disease_id}/{method}/{key}")
    if len(metrics) != len(cohort) * len(expected_methods):
        raise ValueError("Extra metric rows")
    summary = pd.read_parquet(ablation / "summary.parquet")
    for row in summary.itertuples(index=False):
        selected = metrics.loc[metrics.method.eq(row.method)]
        if row.scope != "overall":
            selected = selected.loc[selected.fold.eq(int(row.scope.removeprefix("fold_")))]
        values = selected[row.metric].dropna().to_numpy(dtype=float)
        estimate = np.median(values) if row.metric == "best_positive_rank" else values.mean()
        _assert_value(estimate, row.estimate, f"summary/{row.scope}/{row.method}/{row.metric}")
        if row.metric_disease_count != len(values) or row.disease_count != len(selected):
            raise ValueError("Summary denominator mismatch")
    deltas = pd.read_parquet(ablation / "paired_deltas.parquet")
    for row in deltas.itertuples(index=False):
        selected = metrics if row.scope == "overall" else metrics.loc[metrics.fold.eq(int(row.scope.removeprefix("fold_")))]
        paired = selected.pivot(index="disease_id", columns="method", values=row.metric)
        _assert_value((paired[row.method] - paired[row.reference]).mean(), row.delta, "paired delta")
    diagnostic_table = pd.DataFrame(diagnostics)
    result = {
        "status": "complete", "disease_count": len(cohort), "method_count": len(expected_methods),
        "independent_metric_value_checks": metric_checks,
        "all_queries_and_candidates_identical": True, "score_order_and_ties_verified": True,
        "new_sources_fully_recomputed": True, "source_selection_on_test": False,
        "strict_discovery_allowed": False, "protocol": "knowledge_assisted",
        "ablation_manifest_sha256": file_hash(ablation / "manifest.json"),
        "score_diagnostics": diagnostic_table.groupby("method", sort=True).apply(
            lambda group: pd.Series({
                "queries_top_score_one": int(group.top_score.eq(1.).sum()),
                "queries_with_top_ties": int(group.top_score_tie_count.gt(1).sum()),
                "maximum_top_score_tie_count": int(group.top_score_tie_count.max()),
                "queries_all_zero": int(group.positive_score_count.eq(0).sum()),
            }),
            include_groups=False,
        ).to_dict(orient="index"),
    }
    return result, diagnostic_table


def main() -> None:
    """Save immutable diagnostic and verification artifacts beside completed results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    args = parser.parse_args()
    result, diagnostics = verify(args.ablation_dir.resolve(), args.benchmark_dir.resolve())
    path = args.ablation_dir / "score_diagnostics.parquet"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(path), diagnostics)
    else:
        diagnostics.to_parquet(path, index=False)
    result["score_diagnostics_sha256"] = file_hash(path)
    report = args.ablation_dir / "independent_verification.json"
    if report.exists():
        if json.loads(report.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing independent verification differs; refusing overwrite")
    else:
        with report.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True, indent=2)
            stream.write("\n")
    configure_logger().info("stage=independent_source_verification_complete output=%s", report)


if __name__ == "__main__":
    main()
