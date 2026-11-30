"""Read-only independent arithmetic checks of the public CAD development run."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def document(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify(run_id: str) -> dict[str, Any]:
    out = ROOT / "outputs/cardio_optimization" / run_id
    data = ROOT / "data/processed/cardio_optimization" / run_id
    checks: dict[str, bool] = {}
    protocol, frozen = document(out / "protocol.json"), document(out / "prediction_freeze.json")
    checks["protocol_hash"] = digest(out / "protocol.json") == frozen["protocol_sha256"]
    checks["protocol_inputs"] = all(digest(Path(name)) == value for name, value in protocol["sha256"].items())
    checks["v1_source_unchanged"] = all(digest(Path(name)) == value for name, value in frozen["source_code"].items())
    checks["v1_prediction_artifacts"] = all(digest(ROOT / name) == value for name, value in frozen["prediction_artifacts"].items())
    checks["public_supplement_identity"] = digest(ROOT / "data/raw/cardio_optimization/cad2022_20261027/supplementary_tables.xlsx") == frozen["raw_source"]["sha256"]
    correction = document(out / "prediction_correction_v2.json")
    checks["v2_prediction_identity"] = digest(data / "hiphive_pops_scored_ties_v2.parquet") == correction["prediction_sha256"]
    checks["v2_source_identity"] = all(digest(Path(name)) == value for name, value in correction["source_code"].items())
    base = pd.read_parquet(data / "hiphive_baseline.parquet").sort_values("rank")
    new = pd.read_parquet(data / "hiphive_pops_scored_ties_v2.parquet").sort_values("rank")
    evidence = pd.read_parquet(data / "published_pops_gene_evidence.parquet")
    by_gene = dict(zip(evidence.gene_id, evidence.pops_score))
    groups = defaultdict(list)
    for row in base.loc[base.scored].itertuples(index=False):
        groups[float(row.score)].append(row.gene_id)
    expected = []
    for score in sorted(groups, reverse=True):
        expected.extend(sorted(groups[score], key=lambda gene: (gene not in by_gene, -by_gene.get(gene, 0.), int(gene))))
    expected.extend(base.loc[~base.scored, "gene_id"])
    checks["independent_exact_tie_order"] = new.gene_id.tolist() == expected
    checks["unscored_tail_preserved"] = new.loc[~new.scored, "gene_id"].tolist() == base.loc[~base.scored, "gene_id"].tolist()
    checks["primary_scores_preserved"] = np.array_equal(new.set_index("gene_id").loc[base.gene_id, "score"], base.score)
    checks["candidate_scope"] = len(new) == 65692 and set(new.gene_id) == set(base.gene_id)
    labels = pd.read_parquet(data / "ST29_positive_control_lineage.parquet")
    recorded = pd.read_parquet(out / "ranking_development_metrics.parquet").set_index("method")
    checks["all_30_positive_controls_retained"] = len(labels) == 30 and labels.gene_id.ne("").sum() == 29
    for method, column in [("hiphive", "hiphive_rank"), ("hiphive_pops_scored_ties_v2", "hiphive_pops_scored_ties_v2_rank")]:
        positions = sorted(labels[column].dropna().astype(int))
        values = {"mrr": 1. / min(positions),
            "average_precision": sum((i + 1) / rank for i, rank in enumerate(positions)) / 30,
            "auprc": sum(.5 * ((i + 1) / rank + (i / (rank - 1) if rank > 1 else 1.))
                         for i, rank in enumerate(positions)) / 30}
        values.update({f"recall_at_{k}": sum(rank <= k for rank in positions) / 30 for k in (1, 5, 10, 20, 50, 100)})
        checks[method + "_independent_metrics"] = all(np.isclose(value, recorded.loc[method, name], rtol=0., atol=1e-14) for name, value in values.items())
    controls = pd.read_parquet(data / "matched_hpo_controls.parquet")
    edges = pd.read_parquet(ROOT / "data/processed/hpo_edges.parquet")
    def closure(term: str, down: bool) -> set[str]:
        adjacent = defaultdict(list)
        for child, parent in edges[["child_hpo_id", "parent_hpo_id"]].itertuples(index=False, name=None):
            adjacent[parent if down else child].append(child if down else parent)
        queue, found = deque([term]), {term}
        while queue:
            for item in adjacent[queue.popleft()]:
                if item not in found:
                    queue.append(item); found.add(item)
        return found
    excluded = closure("HP:0001677", True) | closure("HP:0001677", False) | closure("HP:0001626", True)
    checks["100_unique_ontology_excluded_controls"] = len(controls) == 100 and controls.hpo_id.nunique() == 100 and not (set(controls.hpo_id) & excluded)
    checks["fixed_matching_calipers"] = controls.ic_distance.le(.5).all() and controls.degree_ratio.between(.5, 2.).all()
    samples = pd.read_parquet(data / "specificity_control_statistics.parquet")
    stats = pd.read_parquet(out / "module_specificity.parquet")
    checks["control_statistics_complete"] = len(samples) == 2000 and not samples.duplicated(["method", "control_hpo", "module_id"]).any()
    tails_ok = True
    for row in stats.itertuples(index=False):
        group = samples.loc[samples.method.eq(row.method) & samples.module_id.eq(row.module_id)]
        tail = (1 + sum(value >= row.target_mean_normalized_gene_signal for value in group.mean_normalized_gene_signal)) / (1 + len(group))
        tails_ok &= len(group) == 100 and np.isclose(tail, row.empirical_control_tail_fraction, atol=1e-15, rtol=0.)
    checks["independent_tail_fraction_arithmetic"] = bool(tails_ok)
    modules = pd.read_parquet(data / "control_discovered_modules.parquet")
    checks["both_solvers_discovered_modules_for_all_controls"] = len(modules.groupby(["method", "control_hpo"])) == 200
    checks["no_independent_validation_claim"] = not document(out / "ranking_development_summary.json")["independent_accuracy_improvement_established"]
    readiness = document(out / "clinical_interface/readiness.json")
    checks["no_fabricated_clinical_calibration_or_patients"] = readiness["approved_calibrations"] == 0 and readiness["patient_measurements_used"] == 0
    parent = ROOT / protocol["config"]["baseline_run"] / "contract.json"
    checks["historical_baseline_code_unchanged"] = all(digest(Path(name)) == value for name, value in document(parent)["code"].items())
    completion = out / "completion_manifest.json"
    if completion.exists():
        manifest = document(completion)
        for field in ("code_sha256", "input_raw_sha256", "artifact_sha256"):
            checks["completion_" + field] = all(digest(Path(name)) == value for name, value in manifest[field].items())
    result = {"all_passed": all(checks.values()), "checks": {key: bool(value) for key, value in checks.items()},
        "limitations": ["arithmetic and artifact checks are not independent biomedical validation",
                        "matched controls do not correct target-module postselection"]}
    if not result["all_passed"]:
        raise AssertionError(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="optimization_20261027_v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.run_id)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(text, encoding="utf-8")
    else:
        from cardio_mechanism_system.io import configure_logger
        configure_logger().info("stage=verification passed=%s checks=%s", result["all_passed"], len(result["checks"]))


if __name__ == "__main__":
    main()
