"""Read-only independent recomputation of ranking-diagnostic metrics and hashes."""

from __future__ import annotations

import argparse
import json
import re
import runpy
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging


def verify(config: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Check hashes and recompute metrics without using the production evaluator."""
    script = Path(__file__).with_name("run_ranking_diagnostics.py")
    functions = runpy.run_path(str(script))
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Only complete experiments can be verified")
    inputs = functions["source_inputs"](config)
    for name, path in inputs.items():
        if source_fingerprint(path) != manifest["contract"]["inputs"][name]:
            raise ValueError(f"Changed input: {name}")
    for name, fingerprint in manifest["contract"]["code"].items():
        if source_fingerprint(Path(config["project_root"]) / name) != fingerprint:
            raise ValueError(f"Changed code: {name}")
    for name, fingerprint in manifest["outputs"].items():
        if source_fingerprint(directory / name) != fingerprint:
            raise ValueError(f"Changed output: {name}")
    saved = pd.read_parquet(directory / "per_disease_metrics.parquet").set_index(["method", "disease_id"])
    positive_saved = pd.read_parquet(directory / "positive_gene_diagnostics.parquet").set_index(
        ["method", "disease_id", "gene_id"],
    )
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(d): set(g.gene_id) for d, g in labels.groupby("disease_id")}
    summary = json.loads((directory / "comparison.json").read_text())["absolute_metrics"]
    query_source = pd.read_parquet(inputs["queries"])
    nodes = pd.read_parquet(inputs["hpo_edges"])
    parents = {str(t): set(g.parent_hpo_id) for t, g in nodes.groupby("child_hpo_id")}

    @lru_cache(None)
    def ancestors(term: str) -> frozenset[str]:
        seen, pending = {term}, [term]
        while pending:
            for parent in parents.get(pending.pop(), set()):
                if parent not in seen:
                    seen.add(parent)
                    pending.append(parent)
        return frozenset(seen)

    checked, positive_checks, semantic_checks, audit_removed = 0, 0, 0, 0
    new_qcs = []
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        expected = set(inputs[f"{key}_test_diseases.txt"].read_text().split())
        fold_data = Path(config["background_expansion"]["data_dir"]) / key
        profiles = pd.read_parquet(fold_data / "expanded/phenotype_gene_edges.parquet")
        profiles = profiles.loc[profiles.weight.gt(0)]
        gene_terms = {str(gene): set(g.hpo_id) for gene, g in profiles.groupby("gene_id")}
        sample_genes = sorted(gene_terms, key=int)[::1000]
        sample_queries = sorted(expected)[:2]
        ic = pd.read_parquet(fold_data / "train_hpo_ic.parquet").set_index("hpo_id").ic.to_dict()

        def resnik(a: str, b: str) -> float:
            return max((float(ic[t]) for t in ancestors(a) & ancestors(b)), default=0.)

        query_rows = query_source.loc[query_source.disease_id.isin(expected)]
        zero_count = int(query_rows.frequency_weight.le(0).sum())
        duplicate_count = int(query_rows.loc[query_rows.frequency_weight.gt(0)].duplicated(
            ["disease_id", "hpo_id"],
        ).sum())
        audit = pd.read_parquet(directory / key / "semantic_query_audit.parquet")
        if len(audit) != zero_count + duplicate_count or audit.source_processed_row.duplicated().any():
            raise ValueError("Query removal audit mismatch")
        if int(audit.reason.eq("duplicate_query_hpo_keep_max_frequency").sum()) != duplicate_count:
            raise ValueError("Query duplicate audit mismatch")
        audit_removed += len(audit)
        for method in functions["METHODS"]:
            if method in functions["BASELINES"]:
                path = inputs[f"{key}_{method}_rankings"]
            else:
                path = directory / key / method / "rankings.parquet"
                qc = json.loads((path.parent / "qc.json").read_text())
                new_qcs.append(qc)
            ranking = pd.read_parquet(path)
            score_column = "score" if "score" in ranking else "raw_rwr_score"
            if set(ranking.disease_id) != expected:
                raise ValueError("Unexpected query set")
            for disease, group in ranking.groupby("disease_id"):
                reference = known[disease]
                positions = group.loc[group.gene_id.isin(reference), "rank"]
                actual = saved.loc[(method, disease)]
                independent = {"mrr": 1. / int(positions.min()) if len(positions) else 0.}
                for k in (10, 20, 100, 500, 1000):
                    independent[f"recall_at_{k}"] = float((positions <= k).sum()) / len(reference)
                    independent[f"hit_at_{k}"] = float(bool(len(positions) and positions.min() <= k))
                for metric, value in independent.items():
                    if not np.isclose(actual[metric], value, atol=1e-12, rtol=0):
                        raise ValueError(f"Metric mismatch: {method} {disease} {metric}")
                    checked += 1
                lookup = group.set_index("gene_id")
                for gene in reference:
                    rank = lookup.loc[gene, "rank"] if gene in lookup.index else np.nan
                    recorded = positive_saved.loc[(method, disease, gene), "rank"]
                    if not ((pd.isna(recorded) and pd.isna(rank)) or recorded == rank):
                        raise ValueError("Positive gene rank mismatch")
                    positive_checks += 1
                if method in ("semantic_bma", "semantic_query_weighted") and disease in sample_queries:
                    query = query_rows.loc[
                        query_rows.disease_id.eq(disease) & query_rows.frequency_weight.gt(0)
                    ].groupby("hpo_id").frequency_weight.max()
                    weights = {term: float(frequency * ic[term]) for term, frequency in query.items()}
                    total = sum(weights.values())
                    weights = {term: weight / total if total else 1 / len(query) for term, weight in weights.items()}
                    for gene in sample_genes:
                        annotations = gene_terms[gene]
                        forward = {q: max(resnik(q, a) for a in annotations) for q in query.index}
                        if method == "semantic_bma":
                            reverse = [max(resnik(a, q) for q in query.index) for a in annotations]
                            expected_score = .5 * (sum(forward.values()) / len(query) +
                                                    sum(reverse) / len(reverse))
                        else:
                            expected_score = sum(weights[q] * value for q, value in forward.items())
                        if not np.isclose(
                            lookup.loc[gene, score_column], expected_score, atol=1e-12, rtol=0,
                        ):
                            raise ValueError("Independent semantic score mismatch")
                        semantic_checks += 1
    for method in functions["METHODS"]:
        group = saved.loc[method]
        for metric in functions["METRICS"]:
            if not np.isclose(group[metric].mean(), summary[method][metric], atol=1e-12, rtol=0):
                raise ValueError("Summary mismatch")
            checked += 1
        if float(group.best_positive_rank.median()) != summary[method]["median_first_positive_rank"]:
            raise ValueError("Median mismatch")
    rwr_qcs = [qc for qc in new_qcs if qc["method"].startswith("rwr_")]
    return {
        "status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "run": directory.name, "run_contract_hash": manifest["contract_hash"],
        "input_files_checked": len(inputs), "output_files_checked": len(manifest["outputs"]),
        "code_files_checked": len(manifest["contract"]["code"]),
        "metric_values_checked": checked, "positive_rank_values_checked": positive_checks,
        "independent_real_semantic_scores_checked": semantic_checks,
        "query_removal_audit_rows_checked": audit_removed,
        "new_rwr_runs": len(rwr_qcs), "all_new_rwr_converged": all(qc["converged"] for qc in rwr_qcs),
        "all_new_runs_no_embargoed_contributors": all(qc["no_embargoed_contributors"] for qc in new_qcs),
        "verifier": source_fingerprint(Path(__file__)),
    }


def main() -> None:
    """Write a separate verification record without modifying the completed run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/ranking_diagnostics.yaml")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("Invalid run-id")
    config = load_config(args.config)
    root = Path(config["ranking_diagnostics"]["outputs_dir"])
    result = verify(config, root / args.run_id)
    output = root / f"{args.run_id}_verification.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    configure_logging(logger_name=__name__).info("Independent verification passed: %s", output)


if __name__ == "__main__":
    main()
