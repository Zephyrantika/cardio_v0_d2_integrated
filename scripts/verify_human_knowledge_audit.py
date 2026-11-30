"""Independently verify human-source accounting, strict provenance and metrics."""

from __future__ import annotations

import argparse
import json
import re
import runpy
import hashlib
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import _read_source, source_fingerprint
from phenotype_network_v0.data.disease_benchmark import parse_frequency
from phenotype_network_v0.logging_utils import configure_logging

METHODS = ("expanded_rwr", "merged_gene_bma", "disease_bma_max")
CUTOFFS = (10, 20, 100, 500, 1000)


def check_ranking(
    ranking: pd.DataFrame, expected: set[str], candidates: set[str],
    known: dict[str, set[str]],
) -> pd.DataFrame:
    """Recompute per-disease ranks/metrics without importing the reporting engine."""
    if set(ranking.disease_id) != expected:
        raise ValueError("Unexpected ranking query set")
    score = "score" if "score" in ranking else "raw_rwr_score"
    rows = []
    for disease, group in ranking.groupby("disease_id"):
        if (len(group) != len(candidates) or set(group.gene_id) != candidates
                or group.gene_id.duplicated().any()):
            raise ValueError("Invalid full candidate universe")
        ordered = group.sort_values("rank")
        values = ordered[score].to_numpy()
        if (not np.array_equal(ordered["rank"], np.arange(1, len(candidates) + 1))
                or not np.isfinite(values).all() or (np.diff(values) > 0).any()):
            raise ValueError("Invalid ranking order or scores")
        gene_numbers = ordered.gene_id.to_numpy().astype(np.int64)
        if np.any((np.diff(values) == 0) & (np.diff(gene_numbers) <= 0)):
            raise ValueError("Numeric Gene ID tie order changed")
        reference = known[str(disease)]
        ranks = ordered.loc[ordered.gene_id.isin(reference), "rank"].to_numpy()
        first = int(ranks.min()) if len(ranks) else None
        row = {
            "disease_id": str(disease), "mrr": 1. / first if first else 0.,
            "best_positive_rank": first, "reference_positives": len(reference),
            "candidate_positives": len(ranks),
            "positive_score_candidates": int((values > 0).sum()),
        }
        for cutoff in CUTOFFS:
            row[f"recall_at_{cutoff}"] = float((ranks <= cutoff).sum() / len(reference))
            row[f"hit_at_{cutoff}"] = float(first is not None and first <= cutoff)
        rows.append(row)
    return pd.DataFrame(rows)


def verify(config: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Verify frozen files and explicitly recompute sampled disease/gene BMA."""
    helpers = runpy.run_path(str(Path(__file__).with_name("run_ranking_diagnostics.py")))
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Only complete runs can be verified")
    effective = json.loads(json.dumps(config, default=str))
    config_hash = hashlib.sha256(json.dumps(
        effective, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    if config_hash != manifest["contract"]["config_hash"]:
        raise ValueError("Effective config changed")
    contract_hash = hashlib.sha256(json.dumps(
        manifest["contract"], sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    if contract_hash != manifest["contract_hash"]:
        raise ValueError("Contract identity mismatch")
    inputs = helpers["source_inputs"](config)
    for name in ("source_phenotypes.parquet", "source_genes.parquet", "disease_mapping.parquet"):
        inputs[name] = Path(config["background_expansion"]["data_dir"]) / name
    raw = Path(config["human_knowledge_audit"]["raw_dir"])
    inputs.update(derived_source=raw / "genes_to_phenotype.txt", download_manifest=raw / "manifest.json")
    if set(inputs) != set(manifest["contract"]["inputs"]):
        raise ValueError("Input contract key mismatch")
    for name, path in inputs.items():
        if source_fingerprint(path) != manifest["contract"]["inputs"][name]:
            raise ValueError(f"Input changed: {name}")
    for name, identity in manifest["contract"]["code"].items():
        if source_fingerprint(Path(config["project_root"]) / name) != identity:
            raise ValueError(f"Code changed: {name}")
    for name, identity in manifest["outputs"].items():
        if source_fingerprint(directory / name) != identity:
            raise ValueError(f"Output changed: {name}")
    audit = json.loads((directory / "source_audit_summary.json").read_text())
    retained = pd.read_parquet(directory / "source_overlap.parquet")
    removed = pd.read_parquet(directory / "source_removed_audit.parquet")
    raw_rows, malformed = _read_source(inputs["derived_source"], {"ncbi_gene_id", "hpo_id", "disease_id"})
    if (len(retained) != audit["parser"]["output_records"]
            or len(removed) != audit["parser"]["removed_records"]
            or len(retained) + len(removed) != len(raw_rows) + len(malformed)):
        raise ValueError("Incomplete source accounting")
    combined_rows = pd.concat([retained.source_row, removed.source_row])
    if combined_rows.duplicated().any() or set(combined_rows) != (
        set(raw_rows.source_row) | {row["source_row"] for row in malformed}
    ):
        raise ValueError("Raw row partition is not exact")
    keys = ["disease_id", "gene_id", "hpo_id"]
    source_p = pd.read_parquet(inputs["source_phenotypes.parquet"])
    source_g = pd.read_parquet(inputs["source_genes.parquet"])
    original_terms = {
        str(d): set(g.hpo_id) for d, g in source_p.groupby("original_disease_id")
    }
    original_genes = {
        str(d): set(g.gene_id) for d, g in source_g.groupby("original_disease_id")
    }
    canonical_terms = {str(d): set(g.hpo_id) for d, g in source_p.groupby("disease_id")}
    canonical_genes = {str(d): set(g.gene_id) for d, g in source_g.groupby("disease_id")}
    for row in retained.itertuples(index=False):
        canonical_match = (
            row.hpo_id in canonical_terms.get(row.disease_id, set())
            and row.gene_id in canonical_genes.get(row.disease_id, set())
        )
        original_match = (
            row.hpo_id in original_terms.get(row.original_disease_id, set())
            and row.gene_id in original_genes.get(row.original_disease_id, set())
        )
        if (canonical_match != row.already_in_canonical_cross_product
                or original_match != row.already_in_original_disease_cross_product):
            raise ValueError("Source cross-product overlap mismatch")
    unique = retained.drop_duplicates(keys)
    if int((~unique.already_in_canonical_cross_product).sum()) != audit["overlap"]["new_canonical_triples"]:
        raise ValueError("Canonical novelty count mismatch")
    parent = pd.read_parquet(directory / "parent_assertions.parquet")
    raw_parent, malformed_parent = _read_source(inputs["source_hpoa"], {
        "database_id", "hpo_id", "qualifier", "frequency", "reference", "evidence",
    })
    malformed_saved = pd.read_parquet(directory / "parent_malformed_audit.parquet")
    if len(parent) + len(malformed_saved) != len(raw_parent) + len(malformed_parent):
        raise ValueError("Parent source partition mismatch")
    pd.testing.assert_frame_equal(
        parent[["source_row", "original_disease_id", "original_hpo_id", "qualifier", "frequency", "reference", "evidence"]]
        .rename(columns={"original_disease_id": "database_id", "original_hpo_id": "hpo_id"}).reset_index(drop=True),
        raw_parent[["source_row", "database_id", "hpo_id", "qualifier", "frequency", "reference", "evidence"]]
        .reset_index(drop=True),
    )
    frequencies = raw_parent.frequency.map(parse_frequency)
    active_hpo = set(pd.read_parquet(inputs["source_hpo_nodes"]).hpo_id)
    parent_status = np.select(
        [~parent.hpo_id.isin(active_hpo), raw_parent.qualifier.str.strip().str.upper().eq("NOT"),
         raw_parent.qualifier.str.strip().ne(""), frequencies.map(lambda value: value[2] is not None),
         frequencies.map(lambda value: value[0]).le(0)],
        ["unresolved_hpo", "negative_phenotype", "unsupported_qualifier",
         "unresolved_frequency", "zero_frequency"], default="positive_phenotype",
    )
    if not np.array_equal(parent_status, parent.assertion_status):
        raise ValueError("Parent polarity classification mismatch")
    assertions = {
        (str(d), str(h)): set(group.assertion_status)
        for (d, h), group in parent.groupby(["original_disease_id", "hpo_id"])
    }
    assertion_decisions = []
    for row in retained.itertuples(index=False):
        statuses = assertions.get((row.original_disease_id, row.hpo_id), set())
        positive = "positive_phenotype" in statuses
        negative = bool(statuses & {"negative_phenotype", "zero_frequency"})
        unresolved = bool(statuses - {"positive_phenotype", "negative_phenotype", "zero_frequency"})
        if not statuses:
            decision = "missing_parent_assertion"
        elif negative and positive:
            decision = "conflicting_parent_assertions"
        elif negative:
            decision = "negative_or_zero_parent_assertion"
        elif unresolved:
            decision = "unresolved_parent_assertion"
        elif not positive:
            decision = "no_positive_parent_assertion"
        else:
            decision = "eligible_positive_parent"
        assertion_decisions.append(decision)
    if not np.array_equal(assertion_decisions, retained.evidence_decision):
        raise ValueError("Derived assertion gate mismatch")
    eligible_novel = retained.loc[
        retained.evidence_decision.eq("eligible_positive_parent")
        & ~retained.already_in_canonical_cross_product
    ].drop_duplicates(keys)
    if len(eligible_novel) != audit["parent_assertion_gate"]["eligible_novel_canonical_triples"]:
        raise ValueError("Qualified novel triple count mismatch")
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(d): set(g.gene_id) for d, g in labels.groupby("disease_id")}
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id)
    saved = pd.read_parquet(directory / "per_disease_metrics.parquet").set_index(["method", "disease_id"])
    summary = json.loads((directory / "comparison.json").read_text())["absolute_metrics"]
    query_source = pd.read_parquet(inputs["queries"])
    hpo_edges = pd.read_parquet(inputs["hpo_edges"])
    parents = {str(term): set(group.parent_hpo_id) for term, group in hpo_edges.groupby("child_hpo_id")}

    @lru_cache(None)
    def ancestors(term: str) -> frozenset[str]:
        seen, pending = {term}, [term]
        while pending:
            for parent in parents.get(pending.pop(), set()):
                if parent not in seen:
                    seen.add(parent)
                    pending.append(parent)
        return frozenset(seen)

    metrics_checked = scores_checked = provenance_checked = fold_rows_checked = 0
    all_rows = []
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        folder = directory / key
        expected = set(inputs[f"{key}_test_diseases.txt"].read_text().split())
        allowed = set(pd.read_parquet(inputs[f"{key}_allowed_diseases.parquet"]).disease_id)
        blocked = set(pd.read_parquet(inputs[f"{key}_embargo.parquet"]).disease_id)
        p = pd.read_parquet(folder / "profile_phenotype_decisions.parquet")
        g = pd.read_parquet(folder / "profile_gene_decisions.parquet")
        if (allowed & blocked or set(p.disease_id) - allowed or set(g.disease_id) - allowed
                or allowed & expected):
            raise ValueError("Forbidden profile provenance")
        p = p.loc[p.decision.eq("retained_profile_annotation")]
        g = g.loc[g.decision.eq("retained_profile_gene")]
        disease_terms = {str(d): set(group.hpo_id) for d, group in p.groupby("disease_id")}
        gene_models = {str(gene): set(group.disease_id) for gene, group in g.groupby("gene_id")}
        model_gene_pairs = p[["disease_id", "hpo_id"]].merge(
            g[["disease_id", "gene_id"]], on="disease_id",
        )[["gene_id", "hpo_id"]].drop_duplicates()
        edge_source = pd.read_parquet(inputs[f"{key}_phenotype_gene_edges.parquet"])
        old_pairs = set(map(tuple, edge_source.loc[edge_source.weight.gt(0), ["gene_id", "hpo_id"]].to_numpy()))
        if set(map(tuple, model_gene_pairs.to_numpy())) != old_pairs:
            raise ValueError("Representation changed source evidence")
        merged_terms = {
            str(gene): set(group.hpo_id) for gene, group in model_gene_pairs.groupby("gene_id")
        }
        decisions = pd.read_parquet(folder / "derived_source_decisions.parquet")
        if set(decisions.source_row) != set(retained.source_row) or len(decisions) != len(retained):
            raise ValueError("Incomplete fold source decisions")
        ic = pd.read_parquet(inputs[f"{key}_train_hpo_ic.parquet"]).set_index("hpo_id").ic.to_dict()
        expected_decision = np.select(
            [decisions.evidence_decision.ne("eligible_positive_parent"),
             decisions.disease_id.isin(blocked), ~decisions.disease_id.isin(allowed),
             ~decisions.gene_id.isin(candidates), ~decisions.hpo_id.map(ic).gt(0)],
            ["rejected_parent_assertion", "embargoed_disease", "not_in_frozen_allowed_sources",
             "outside_fixed_candidates", "nonpositive_training_ic"], default="permitted",
        )
        if not np.array_equal(expected_decision, decisions.decision):
            raise ValueError("Fold source permit/reject mismatch")
        permitted = decisions.loc[decisions.decision.eq("permitted")]
        new_pairs = set(zip(permitted.gene_id, permitted.hpo_id)) - old_pairs
        qc = json.loads((folder / "qc.json").read_text())
        if (len(new_pairs) != qc["increment"]["new_positive_hpo_gene_pairs"]
                or len(permitted) != qc["increment"]["output_permitted_records"]):
            raise ValueError("Fold novelty count mismatch")
        fold_rows_checked += len(decisions)
        provenance = pd.read_parquet(folder / "best_model_provenance.parquet")
        if (not provenance.allowed.all() or provenance.embargoed.any()
                or set(provenance.matching_disease_id) - allowed):
            raise ValueError("Forbidden best model")

        @lru_cache(None)
        def resnik(a: str, b: str) -> float:
            return max((float(ic[t]) for t in ancestors(a) & ancestors(b)), default=0.)

        def bma(query: set[str], terms: set[str]) -> float:
            if not terms:
                return 0.
            forward = sum(max(resnik(q, t) for t in terms) for q in query) / len(query)
            backward = sum(max(resnik(t, q) for q in query) for t in terms) / len(terms)
            return .5 * (forward + backward)

        # Predetermined deterministic sample; no selection using test outcomes.
        sample_genes = sorted(gene_models, key=int)[::1000]
        for method in METHODS:
            path = (inputs[f"{key}_expanded_rwr_rankings"] if method == "expanded_rwr"
                    else folder / method / "rankings.parquet")
            ranking = pd.read_parquet(path)
            rows = check_ranking(ranking, expected, candidates, known)
            rows["method"], rows["fold"] = method, fold
            all_rows.append(rows)
            for row in rows.to_dict("records"):
                actual = saved.loc[(method, row["disease_id"])]
                for name, value in row.items():
                    if name in {"disease_id", "method", "fold"}:
                        continue
                    if pd.isna(value) and pd.isna(actual[name]):
                        continue
                    if not np.isclose(float(value), float(actual[name]), rtol=0, atol=1e-12):
                        raise ValueError(f"Independent metric mismatch: {method} {name}")
                    metrics_checked += 1
            if method == "expanded_rwr":
                continue
            for disease in sorted(expected)[:2]:
                query = set(query_source.loc[
                    query_source.disease_id.eq(disease) & query_source.frequency_weight.gt(0), "hpo_id"
                ])
                lookup = ranking.loc[ranking.disease_id.eq(disease)].set_index("gene_id")
                for gene in sample_genes:
                    if method == "disease_bma_max":
                        scores = {model: bma(query, disease_terms[model]) for model in gene_models[gene]}
                        value = max(scores.values())
                        best = min(model for model, score in scores.items() if score == value) if value > 0 else None
                        recorded_best = lookup.loc[gene, "best_matching_disease"]
                        if not ((best is None and pd.isna(recorded_best)) or recorded_best == best):
                            raise ValueError("Independent best-model tie mismatch")
                    else:
                        value = bma(query, merged_terms[gene])
                    if not np.isclose(value, lookup.loc[gene, "score"], rtol=0, atol=1e-12):
                        raise ValueError("Independent BMA score mismatch")
                    scores_checked += 1
            if method == "disease_bma_max":
                memberships = set(zip(g.disease_id, g.gene_id))
                scored = ranking.loc[ranking.score.gt(0)]
                if (scored.best_matching_disease.isna().any()
                        or ranking.loc[ranking.score.eq(0)].best_matching_disease.notna().any()):
                    raise ValueError("Missing or invalid zero-score provenance")
                distinct = scored[["best_matching_disease", "gene_id"]].drop_duplicates()
                if any(pair not in memberships for pair in distinct.itertuples(index=False, name=None)):
                    raise ValueError("Best matching disease does not support gene")
                model_lookup = provenance.set_index(["query_disease_id", "matching_disease_id"]).score
                score_pairs = scored[["disease_id", "best_matching_disease", "score"]].drop_duplicates()
                for disease, model, score in score_pairs.itertuples(index=False, name=None):
                    if score != model_lookup.loc[(disease, model)]:
                        raise ValueError("Score differs from recorded source model")
                provenance_checked += len(scored)
    independent = pd.concat(all_rows, ignore_index=True)
    for method, group in independent.groupby("method"):
        for name in ("mrr", *(f"{metric}_at_{k}" for metric in ("hit", "recall") for k in CUTOFFS)):
            if not np.isclose(group[name].mean(), summary[method][name], rtol=0, atol=1e-12):
                raise ValueError("Aggregate metric mismatch")
            metrics_checked += 1
        if float(group.best_positive_rank.median()) != summary[method]["median_first_positive_rank"]:
            raise ValueError("Aggregate median mismatch")
    folds_saved = pd.read_parquet(directory / "per_fold_metrics.parquet").set_index(["method", "fold"])
    for (method, fold), group in independent.groupby(["method", "fold"]):
        for name in ("mrr", "hit_at_10", "hit_at_20", "recall_at_20", "recall_at_500"):
            if not np.isclose(group[name].mean(), folds_saved.loc[(method, fold), name], atol=1e-12, rtol=0):
                raise ValueError("Per-fold metric mismatch")
            metrics_checked += 1
    assignments = pd.read_parquet(inputs["assignments"]).set_index("disease_id")
    comparison = json.loads((directory / "comparison.json").read_text())
    metric_names = ["mrr", *(f"hit_at_{k}" for k in CUTOFFS), *(f"recall_at_{k}" for k in CUTOFFS)]
    baseline = independent.loc[independent.method.eq("expanded_rwr")].set_index("disease_id").sort_index()
    families = assignments.loc[baseline.index, "disease_family_id"].to_numpy()
    family_ids = sorted(set(families))
    family_sizes = np.array([int((families == family).sum()) for family in family_ids])
    bootstrap_checks = 0
    for method in METHODS[1:]:
        other = independent.loc[independent.method.eq(method)].set_index("disease_id").loc[baseline.index]
        differences = other[metric_names].to_numpy() - baseline[metric_names].to_numpy()
        by_family = np.stack([differences[families == family].sum(axis=0) for family in family_ids])
        rng = np.random.default_rng(int(config["random_seed"]))
        intervals = []
        for _ in range(int(config["human_knowledge_audit"]["bootstrap_iterations"])):
            draw = rng.integers(len(family_ids), size=len(family_ids))
            intervals.append(by_family[draw].sum(axis=0) / family_sizes[draw].sum())
        percentiles = np.quantile(np.asarray(intervals), [.025, .975], axis=0)
        for i, name in enumerate(metric_names):
            expected_values = {
                "delta": float(differences[:, i].mean()),
                "low": float(percentiles[0, i]), "high": float(percentiles[1, i]),
            }
            for estimate, value in expected_values.items():
                saved_value = comparison["paired_vs_expanded_rwr"][method][name][estimate]
                if not np.isclose(saved_value, value, rtol=0, atol=1e-12):
                    raise ValueError("Independent family bootstrap mismatch")
                bootstrap_checks += 1
    return {
        "status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "run": directory.name, "contract_hash": manifest["contract_hash"],
        "input_files_checked": len(inputs), "output_files_checked": len(manifest["outputs"]),
        "code_files_checked": len(manifest["contract"]["code"]),
        "raw_source_rows_accounted": len(combined_rows),
        "source_overlap_rows_checked": len(retained), "fold_source_decisions_checked": fold_rows_checked,
        "parent_assertion_rows_checked": len(parent),
        "derived_polarity_decisions_checked": len(retained),
        "metric_values_checked": metrics_checked, "independent_bma_scores_checked": scores_checked,
        "independent_paired_bootstrap_values_checked": bootstrap_checks,
        "positive_score_gene_provenance_rows_checked": provenance_checked,
        "forbidden_model_rows": 0, "default_changed": False,
        "verifier": source_fingerprint(Path(__file__)),
    }


def main() -> None:
    """Write verification beside the immutable run, not inside its output contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/human_knowledge_audit.yaml")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id) or args.run_id in {".", ".."}:
        raise ValueError("Invalid run-id")
    config = load_config(args.config)
    root = Path(config["human_knowledge_audit"]["outputs_dir"])
    result = verify(config, root / args.run_id)
    output = root / f"{args.run_id}_verification.json"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    configure_logging(logger_name=__name__).info("Independent verification passed: %s", output)


if __name__ == "__main__":
    main()
