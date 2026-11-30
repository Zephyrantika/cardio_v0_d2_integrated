"""Read-only QDGP experiment verification with an independent Taylor solver."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.rwr import build_seed_matrix, rwr_config_hash
from run_qdgp_experiment import METHODS, NEW_METHODS
from run_ranking_diagnostics import METRICS, read_ids, source_inputs
from verify_heat_kernel_experiment import independent_metrics


def taylor_reference(
    adjacency: csr_matrix,
    seeds: Sequence[int],
    times: Sequence[float],
    diagonal: float,
) -> np.ndarray:
    """Compute summed seed probabilities without calling a matrix exponential."""
    potential = np.zeros(adjacency.shape[0])
    potential[list(seeds)] = diagonal
    hamiltonian = adjacency + diags(potential)
    bound = float(np.asarray(abs(hamiltonian).sum(axis=1)).max())
    scores = np.zeros((len(times), adjacency.shape[0]))
    for index in seeds:
        state = np.zeros(adjacency.shape[0], dtype=complex)
        state[index] = 1.
        previous = 0.
        for row, time in enumerate(times):
            if not np.isfinite(time) or time <= previous:
                raise ValueError("Reference times must be finite, positive and increasing")
            steps = max(1, int(np.ceil((time - previous) * bound)))
            step = (time - previous) / steps
            for _ in range(steps):
                term, evolved = state.copy(), state.copy()
                for order in range(1, 80):
                    term = (-1j * step / order) * (hamiltonian @ term)
                    evolved += term
                    if float(np.abs(term).sum()) < 1e-17:
                        break
                else:
                    raise RuntimeError("Independent Taylor series did not converge")
                state = evolved
            scores[row] += np.abs(state) ** 2
            previous = time
    np.testing.assert_allclose(scores.sum(axis=1), len(seeds), atol=1e-10, rtol=0)
    return scores


def independent_proxy(
    relation: csr_matrix,
    query: np.ndarray,
    gene_indices: np.ndarray,
    candidates: tuple[str, ...],
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct direct evidence and binary seeds without the proxy builder."""
    evidence = np.asarray(relation.T @ query)[gene_indices]
    order = sorted(range(len(candidates)), key=lambda i: (-float(evidence[i]), int(candidates[i])))
    selected = np.array([i for i in order if evidence[i] > 0][:count], dtype=int)
    initial = np.zeros(len(candidates))
    if len(selected):
        initial[selected] = 1. / len(selected)
    return evidence, selected, initial


def reference_ppi_rwr(adjacency: csr_matrix, initial: np.ndarray, alpha: float) -> np.ndarray:
    """Compute PPI RWR directly from adjacency, including isolated-node loops."""
    if not initial.any():
        return initial.copy()
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(1., degrees, out=np.zeros_like(degrees), where=degrees > 0)
    current = initial.copy()
    for _ in range(2000):
        propagated = adjacency.T @ (inverse * current)
        propagated[degrees == 0] += current[degrees == 0]
        updated = alpha * initial + (1 - alpha) * propagated
        if np.abs(updated - current).sum() < 1e-13:
            return updated
        current = updated
    raise RuntimeError("Independent PPI RWR did not converge")


def paired_family_intervals(
    rows: pd.DataFrame,
    method: str,
    baseline: str,
    *,
    seed: int,
    iterations: int,
) -> dict[str, dict[str, float]]:
    """Bootstrap paired diseases by family, explicitly resampling member rows."""
    base = rows.loc[rows.method.eq(baseline)].set_index("disease_id").sort_index()
    other = rows.loc[rows.method.eq(method)].set_index("disease_id").sort_index()
    if (base.empty or base.index.duplicated().any() or other.index.duplicated().any()
            or not base.index.equals(other.index) or iterations < 1):
        raise ValueError("Paired intervals require matching unique, nonempty disease sets")
    if (base.disease_family_id.isna().any()
            or not base.disease_family_id.equals(other.disease_family_id)):
        raise ValueError("Paired diseases must have identical nonmissing family assignments")
    differences = other[list(METRICS)].to_numpy() - base[list(METRICS)].to_numpy()
    if not np.isfinite(differences).all():
        raise ValueError("Paired metrics must be finite")
    clusters = list(base.groupby("disease_family_id").indices.values())
    rng = np.random.default_rng(seed)
    samples = np.empty((iterations, len(METRICS)))
    for iteration in range(iterations):
        draw = rng.integers(0, len(clusters), len(clusters))
        members = np.concatenate([clusters[index] for index in draw])
        samples[iteration] = differences[members].mean(axis=0)
    return {
        metric: {
            "delta": float(differences[:, index].mean()),
            "low": float(np.quantile(samples[:, index], .025)),
            "high": float(np.quantile(samples[:, index], .975)),
        }
        for index, metric in enumerate(METRICS)
    }


def verify(config: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Verify hashes, disease isolation, parameter choice and real rankings."""
    logger = configure_logging(logger_name=__name__)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Only completed QDGP experiments can be verified")
    contract = manifest["contract"]
    if rwr_config_hash(contract) != manifest["contract_hash"]:
        raise ValueError("Contract hash mismatch")
    inputs = source_inputs(config)
    inputs["experiment_config"] = Path(config["_experiment_config"])
    for name, fingerprint in contract["inputs"].items():
        if source_fingerprint(inputs[name]) != fingerprint:
            raise ValueError(f"Changed input: {name}")
    for name, fingerprint in contract["code"].items():
        if source_fingerprint(Path(config["project_root"]) / name) != fingerprint:
            raise ValueError(f"Changed code: {name}")
    for name, fingerprint in manifest["outputs"].items():
        if source_fingerprint(directory / name) != fingerprint:
            raise ValueError(f"Changed output: {name}")
    saved = pd.read_parquet(directory / "per_disease_metrics.parquet").set_index(["method", "disease_id"])
    positives = pd.read_parquet(directory / "positive_gene_diagnostics.parquet").set_index(
        ["method", "disease_id", "gene_id"],
    )
    summary = json.loads((directory / "comparison.json").read_text())
    labels = pd.read_parquet(inputs["labels_for_report_only"])
    known = {str(d): set(g.gene_id.astype(str)) for d, g in labels.groupby("disease_id")}
    candidates = tuple(sorted(pd.read_parquet(inputs["candidates"]).gene_id.astype(str), key=int))
    phenotypes = pd.read_parquet(inputs["queries"])
    counts = dict.fromkeys((
        "metric_values", "positive_ranks", "selected_parameters", "independent_embargo_checks",
        "query_audit_rows", "proxy_audit_queries", "real_test_scores", "validation_metric_values",
        "paired_interval_values",
    ), 0)
    settings = contract["settings"]
    all_test: set[str] = set()
    for fold in range(contract["folds"]):
        logger.info("Independent QDGP verification fold=%d", fold)
        key, folder = f"fold_{fold}", directory / f"fold_{fold}"
        train, validation, test = (read_ids(inputs[f"{key}_{s}_diseases.txt"]) for s in ("train", "val", "test"))
        if all_test & test:
            raise ValueError("Repeated cross-validation test disease")
        all_test |= test
        selection = json.loads((folder / "selection.json").read_text())
        if (set(selection["validation_diseases"]) != validation or selection["test_labels_used"]
                or selection["contract_hash"] != manifest["contract_hash"]):
            raise ValueError("Invalid selection provenance")
        for name, fingerprint in selection["artifacts"].items():
            if source_fingerprint(folder / name) != fingerprint:
                raise ValueError("Changed validation artifact")
        values = pd.read_parquet(folder / "validation_metrics.parquet")
        for method, columns, expected in (
            ("ppi_rwr", ["alpha"], {(float(a),) for a in settings["ppi_rwr_alphas"]}),
            ("qdgp_hpo", ["seed_diagonal", "time"],
             {(float(d), float(t)) for d in settings["qdgp_seed_diagonals"] for t in settings["qdgp_times"]}),
        ):
            subset = values.loc[values.method.eq(method)]
            if (subset.duplicated([*columns, "disease_id"]).any()
                    or set(subset[columns].itertuples(index=False, name=None)) != expected):
                raise ValueError("Invalid validation grid")
            choices = []
            for raw_key, group in subset.groupby(columns):
                if set(group.disease_id) != validation:
                    raise ValueError("Validation query set mismatch")
                key_values = raw_key if isinstance(raw_key, tuple) else (raw_key,)
                choices.append((-float(group.mrr.mean()), tuple(map(float, key_values))))
            best = sorted(choices)[0][1]
            if selection["selected"][method] != dict(zip(columns, best, strict=True)):
                raise ValueError("Selection is not the validation MRR optimum")
            counts["selected_parameters"] += 1
        direct = values.loc[values.method.eq("direct_hpo_gene")]
        if direct.disease_id.duplicated().any() or set(direct.disease_id) != validation:
            raise ValueError("Invalid direct-evidence validation queries")
        data = Path(config["background_expansion"]["data_dir"]) / f"fold_{fold}"
        graph = Path(config["background_expansion"]["graphs_dir"]) / f"fold_{fold}" / "expanded"
        blocked = set(pd.read_parquet(data / "embargo.parquet").disease_id)
        allowed = set(pd.read_parquet(data / "expanded/allowed_diseases.parquet").disease_id)
        edges = pd.read_parquet(data / "expanded/phenotype_gene_edges.parquet")
        contributors = {str(d) for ds in edges.contributing_disease_ids for d in ds}
        if (train & (validation | test) or validation & test or not (validation | test) <= blocked
                or allowed & blocked or not contributors <= allowed or contributors & blocked):
            raise ValueError("Independent annotation-provenance embargo check failed")
        counts["independent_embargo_checks"] += 1
        query = phenotypes.loc[phenotypes.disease_id.isin(validation | test)]
        query = query.sort_values(["disease_id", "hpo_id", "frequency_weight"], ascending=[True, True, False])
        audit = pd.read_parquet(folder / "query_audit.parquet")
        if len(audit) != query.duplicated(["disease_id", "hpo_id"]).sum():
            raise ValueError("Query duplicates not fully audited")
        counts["query_audit_rows"] += len(audit)
        nodes = pd.read_parquet(graph / "node_map.parquet")
        indices = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy()
        if tuple(nodes.loc[indices, "node_id"].astype(str)) != candidates:
            raise ValueError("Candidate ordering mismatch")
        adjacency = load_npz(graph / "A_gene_gene.npz").tocsr()[indices][:, indices]
        relation = load_npz(graph / "A_hpo_gene.npz").tocsr()
        ic = pd.read_parquet(data / "train_hpo_ic.parquet")
        reconstructed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        sample_test, sample_val = sorted(test)[0], sorted(validation)[0]
        for split, diseases in (("validation", validation), ("test", test)):
            ordered = tuple(sorted(diseases))
            seeds, _ = build_seed_matrix(ordered, query, ic, nodes)
            proxy_saved = pd.read_parquet(folder / f"{split}_proxy_seed_audit.parquet").set_index("disease_id")
            if set(proxy_saved.index) != diseases or proxy_saved.index.duplicated().any():
                raise ValueError("Proxy audit query mismatch")
            for i, disease in enumerate(ordered):
                evidence, selected, initial = independent_proxy(
                    relation, seeds[:, i], indices, candidates, int(settings["seed_gene_count"]),
                )
                actual = proxy_saved.loc[disease]
                if (actual.available_positive_evidence_genes != (evidence > 0).sum()
                        or actual.selected_proxy_seed_genes != len(selected)
                        or bool(actual.zero_evidence_query) != (not len(selected))):
                    raise ValueError("Proxy seed audit mismatch")
                counts["proxy_audit_queries"] += 1
                if disease in (sample_test, sample_val):
                    reconstructed[disease] = (evidence, selected, initial)
        evidence, selected, initial = reconstructed[sample_val]
        for diagonal in settings["qdgp_seed_diagonals"]:
            scores = (taylor_reference(adjacency, selected, settings["qdgp_times"], diagonal)
                      if len(selected) else np.zeros((len(settings["qdgp_times"]), len(candidates))))
            for i, time in enumerate(settings["qdgp_times"]):
                order = np.lexsort((np.asarray(candidates, dtype=np.int64), -scores[i]))
                positions = [r for r, j in enumerate(order, 1) if candidates[j] in known[sample_val]]
                expected_metrics = independent_metrics(positions, len(known[sample_val]))
                actual = values.loc[
                    values.method.eq("qdgp_hpo") & values.disease_id.eq(sample_val)
                    & values.seed_diagonal.eq(diagonal) & values.time.eq(time)
                ].iloc[0]
                for metric, value in expected_metrics.items():
                    if not np.isclose(actual[metric], value, atol=1e-12, rtol=0):
                        raise ValueError("Independent validation quantum metric mismatch")
                    counts["validation_metric_values"] += 1
        evidence, selected, initial = reconstructed[sample_test]
        parameters = selection["selected"]["qdgp_hpo"]
        quantum = (taylor_reference(adjacency, selected, [parameters["time"]], parameters["seed_diagonal"])[0]
                   if len(selected) else np.zeros(len(candidates)))
        expected_scores = {
            "direct_hpo_gene": evidence,
            "ppi_rwr": reference_ppi_rwr(adjacency, initial, selection["selected"]["ppi_rwr"]["alpha"]),
            "qdgp_hpo": quantum,
        }
        for method in METHODS:
            path = (inputs[f"fold_{fold}_expanded_rwr_rankings"] if method == "expanded_rwr"
                    else folder / method / "rankings.parquet")
            ranking = pd.read_parquet(path).rename(columns={"raw_rwr_score": "score"})
            if set(ranking.disease_id) != test:
                raise ValueError("Test query set mismatch")
            if method in NEW_METHODS:
                qc = json.loads((path.parent / "qc.json").read_text())
                if (qc["test_labels_used"] or not qc["no_embargoed_contributors"]
                        or qc["selection"] != source_fingerprint(folder / "selection.json")
                        or qc["ranking"] != source_fingerprint(path)
                        or qc["contract_hash"] != manifest["contract_hash"]
                        or qc["proxy_seed_audit"] != source_fingerprint(folder / "test_proxy_seed_audit.parquet")):
                    raise ValueError("Prediction QC provenance mismatch")
            for disease, group in ranking.groupby("disease_id"):
                group = group.sort_values("rank")
                if (len(group) != len(candidates) or set(group.gene_id) != set(candidates)
                        or group.gene_id.duplicated().any()
                        or not np.array_equal(group["rank"], np.arange(1, len(candidates) + 1))
                        or not np.isfinite(group.score).all() or (np.diff(group.score) > 0).any()):
                    raise ValueError("Incomplete or invalid ranking")
                tied = group.loc[group.score.duplicated(keep=False)]
                if any(not g.gene_id.astype(int).is_monotonic_increasing for _, g in tied.groupby("score")):
                    raise ValueError("Numeric gene-ID tie order mismatch")
                positions = group.loc[group.gene_id.isin(known[disease]), "rank"].tolist()
                metrics = independent_metrics(positions, len(known[disease]))
                recorded = saved.loc[(method, disease)]
                best = min(positions) if positions else np.nan
                if (recorded.reference_positives != len(known[disease])
                        or recorded.candidate_positives != len(positions)
                        or not ((pd.isna(best) and pd.isna(recorded.best_positive_rank))
                                or best == recorded.best_positive_rank)):
                    raise ValueError("Reference counts or first-positive rank mismatch")
                for metric, value in metrics.items():
                    if not np.isclose(recorded[metric], value, atol=1e-12, rtol=0):
                        raise ValueError("Independent test metric mismatch")
                    counts["metric_values"] += 1
                lookup = group.set_index("gene_id")
                for gene in known[disease]:
                    expected_rank = lookup.loc[gene, "rank"] if gene in lookup.index else np.nan
                    actual_rank = positives.loc[(method, disease, gene), "rank"]
                    if not ((pd.isna(expected_rank) and pd.isna(actual_rank)) or expected_rank == actual_rank):
                        raise ValueError("Positive-gene rank mismatch")
                    counts["positive_ranks"] += 1
                if method in NEW_METHODS and disease == sample_test:
                    np.testing.assert_allclose(
                        lookup.loc[list(candidates), "score"], expected_scores[method], atol=1e-12, rtol=1e-9,
                    )
                    counts["real_test_scores"] += len(candidates)
    if (saved.index.duplicated().any() or set(saved.index.get_level_values("method")) != set(METHODS)
            or any(set(saved.loc[m].index) != all_test for m in METHODS)):
        raise ValueError("Missing or repeated test metric")
    for method in METHODS:
        group = saved.loc[method]
        for metric in METRICS:
            if not np.isclose(group[metric].mean(), summary["absolute_metrics"][method][metric], atol=1e-12, rtol=0):
                raise ValueError("Aggregate metric mismatch")
            counts["metric_values"] += 1
        if group.best_positive_rank.median() != summary["absolute_metrics"][method]["median_first_positive_rank"]:
            raise ValueError("Median rank mismatch")
    for actual in pd.read_parquet(directory / "per_fold_metrics.parquet").itertuples(index=False):
        group = saved.loc[actual.method]
        group = group.loc[group.fold.eq(actual.fold)]
        for metric in METRICS:
            if not np.isclose(group[metric].mean(), getattr(actual, metric), atol=1e-12, rtol=0):
                raise ValueError("Per-fold metric mismatch")
            counts["metric_values"] += 1
    rows = saved.reset_index()
    for method in NEW_METHODS:
        intervals = paired_family_intervals(
            rows, method, "expanded_rwr",
            seed=int(contract["seed"]), iterations=int(settings["bootstrap_iterations"]),
        )
        for metric, values in intervals.items():
            for field, value in values.items():
                if not np.isclose(
                    value, summary["paired_vs_expanded_rwr"][method][metric][field],
                    atol=1e-12, rtol=0,
                ):
                    raise ValueError("Independent paired bootstrap mismatch")
                counts["paired_interval_values"] += 1
    return {
        "status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract_hash": manifest["contract_hash"], "checks": counts,
        "input_hashes": len(contract["inputs"]), "code_hashes": len(contract["code"]),
        "output_hashes": len(manifest["outputs"]), "verifier": source_fingerprint(Path(__file__)),
        "paired_qdgp_vs_ppi_rwr": paired_family_intervals(
            rows, "qdgp_hpo", "ppi_rwr",
            seed=int(contract["seed"]), iterations=int(settings["bootstrap_iterations"]),
        ),
        "scope": "all metrics/provenance; one test and one validation query per fold for independent quantum checks",
    }


def main() -> None:
    """Write verification outside the completed experiment's frozen directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/qdgp_experiment.yaml")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise ValueError("Invalid run-id")
    config = load_config(args.config)
    config["_experiment_config"] = args.config.resolve()
    root = Path(config["qdgp_experiment"]["outputs_dir"])
    result = verify(config, root / args.run_id)
    output = root / f"{args.run_id}_verification.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    configure_logging(logger_name=__name__).info("Independent QDGP verification passed: %s", output)


if __name__ == "__main__":
    main()
