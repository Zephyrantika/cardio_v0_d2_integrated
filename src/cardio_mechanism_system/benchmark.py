"""Frozen, resumable, same-input evaluation with validation-only feedback choice."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from cardio_mechanism_system import __version__
from cardio_mechanism_system.graph import FoldGraph, load_fold_graph
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.mechanism import learn_mechanism
from cardio_mechanism_system.pipeline import _safe_destination
from cardio_mechanism_system.query import normalize_query, seed_vector
from cardio_mechanism_system.ranking import FrozenHiPhiveStore, rank_scores
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_ordered_ranking
from phenotype_network_v0.graph.graph_builder import GraphResult, compose_transition_matrix, write_graph_outputs
from phenotype_network_v0.models.rwr import run_rwr

SUMMARY_METRICS = (
    "mrr", "recall_at_10", "recall_at_20", "hit_at_10", "hit_at_20",
    "average_precision", "auprc", "candidate_coverage", "best_positive_rank",
)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def aggregate_metrics(
    table: pd.DataFrame, *, runs: int, seed: int, confidence: float = .95,
    summary_metrics: Sequence[str] = SUMMARY_METRICS,
    reference_method: str = "rwr",
    delta_metrics: Sequence[str] = ("mrr", "recall_at_20", "average_precision"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Disease-macro metrics and family-cluster percentile bootstrap intervals.

    Labelled diseases with zero candidate coverage count as zeros. Rank median
    excludes absent ranks and reports their count. CI measures cohort sampling,
    not clinical certainty, resource independence, or unbiased novel discovery.
    """
    if runs < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings")
    if table.duplicated(["fold", "disease_id", "method"]).any():
        raise ValueError("Duplicate fold/disease/method evaluation")
    records, paired = [], []
    scopes = [("overall", table)] + [
        (f"fold_{int(fold)}", group) for fold, group in table.groupby("fold", sort=True)
    ]
    lower, upper = (1 - confidence) / 2, 1 - (1 - confidence) / 2
    for scope, frame in scopes:
        for method, group in frame.groupby("method", sort=True):
            labelled = group.loc[group.reference_positive_count.gt(0)]
            for metric in summary_metrics:
                eligible = labelled.loc[labelled[metric].notna()]
                estimate = low = high = None
                if len(eligible):
                    family_arrays = [
                        chunk[metric].to_numpy(dtype=float)
                        for _, chunk in eligible.groupby("disease_family_id", sort=True)
                    ]
                    rng = np.random.default_rng(seed)
                    values = eligible[metric].to_numpy(dtype=float)
                    reducer = np.median if metric == "best_positive_rank" else np.mean
                    estimate = float(reducer(values))
                    samples = np.asarray([
                        reducer(np.concatenate([family_arrays[i] for i in rng.integers(
                            0, len(family_arrays), size=len(family_arrays),
                        )])) for _ in range(runs)
                    ])
                    low, high = map(float, np.quantile(samples, [lower, upper]))
                records.append({
                    "scope": scope, "method": method, "metric": metric, "estimate": estimate,
                    "ci_low": low, "ci_high": high, "confidence_level": confidence,
                    "disease_count": len(group), "labelled_disease_count": len(labelled),
                    "covered_disease_count": int(group.covered_positive_count.gt(0).sum()),
                    "metric_disease_count": len(eligible),
                    "missing_metric_count": len(group) - len(eligible),
                    "family_count": eligible.disease_family_id.nunique(),
                    "aggregation": "median" if metric == "best_positive_rank" else "disease_macro_mean",
                    "bootstrap_unit": "disease_family",
                })
        baseline = frame.loc[frame.method.eq(reference_method)]
        for method in sorted(set(frame.method) - {reference_method}):
            comparison = frame.loc[frame.method.eq(method)].merge(
                baseline, on=["fold", "disease_id", "disease_family_id"], suffixes=("_new", "_rwr"),
                validate="one_to_one",
            )
            for metric in delta_metrics:
                selected = comparison.loc[
                    comparison.reference_positive_count_new.gt(0)
                    & comparison[metric + "_new"].notna() & comparison[metric + "_rwr"].notna()
                ].copy()
                if selected.empty:
                    continue
                selected["delta"] = selected[metric + "_new"] - selected[metric + "_rwr"]
                families = [g.delta.to_numpy() for _, g in selected.groupby("disease_family_id", sort=True)]
                rng = np.random.default_rng(seed)
                samples = [
                    np.concatenate([families[i] for i in rng.integers(0, len(families), len(families))]).mean()
                    for _ in range(runs)
                ]
                lo, hi = map(float, np.quantile(samples, [lower, upper]))
                paired.append({"scope": scope, "method": method, "reference": reference_method, "metric": metric,
                               "delta": float(selected.delta.mean()), "ci_low": lo, "ci_high": hi,
                               "disease_count": len(selected), "family_count": len(families),
                               "bootstrap_unit": "paired_disease_family"})
    return pd.DataFrame(records), pd.DataFrame(paired)


def select_feedback(validation: pd.DataFrame, metric: str) -> tuple[float, pd.DataFrame]:
    """Choose only from validation data; prefer no feedback on exact ties."""
    if validation.empty or set(validation.split) != {"validation"}:
        raise ValueError("Feedback selection requires validation-only metrics")
    if metric not in {"recall_at_20", "mrr", "average_precision"}:
        raise ValueError("Unsupported feedback selection metric")
    eligible = validation.loc[validation.reference_positive_count.gt(0)]
    if eligible.empty:
        return 0., pd.DataFrame(columns=["strength", "objective", "validation_disease_count"])
    rows = []
    for strength, group in eligible.groupby("strength", sort=True):
        rows.append({
            "strength": float(strength), "objective": float(group[metric].mean()),
            "validation_disease_count": len(group),
        })
    choices = pd.DataFrame(rows).sort_values(["objective", "strength"], ascending=[False, True], kind="stable")
    cohorts = [set(group.disease_id) for _, group in eligible.groupby("strength")]
    if choices.validation_disease_count.nunique() != 1 or any(group != cohorts[0] for group in cohorts):
        raise ValueError("Feedback variants must be compared on identical validation cohorts")
    return float(choices.iloc[0].strength), choices


def _contract(config: dict[str, Any], folds: Sequence[int], limit: int | None) -> dict[str, Any]:
    paths = config["resolved_paths"]
    files = [
        paths["processed"] / f"{name}.parquet" for name in (
            "hpo_nodes", "hpo_edges", "string_gene_edges_700", "reactome_pathways",
            "reactome_gene_pathway", "reactome_pathway_hierarchy",
            "cardiovascular_disease_phenotypes", "cardiovascular_disease_genes",
        )
    ] + [paths["folds"] / "disease_fold_assignments.parquet"]
    for fold in folds:
        files.extend(paths["folds"].joinpath(f"fold_{fold}", name) for name in (
            "candidate_gene_universe.parquet", "train_diseases.txt", "val_diseases.txt",
            "test_diseases.txt", "leakage_report.json", "phenotype_gene_edges.parquet", "train_hpo_ic.parquet",
        ))
    if config["ranking"]["engine"] == "hiphive":
        files.extend(paths["hiphive_store"] / name for name in ("manifest.json", "scores.parquet"))
    return {
        "system_version": __version__, "folds": list(folds), "limit_per_split": limit,
        "seed": config["seed"], "ranking": config["ranking"],
        "benchmark": config.get("benchmark", {}), "propagation": config["propagation"],
        "modules": config["modules"], "relation_budget": config["relation_budget"],
        "input_sha256": {str(path): file_hash(path) for path in files},
        "label_hashing_is_not_label_use_for_prediction": True,
        "code_sha256": {path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    }


def _freeze_query(
    folder: Path, disease: str, graph: FoldGraph, config: dict[str, Any], strengths: Sequence[float],
    hpo: pd.DataFrame, phenotypes: pd.DataFrame, store: FrozenHiPhiveStore | None, *, resume: bool,
) -> pd.DataFrame:
    destination = folder / disease.replace(":", "_")
    checkpoint = destination / "freeze.json"
    if checkpoint.exists() and resume:
        frozen = json.loads(checkpoint.read_text(encoding="utf-8"))
        if frozen["sha256"] != file_hash(destination / "predictions.parquet"):
            raise ValueError("Checkpoint prediction checksum mismatch")
        return pd.read_parquet(destination / "predictions.parquet")
    if checkpoint.exists():
        raise FileExistsError("Query predictions already exist")
    destination.mkdir(parents=True, exist_ok=True)
    if disease in graph.train:
        raise ValueError("Training disease reached benchmark query")
    selected = phenotypes.loc[phenotypes.disease_id.eq(disease)]
    if selected.empty:
        raise ValueError("Missing disease phenotype query")
    payload = {
        "query_id": disease.replace(":", "_"), "disease_id": disease, "fold": int(graph.manifest["fold"]),
        "phenotypes": [{"id": str(row.hpo_id), "weight": float(row.frequency_weight),
                        "source": str(row.source_database)} for row in selected.itertuples(index=False)],
        "clinical_measurements": [],
    }
    query, audit, qc = normalize_query(payload, hpo, graph.node_map)
    audit.to_parquet(destination / "query_audit.parquet", index=False)
    query.phenotypes.to_parquet(destination / "query_phenotypes.parquet", index=False)
    vector = seed_vector(query, graph.node_map, graph.hpo_ic)
    rows = graph.node_map.loc[graph.node_map.node_type.eq("gene")]
    candidates, indices = tuple(rows.node_id.astype(str)), rows.node_index.to_numpy(dtype=int)
    transition = compose_transition_matrix(graph.relations, config["relation_budget"])
    baseline = run_rwr(
        transition, vector, alpha=config["propagation"]["alpha"],
        tolerance=config["propagation"]["tolerance"], max_iterations=config["propagation"]["max_iterations"],
    )
    if not baseline.converged:
        raise ValueError("RWR did not converge")
    rankings = {"rwr": rank_scores(candidates, baseline.scores[indices, 0])}
    if store is not None:
        rankings["hiphive"] = store.rank(query, candidates)
        pd.DataFrame([
            {"gene_id": gene, "reason": "unmapped_by_exomiser"}
            for gene in rankings["hiphive"].loc[~rankings["hiphive"].scored, "gene_id"]
        ], columns=["gene_id", "reason"]).to_parquet(destination / "ranking_audit.parquet", index=False)
    diagnostics = {}
    for strength in strengths:
        method = f"feedback_{strength:g}"
        if strength == 0:
            rankings[method] = rankings["rwr"].copy()
            diagnostics[method] = {"identical_to_rwr": True, "reason": "zero_feedback_preserves_transition"}
        else:
            variant = deepcopy(config)
            variant["modules"]["feedback_strength"] = float(strength)
            result = learn_mechanism(graph.relations, graph.node_map, vector, variant, seed=config["seed"], trace=False)
            rankings[method] = rank_scores(candidates, result.scores[indices])
            diagnostics[method] = result.diagnostics
    wide = pd.DataFrame({"gene_id": list(candidates)})
    for method, ranking in rankings.items():
        indexed = ranking.set_index("gene_id").loc[list(candidates)]
        for column in ("score", "rank", "scored"):
            wide[f"{method}_{column}"] = indexed[column].to_numpy()
    wide.to_parquet(destination / "predictions.parquet", index=False)
    write_json(checkpoint, {
        "sha256": file_hash(destination / "predictions.parquet"), "query": qc,
        "fold": graph.manifest["fold"], "disease_id": disease, "methods": list(rankings),
        "labels_used": False, "diagnostics": diagnostics,
        "ranking_protocol": "knowledge_assisted" if store is not None else "train_only_network",
        "candidate_count": len(candidates), "graph_transition_sha256": graph.manifest["transition_sha256"],
    })
    return wide


def _evaluate_frozen(
    predictions: pd.DataFrame, disease: str, folder: Path, config: dict[str, Any],
    family: str, split: str, selected_strength: float | None = None,
) -> list[dict[str, Any]]:
    # This function is called only after freeze.json exists. No labels go to _freeze_query.
    labels = pd.read_parquet(config["resolved_paths"]["processed"] / "cardiovascular_disease_genes.parquet",
                             filters=[("disease_id", "==", disease)])
    positives = set(labels.gene_id.astype(str))
    records = []
    for column in predictions.columns:
        if not column.endswith("_rank"):
            continue
        method = column.removesuffix("_rank")
        ordered = predictions.sort_values(column, kind="stable").gene_id.astype(str)
        values = evaluate_ordered_ranking(
            ordered, positives,
            recall_ks=tuple(config.get("benchmark", {}).get("recall_ks", (1, 5, 10, 20))),
        )
        values.pop("unevaluable_gene_ids")
        records.append({
            "fold": int(folder.parent.name.removeprefix("fold_")), "disease_id": disease,
            "disease_family_id": family, "split": split, "method": method,
            "strength": float(method.removeprefix("feedback_")) if method.startswith("feedback_") else None,
            **values,
        })
    unresolved = positives - set(predictions.gene_id)
    pd.DataFrame([{"gene_id": gene, "reason": "outside_candidate_universe"} for gene in sorted(unresolved, key=int)],
                 columns=["gene_id", "reason"]).to_parquet(
        folder / disease.replace(":", "_") / "evaluation_audit.parquet", index=False,
    )
    if selected_strength is not None:
        chosen = next(row for row in records if row["method"] == f"feedback_{selected_strength:g}")
        records.append({**chosen, "method": "feedback_selected"})
    return records


def run_benchmark(
    config: dict[str, Any], *, run_id: str, folds: Sequence[int] = (0, 1, 2, 3, 4),
    resume: bool = False, limit: int | None = None,
) -> Path:
    """Run validation choice before held-out test evaluation, on one shared graph per fold."""
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", run_id) or run_id in {".", ".."}
        or not folds or len(set(folds)) != len(folds) or any(f < 0 for f in folds)
        or (limit is not None and limit < 1)
    ):
        raise ValueError("Unsafe run id, invalid folds or limit")
    paths = config["resolved_paths"]
    folder = paths["output_root"] / run_id / "benchmark"
    _safe_destination(folder, paths)
    contract = _contract(config, folds, limit)
    signature = _digest(contract)
    contract_path = folder / "contract.json"
    if folder.exists():
        if not resume or not contract_path.exists():
            raise FileExistsError("Existing benchmark requires explicit --resume and a matching contract")
        if json.loads(contract_path.read_text(encoding="utf-8"))["sha256"] != signature:
            raise ValueError("Resume contract differs: input data, configuration or software version changed")
    else:
        folder.mkdir(parents=True)
        write_json(contract_path, {"sha256": signature, "contract": contract})
    lock_path = folder / "run.lock"
    with lock_path.open("x", encoding="utf-8") as lock:
        lock.write(signature)
    logger, errors, test_records = configure_logger(), [], []
    status = {"status": "running", "contract_sha256": signature, "system_version": __version__}
    write_json(folder / "manifest.json", status)
    try:
        strengths = sorted(map(float, config.get("benchmark", {}).get("feedback_strengths", [0., .1, .25, .5])))
        if .5 not in strengths:
            raise ValueError("The fixed 0.1-system feedback comparator requires strength 0.5 in the grid")
        store = FrozenHiPhiveStore(
            paths["hiphive_store"], expected_params=str(config["ranking"].get("prioritiser_params", "")),
        ) if config["ranking"]["engine"] == "hiphive" else None
        hpo = pd.read_parquet(paths["processed"] / "hpo_nodes.parquet")
        phenotypes = pd.read_parquet(paths["processed"] / "cardiovascular_disease_phenotypes.parquet")
        assignments = pd.read_parquet(paths["folds"] / "disease_fold_assignments.parquet")
        families = assignments.set_index("disease_id").disease_family_id.astype(str).to_dict()
        candidate_order = None
        expected_test_count = 0
        excluded_validation = set(config.get("benchmark", {}).get("selection_excluded_diseases", []))
        for fold in folds:
            graph = load_fold_graph(paths, fold, config["relation_budget"], None)
            candidates = tuple(graph.node_map.loc[graph.node_map.node_type.eq("gene"), "node_id"].astype(str))
            if candidate_order is not None and candidates != candidate_order:
                raise ValueError("Fold candidate universes differ: same-universe benchmark rejected")
            candidate_order = candidates
            fold_dir = folder / f"fold_{fold}"
            fold_dir.mkdir(exist_ok=True)
            graph_dir = fold_dir / "graph"
            graph_manifest_path = fold_dir / "graph_manifest.json"
            if not graph_dir.exists():
                _safe_destination(graph_dir, paths)
                write_graph_outputs(GraphResult(
                    graph.node_map, graph.relations,
                    compose_transition_matrix(graph.relations, config["relation_budget"]), graph.qc,
                ), graph_dir)
                graph.audit.to_parquet(fold_dir / "graph_audit.parquet", index=False)
                write_json(graph_manifest_path, {
                    **graph.manifest, "output_sha256": {
                        path.name: file_hash(path) for path in sorted(graph_dir.iterdir()) if path.is_file()
                    },
                })
            else:
                saved_graph = json.loads(graph_manifest_path.read_text(encoding="utf-8"))
                if (
                    saved_graph["transition_sha256"] != graph.manifest["transition_sha256"]
                    or any(file_hash(graph_dir / name) != value for name, value in saved_graph["output_sha256"].items())
                ):
                    raise ValueError("Shared graph artifact checksum mismatch on resume")
            validation = []
            val_dir = fold_dir / "validation"
            val_dir.mkdir(exist_ok=True)
            val_diseases = sorted(graph.validation - excluded_validation)
            if limit is not None:
                val_diseases = val_diseases[:limit]
            for i, disease in enumerate(val_diseases):
                logger.info("stage=validation fold=%s query=%s index=%s/%s", fold, disease, i + 1, len(val_diseases))
                try:
                    frozen = _freeze_query(val_dir, disease, graph, config, strengths, hpo, phenotypes, store, resume=resume)
                    validation.extend(row for row in _evaluate_frozen(
                        frozen, disease, val_dir, config, families[disease], "validation",
                    ) if row["method"].startswith("feedback_"))
                except (ValueError, FileNotFoundError) as error:
                    errors.append({"fold": fold, "split": "validation", "disease_id": disease, "reason": str(error)})
                    logger.error("stage=query_failed fold=%s query=%s error=%s", fold, disease, error)
            val_table = pd.DataFrame(validation)
            if val_table.empty:
                raise ValueError(f"Fold {fold} has no usable validation queries; cannot select feedback")
            strength, choices = select_feedback(
                val_table, config.get("benchmark", {}).get("selection_metric", "recall_at_20"),
            )
            val_table.to_parquet(fold_dir / "validation_metrics.parquet", index=False)
            selection = {
                "selected_strength": strength, "selection_metric": config.get("benchmark", {}).get("selection_metric", "recall_at_20"),
                "test_labels_used": False, "choices": choices.to_dict("records"),
                "excluded_previously_inspected_diseases": sorted(excluded_validation),
                "tie_breaker": "lower_feedback_strength", "validation_count": len(val_diseases),
            }
            selection_path = fold_dir / "selection.json"
            if selection_path.exists() and json.loads(selection_path.read_text(encoding="utf-8")) != selection:
                raise ValueError("Frozen feedback choice differs on resume")
            write_json(selection_path, selection)
            test_dir = fold_dir / "test"
            test_dir.mkdir(exist_ok=True)
            diseases = sorted(graph.test)
            if limit is not None:
                diseases = diseases[:limit]
            expected_test_count += len(diseases)
            for i, disease in enumerate(diseases):
                logger.info("stage=test fold=%s query=%s index=%s/%s selected=%s", fold, disease, i + 1, len(diseases), strength)
                try:
                    frozen = _freeze_query(
                        test_dir, disease, graph, config, sorted({0., .5, strength}), hpo, phenotypes, store, resume=resume,
                    )
                    test_records.extend(_evaluate_frozen(
                        frozen, disease, test_dir, config, families[disease], "test", strength,
                    ))
                except (ValueError, FileNotFoundError) as error:
                    errors.append({"fold": fold, "split": "test", "disease_id": disease, "reason": str(error)})
                    logger.error("stage=query_failed fold=%s query=%s error=%s", fold, disease, error)
            pd.DataFrame(test_records).to_parquet(folder / "disease_metrics.parquet", index=False)
        metrics = pd.DataFrame(test_records)
        if metrics.empty:
            raise ValueError("No frozen test predictions could be evaluated")
        # Only fixed comparators and validation-selected feedback belong to primary summary.
        summary_input = metrics.loc[metrics.method.isin({"rwr", "hiphive", "feedback_0", "feedback_0.5", "feedback_selected"})]
        settings = config.get("benchmark", {})
        summary, deltas = aggregate_metrics(
            summary_input, runs=int(settings.get("bootstrap_runs", 1000)),
            seed=config["seed"], confidence=float(settings.get("confidence_level", .95)),
        )
        summary.to_parquet(folder / "summary.parquet", index=False)
        deltas.to_parquet(folder / "paired_deltas.parquet", index=False)
        pd.DataFrame(errors, columns=["fold", "split", "disease_id", "reason"]).to_parquet(folder / "query_errors.parquet", index=False)
        completed = metrics[["fold", "disease_id"]].drop_duplicates().shape[0]
        write_json(folder / "manifest.json", {
            **status, "status": "complete" if not errors and limit is None else "partial",
            "expected_test_diseases": expected_test_count, "completed_test_diseases": completed,
            "query_error_count": len(errors), "same_input_comparison": True,
            "historical_v0_is_not_a_controlled_comparator": True, "runtime": runtime_versions(),
            "primary_protocol": "knowledge_assisted" if store is not None else "train_only_network",
            "strict_discovery_allowed": False if store is not None else None,
            "test_labels_read_after_prediction_freeze": True, "validation_only_selection": True,
            "external_evidence_used": False, "candidate_count": len(candidate_order or ()),
            "output_sha256": {name: file_hash(folder / name) for name in (
                "summary.parquet", "paired_deltas.parquet", "disease_metrics.parquet", "query_errors.parquet",
            )},
        })
        _write_summary(folder, summary, deltas)
        logger.info("stage=benchmark_complete diseases=%s errors=%s output=%s", completed, len(errors), folder)
        return folder
    except Exception as error:
        write_json(folder / "manifest.json", {**status, "status": "failed", "error": str(error)})
        pd.DataFrame(errors, columns=["fold", "split", "disease_id", "reason"]).to_parquet(folder / "query_errors.parquet", index=False)
        raise
    finally:
        lock_path.unlink(missing_ok=True)


def _write_summary(folder: Path, summary: pd.DataFrame, deltas: pd.DataFrame) -> None:
    from cardio_mechanism_system.report import _markdown_table

    overall = summary.loc[summary.scope.eq("overall")]
    view = overall.pivot(index="method", columns="metric", values="estimate").reset_index()
    text = (
        "# Cardio Mechanism System 0.2 — 同输入评测\n\n"
        "所有方法共享当前清洗数据、候选基因和训练图；不等同于历史 V0 的旧输入。\n"
        "HiPhive 为知识辅助检索，不能据此证明严格无泄漏新基因发现。\n"
        "有标签但无候选覆盖的疾病计零；无标签不生成恢复指标。首阳性排名中位数只使用存在的排名。\n"
        "置信区间按疾病家族重采样，只反映当前队列抽样不确定性。\n"
        "零反馈与 RWR 应完全一致；feedback_selected 仅由对应验证集选择。\n\n"
        "## 完整绝对结果\n\n" + _markdown_table(view)
        + "\n\n## 家族聚类 Bootstrap 置信区间\n\n" + _markdown_table(overall)
        + "\n\n## 相对于同输入 RWR 的配对差异\n\n" + _markdown_table(deltas.loc[deltas.scope.eq("overall")])
        + "\n\n逐疾病/逐折/缺失审计见 Parquet、各折 selection.json 和 manifest.json。反馈强度并非根据测试结果选择。\n"
    )
    (folder / "REPORT.md").write_text(text, encoding="utf-8")
