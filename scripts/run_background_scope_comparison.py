"""Controlled cohort-only versus all-disease background, with a frozen case."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path, PureWindowsPath
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import build_background_edges, source_fingerprint
from phenotype_network_v0.data.background_scope import (
    ARMS, FIXED_RELATIONS, edge_coverage, reviewed_supports, select_scope, verify_edge_sources,
)
from phenotype_network_v0.data.clingen_experiment import aggregate_metrics, paired_intervals
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import (
    _sparse_hash, build_heterogeneous_graph, write_graph_outputs,
)
from phenotype_network_v0.models.rwr import build_seed_matrix, rank_rwr_query, run_rwr, rwr_config_hash
from cardio_mechanism_system.io import configure_logger

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict[str, Any]:
    """Read UTF-8 frozen metadata."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Publish new metadata without overwriting earlier runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def fingerprints(paths: dict[str, Path]) -> dict[str, Any]:
    """Use portable content identities, not machine-specific absolute paths."""
    return {name: source_fingerprint(path) for name, path in paths.items()}


def configuration(data_root: Path, parent_run: str, trace_run: str) -> dict[str, Any]:
    """Reuse frozen parent settings without relaxing the default graph loader."""
    for name in (parent_run, trace_run):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("Unsafe parent run identifier")
    config = load_config(ROOT / "configs/clingen_rwr_experiment.yaml")
    return {
        "data_root": data_root.resolve(), "parent_run": parent_run, "trace_run": trace_run,
        "fold_count": int(config["number_of_folds"]), "relation_budget": config["relation_budget"],
        "rwr": config["rwr"], "clip_quantile": float(config["folds"]["weight_clip_quantile"]),
        "seed": int(config["random_seed"]), "bootstrap_iterations": 2000,
        "case_alpha": .30,
    }


def inputs(settings: dict[str, Any]) -> dict[str, Path]:
    """Explicit frozen input allowlist; never open external validation resources."""
    root = settings["data_root"]
    parent = root / "data/processed/clingen_rwr" / settings["parent_run"]
    parent_out = root / "outputs/clingen_rwr" / settings["parent_run"]
    trace_out = root / "outputs/cases/evidence_tracing" / settings["trace_run"]
    trace_data = root / "data/processed/case_evidence_trace" / settings["trace_run"]
    # The trace contract defines the frozen case; relative-to-root relocation
    # makes a copied data tree usable without editing its historical contracts.
    trace = read_json(trace_out / "contract.json")
    recorded = trace["inputs"]["edges"]["path"]
    path_type = PureWindowsPath if re.match(r"^[A-Za-z]:", recorded) else Path
    old_root = path_type(recorded).parents[3]

    def relocate(value: str) -> Path:
        return root.joinpath(*path_type(value).relative_to(old_root).parts)

    case = relocate(trace["inputs"]["case_contract"]["path"]).parent
    comparison = read_json(case / "manifest.json")
    report = case.parent / path_type(comparison["report_directory"]).name
    paths = {
        "parent_contract": parent_out / "contract.json",
        "parent_preparation": parent_out / "preparation.json",
        "parent_manifest": parent_out / "manifest.json",
        "trace_contract": trace_out / "contract.json", "trace_manifest": trace_out / "manifest.json",
        "review": trace_data / "reviewable_exact_assertions.parquet",
        "trace_coverage": trace_data / "candidate_coverage.parquet",
        "case_contract": case / "contract.json", "case_manifest": case / "manifest.json",
        "case_ranking": report / "rwr_ranking.parquet",
        "hiphive_ranking": report / "primary_ranking.parquet",
        "candidates": root / "data/folds/candidate_gene_universe.parquet",
        "queries": root / "data/processed/cardiovascular_disease_phenotypes.parquet",
        "labels_evaluation_only": root / "data/processed/cardiovascular_disease_genes.parquet",
        "assignments": root / "data/folds/disease_fold_assignments.parquet",
        **{name: root / "data/processed" / filename for name, filename in {
            "hpo_nodes": "hpo_nodes.parquet", "hpo_edges": "hpo_edges.parquet",
            "string_edges": "string_gene_edges_700.parquet",
            "reactome_gene_pathway": "reactome_gene_pathway.parquet",
            "pathways": "reactome_pathways.parquet", "pathway_hierarchy": "reactome_pathway_hierarchy.parquet",
        }.items()},
    }
    for fold in range(settings["fold_count"]):
        prefix = f"fold_{fold}"
        paths.update({
            f"{prefix}_{name}": parent / prefix / "matched_control" / file
            for name, file in {
                "p": "phenotype_sources.parquet", "g": "gene_sources.parquet",
                "allowed": "allowed_diseases.parquet", "parent_edges": "phenotype_gene_edges.parquet",
            }.items()
        })
        paths[f"{prefix}_ic"] = root / f"data/processed/background_expansion/{prefix}/train_hpo_ic.parquet"
        paths[f"{prefix}_blocked"] = root / f"data/processed/background_expansion/{prefix}/embargo.parquet"
        paths[f"{prefix}_alpha"] = root / f"outputs/rankings/{prefix}/rwr/validation_metrics.json"
        for part in ("train", "val", "test"):
            paths[f"{prefix}_{part}"] = root / f"data/folds/{prefix}/{part}_diseases.txt"
    return paths


def roots(settings: dict[str, Any], run_id: str) -> tuple[Path, Path, Path]:
    """Keep dedicated run trees away from raw/default/parent data."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    root = settings["data_root"]
    return (
        root / "data/processed/background_scope" / run_id,
        root / "data/graphs/background_scope" / run_id,
        root / "outputs/background_scope" / run_id,
    )


def code_identity() -> dict[str, Any]:
    """Fingerprint the adapter and reused scientific implementation."""
    files = ["scripts/run_background_scope_comparison.py", "src/phenotype_network_v0/data/background_scope.py",
             "src/phenotype_network_v0/data/background_expansion.py", "src/phenotype_network_v0/data/fold_builder.py",
             "src/phenotype_network_v0/data/clingen_experiment.py", "src/phenotype_network_v0/models/rwr.py",
             "src/phenotype_network_v0/graph/graph_builder.py", "src/phenotype_network_v0/evaluation/ranking_metrics.py"]
    return fingerprints({name: ROOT / name for name in files})


def policy(settings: dict[str, Any]) -> dict[str, Any]:
    """Freeze scientific decisions before any new predictions."""
    return {
        **{name: value for name, value in settings.items() if name != "data_root"},
        "arms": list(ARMS), "gate": "same_frozen_eligible_positive_parent",
        "ic": "same_frozen_strict_cohort_training_ic_in_both_arms",
        "benchmark_alpha": "fixed_historical_validation_per_fold",
        "case_labels": "never_read_no_accuracy_metrics",
        "benchmark_labels": "only_read_after_all_predictions_verified",
        "external_validation": "never_read", "default_graph_modified": False,
        "selection": "all_permitted_backgrounds_not_13_gene_whitelist",
        "benchmark": "repeatedly_used_development_folds_not_independent_validation",
        "source_join": "unchanged_canonical_disease_projection_not_new_experimental_hpo_gene_assertions",
        "historical_case": "descriptive_only_different_embargo_gate_ic",
        "case_isolation": "frozen_fold0_embargo_not_target_family_discovery_split",
    }


def assert_contract(settings: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Reject drift on resume and before evaluation."""
    output = roots(settings, run_id)[2]
    contract = read_json(output / "contract.json")
    if (contract["inputs"] != fingerprints(inputs(settings)) or contract["code"] != code_identity()
            or contract["policy"] != policy(settings)):
        raise ValueError("Frozen inputs/code/policy changed")
    return contract


def check_parent(settings: dict[str, Any], paths: dict[str, Path]) -> None:
    """Check reused source artifacts against their frozen upstream manifests."""
    contract = read_json(paths["parent_contract"])
    prepared = read_json(paths["parent_preparation"])
    manifest = read_json(paths["parent_manifest"])
    trace = read_json(paths["trace_contract"])
    trace_manifest = read_json(paths["trace_manifest"])
    case_manifest = read_json(paths["case_manifest"])
    if (manifest["status"] != "complete" or prepared["status"] != "complete"
            or trace_manifest["status"] != "complete"
            or trace["heldout_dg_labels"] != "never_read"
            or case_manifest["labels_used"] is not False):
        raise ValueError("Parent audit/case incomplete or labelled")
    parent = settings["data_root"] / "data/processed/clingen_rwr" / settings["parent_run"]
    for fold in range(settings["fold_count"]):
        for name in ("p", "g", "allowed", "parent_edges"):
            path = paths[f"fold_{fold}_{name}"]
            if source_fingerprint(path) != prepared["artifacts"][path.relative_to(parent).as_posix()]:
                raise ValueError("Frozen parent source changed")
        for name, old in (("ic", "ic"), ("blocked", "blocked"), ("train", "train"),
                          ("val", "val"), ("test", "test"), ("alpha", "historical_alpha")):
            if source_fingerprint(paths[f"fold_{fold}_{name}"]) != contract["inputs"][f"fold_{fold}_{old}"]:
                raise ValueError("Frozen split/IC/embargo changed")
    for name, old in (("candidates", "candidates"), ("queries", "queries"),
                      ("assignments", "assignments"), ("labels_evaluation_only", "base_g_train_filtered"),
                      *[(n, n) for n in ("hpo_nodes", "hpo_edges", "string_edges",
                                        "reactome_gene_pathway", "pathways", "pathway_hierarchy")]):
        if source_fingerprint(paths[name]) != contract["inputs"][old]:
            raise ValueError(f"Frozen common input changed: {name}")
    for name, table in (("review", "reviewable_exact_assertions.parquet"),
                        ("trace_coverage", "candidate_coverage.parquet")):
        if source_fingerprint(paths[name])["sha256"] != trace_manifest["processed_sha256"][table]:
            raise ValueError("Frozen evidence trace changed")
    if source_fingerprint(paths["case_contract"])["sha256"] != trace["inputs"]["case_contract"]["sha256"]:
        raise ValueError("Frozen case contract changed")
    for name in ("case_ranking", "hiphive_ranking"):
        report_manifest = read_json(paths[name].parent / "manifest.json")
        if source_fingerprint(paths[name])["sha256"] != report_manifest["output_sha256"][paths[name].name]:
            raise ValueError("Historical case ranking changed")


def prepare(settings: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Build both scope arms from the same already gated sources."""
    data, graphs, output = roots(settings, run_id)
    if any(path.exists() for path in (data, graphs, output)):
        raise FileExistsError("Refusing to overwrite a previous/incomplete run")
    paths = inputs(settings)
    check_parent(settings, paths)
    case = read_json(paths["case_contract"])
    if (len(case["hpo_ids"]) != 1
            or float(case["effective_parameters"]["propagation"]["alpha"]) != settings["case_alpha"]):
        raise ValueError("Adapter requires the frozen single-HPO case and unchanged case alpha")
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "inputs": fingerprints(paths),
        "code": code_identity(), "policy": policy(settings), "case_fold": case["graph"]["fold"],
        "disease_id": case["disease_id"], "hpo_ids": case["hpo_ids"],
    })
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    benchmark = set(pd.read_parquet(paths["assignments"]).disease_id)
    write_json(output / "case_scope.json", {
        "target_in_451_disease_benchmark": case["disease_id"] in benchmark,
        "case_is_knowledge_assisted_explanation_not_target_family_holdout": True,
        "target_assertions_allowed_in_new_case_graph": False,
        "embargo": "unchanged frozen fold embargo; not a newly created target-family test split",
    })
    summaries = []
    for fold in range(settings["fold_count"]):
        key = f"fold_{fold}"
        blocked = set(pd.read_parquet(paths[f"{key}_blocked"]).disease_id)
        allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
        parts = {part: set(paths[f"{key}_{part}"].read_text().split())
                 for part in ("train", "val", "test")}
        train = parts["train"] - blocked
        if ((parts["train"] & (parts["val"] | parts["test"])) or parts["val"] & parts["test"]
                or set.union(*parts.values()) != benchmark or (allowed & benchmark) != train
                or not (parts["val"] | parts["test"]) <= blocked):
            raise ValueError("Invalid split/embargo")
        phenotypes, genes = (pd.read_parquet(paths[f"{key}_{name}"]) for name in ("p", "g"))
        if fold == case["graph"]["fold"] and (
            case["disease_id"] in set(phenotypes.disease_id) | set(genes.disease_id)
        ):
            raise ValueError("Case target has direct assertions in background")
        for arm in ARMS:
            folder = data / key / arm
            folder.mkdir(parents=True)
            p, g, audit, qc = select_scope(phenotypes, genes, allowed, train, blocked,
                                          expanded=arm == "all_disease")
            scope = allowed if arm == "all_disease" else train
            edges, outside, edge_qc = build_background_edges(
                p, g, scope, pd.read_parquet(paths[f"{key}_ic"]), candidates, settings["clip_quantile"],
            )
            verify_edge_sources(edges, scope, blocked, candidates)
            if arm == "all_disease":
                pd.testing.assert_frame_equal(edges, pd.read_parquet(paths[f"{key}_parent_edges"]))
            # Both retained assertions and excluded original rows remain available.
            for name, table in {
                "phenotype_sources": p, "gene_sources": g, "scope_exclusions": audit,
                "phenotype_gene_edges": edges, "outside_candidates": outside,
                "allowed_diseases": pd.DataFrame({"disease_id": sorted(scope)}),
            }.items():
                table.to_parquet(folder / f"{name}.parquet", index=False)
            entry = {"fold": fold, "arm": arm, "selection": qc, "edges": edge_qc,
                     "embargoed_contributors": 0, "allowed_diseases": len(scope)}
            if fold == case["graph"]["fold"]:
                entry["case_coverage"] = edge_coverage(edges, case["hpo_ids"])
            summaries.append(entry)
            logger.info("prepared fold=%d arm=%s genes=%d edges=%d", fold, arm,
                        edge_qc["output_connected_genes"], len(edges))
    write_json(output / "preparation.json", {
        "counts": summaries,
        "artifacts": {p.relative_to(data).as_posix(): source_fingerprint(p)
                      for p in sorted(data.rglob("*")) if p.is_file()},
    })
    assert_contract(settings, run_id)


def check_artifacts(folder: Path, entries: dict[str, Any]) -> None:
    """Reject altered files and paths escaping their declared run tree."""
    for relative, identity in entries.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder.resolve()) or source_fingerprint(path) != identity:
            raise ValueError(f"Artifact mismatch: {relative}")


def predict(settings: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Run full benchmark predictions plus a distinct single-HPO case query."""
    data, graphs, output = roots(settings, run_id)
    paths = inputs(settings)
    contract = assert_contract(settings, run_id)
    check_artifacts(data, read_json(output / "preparation.json")["artifacts"])
    common = {name: pd.read_parquet(paths[name]) for name in (
        "hpo_nodes", "hpo_edges", "candidates", "string_edges",
        "reactome_gene_pathway", "pathways", "pathway_hierarchy",
    )}
    common["relation_budget"] = settings["relation_budget"]
    candidates = tuple(common["candidates"].gene_id.astype(str))
    queries = pd.read_parquet(paths["queries"])
    for fold in range(settings["fold_count"]):
        key = f"fold_{fold}"
        ic = pd.read_parquet(paths[f"{key}_ic"])
        tests = tuple(sorted(paths[f"{key}_test"].read_text().split()))
        alpha = float(read_json(paths[f"{key}_alpha"])["selected_alpha"])
        if alpha not in settings["rwr"]["alpha_grid"]:
            raise ValueError("Historical alpha outside frozen grid")
        reference = None
        for arm in ARMS:
            folder, graph_folder = output / key / arm, graphs / key / arm
            if (folder / "prediction_qc.json").exists():
                qc = read_json(folder / "prediction_qc.json")
                check_artifacts(folder, qc["artifacts"])
                check_artifacts(graph_folder, qc["graph_artifacts"])
                logger.info("verified_resume fold=%d arm=%s", fold, arm)
                continue
            if folder.exists() or graph_folder.exists():
                raise FileExistsError("Incomplete prediction; choose a new run ID")
            graph = build_heterogeneous_graph(
                hpo_gene_edges=pd.read_parquet(data / key / arm / "phenotype_gene_edges.parquet"), **common,
            )
            if reference is not None:
                pd.testing.assert_frame_equal(reference.node_map, graph.node_map)
                if any(reference.qc["relation_sha256"][r] != graph.qc["relation_sha256"][r]
                       for r in FIXED_RELATIONS):
                    raise ValueError("Non-HPO-gene relations differ")
            reference = graph
            write_graph_outputs(graph, graph_folder)
            gene_rows = graph.node_map.loc[graph.node_map.node_type.eq("gene")]
            if tuple(gene_rows.node_id.astype(str)) != candidates:
                raise ValueError("Candidate order differs")
            jobs = [("benchmark", tests, queries, alpha)]
            if fold == contract["case_fold"]:
                # The exact frozen minimal input, not the full disease HPO profile.
                case_query = pd.DataFrame({
                    "disease_id": [contract["disease_id"]] * len(contract["hpo_ids"]),
                    "hpo_id": contract["hpo_ids"], "frequency_weight": 1.,
                })
                jobs.append(("case", (contract["disease_id"],), case_query, settings["case_alpha"]))
            folder.mkdir(parents=True)
            jobs_qc = {}
            for name, diseases, query, restart in jobs:
                seeds, seed_qc = build_seed_matrix(diseases, query, ic, graph.node_map)
                logger.info("propagation fold=%d arm=%s query=%s n=%d alpha=%.2f",
                            fold, arm, name, len(diseases), restart)
                result = run_rwr(graph.transition, seeds, alpha=restart,
                                 tolerance=float(settings["rwr"]["tolerance"]),
                                 max_iterations=int(settings["rwr"]["max_iterations"]))
                if not result.converged:
                    raise RuntimeError("RWR did not converge")
                writer = None
                try:
                    for column, disease in enumerate(diseases):
                        ranking = rank_rwr_query(
                            disease, result.scores[gene_rows.node_index.to_numpy(), column], candidates,
                            alpha=restart, iterations=result.iterations,
                            final_difference=float(result.final_differences[column]),
                            config_hash=rwr_config_hash(contract),
                        )
                        table = pa.Table.from_pandas(ranking, preserve_index=False)
                        if writer is None:
                            writer = pq.ParquetWriter(folder / f"{name}_rankings.parquet", table.schema,
                                                     compression="zstd")
                        writer.write_table(table)
                finally:
                    if writer is not None:
                        writer.close()
                jobs_qc[name] = {
                    "converged": result.converged, "iterations": result.iterations, "alpha": restart,
                    "final_difference": float(result.final_differences.max()),
                    "mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
                    "seed_sha256": hashlib.sha256(seeds.tobytes()).hexdigest(), "seed_qc": seed_qc,
                }
            write_json(folder / "prediction_qc.json", {
                "contract_hash": rwr_config_hash(contract), "jobs": jobs_qc,
                "artifacts": {p.name: source_fingerprint(p) for p in folder.glob("*.parquet")},
                "graph_artifacts": {p.name: source_fingerprint(p) for p in graph_folder.iterdir() if p.is_file()},
            })
    assert_contract(settings, run_id)


def verify_predictions(settings: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Independently rebuild edges/seeds and check all rankings before labels."""
    data, graphs, output = roots(settings, run_id)
    paths = inputs(settings)
    contract = assert_contract(settings, run_id)
    check_parent(settings, paths)
    check_artifacts(data, read_json(output / "preparation.json")["artifacts"])
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    universe = tuple(sorted(candidates, key=int))
    queries = pd.read_parquet(paths["queries"])
    checked = []
    for fold in range(settings["fold_count"]):
        key = f"fold_{fold}"
        blocked = set(pd.read_parquet(paths[f"{key}_blocked"]).disease_id)
        allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
        train = set(paths[f"{key}_train"].read_text().split()) - blocked
        ic = pd.read_parquet(paths[f"{key}_ic"])
        parent_p, parent_g = (pd.read_parquet(paths[f"{key}_{n}"]) for n in ("p", "g"))
        reference = None
        for arm in ARMS:
            source, folder, graph_folder = data / key / arm, output / key / arm, graphs / key / arm
            qc = read_json(folder / "prediction_qc.json")
            if qc["contract_hash"] != rwr_config_hash(contract):
                raise ValueError("Prediction contract mismatch")
            check_artifacts(folder, qc["artifacts"])
            check_artifacts(graph_folder, qc["graph_artifacts"])
            scope = allowed if arm == "all_disease" else train
            p, g, audit, _ = select_scope(parent_p, parent_g, allowed, train, blocked,
                                          expanded=arm == "all_disease")
            if fold == contract["case_fold"] and contract["disease_id"] in set(p.disease_id) | set(g.disease_id):
                raise ValueError("Target case assertion entered background")
            for name, frame in (("phenotype_sources", p), ("gene_sources", g), ("scope_exclusions", audit)):
                # Concatenating unlike assertion schemas creates NaN object
                # cells; Parquet restores them as None. Compare canonical Arrow
                # nulls without replacing biomedical values or dropping columns.
                expected_table = pa.Table.from_pandas(frame, preserve_index=False)
                if not expected_table.equals(pq.read_table(source / f"{name}.parquet")):
                    raise ValueError(f"Prepared source table differs: {name}")
            rebuilt, _, _ = build_background_edges(p, g, scope, ic, candidates, settings["clip_quantile"])
            edges = pd.read_parquet(source / "phenotype_gene_edges.parquet")
            pd.testing.assert_frame_equal(edges, rebuilt)
            verify_edge_sources(edges, scope, blocked, candidates)
            nodes = pd.read_parquet(graph_folder / "node_map.parquet")
            graph_qc = read_json(graph_folder / "graph_qc.json")
            transition = load_npz(graph_folder / "transition_matrix.npz")
            if (transition.shape != (len(nodes), len(nodes)) or not np.isfinite(transition.data).all()
                    or (transition.data < 0).any()
                    or not np.allclose(np.asarray(transition.sum(axis=1)).ravel(), 1., atol=1e-12, rtol=1e-12)
                    or _sparse_hash(transition) != graph_qc["transition_sha256"]):
                raise ValueError("Transition shape/normalization/identity mismatch")
            if tuple(nodes.loc[nodes.node_type.eq("gene"), "node_id"]) != universe:
                raise ValueError("Graph candidate identity/order changed")
            if reference is not None:
                pd.testing.assert_frame_equal(reference[0], nodes)
                if any(reference[1]["relation_sha256"][r] != graph_qc["relation_sha256"][r]
                       for r in FIXED_RELATIONS):
                    raise ValueError("Fixed graph relations differ")
                if reference[2] != {n: q["seed_sha256"] for n, q in qc["jobs"].items()}:
                    raise ValueError("Query seeds differ between arms")
            reference = (nodes, graph_qc, {n: q["seed_sha256"] for n, q in qc["jobs"].items()})
            # Rebuild from qualified source tables, not merely from self-reported
            # transition hashes. This also verifies the node/relationship mapping.
            rebuilt_graph = build_heterogeneous_graph(
                hpo_gene_edges=rebuilt, relation_budget=settings["relation_budget"],
                **{name: pd.read_parquet(paths[name]) for name in (
                    "hpo_nodes", "hpo_edges", "candidates", "string_edges",
                    "reactome_gene_pathway", "pathways", "pathway_hierarchy",
                )},
            )
            pd.testing.assert_frame_equal(nodes, rebuilt_graph.node_map)
            if _sparse_hash(rebuilt_graph.transition) != _sparse_hash(transition):
                raise ValueError("Transition differs from independently rebuilt sources")
            for relation in rebuilt_graph.relations:
                if _sparse_hash(load_npz(graph_folder / f"A_{relation}.npz")) != _sparse_hash(
                    rebuilt_graph.relations[relation]
                ):
                    raise ValueError("Stored relation differs from qualified source graph")
            expected_jobs = {"benchmark"} | ({"case"} if fold == contract["case_fold"] else set())
            if set(qc["jobs"]) != expected_jobs:
                raise ValueError("Missing prediction jobs")
            for job, job_qc in qc["jobs"].items():
                expected = (tuple(sorted(paths[f"{key}_test"].read_text().split())) if job == "benchmark"
                            else (contract["disease_id"],))
                alpha = (float(read_json(paths[f"{key}_alpha"])["selected_alpha"])
                         if job == "benchmark" else settings["case_alpha"])
                query = queries if job == "benchmark" else pd.DataFrame({
                    "disease_id": [contract["disease_id"]] * len(contract["hpo_ids"]),
                    "hpo_id": contract["hpo_ids"], "frequency_weight": 1.,
                })
                seeds, _ = build_seed_matrix(expected, query, ic, nodes)
                if (hashlib.sha256(seeds.tobytes()).hexdigest() != job_qc["seed_sha256"]
                        or job_qc["alpha"] != alpha or not job_qc["converged"]
                        or job_qc["iterations"] > settings["rwr"]["max_iterations"]
                        or job_qc["final_difference"] >= float(settings["rwr"]["tolerance"])
                        or job_qc["mass_error"] > 1e-9):
                    raise ValueError("Propagation or seed QC failed")
                rankings = pd.read_parquet(folder / f"{job}_rankings.parquet")
                if set(rankings.disease_id) != set(expected):
                    raise ValueError("Prediction query universe mismatch")
                for disease, ranking in rankings.groupby("disease_id"):
                    if (len(ranking) != len(candidates) or set(ranking.gene_id) != candidates
                            or ranking.gene_id.duplicated().any() or not np.isfinite(ranking.raw_rwr_score).all()
                            or ranking.raw_rwr_score.lt(0).any()
                            or ranking["rank"].tolist() != list(range(1, len(candidates) + 1))):
                        raise ValueError("Incomplete/invalid candidate rankings")
                    expected_order = ranking.assign(numeric_id=ranking.gene_id.astype("int64")).sort_values(
                        ["raw_rwr_score", "numeric_id"], ascending=[False, True], kind="stable",
                    ).gene_id.tolist()
                    if expected_order != ranking.gene_id.tolist():
                        raise ValueError("Nondeterministic score/tie order")
                # The one-case result is cheap to recompute independently. It
                # protects the central rank-movement claim against coherent
                # Parquet/hash edits; benchmark provenance uses the frozen
                # exhaustive rankings, numerical QC, and identical implementation.
                if job == "case":
                    recomputed = run_rwr(
                        rebuilt_graph.transition, seeds, alpha=alpha,
                        tolerance=float(settings["rwr"]["tolerance"]),
                        max_iterations=int(settings["rwr"]["max_iterations"]),
                    )
                    gene_rows = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy()
                    values = rankings.set_index("gene_id").loc[list(universe), "raw_rwr_score"].to_numpy()
                    if not recomputed.converged or not np.allclose(
                        values, recomputed.scores[gene_rows, 0], atol=1e-15, rtol=1e-12,
                    ):
                        raise ValueError("Case scores differ from independently recomputed RWR")
            checked.append({"fold": fold, "arm": arm, "forbidden_contributors": 0})
    return {"status": "passed", "fold_arms": checked, "external_validation_read": False,
            "case_labels_read": False, "source_edges_rebuilt": True}


def case_report(settings: dict[str, Any], run_id: str, contract: dict[str, Any]) -> dict[str, Any]:
    """Describe recovered evidence and rank movements without claiming accuracy."""
    data, _, output = roots(settings, run_id)
    paths = inputs(settings)
    fold = contract["case_fold"]
    blocked = set(pd.read_parquet(paths[f"fold_{fold}_blocked"]).disease_id)
    review = pd.read_parquet(paths["review"])
    coverage = []
    trace = pd.read_parquet(paths["trace_coverage"])
    ranks = trace[["gene_id", "gene_symbol", "rank"]].rename(columns={"rank": "hiphive_rank"})
    old = pd.read_parquet(paths["case_ranking"])[["gene_id", "rank"]].rename(
        columns={"rank": "historical_cohort_rank"})
    ranks = ranks.merge(old, on="gene_id", validate="1:1")
    for arm in ARMS:
        folder = data / f"fold_{fold}" / arm
        p, g, edges = (pd.read_parquet(folder / f"{name}.parquet")
                       for name in ("phenotype_sources", "gene_sources", "phenotype_gene_edges"))
        supports = reviewed_supports(review, p, g, edges, blocked)
        supports.to_parquet(output / f"case_reviewed_supports_{arm}.parquet", index=False)
        direct = set(edges.loc[edges.weight.gt(0) & edges.hpo_id.isin(contract["hpo_ids"]), "gene_id"])
        rank = pd.read_parquet(output / f"fold_{fold}/{arm}/case_rankings.parquet")
        ranks = ranks.merge(rank[["gene_id", "rank"]].rename(columns={"rank": f"{arm}_rank"}),
                            on="gene_id", validate="1:1")
        ranks[f"{arm}_direct_query_edge"] = ranks.gene_id.isin(direct)
        coverage.append({
            "arm": arm, **edge_coverage(edges, contract["hpo_ids"]),
            "hiphive_top100_with_direct_query_edge": int(
                (ranks.hiphive_rank.le(100) & ranks.gene_id.isin(direct)).sum()),
            "recovered_reviewed_assertions": int(supports.recovered_exact_support.sum()),
            "recovered_reviewed_genes": int(supports.loc[supports.recovered_exact_support, "gene_id"].nunique()),
            "top300_overlap_with_hiphive": len(set(rank.head(300).gene_id) & set(trace.head(300).gene_id)),
        })
    ranks.to_parquet(output / "case_gene_comparison.parquet", index=False)
    reviewed_genes = set(review.gene_id)
    selected = ranks.loc[ranks.gene_id.isin(reviewed_genes)].sort_values("hiphive_rank")
    selected.to_parquet(output / "case_reviewed_gene_ranks.parquet", index=False)
    return {"coverage": coverage, "reviewed_gene_ranks": selected.to_dict("records"),
            "case_accuracy": "not_evaluable_no_approved_labels", "historical_case_direct_genes": 3,
            "reviewed_gene_list_used_for_construction": False,
            "rank_movement_is_not_correctness": True}


def report(settings: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Open development labels only after all predictions and provenance pass."""
    data, _, output = roots(settings, run_id)
    if (output / "comparison.json").exists():
        raise FileExistsError("Report already exists")
    verification = verify_predictions(settings, run_id)
    contract = assert_contract(settings, run_id)
    case = case_report(settings, run_id, contract)
    paths = inputs(settings)
    logger.info("all_predictions_verified opening_development_evaluation_labels=true")
    labels = pd.read_parquet(paths["labels_evaluation_only"])
    known = {str(d): set(frame.gene_id.astype(str)) for d, frame in labels.groupby("disease_id")}
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    assignments = pd.read_parquet(paths["assignments"])[["disease_id", "disease_family_id"]]
    tables, fold_metrics, coverage = [], [], []
    for fold in range(settings["fold_count"]):
        for arm in ARMS:
            ranking = pd.read_parquet(output / f"fold_{fold}/{arm}/benchmark_rankings.parquet")
            edges = pd.read_parquet(data / f"fold_{fold}/{arm}/phenotype_gene_edges.parquet")
            rows = []
            for disease, group in ranking.groupby("disease_id", sort=True):
                positives = known[str(disease)]
                hit = group.loc[group.gene_id.isin(positives)]
                metric = evaluate_positive_ranks(
                    hit["rank"], candidate_gene_count=len(candidates),
                    reference_positive_count=len(positives), recall_ks=(10, 20, 500),
                )
                rows.append({
                    "disease_id": disease, "fold": fold, "arm": arm, **metric,
                    "reference_positives": len(positives), "candidate_positives": len(hit),
                })
            frame = pd.DataFrame(rows).merge(assignments, on="disease_id", validate="1:1")
            tables.append(frame)
            fold_metrics.append({"fold": fold, "arm": arm, **aggregate_metrics(frame)})
            coverage.append({"fold": fold, "arm": arm, **edge_coverage(edges, [])})
    metrics = pd.concat(tables, ignore_index=True)
    if metrics.duplicated(["arm", "disease_id"]).any():
        raise ValueError("Repeated outer test query")
    absolute = {arm: aggregate_metrics(metrics.loc[metrics.arm.eq(arm)]) for arm in ARMS}
    # The reused bootstrap has fixed legacy arm names. Relabel only its input,
    # record the mapping, and leave all reported experiment names unambiguous.
    boot = metrics.assign(arm=metrics.arm.map({"cohort_only": "matched_control", "all_disease": "plus_clingen"}))
    intervals = paired_intervals(boot, seed=settings["seed"], iterations=settings["bootstrap_iterations"])
    intervals["comparison"] = "all_disease_minus_cohort_only"
    intervals["legacy_input_aliases"] = {"matched_control": "cohort_only", "plus_clingen": "all_disease"}
    delta = metrics.pivot(index="disease_id", columns="arm", values="mrr")
    differences = delta.all_disease - delta.cohort_only
    result = {
        "absolute_metrics": absolute, "per_fold": fold_metrics, "paired_uncertainty": intervals,
        "per_disease_direction": {"higher_mrr": int(differences.gt(0).sum()),
                                  "lower_mrr": int(differences.lt(0).sum()),
                                  "equal_mrr": int(differences.eq(0).sum())},
        "case": case, "verification": verification, "policy": policy(settings),
    }
    metrics.to_parquet(output / "per_disease_metrics.parquet", index=False)
    pd.DataFrame(fold_metrics).to_parquet(output / "per_fold_metrics.parquet", index=False)
    pd.DataFrame(coverage).to_parquet(output / "coverage.parquet", index=False)
    write_json(output / "comparison.json", result)
    lines = ["# Matched disease-background scope comparison", "",
             "New scope-only development experiment. Default system unchanged.", "",
             "| Metric | Cohort only | All disease |", "|---|---:|---:|"]
    for metric in absolute[ARMS[0]]:
        lines.append(f"| {metric} | {absolute[ARMS[0]][metric]} | {absolute[ARMS[1]][metric]} |")
    lines += ["", "## Frozen coronary case (no approved accuracy labels)", "",
              "| Arm | Direct query genes | Annotated candidates | Recovered reviewed genes |",
              "|---|---:|---:|---:|"]
    for row in case["coverage"]:
        lines.append(f"| {row['arm']} | {row['direct_query_genes']} | "
                     f"{row['annotated_candidate_genes']} | {row['recovered_reviewed_genes']} |")
    lines += ["", "Rank movements are not case accuracy or biological validation.",
              "Historical case: 3 direct genes; descriptive only (different gate/embargo/IC).",
              "All 15 reviewed source supports are checked AFTER the full graph is built.",
              "Intervals are exploratory; development folds and family anchors are not independent.",
              "Default HiPhive primary ranking, network, modules and external evidence remain unchanged.", ""]
    with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    assert_contract(settings, run_id)
    write_json(output / "manifest.json", {
        "status": "complete",
        "artifacts": {p.relative_to(output).as_posix(): source_fingerprint(p)
                      for p in sorted(output.rglob("*")) if p.is_file()},
    })
    logger.info("comparison_complete metrics=%s case_coverage=%s", absolute, case["coverage"])


def main() -> None:
    """Expose separate immutable prepare/run/report/verify stages for servers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--parent-run", default="clingen_rwr_20261020")
    parser.add_argument("--trace-run", default="coronary_trace_20261022_final")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("all", "prepare", "run", "report", "verify"), default="all")
    args = parser.parse_args()
    settings = configuration(args.data_root, args.parent_run, args.trace_run)
    logger = configure_logger()
    if args.stage in {"prepare", "all"}:
        prepare(settings, args.run_id, logger)
    if args.stage in {"run", "all"}:
        predict(settings, args.run_id, logger)
    if args.stage in {"report", "all"}:
        report(settings, args.run_id, logger)
    if args.stage == "verify":
        checked = verify_predictions(settings, args.run_id)
        output = roots(settings, args.run_id)[2]
        if (output / "manifest.json").exists():
            check_artifacts(output, read_json(output / "manifest.json")["artifacts"])
        logger.info("independent_verification=%s", checked)


if __name__ == "__main__":
    main()
