"""Frozen same-candidate human/mouse ranking experiment; no default model changes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import build_background_edges, source_fingerprint
from phenotype_network_v0.data.background_scope import verify_edge_sources
from phenotype_network_v0.data.channel_inputs import (
    canonicalize_gene_sources, canonicalize_string, identity_lookup,
)
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import (
    _sparse_hash, build_heterogeneous_graph, write_graph_outputs,
)
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.evidence_channels import (
    ARMS, CUTOFFS, SCOPES, fuse_channels, mouse_query_max_scores, score_ranks, tie_diagnostics,
)
from phenotype_network_v0.models.rwr import build_seed_matrix, run_rwr

ROOT = Path(__file__).resolve().parents[1]
PARENT = runpy.run_path(str(ROOT / "scripts/prepare_reactome_snapshot.py"))
read_json, write_json, safe, run_name = (PARENT[n] for n in ("read_json", "write_json", "safe", "run_name"))
CODE_FILES = (
    "scripts/run_evidence_channels.py", "scripts/prepare_reactome_snapshot.py",
    "src/phenotype_network_v0/models/evidence_channels.py",
    "src/phenotype_network_v0/data/channel_inputs.py",
    "src/phenotype_network_v0/data/background_expansion.py",
    "src/phenotype_network_v0/data/background_scope.py",
    "src/phenotype_network_v0/data/fold_builder.py",
    "src/phenotype_network_v0/graph/graph_builder.py",
    "src/phenotype_network_v0/models/rwr.py",
    "src/phenotype_network_v0/evaluation/ranking_metrics.py",
)


def fingerprints(root: Path, paths: list[Path]) -> dict[str, Any]:
    """Record portable relative path identities."""
    return {p.relative_to(root).as_posix(): source_fingerprint(p) for p in paths}


def check_files(root: Path, expected: dict[str, Any]) -> None:
    """Reject missing, changed or escaping files."""
    for name, identity in expected.items():
        if source_fingerprint(safe(root, name)) != identity:
            raise ValueError(f"Frozen artifact changed: {name}")


def folders(root: Path, run_id: str) -> tuple[Path, Path, Path]:
    """Resolve dedicated data/graph/output trees; never reuse historical locations."""
    name = run_name(run_id)
    return tuple(root / p / name for p in (
        "data/processed/evidence_channels", "data/graphs/evidence_channels", "outputs/evidence_channels",
    ))


def configuration(root: Path, value: dict[str, Any]) -> dict[str, Any]:
    """Inherit graph weights, clipping and historical fold alpha policy unchanged."""
    settings = dict(value)
    for key in ("scope_run", "catalogue_run", "candidate_run", "reactome_run"):
        run_name(settings[key])
    parent = read_json(root / "outputs/background_scope" / settings["scope_run"] / "contract.json")
    settings.update({key: parent["policy"][key] for key in ("fold_count", "relation_budget", "rwr", "clip_quantile")})
    if int(settings["batch_size"]) < 1 or int(settings["bootstrap_iterations"]) < 1:
        raise ValueError("Invalid batch/bootstrap configuration")
    return settings


def source_paths(root: Path, s: dict[str, Any]) -> dict[str, Path]:
    """Validate complete frozen parents; enumerate prediction-only inputs explicitly."""
    paths: dict[str, Path] = {}
    for kind, name, codes in (
        ("cross_species_evidence", s["catalogue_run"], PARENT["CATALOGUE_CODE"]),
        ("candidate_scope", s["candidate_run"], PARENT["CANDIDATE_CODE"]),
        ("reactome_snapshot", s["reactome_run"], PARENT["CODE_FILES"]),
    ):
        data, output = root / "data/processed" / kind / name, root / "outputs" / kind / name
        contract = PARENT["check_frozen_run"](root, data, output, codes)
        for part in ("contract", "manifest", "summary"):
            paths[f"{kind}_{part}"] = output / f"{part}.json"
        if kind == "candidate_scope" and contract["policy"]["source_run"] != s["catalogue_run"]:
            raise ValueError("Candidate/catalogue lineage mismatch")
        if kind == "reactome_snapshot" and (
            contract["policy"]["candidate_run"] != s["candidate_run"]
            or contract["policy"]["catalogue_run"] != s["catalogue_run"]
            or not read_json(output / "summary.json")["gate_passed"]
        ):
            raise ValueError("Reactome lineage/gate mismatch")
        if kind == "cross_species_evidence" and contract["policy"]["source_run"] != s["scope_run"]:
            raise ValueError("Cross-species background lineage mismatch")
    scope_data = root / "data/processed/background_scope" / s["scope_run"]
    scope_out = root / "outputs/background_scope" / s["scope_run"]
    parent = read_json(scope_out / "contract.json")
    if read_json(scope_out / "manifest.json")["status"] != "complete":
        raise ValueError("Incomplete background parent")
    check_files(ROOT, parent["code"])
    check_files(scope_data, read_json(scope_out / "preparation.json")["artifacts"])
    check_files(scope_out, read_json(scope_out / "manifest.json")["artifacts"])
    paths.update({f"scope_{part}": scope_out / f"{part}.json"
                  for part in ("contract", "manifest", "preparation")})
    catalogue = root / "data/processed/cross_species_evidence" / s["catalogue_run"]
    candidate = root / "data/processed/candidate_scope" / s["candidate_run"]
    reactome = root / "data/processed/reactome_snapshot" / s["reactome_run"]
    paths.update({
        "catalogue": catalogue / "candidates.parquet",
        "id_mapping": catalogue / "gene_id_decisions.parquet",
        "mouse_edges": catalogue / "mouse_mp_gene_edges.parquet",
        "candidates": candidate / "candidates.parquet",
        "queries": root / "data/processed/cardiovascular_disease_phenotypes.parquet",
        "assignments": root / "data/folds/disease_fold_assignments.parquet",
        **{key: root / "data/processed" / file for key, file in {
            "hpo_nodes": "hpo_nodes.parquet", "hpo_edges": "hpo_edges.parquet",
            "string_edges": "string_gene_edges_700.parquet",
        }.items()},
    })
    for key in ("queries", "assignments", "hpo_nodes", "hpo_edges", "string_edges"):
        if source_fingerprint(paths[key]) != parent["inputs"][key]:
            raise ValueError(f"Background common input changed: {key}")
    for arm, prefix in (("human_complete", ""), ("human_legacy", "legacy_recleaned_")):
        for key in ("gene_pathway", "pathways", "hierarchy"):
            paths[f"{arm}_{key}"] = reactome / f"{prefix}{key}.parquet"
    for fold in range(s["fold_count"]):
        key = f"fold_{fold}"
        for part in ("train", "val", "test"):
            paths[f"{key}_{part}"] = root / f"data/folds/{key}/{part}_diseases.txt"
        paths.update({
            f"{key}_{name}": scope_data / key / "all_disease" / file
            for name, file in {
                "p": "phenotype_sources.parquet", "g": "gene_sources.parquet",
                "allowed": "allowed_diseases.parquet",
            }.items()
        })
        paths[f"{key}_ic"] = root / f"data/processed/background_expansion/{key}/train_hpo_ic.parquet"
        paths[f"{key}_blocked"] = root / f"data/processed/background_expansion/{key}/embargo.parquet"
        paths[f"{key}_alpha"] = root / f"outputs/rankings/{key}/rwr/validation_metrics.json"
        paths[f"{key}_matches"] = catalogue / key / "hpo_mp_matches.parquet"
        for name in ("train", "val", "test", "ic", "blocked", "alpha"):
            if source_fingerprint(paths[f"{key}_{name}"]) != parent["inputs"][f"{key}_{name}"]:
                raise ValueError(f"Frozen split/IC/alpha changed: {key}/{name}")
    return paths


def policy(settings: dict[str, Any]) -> dict[str, Any]:
    """Freeze scoring and analysis before any labels are opened."""
    return {
        **settings, "arms": list(ARMS), "scopes": list(SCOPES),
        "human": "unchanged_sparse_RWR; historical_validation_alpha_per_fold",
        "mouse": "sum_query_normalized_frequency_times_strict_HPO_IC * max_gene_MP_Resnik",
        "fusion": "equal_mean_of_L1_normalized_active_human_complete_and_mouse_channels",
        "zero_evidence": "zero_score; no_pseudocount; retain_every_candidate",
        "ties": "score_descending_then_numeric_GeneID; also_report_MRR_tie_bounds",
        "candidate_subsets": "rerank_subsets_of_same_global_scores; not_rebuilt_subgraphs",
        "gene_identity": "current_catalogue_or_frozen_unique_human_history_only",
        "unresolved_training_gene": "quarantine_before_weight_denominator; audit_every_row",
        "resolved_outside_gene": "retain_in_weight_denominator_then_audit_excluded_edges",
        "string_duplicate_weight": "max_not_sum; exclude_canonical_self_edges",
        "labels": "read_only_in_report_after_full_prediction_recomputation",
        "external_validation": "never_read", "default_modified": False,
        "evaluation": "repeatedly_used_development_folds_not_independent_validation",
        "cutoffs": list(CUTOFFS), "positive_definition": "known_positive; unlabelled_is_not_confirmed_negative",
    }


def assert_contract(root: Path, s: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Reject drift without rescanning expensive upstream raw files on every batch."""
    output = folders(root, run_id)[2]
    contract = read_json(output / "contract.json")
    if contract["policy"] != policy(s) or contract["code"] != fingerprints(ROOT, [ROOT / n for n in CODE_FILES]):
        raise ValueError("Prediction code/policy changed")
    check_files(root, contract["inputs"])
    check_files(root, read_json(output / "preparation.json")["artifacts"])
    return contract


def _same_table(path: Path, frame: pd.DataFrame) -> None:
    if not pq.read_table(path).equals(pa.Table.from_pandas(frame, preserve_index=False)):
        raise ValueError(f"Table differs from recomputation: {path.name}")


def prepare(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Audit identifiers and rebuild all-disease edges without evaluation labels."""
    data, graphs, output = folders(root, run_id)
    if any(p.exists() for p in (data, graphs, output)):
        raise FileExistsError("Experiment exists; choose a new run ID")
    paths = source_paths(root, s)
    candidates = pd.read_parquet(paths["candidates"])
    ids = set(candidates.gene_id)
    lookup = identity_lookup(pd.read_parquet(paths["catalogue"]), pd.read_parquet(paths["id_mapping"]))
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": policy(s),
        "inputs": fingerprints(root, list(paths.values())),
        "logical_inputs": {k: v.relative_to(root).as_posix() for k, v in paths.items()},
        "code": fingerprints(ROOT, [ROOT / n for n in CODE_FILES]),
    })
    string, string_audit, string_qc = canonicalize_string(pd.read_parquet(paths["string_edges"]), lookup, ids)
    string.to_parquet(data / "string_edges.parquet", index=False)
    string_audit.to_parquet(data / "string_identity_audit.parquet", index=False)
    benchmark = set(pd.read_parquet(paths["assignments"]).disease_id)
    summaries = []
    all_tests: list[str] = []
    for fold in range(s["fold_count"]):
        key = f"fold_{fold}"
        parts = {p: set(paths[f"{key}_{p}"].read_text().split()) for p in ("train", "val", "test")}
        blocked = set(pd.read_parquet(paths[f"{key}_blocked"]).disease_id)
        allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
        if (parts["train"] & (parts["val"] | parts["test"]) or parts["val"] & parts["test"]
                or set.union(*parts.values()) != benchmark or (allowed & benchmark) != parts["train"] - blocked
                or not (parts["val"] | parts["test"]) <= blocked or allowed & blocked):
            raise ValueError("Invalid disease split/embargo")
        all_tests.extend(parts["test"])
        p, g = pd.read_parquet(paths[f"{key}_p"]), pd.read_parquet(paths[f"{key}_g"])
        if not set(p.disease_id) | set(g.disease_id) <= allowed:
            raise ValueError("Source assertions violate allowed disease scope")
        g, decisions, identity_qc = canonicalize_gene_sources(g, lookup, ids)
        edges, outside, edge_qc = build_background_edges(
            p, g, allowed, pd.read_parquet(paths[f"{key}_ic"]), ids, s["clip_quantile"],
        )
        verify_edge_sources(edges, allowed, blocked, ids)
        folder = data / key
        folder.mkdir()
        for name, frame in (
            ("gene_sources", g), ("identity_decisions", decisions),
            ("phenotype_gene_edges", edges), ("outside_candidates", outside),
        ):
            frame.to_parquet(folder / f"{name}.parquet", index=False)
        entry = {"fold": fold, "identity": identity_qc, "edges": edge_qc}
        summaries.append(entry)
        logger.info("channel_prepare fold=%d edges=%d unresolved_gene_rows=%d",
                    fold, len(edges), identity_qc["unresolved_identifiers"])
    if len(all_tests) != len(set(all_tests)) or set(all_tests) != benchmark:
        raise ValueError("Outer test diseases do not occur exactly once")
    write_json(output / "preparation.json", {
        "status": "complete", "string": string_qc, "folds": summaries,
        "labels_read": False, "external_validation_read": False,
        "artifacts": fingerprints(root, sorted(data.rglob("*.parquet"))),
    })
    assert_contract(root, s, run_id)


def _graph(root: Path, s: dict[str, Any], data: Path, paths: dict[str, Path], fold: int, arm: str):
    graph = build_heterogeneous_graph(
        **{k: pd.read_parquet(paths[k]) for k in ("hpo_nodes", "hpo_edges", "candidates")},
        string_edges=pd.read_parquet(data / "string_edges.parquet"),
        hpo_gene_edges=pd.read_parquet(data / f"fold_{fold}/phenotype_gene_edges.parquet"),
        reactome_gene_pathway=pd.read_parquet(paths[f"{arm}_gene_pathway"]),
        pathways=pd.read_parquet(paths[f"{arm}_pathways"]),
        pathway_hierarchy=pd.read_parquet(paths[f"{arm}_hierarchy"]),
        relation_budget=s["relation_budget"],
    )
    edges = pd.read_parquet(data / f"fold_{fold}/phenotype_gene_edges.parquet")
    if not set(edges.hpo_id) <= set(graph.node_map.loc[graph.node_map.node_type.eq("phenotype"), "node_id"]):
        raise ValueError("Graph would silently discard HPO endpoints")
    return graph


def _batch_scores(
    graphs: dict[str, Any], diseases: tuple[str, ...], queries: pd.DataFrame, ic: pd.DataFrame,
    matches: pd.DataFrame, mouse: pd.DataFrame, candidates: tuple[str, ...],
    alpha: float, s: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scores: dict[str, np.ndarray] = {}
    diagnostics: dict[str, Any] = {}
    for arm in ("human_legacy", "human_complete"):
        graph = graphs[arm]
        seeds, seed_qc = build_seed_matrix(diseases, queries, ic, graph.node_map)
        result = run_rwr(
            graph.transition, seeds, alpha=alpha, tolerance=float(s["rwr"]["tolerance"]),
            max_iterations=int(s["rwr"]["max_iterations"]),
        )
        if not result.converged:
            raise ValueError(f"RWR did not converge: {arm}/{diseases}")
        indices = graph.node_map.loc[graph.node_map.node_type.eq("gene"), "node_index"].to_numpy()
        scores[arm] = result.scores[indices]
        diagnostics[arm] = {
            "alpha": alpha, "iterations": result.iterations, "converged": result.converged,
            "max_final_difference": float(result.final_differences.max()),
            "mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
            "seed_sha256": hashlib.sha256(seeds.tobytes()).hexdigest(), "seed_qc": seed_qc,
        }
    # Query weights come from the exact same HPO seed builder as the human arm.
    nodes = graphs["human_complete"].node_map
    hpo_rows = nodes.loc[nodes.node_type.eq("phenotype")]
    values = []
    for column in range(len(diseases)):
        active = hpo_rows.loc[seeds[hpo_rows.node_index.to_numpy(), column] > 0]
        values.append(mouse_query_max_scores(
            matches, mouse, tuple(active.node_id),
            seeds[active.node_index.to_numpy(), column], candidates,
        ))
    scores["mouse_only"] = np.column_stack(values)
    scores["dual_channel"] = np.column_stack([
        fuse_channels(scores["human_complete"][:, c], scores["mouse_only"][:, c])
        for c in range(len(diseases))
    ])
    return scores, diagnostics


def predict(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Compute all 65k-candidate scores in CPU batches and keep every zero."""
    data, graph_dir, output = folders(root, run_id)
    contract = assert_contract(root, s, run_id)
    paths = {k: safe(root, v) for k, v in contract["logical_inputs"].items()}
    candidates = tuple(sorted(pd.read_parquet(paths["candidates"]).gene_id, key=int))
    queries, mouse = pd.read_parquet(paths["queries"]), pd.read_parquet(paths["mouse_edges"])
    for fold in range(s["fold_count"]):
        key, folder = f"fold_{fold}", output / f"fold_{fold}"
        if folder.exists():
            qc = read_json(folder / "prediction_qc.json")
            check_files(root, qc["artifacts"])
            logger.info("channel_verified_resume fold=%d", fold)
            continue
        folder.mkdir()
        graphs = {}
        for arm in ("human_legacy", "human_complete"):
            graphs[arm] = _graph(root, s, data, paths, fold, arm)
            write_graph_outputs(graphs[arm], graph_dir / key / arm)
            if tuple(graphs[arm].node_map.loc[graphs[arm].node_map.node_type.eq("gene"), "node_id"]) != candidates:
                raise ValueError("Graph gene order differs")
        tests = tuple(sorted(paths[f"{key}_test"].read_text().split()))
        ic, matches = pd.read_parquet(paths[f"{key}_ic"]), pd.read_parquet(paths[f"{key}_matches"])
        alpha = float(read_json(paths[f"{key}_alpha"])["selected_alpha"])
        if alpha not in s["rwr"]["alpha_grid"]:
            raise ValueError("Historical alpha outside inherited validation grid")
        writer, batches = None, []
        try:
            for start in range(0, len(tests), s["batch_size"]):
                diseases = tests[start:start + s["batch_size"]]
                scores, qc = _batch_scores(graphs, diseases, queries, ic, matches, mouse, candidates, alpha, s)
                for c, disease in enumerate(diseases):
                    table = pa.Table.from_pydict({
                        "disease_id": [disease] * len(candidates), "gene_id": list(candidates),
                        **{arm: scores[arm][:, c] for arm in ARMS},
                    })
                    if writer is None:
                        writer = pq.ParquetWriter(folder / "scores.parquet", table.schema, compression="zstd")
                    writer.write_table(table)
                batches.append({"disease_ids": list(diseases), "rwr": qc})
                logger.info("channel_predict fold=%d complete=%d total=%d", fold, min(start + len(diseases), len(tests)), len(tests))
        finally:
            if writer is not None:
                writer.close()
        write_json(folder / "prediction_qc.json", {
            "batches": batches, "labels_read": False,
            "artifacts": fingerprints(root, [
                folder / "scores.parquet", *sorted((graph_dir / key).rglob("*.*")),
            ]),
        })
    assert_contract(root, s, run_id)


def verify(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> dict[str, Any]:
    """Recompute every graph and prediction, without ever opening answer labels."""
    data, graph_dir, output = folders(root, run_id)
    contract = assert_contract(root, s, run_id)
    paths = source_paths(root, s)
    if contract["logical_inputs"] != {k: p.relative_to(root).as_posix() for k, p in paths.items()}:
        raise ValueError("Input allowlist changed")
    candidates_frame = pd.read_parquet(paths["candidates"])
    candidates = tuple(sorted(candidates_frame.gene_id, key=int))
    ids = set(candidates)
    lookup = identity_lookup(pd.read_parquet(paths["catalogue"]), pd.read_parquet(paths["id_mapping"]))
    string, audit, string_qc = canonicalize_string(pd.read_parquet(paths["string_edges"]), lookup, ids)
    _same_table(data / "string_edges.parquet", string)
    _same_table(data / "string_identity_audit.parquet", audit)
    prepared = read_json(output / "preparation.json")
    if prepared["string"] != string_qc:
        raise ValueError("STRING QC differs")
    queries, mouse = pd.read_parquet(paths["queries"]), pd.read_parquet(paths["mouse_edges"])
    count = 0
    for fold in range(s["fold_count"]):
        key, folder = f"fold_{fold}", output / f"fold_{fold}"
        g, decisions, identity_qc = canonicalize_gene_sources(pd.read_parquet(paths[f"{key}_g"]), lookup, ids)
        allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
        blocked = set(pd.read_parquet(paths[f"{key}_blocked"]).disease_id)
        ic = pd.read_parquet(paths[f"{key}_ic"])
        edges, outside, edge_qc = build_background_edges(
            pd.read_parquet(paths[f"{key}_p"]), g, allowed, ic, ids, s["clip_quantile"],
        )
        verify_edge_sources(edges, allowed, blocked, ids)
        for name, frame in (("gene_sources", g), ("identity_decisions", decisions),
                            ("phenotype_gene_edges", edges), ("outside_candidates", outside)):
            _same_table(data / key / f"{name}.parquet", frame)
        if prepared["folds"][fold] != {"fold": fold, "identity": identity_qc, "edges": edge_qc}:
            raise ValueError("Prepared QC differs")
        qc = read_json(folder / "prediction_qc.json")
        check_files(root, qc["artifacts"])
        graphs = {}
        for arm in ("human_legacy", "human_complete"):
            graph = _graph(root, s, data, paths, fold, arm)
            saved = graph_dir / key / arm
            _same_table(saved / "node_map.parquet", graph.node_map)
            if _sparse_hash(load_npz(saved / "transition_matrix.npz")) != _sparse_hash(graph.transition):
                raise ValueError("Rebuilt transition differs")
            for name, matrix in graph.relations.items():
                if _sparse_hash(load_npz(saved / f"A_{name}.npz")) != _sparse_hash(matrix):
                    raise ValueError("Rebuilt relation differs")
            if read_json(saved / "graph_qc.json") != graph.qc:
                raise ValueError("Graph QC differs")
            graphs[arm] = graph
        for name in ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene"):
            # Pathway-node counts differ, so compare the common HPO+gene block.
            size = len(graphs["human_complete"].node_map.query("node_type != 'pathway'"))
            if _sparse_hash(graphs["human_legacy"].relations[name][:size, :size]) != _sparse_hash(
                graphs["human_complete"].relations[name][:size, :size]
            ):
                raise ValueError("Non-Reactome source relations differ between human arms")
        tests = tuple(sorted(paths[f"{key}_test"].read_text().split()))
        if [d for batch in qc["batches"] for d in batch["disease_ids"]] != list(tests):
            raise ValueError("Prediction query scope differs")
        parquet = pq.ParquetFile(folder / "scores.parquet")
        if parquet.num_row_groups != len(tests):
            raise ValueError("Incomplete candidate scores")
        matches = pd.read_parquet(paths[f"{key}_matches"])
        alpha = float(read_json(paths[f"{key}_alpha"])["selected_alpha"])
        row = 0
        for batch in qc["batches"]:
            diseases = tuple(batch["disease_ids"])
            scores, rebuilt_qc = _batch_scores(graphs, diseases, queries, ic, matches, mouse, candidates, alpha, s)
            if rebuilt_qc != batch["rwr"]:
                raise ValueError("RWR diagnostics differ on recomputation")
            for column, disease in enumerate(diseases):
                actual = parquet.read_row_group(row).to_pandas()
                row += 1
                if (list(actual) != ["disease_id", "gene_id", *ARMS]
                        or actual.disease_id.tolist() != [disease] * len(candidates)
                        or tuple(actual.gene_id) != candidates):
                    raise ValueError("Incomplete or altered candidate/query universe")
                for arm in ARMS:
                    if not np.array_equal(actual[arm].to_numpy(), scores[arm][:, column]):
                        raise ValueError(f"Score differs from full recomputation: {disease}/{arm}")
                count += 1
        logger.info("channel_recomputed fold=%d queries=%d labels_read=false", fold, len(tests))
    return {"status": "passed", "recomputed_queries": count, "recomputed_arms": len(ARMS),
            "labels_read": False, "external_validation_read": False}


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    """Disease-macro absolute metrics, with explicit coverage and tie bounds."""
    metrics = ["mrr", "average_precision", "mrr_tie_optimistic", "mrr_tie_pessimistic",
               *[f"{m}_at_{k}" for m in ("hit", "recall") for k in CUTOFFS]]
    first = frame.best_positive_rank.dropna()
    return {
        "diseases": len(frame),
        **{m: float(frame[m].mean()) for m in metrics},
        **{f"hit_count_at_{k}": int(frame[f"hit_at_{k}"].sum()) for k in CUTOFFS},
        "median_first_positive_rank": float(first.median()) if len(first) else None,
        "median_rank_denominator": len(first),
        "reference_positive_relations": int(frame.reference_positives.sum()),
        "candidate_positive_relations": int(frame.candidate_positives.sum()),
        "diseases_without_candidate_positive": int(frame.candidate_positives.eq(0).sum()),
        "diseases_with_any_score": int(frame.positive_score_candidates.gt(0).sum()),
        "median_nonzero_candidates": float(frame.positive_score_candidates.median()),
        "median_largest_tie": float(frame.largest_tie.median()),
    }


def paired_bootstrap(frame: pd.DataFrame, before: str, after: str, seed: int, iterations: int) -> dict[str, Any]:
    """Exploratory paired family-cluster bootstrap; never use it to tune fusion."""
    names = ("mrr", "hit_at_10", "hit_at_20", "recall_at_500")
    base = frame.loc[frame.arm.eq(before)].sort_values("disease_id").reset_index(drop=True)
    other = frame.loc[frame.arm.eq(after)].sort_values("disease_id").reset_index(drop=True)
    if base.disease_id.tolist() != other.disease_id.tolist():
        raise ValueError("Unpaired diseases")
    families = sorted(base.disease_family_id.unique())
    groups = [np.flatnonzero(base.disease_family_id.eq(f)) for f in families]
    diff = other[list(names)].to_numpy() - base[list(names)].to_numpy()
    sums = np.asarray([diff[g].sum(axis=0) for g in groups])
    counts = np.asarray([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    draws = np.empty((iterations, len(names)))
    for i in range(iterations):
        selected = rng.integers(0, len(groups), len(groups))
        draws[i] = sums[selected].sum(axis=0) / counts[selected].sum()
    return {
        "comparison": f"{after}_minus_{before}", "family_clusters": len(groups),
        "seed": seed, "iterations": iterations,
        "intervals": {m: {"difference": float(diff[:, j].mean()),
                          "lower_95": float(np.quantile(draws[:, j], .025)),
                          "upper_95": float(np.quantile(draws[:, j], .975))}
                      for j, m in enumerate(names)},
        "higher_mrr_diseases": int((diff[:, 0] > 0).sum()),
        "lower_mrr_diseases": int((diff[:, 0] < 0).sum()),
        "equal_mrr_diseases": int((diff[:, 0] == 0).sum()),
    }


def report(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Evaluate only after all scores have passed full independent recomputation."""
    _, _, output = folders(root, run_id)
    if (output / "comparison.json").exists():
        raise FileExistsError("Report exists")
    verified = verify(root, s, run_id, logger)
    contract = assert_contract(root, s, run_id)
    paths = {k: safe(root, v) for k, v in contract["logical_inputs"].items()}
    label_path = root / "data/processed/cardiovascular_disease_genes.parquet"
    parent = read_json(paths["scope_contract"])
    if source_fingerprint(label_path) != parent["inputs"]["labels_evaluation_only"]:
        raise ValueError("Development label snapshot changed")
    logger.info("channel_all_predictions_recomputed opening_development_labels=true")
    labels = pd.read_parquet(label_path)
    lookup = identity_lookup(pd.read_parquet(paths["catalogue"]), pd.read_parquet(paths["id_mapping"]))
    labels["pre_scope_gene_id"] = labels.gene_id.astype(str)
    labels["gene_id"] = labels.pre_scope_gene_id.map(lookup)
    labels["identity_decision"] = np.where(labels.gene_id.isna(), "unresolved_not_dropped",
                                          np.where(labels.gene_id.eq(labels.pre_scope_gene_id),
                                                   "current_identifier", "unique_history_replacement"))
    # Unknown positives remain in denominators under unique, noncandidate sentinel IDs.
    labels["evaluation_gene_id"] = labels.gene_id.fillna("UNRESOLVED:" + labels.pre_scope_gene_id)
    labels.to_parquet(output / "evaluation_label_identity_audit.parquet", index=False)
    known = {d: set(g.evaluation_gene_id) for d, g in labels.groupby("disease_id")}
    candidate_frame = pd.read_parquet(paths["candidates"])
    candidate_ids = tuple(sorted(candidate_frame.gene_id, key=int))
    scopes = {
        "all_human": set(candidate_ids),
        "matched_legacy": set(candidate_frame.loc[candidate_frame.in_matched_legacy_scope, "gene_id"]),
        "protein_coding": set(candidate_frame.loc[candidate_frame.type_of_gene.eq("protein-coding"), "gene_id"]),
    }
    assignments = pd.read_parquet(paths["assignments"])[["disease_id", "disease_family_id"]]
    rows, positive_rows, uncovered = [], [], []
    for fold in range(s["fold_count"]):
        parquet = pq.ParquetFile(output / f"fold_{fold}/scores.parquet")
        for row_group in range(parquet.num_row_groups):
            frame = parquet.read_row_group(row_group).to_pandas()
            disease = str(frame.disease_id.iloc[0])
            positives = known[disease]
            for scope, selected in scopes.items():
                sub = frame.loc[frame.gene_id.isin(selected)]
                ids = tuple(sub.gene_id)
                pos = sub.gene_id.isin(positives).to_numpy()
                for gene in sorted(positives - selected):
                    uncovered.append({"fold": fold, "disease_id": disease, "scope": scope,
                                      "gene_id": gene, "reason": "positive_outside_candidate_scope"})
                for arm in ARMS:
                    values = sub[arm].to_numpy()
                    ranks = score_ranks(ids, values)
                    metric = evaluate_positive_ranks(
                        ranks[pos], candidate_gene_count=len(ids), reference_positive_count=len(positives),
                        recall_ks=CUTOFFS,
                    )
                    rows.append({
                        "fold": fold, "disease_id": disease, "scope": scope, "arm": arm, **metric,
                        "reference_positives": len(positives), "candidate_positives": int(pos.sum()),
                        **tie_diagnostics(values, pos),
                    })
                    for gene, rank, value in zip(np.asarray(ids)[pos], ranks[pos], values[pos], strict=True):
                        positive_rows.append({
                            "fold": fold, "disease_id": disease, "scope": scope, "arm": arm,
                            "gene_id": gene, "rank": int(rank), "score": float(value),
                        })
        logger.info("channel_evaluated fold=%d", fold)
    metrics = pd.DataFrame(rows).merge(assignments, on="disease_id", validate="m:1")
    if metrics.duplicated(["scope", "arm", "disease_id"]).any():
        raise ValueError("Repeated disease in evaluation")
    absolute, intervals = {}, {}
    for scope in SCOPES:
        sub = metrics.loc[metrics.scope.eq(scope)]
        absolute[scope] = {arm: summarize(sub.loc[sub.arm.eq(arm)]) for arm in ARMS}
        intervals[scope] = [
            paired_bootstrap(sub, before, after, s["seed"], s["bootstrap_iterations"])
            for before, after in (("human_legacy", "human_complete"),
                                  ("human_complete", "mouse_only"), ("human_complete", "dual_channel"))
        ]
    fold_metrics = [
        {"scope": scope, "fold": int(fold), "arm": arm, **summarize(group)}
        for (scope, fold, arm), group in metrics.groupby(["scope", "fold", "arm"], sort=True)
    ]
    metrics.to_parquet(output / "per_disease_metrics.parquet", index=False)
    pd.DataFrame(positive_rows).to_parquet(output / "positive_ranks.parquet", index=False)
    pd.DataFrame(uncovered, columns=["fold", "disease_id", "scope", "gene_id", "reason"]).to_parquet(
        output / "uncovered_positives.parquet", index=False,
    )
    pd.DataFrame(fold_metrics).to_parquet(output / "per_fold_metrics.parquet", index=False)
    result = {
        "absolute_metrics": absolute, "per_fold": fold_metrics, "paired_uncertainty": intervals,
        "verification": verified, "candidate_counts": {k: len(v) for k, v in scopes.items()},
        "label_fingerprint": source_fingerprint(label_path), "policy": policy(s),
        "label_identity_counts": labels.identity_decision.value_counts().to_dict(),
        "reference_relation_definition": "unique_disease_canonical_gene; unresolved_counted_not_discarded",
    }
    write_json(output / "comparison.json", result)
    assert_contract(root, s, run_id)
    data, graphs, _ = folders(root, run_id)
    write_json(output / "manifest.json", {
        "status": "complete", "artifacts": fingerprints(root, [
            p for directory in (data, graphs, output) for p in sorted(directory.rglob("*")) if p.is_file()
        ]),
    })
    logger.info("channel_report_complete absolute_metrics=%s", absolute)


def main() -> None:
    """Separate stages allow resumable CPU execution on the local machine or server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evidence_channels.yaml")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="channels_20261023")
    parser.add_argument("--stage", choices=("prepare", "run", "verify", "report", "all"), default="all")
    args = parser.parse_args()
    root = args.data_root.resolve()
    settings = configuration(root, load_config(args.config)["evidence_channels"])
    logger = configure_logging(logger_name=__name__)
    if args.stage in {"prepare", "all"}:
        prepare(root, settings, args.run_id, logger)
    if args.stage in {"run", "all"}:
        predict(root, settings, args.run_id, logger)
    if args.stage in {"report", "all"}:
        report(root, settings, args.run_id, logger)
    if args.stage == "verify":
        logger.info("channel_verification=%s", verify(root, settings, args.run_id, logger))
        manifest = folders(root, args.run_id)[2] / "manifest.json"
        if manifest.exists():
            check_files(root, read_json(manifest)["artifacts"])


if __name__ == "__main__":
    main()
