"""Run a non-overwriting, matched positive-parent-gated ClinGen RWR comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import runpy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import build_background_edges, source_fingerprint
from phenotype_network_v0.data.clingen_experiment import ARMS, aggregate_metrics, assemble_sources, paired_intervals
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import build_heterogeneous_graph, write_graph_outputs, _sparse_hash
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.rwr import build_seed_matrix, rank_rwr_query, run_rwr, rwr_config_hash

FIXED_RELATIONS = ("hpo_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def write_json(path: Path, value: Any) -> None:
    """Never replace an existing run artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def roots(config: dict[str, Any], run_id: str) -> tuple[Path, Path, Path]:
    """Resolve dedicated run roots and reject path traversal/protected trees."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    settings = config["clingen_rwr_experiment"]
    paths = tuple((Path(settings[name]) / run_id).resolve()
                  for name in ("data_dir", "graphs_dir", "outputs_dir"))
    root = Path(config["project_root"]).resolve()
    protected = [Path(config["paths"][name]).resolve() for name in ("raw", "folds", "interim")]
    protected += [root / name for name in ("src", "scripts", "tests", "configs", "docs", ".git")]
    protected += [Path(config["background_expansion"][name]).resolve()
                  for name in ("data_dir", "graphs_dir", "outputs_dir")]
    protected += [Path(config["gene_validity_audit"][name]).resolve()
                  for name in ("processed_dir", "outputs_dir")]
    protected += [Path(config["paths"]["outputs"]) / "rankings"]
    protected += [Path(config["paths"]["graphs"]) / f"fold_{fold}"
                  for fold in range(int(config["number_of_folds"]))]
    protected += list(input_paths(config).values())
    for path in paths:
        if path == root or root.is_relative_to(path) or any(
            path == item or path.is_relative_to(item) or item.is_relative_to(path) for item in protected
        ):
            raise ValueError(f"Unsafe experiment destination: {path}")
        if any(path == other or path.is_relative_to(other) or other.is_relative_to(path)
               for other in paths if other is not path):
            raise ValueError("Experiment roots must be separate")
    if (settings["external_validation_policy"] != "never_read"
            or settings["alpha_policy"] != "fixed_historical_validation"
            or settings["control_policy"] != "matched_positive_parent_gate"):
        raise ValueError("Frozen experiment policy changed")
    return paths


def input_paths(config: dict[str, Any]) -> dict[str, Path]:
    """Explicit allowlist; no external-validation resource is opened."""
    processed, folds = (Path(config["paths"][name]) for name in ("processed", "folds"))
    background = Path(config["background_expansion"]["data_dir"])
    parent_id = config["clingen_rwr_experiment"]["source_run_id"]
    audit = Path(config["gene_validity_audit"]["processed_dir"]) / parent_id
    audit_out = Path(config["gene_validity_audit"]["outputs_dir"]) / parent_id
    paths = {
        "audit_contract": audit_out / "contract.json", "audit_manifest": audit_out / "manifest.json",
        "audit_summary": audit_out / "summary.json",
        "source_p": audit / "phenotype_parent_decisions.parquet",
        "base_p": audit / "benchmark_phenotype_parent_decisions.parquet",
        "source_g": background / "source_genes.parquet",
        "base_g_train_filtered": processed / "cardiovascular_disease_genes.parquet",
        "queries": processed / "cardiovascular_disease_phenotypes.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        **{name: processed / file for name, file in {
            "hpo_nodes": "hpo_nodes.parquet", "hpo_edges": "hpo_edges.parquet",
            "string_edges": "string_gene_edges_700.parquet",
            "reactome_gene_pathway": "reactome_gene_pathway.parquet",
            "pathways": "reactome_pathways.parquet", "pathway_hierarchy": "reactome_pathway_hierarchy.parquet",
        }.items()},
    }
    for fold in range(int(config["number_of_folds"])):
        for name, path in {
            "decisions": audit / f"fold_{fold}/pair_decisions.parquet",
            "ic": background / f"fold_{fold}/train_hpo_ic.parquet",
            "blocked": background / f"fold_{fold}/embargo.parquet",
            "allowed": background / f"fold_{fold}/expanded/allowed_diseases.parquet",
            "historical_edges": background / f"fold_{fold}/expanded/phenotype_gene_edges.parquet",
            "historical_alpha": Path(config["paths"]["outputs"]) / f"rankings/fold_{fold}/rwr/validation_metrics.json",
            **{part: folds / f"fold_{fold}/{part}_diseases.txt" for part in ("train", "val", "test")},
        }.items():
            paths[f"fold_{fold}_{name}"] = path
    return paths


def implementation(config: dict[str, Any]) -> dict[str, Any]:
    """Fingerprint this implementation and all reused scientific code/config."""
    root = Path(config["project_root"])
    files = [Path(__file__), root / "configs/clingen_rwr_experiment.yaml"]
    files += [root / f"src/phenotype_network_v0/{name}" for name in (
        "data/clingen_experiment.py", "data/background_expansion.py", "data/fold_builder.py",
        "graph/graph_builder.py", "models/rwr.py", "evaluation/ranking_metrics.py", "config.py",
    )]
    return {path.relative_to(root).as_posix(): source_fingerprint(path) for path in files}


def assert_contract(config: dict[str, Any], output: Path, inputs: dict[str, Path]) -> dict[str, Any]:
    """Reject changed inputs, code or settings before resuming any stage."""
    contract = json.loads((output / "contract.json").read_text())
    if contract["inputs"] != {name: source_fingerprint(path) for name, path in inputs.items()}:
        raise ValueError("Frozen experiment inputs changed")
    if contract["code"] != implementation(config):
        raise ValueError("Implementation changed since preparation")
    if contract["settings_hash"] != rwr_config_hash({
        "rwr": config["rwr"], "relation_budget": config["relation_budget"], "folds": config["folds"],
        "seed": config["random_seed"], "settings": {
            key: value for key, value in config["clingen_rwr_experiment"].items()
            if not isinstance(value, Path)
        },
    }):
        raise ValueError("Frozen experiment settings changed")
    return contract


def prepare(config: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Rebuild both matched arms; do not use test genes for evidence selection."""
    data, graphs, output = roots(config, run_id)
    for path in (data, graphs, output):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite run: {path}")
    verifier = runpy.run_path(str(Path(config["project_root"]) / "scripts/verify_gene_validity_audit.py"))
    verified = verifier["verify"](config, config["clingen_rwr_experiment"]["source_run_id"])
    if verified["status"] != "passed":
        raise ValueError("Parent source audit not verified")
    inputs = input_paths(config)
    identities = {name: source_fingerprint(path) for name, path in inputs.items()}
    settings_hash = rwr_config_hash({
        "rwr": config["rwr"], "relation_budget": config["relation_budget"], "folds": config["folds"],
        "seed": config["random_seed"], "settings": {
            key: value for key, value in config["clingen_rwr_experiment"].items()
            if not isinstance(value, Path)
        },
    })
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", {
        "run_id": run_id, "inputs": identities, "code": implementation(config), "settings_hash": settings_hash,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "arms": list(ARMS), "parent_audit_verification": verified,
        "control": "Rebuilt frozen expanded scope with SAME positive-parent gate as plus_clingen",
        "historical_expanded_is_not_matched_control": True, "external_validation": "never_read",
        "evaluation_labels": "Read for evaluation only after all arm/fold predictions are complete",
        "weight_policy": "Unchanged V0 formula; canonical DG dedup, no extra votes for databases",
        "benchmark_policy": "Existing repeatedly used development folds; not untouched final validation",
    })
    parent_p = {name: pd.read_parquet(inputs[name]) for name in ("base_p", "source_p")}
    parent_p = {name: frame.loc[frame.evidence_decision.eq("eligible_positive_parent")].copy()
                for name, frame in parent_p.items()}
    source_g = pd.read_parquet(inputs["source_g"])
    benchmark = set(pd.read_parquet(inputs["assignments"]).disease_id)
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    summaries = []
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        blocked = set(pd.read_parquet(inputs[f"{key}_blocked"]).disease_id)
        allowed = set(pd.read_parquet(inputs[f"{key}_allowed"]).disease_id)
        parts = {part: set(inputs[f"{key}_{part}"].read_text().split()) for part in ("train", "val", "test")}
        if (parts["train"] & (parts["val"] | parts["test"]) or parts["val"] & parts["test"]
                or set.union(*parts.values()) != benchmark
                or not (parts["val"] | parts["test"]) <= blocked):
            raise ValueError("Frozen split invalid")
        train = parts["train"] - blocked
        # Parquet predicate pushdown: held-out gene rows are not loaded for predictions.
        base_g = pd.read_parquet(inputs["base_g_train_filtered"], filters=[("disease_id", "in", sorted(train))])
        arms, extra, qc = assemble_sources(
            parent_p["base_p"], parent_p["source_p"], base_g, source_g,
            pd.read_parquet(inputs[f"{key}_decisions"]), benchmark, train, allowed, blocked,
        )
        folder = data / key
        folder.mkdir()
        extra.to_parquet(folder / "new_clingen_pairs.parquet", index=False)
        new_counts = {}
        positive_pairs = {}
        for arm, (pheno, genes, scope) in arms.items():
            arm_dir = folder / arm
            arm_dir.mkdir()
            pheno.to_parquet(arm_dir / "phenotype_sources.parquet", index=False)
            genes.to_parquet(arm_dir / "gene_sources.parquet", index=False)
            excluded = []
            for name, frame, retained in (
                ("benchmark_phenotypes", parent_p["base_p"], train),
                ("background_phenotypes", parent_p["source_p"], scope - benchmark),
                ("background_genes", source_g, allowed - benchmark),
            ):
                rejected = frame.loc[~frame.disease_id.isin(retained)].copy()
                rejected["input_table"] = name
                rejected["exclusion_reason"] = "outside_frozen_arm_disease_scope"
                excluded.append(rejected)
            pd.concat(excluded, ignore_index=True, sort=False).to_parquet(
                arm_dir / "scope_exclusions.parquet", index=False,
            )
            pd.DataFrame({"disease_id": sorted(scope)}).to_parquet(arm_dir / "allowed_diseases.parquet", index=False)
            edges, outside, edge_qc = build_background_edges(
                pheno, genes, scope, pd.read_parquet(inputs[f"{key}_ic"]), candidates,
                float(config["folds"]["weight_clip_quantile"]),
            )
            contributors = {str(d) for values in edges.contributing_disease_ids for d in values}
            if contributors & blocked or not contributors <= scope:
                raise ValueError("Forbidden graph contributor")
            edges.to_parquet(arm_dir / "phenotype_gene_edges.parquet", index=False)
            outside.to_parquet(arm_dir / "outside_candidates.parquet", index=False)
            positive = edges.loc[edges.weight.gt(0)]
            positive_pairs[arm] = set(zip(positive.hpo_id, positive.gene_id))
            qc[arm]["edges"] = edge_qc
            new_counts[arm] = positive
        new_pairs = positive_pairs[ARMS[1]] - positive_pairs[ARMS[0]]
        qc.update({
            "fold": fold, "forbidden_contributors": 0,
            "new_positive_hpo_gene_pairs_vs_matched_control": len(new_pairs),
            "newly_annotated_candidates_vs_matched_control": len(
                set(new_counts[ARMS[1]].gene_id) - set(new_counts[ARMS[0]].gene_id)
            ),
            "positive_parent_gate_shared": True,
        })
        write_json(folder / "preparation_qc.json", qc)
        summaries.append(qc)
        logger.info("Prepared %s new_dg=%d new_positive_edges=%d", key, len(extra), len(new_pairs))
    assert_contract(config, output, inputs)
    artifacts = {p.relative_to(data).as_posix(): source_fingerprint(p)
                 for p in sorted(data.rglob("*")) if p.is_file()}
    write_json(output / "preparation.json", {"status": "complete", "artifacts": artifacts, "folds": summaries})


def verify_preparation(data: Path, output: Path) -> None:
    """Check every prepared file before propagation or evaluation."""
    prepared = json.loads((output / "preparation.json").read_text())
    if prepared["status"] != "complete":
        raise ValueError("Preparation incomplete")
    for relative, identity in prepared["artifacts"].items():
        if source_fingerprint(data / relative) != identity:
            raise ValueError(f"Prepared artifact changed: {relative}")


def predict(config: dict[str, Any], run_id: str, folds: list[int], logger: logging.Logger) -> None:
    """Run fixed settings on every complete candidate universe, with resume checks."""
    data, graphs, output = roots(config, run_id)
    inputs = input_paths(config)
    contract = assert_contract(config, output, inputs)
    verify_preparation(data, output)
    common = {name: pd.read_parquet(inputs[name]) for name in (
        "hpo_nodes", "hpo_edges", "candidates", "string_edges",
        "reactome_gene_pathway", "pathways", "pathway_hierarchy",
    )}
    common["relation_budget"] = config["relation_budget"]
    candidates = tuple(common["candidates"].gene_id.astype(str))
    query = pd.read_parquet(inputs["queries"])
    for fold in folds:
        if fold not in range(int(config["number_of_folds"])):
            raise ValueError("Invalid fold")
        key = f"fold_{fold}"
        tests = tuple(sorted(inputs[f"{key}_test"].read_text().split()))
        ic = pd.read_parquet(inputs[f"{key}_ic"])
        alpha = float(json.loads(inputs[f"{key}_historical_alpha"].read_text())["selected_alpha"])
        if alpha not in config["rwr"]["alpha_grid"]:
            raise ValueError("Historical alpha absent from frozen grid")
        reference_qc = None
        reference_nodes = None
        for arm in ARMS:
            folder, graph_dir = output / key / arm, graphs / key / arm
            qc_path = folder / "prediction_qc.json"
            if qc_path.exists():
                qc = json.loads(qc_path.read_text())
                for relative, identity in qc["artifacts"].items():
                    if source_fingerprint(folder / relative) != identity:
                        raise ValueError("Completed prediction changed")
                for relative, identity in qc["graph_artifacts"].items():
                    if source_fingerprint(graph_dir / relative) != identity:
                        raise ValueError("Completed graph changed")
                if not qc["converged"] or qc["contract_hash"] != rwr_config_hash(contract):
                    raise ValueError("Stale completed prediction")
                reference_qc = json.loads((graph_dir / "graph_qc.json").read_text())
                reference_nodes = pd.read_parquet(graph_dir / "node_map.parquet")
                logger.info("Verified completed %s %s; skipping", key, arm)
                continue
            if folder.exists() or graph_dir.exists():
                raise FileExistsError(f"Incomplete artifact exists; use a new run ID: {folder}")
            graph = build_heterogeneous_graph(
                hpo_gene_edges=pd.read_parquet(data / key / arm / "phenotype_gene_edges.parquet"), **common
            )
            if reference_qc is not None:
                pd.testing.assert_frame_equal(reference_nodes, graph.node_map)
                for relation in FIXED_RELATIONS:
                    if reference_qc["relation_sha256"][relation] != graph.qc["relation_sha256"][relation]:
                        raise ValueError("Non-HPO-gene relation changed between arms")
            reference_qc, reference_nodes = graph.qc, graph.node_map
            write_graph_outputs(graph, graph_dir, overwrite=False)
            gene_rows = graph.node_map.loc[graph.node_map.node_type.eq("gene")]
            if tuple(gene_rows.node_id.astype(str)) != candidates:
                raise ValueError("Candidate order changed")
            seeds, seed_qc = build_seed_matrix(tests, query, ic, graph.node_map)
            logger.info("RWR %s %s queries=%d alpha=%.2f", key, arm, len(tests), alpha)
            result = run_rwr(graph.transition, seeds, alpha=alpha,
                             tolerance=float(config["rwr"]["tolerance"]),
                             max_iterations=int(config["rwr"]["max_iterations"]))
            if not result.converged:
                raise RuntimeError("RWR failed to converge; no complete prediction published")
            folder.mkdir(parents=True)
            path = folder / "rankings.parquet"
            writer = None
            try:
                for column, disease in enumerate(tests):
                    ranking = rank_rwr_query(
                        disease, result.scores[gene_rows.node_index.to_numpy(), column], candidates,
                        alpha=alpha, iterations=result.iterations,
                        final_difference=float(result.final_differences[column]), config_hash=rwr_config_hash(contract),
                    )
                    table = pa.Table.from_pandas(ranking, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
                    writer.write_table(table)
            finally:
                if writer is not None:
                    writer.close()
            write_json(qc_path, {
                "contract_hash": rwr_config_hash(contract), "converged": True,
                "fold": fold, "arm": arm, "alpha": alpha, "iterations": result.iterations,
                "max_iterations": int(config["rwr"]["max_iterations"]),
                "tolerance": float(config["rwr"]["tolerance"]), "seed_qc": seed_qc,
                "maximum_final_difference": float(result.final_differences.max()),
                "maximum_mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
                "seed_sha256": hashlib.sha256(seeds.tobytes()).hexdigest(),
                "transition_sha256": graph.qc["transition_sha256"],
                "artifacts": {path.name: source_fingerprint(path)},
                "graph_artifacts": {p.name: source_fingerprint(p) for p in sorted(graph_dir.iterdir()) if p.is_file()},
            })
            logger.info("Completed %s %s iterations=%d", key, arm, result.iterations)
    assert_contract(config, output, inputs)


def verify_predictions(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Verify inputs, graph normalization/provenance, and immutable predictions."""
    data, graphs, output = roots(config, run_id)
    inputs = input_paths(config)
    contract = assert_contract(config, output, inputs)
    verify_preparation(data, output)
    results = []
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        blocked = set(pd.read_parquet(inputs[f"{key}_blocked"]).disease_id)
        source = pd.read_parquet(inputs[f"{key}_decisions"])
        expected = source.loc[source.decision.eq("permitted") & ~source.existing_disease_gene_pair]
        extra = pd.read_parquet(data / key / "new_clingen_pairs.parquet")
        if set(zip(extra.disease_id, extra.gene_id)) != set(zip(expected.disease_id, expected.gene_id)):
            raise ValueError("New ClinGen DG identities changed")
        qc_by_arm = {}
        reference_nodes = None
        reference_relations = None
        for arm in ARMS:
            folder, graph_dir = output / key / arm, graphs / key / arm
            qc = json.loads((folder / "prediction_qc.json").read_text())
            if not qc["converged"] or qc["contract_hash"] != rwr_config_hash(contract):
                raise ValueError("Incomplete or mismatched predictions")
            for relative, identity in qc["artifacts"].items():
                if source_fingerprint(folder / relative) != identity:
                    raise ValueError("Prediction digest mismatch")
            for relative, identity in qc["graph_artifacts"].items():
                if source_fingerprint(graph_dir / relative) != identity:
                    raise ValueError("Graph digest mismatch")
            transition = load_npz(graph_dir / "transition_matrix.npz")
            graph_qc = json.loads((graph_dir / "graph_qc.json").read_text())
            nodes = pd.read_parquet(graph_dir / "node_map.parquet")
            if reference_nodes is not None:
                pd.testing.assert_frame_equal(reference_nodes, nodes)
                if any(graph_qc["relation_sha256"][r] != reference_relations[r] for r in FIXED_RELATIONS):
                    raise ValueError("Non-HPO-gene relation changed between arms")
            reference_nodes, reference_relations = nodes, graph_qc["relation_sha256"]
            if (_sparse_hash(transition) != qc["transition_sha256"]
                    or transition.shape != (len(nodes), len(nodes))
                    or not np.isfinite(transition.data).all() or (transition.data < 0).any()
                    or not np.allclose(np.asarray(transition.sum(axis=1)).ravel(), 1., atol=1e-12, rtol=1e-12)):
                raise ValueError("Transition hash/normalization mismatch")
            edges = pd.read_parquet(data / key / arm / "phenotype_gene_edges.parquet")
            contributors = {str(d) for values in edges.contributing_disease_ids for d in values}
            if contributors & blocked:
                raise ValueError("Forbidden evidence in graph")
            if (qc["maximum_final_difference"] >= float(config["rwr"]["tolerance"])
                    or qc["maximum_mass_error"] > 1e-9):
                raise ValueError("Numerical propagation QC failed")
            qc_by_arm[arm] = qc
        historical_alpha = float(json.loads(inputs[f"{key}_historical_alpha"].read_text())["selected_alpha"])
        if any(qc["alpha"] != historical_alpha for qc in qc_by_arm.values()):
            raise ValueError("Arm differs from frozen historical alpha")
        if qc_by_arm[ARMS[0]]["seed_sha256"] != qc_by_arm[ARMS[1]]["seed_sha256"]:
            raise ValueError("Arms used different query seeds")
        results.append({"fold": fold, "new_clingen_pairs": len(extra), "forbidden_contributors": 0})
    if (output / "manifest.json").exists():
        manifest = json.loads((output / "manifest.json").read_text())
        for relative, identity in manifest["artifacts"].items():
            if source_fingerprint(output / relative) != identity:
                raise ValueError(f"Report digest mismatch: {relative}")
    return {"status": "passed", "folds": results, "external_validation_read": False}


def report(config: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Evaluate only after all predictions are frozen; write complete absolute metrics."""
    data, _, output = roots(config, run_id)
    if (output / "comparison.json").exists():
        raise FileExistsError("Refusing to overwrite completed comparison")
    verification = verify_predictions(config, run_id)
    inputs = input_paths(config)
    logger.info("All arm/fold predictions verified; now opening evaluation gene labels")
    labels = pd.read_parquet(inputs["base_g_train_filtered"])
    known = {str(disease): set(group.gene_id.astype(str)) for disease, group in labels.groupby("disease_id")}
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    assignments = pd.read_parquet(inputs["assignments"])
    tables, coverage, per_fold = [], [], []
    for fold in range(int(config["number_of_folds"])):
        key = f"fold_{fold}"
        expected = set(inputs[f"{key}_test"].read_text().split())
        for arm in ARMS:
            ranking = pd.read_parquet(output / key / arm / "rankings.parquet")
            if set(ranking.disease_id) != expected:
                raise ValueError("Query universe differs")
            edges = pd.read_parquet(data / key / arm / "phenotype_gene_edges.parquet")
            connected = set(edges.loc[edges.weight.gt(0)].gene_id)
            rows, positive_rows = [], []
            for disease, group in ranking.groupby("disease_id", sort=True):
                group = group.sort_values("rank")
                if (len(group) != len(candidates) or set(group.gene_id) != candidates
                        or group.gene_id.duplicated().any()
                        or set(group["rank"]) != set(range(1, len(candidates) + 1))
                        or not np.isfinite(group.raw_rwr_score).all()
                        or np.any(np.diff(group.raw_rwr_score) > 0)):
                    raise ValueError("Incomplete, nonfinite or unsorted candidate ranking")
                reference = known[str(disease)]
                hits = group.loc[group.gene_id.isin(reference)]
                metric = evaluate_positive_ranks(
                    hits["rank"], candidate_gene_count=len(candidates),
                    reference_positive_count=len(reference), recall_ks=(10, 20, 500),
                )
                rows.append({"disease_id": str(disease), "arm": arm, "fold": fold, **metric,
                             "reference_positives": len(reference), "candidate_positives": len(hits)})
                lookup = group.set_index("gene_id")
                for gene in sorted(reference, key=int):
                    positive_rows.append({
                        "disease_id": str(disease), "gene_id": gene,
                        "rank": int(lookup.loc[gene, "rank"]) if gene in candidates else None,
                        "in_candidates": gene in candidates, "has_direct_annotation": gene in connected,
                    })
            frame = pd.DataFrame(rows).merge(assignments[["disease_id", "disease_family_id"]],
                                              on="disease_id", validate="1:1")
            tables.append(frame)
            per_fold.append({"fold": fold, "arm": arm, **aggregate_metrics(frame)})
            positives = pd.DataFrame(positive_rows)
            positives["fold"], positives["arm"] = fold, arm
            positives.to_parquet(output / key / arm / "positive_gene_audit.parquet", index=False)
            coverage.append({
                "fold": fold, "arm": arm, "candidate_genes": len(candidates),
                "positive_hpo_gene_pairs": int(edges.weight.gt(0).sum()), "annotated_candidates": len(connected),
                "unannotated_candidates": len(candidates - connected),
                "test_positive_relations": len(positives),
                "direct_annotated_test_positive_relations": int(positives.has_direct_annotation.sum()),
                "unannotated_test_positive_relations": int((~positives.has_direct_annotation).sum()),
                "recall500_among_unannotated_positives": float(
                    positives.loc[~positives.has_direct_annotation, "rank"].le(500).mean()
                ),
            })
    rows = pd.concat(tables, ignore_index=True)
    if rows.duplicated(["arm", "disease_id"]).any():
        raise ValueError("Repeated disease across outer test folds")
    absolute = {arm: aggregate_metrics(rows.loc[rows.arm.eq(arm)]) for arm in ARMS}
    intervals = paired_intervals(rows, seed=int(config["random_seed"]),
                                 iterations=int(config["clingen_rwr_experiment"]["bootstrap_iterations"]))
    comparison = {
        "absolute_metrics": absolute, "paired_uncertainty": intervals,
        "per_fold": per_fold, "coverage": coverage, "verification": verification,
        "policy": {
            "test_labels_used_for_inclusion_or_tuning": False, "external_validation": "never_read",
            "shared_positive_parent_gate": True, "default_graph_modified": False,
            "recall_denominator": "all reference positives including genes outside candidates",
            "rank_median": "candidate-positive diseases; counts reported",
            "development_results_not_untouched_validation": True,
            "not_time_split_or_independent_source_validation": True,
            "source_assertions_are_disease_derived_not_direct_experimental_hpo_gene": True,
        },
    }
    rows.to_parquet(output / "per_disease_metrics.parquet", index=False)
    pd.DataFrame(per_fold).to_parquet(output / "per_fold_metrics.parquet", index=False)
    pd.DataFrame(coverage).to_parquet(output / "coverage.parquet", index=False)
    write_json(output / "verification.json", verification)
    write_json(output / "comparison.json", comparison)
    lines = ["# ClinGen fixed-RWR matched comparison", "",
             "Development experiment; identical positive-parent gate in both arms.", "",
             "| Metric | Matched control | Plus ClinGen |", "|---|---:|---:|"]
    for name in absolute[ARMS[0]]:
        values = [absolute[arm][name] for arm in ARMS]
        lines.append(f"| {name} | " + " | ".join(f"{value:.8f}" if isinstance(value, float)
                                                else str(value) for value in values) + " |")
    lines += ["", "## Paired family-bootstrap differences (Plus ClinGen - control)", "",
              "| Metric | Delta | 95% low | 95% high |", "|---|---:|---:|---:|"]
    for metric, value in intervals["delta_95_percentile_ci"].items():
        lines.append(f"| {metric} | {value['delta']:.8f} | {value['low']:.8f} | {value['high']:.8f} |")
    lines += ["", "Original MONDO anchor clusters can overlap biologically; intervals are exploratory.",
              "No source added here is an independent clinical or time-split validation.",
              "Historical expanded RWR is not the matched comparator because its parent gate differs.", ""]
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    assert_contract(config, output, inputs)
    write_json(output / "manifest.json", {
        "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": {path.relative_to(output).as_posix(): source_fingerprint(path)
                      for path in sorted(output.rglob("*")) if path.is_file()},
    })
    for arm, values in absolute.items():
        logger.info("arm=%s MRR=%.8f Hit20=%.8f Recall500=%.8f", arm,
                    values["mrr"], values["hit_at_20"], values["recall_at_500"])


def main() -> None:
    """Run prepare, resumable prediction, and all-fold reporting separately."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/clingen_rwr_experiment.yaml"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("prepare", "run", "report", "verify", "all"), default="all")
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    logger = configure_logging(logger_name=__name__)
    if args.stage in ("prepare", "all"):
        prepare(config, args.run_id, logger)
    if args.stage in ("run", "all"):
        folds = list(range(int(config["number_of_folds"]))) if args.fold is None else [args.fold]
        predict(config, args.run_id, folds, logger)
    if args.stage in ("report", "all"):
        report(config, args.run_id, logger)
    if args.stage == "verify":
        logger.info("Verification=%s", verify_predictions(config, args.run_id))


if __name__ == "__main__":
    main()
