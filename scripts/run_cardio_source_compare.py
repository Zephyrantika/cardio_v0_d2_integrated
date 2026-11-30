"""Run source-group holdouts and three fixed propagation methods without tuning."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz
from scipy.sparse.csgraph import dijkstra
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.node_contribution import best_survivor_match
from cardio_mechanism_system.source_compare import (
    association_relations, batched_clamped, harmonic_kernel, mondo_is_a,
    ontology_closure, shared_publication_sources, strict_train_diseases,
)
from cardio_mechanism_system.simplified import assess_stability, clamped_diffusion, current_paths, partition_potentials
from phenotype_network_v0.data.background_expansion import build_background_edges
from phenotype_network_v0.data.channel_inputs import identity_lookup
from phenotype_network_v0.data.fold_builder import _compute_train_ic, _parent_lookup, _phenotype_sets
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from phenotype_network_v0.models.heat_kernel import run_heat_kernel
from phenotype_network_v0.models.rwr import build_seed_matrix, run_rwr

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
NEW_CODE = ["configs/cardio_source_compare.yaml", "docs/cardio_source_compare_plan.md",
            "src/cardio_mechanism_system/source_compare.py", "scripts/run_cardio_source_compare.py"]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def context() -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    settings = yaml.safe_load((ROOT / "configs/cardio_source_compare.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / settings["baseline_config"]).read_text(encoding="utf-8"))
    return settings, config, ROOT / settings["output"], ROOT / settings["processed"]


def check_hashes(entries: dict[str, str]) -> None:
    for path, expected in entries.items():
        if file_hash(Path(path)) != expected:
            raise ValueError("Frozen file changed: " + path)


def original_relations(settings: dict[str, Any], fold: int) -> tuple[pd.DataFrame, dict[str, csr_matrix]]:
    folder = ROOT / "data/graphs/evidence_channels" / settings["channel_run"] / f"fold_{fold}/human_complete"
    return pd.read_parquet(folder / "node_map.parquet"), {name: load_npz(folder / f"A_{name}.npz").tocsr() for name in RELATIONS}


def train_ic(fold: int, removed: set[str], queries: pd.DataFrame, hpo: pd.DataFrame, hierarchy: pd.DataFrame) -> pd.DataFrame:
    embargo = set(pd.read_parquet(ROOT / f"data/processed/background_expansion/fold_{fold}/embargo.parquet").disease_id)
    train = strict_train_diseases(set((ROOT / f"data/folds/fold_{fold}/train_diseases.txt").read_text().split()), embargo, removed)
    return _compute_train_ic(train, _phenotype_sets(queries), tuple(hpo.hpo_id.astype(str)), _parent_lookup(hierarchy))


def prepare() -> None:
    settings, config, out, data = context()
    if out.exists() or data.exists():
        raise FileExistsError("Source comparison run already exists")
    channel = ROOT / "outputs/evidence_channels" / settings["channel_run"]
    parent = read(channel / "manifest.json")
    if parent["status"] != "complete":
        raise ValueError("Incomplete graph parent")
    for path, expected in parent["artifacts"].items():
        target = ROOT / path
        if file_hash(target) != expected["sha256"]:
            raise ValueError("Graph parent artifact changed: " + path)
    contract = read(channel / "contract.json")
    for path, expected in contract["inputs"].items():
        if file_hash(ROOT / path) != expected["sha256"]:
            raise ValueError("Graph parent input changed: " + path)
    for key in ("parent_entry", "parent_contribution"):
        complete = read(ROOT / settings[key] / "completion_manifest.json")
        for field in ("code_sha256", "artifact_sha256"):
            check_hashes(complete[field])
    candidates = pd.read_parquet(ROOT / config["candidate_file"])
    if len(candidates) != 65692 or not candidates.tax_id.astype(str).eq("9606").all() or candidates.gene_id.duplicated().any():
        raise ValueError("Human candidate contract differs")
    queries = pd.read_parquet(ROOT / "data/processed/cardiovascular_disease_phenotypes.parquet")
    hpo = pd.read_parquet(ROOT / "data/processed/hpo_nodes.parquet")
    hierarchy = pd.read_parquet(ROOT / "data/processed/hpo_edges.parquet")
    sources_root = ROOT / "data/processed/background_scope" / settings["scope_run"]
    channel_data = ROOT / "data/processed/evidence_channels" / settings["channel_run"]
    p0 = pd.read_parquet(sources_root / "fold_0/all_disease/phenotype_sources.parquet")
    direct = set(settings["source_groups"]["all_three_sources"])
    extended = ontology_closure(direct, mondo_is_a(ROOT / settings["mondo"]))
    selected = p0[p0.disease_id.isin(extended)]
    shared, shared_qc = shared_publication_sources(selected, p0)
    original_ids = set(selected.original_disease_id.dropna())
    aliases = set(p0[p0.original_disease_id.isin(original_ids)].disease_id)
    groups = {name: set(values) for name, values in settings["source_groups"].items()}
    groups["extended_family_publication"] = extended | shared | aliases
    input_paths = {ROOT / path for path in contract["inputs"]} | {ROOT / path for path in parent["artifacts"]}
    input_paths |= {ROOT / settings["mondo"], ROOT / settings["baseline_config"], ROOT / config["draft_file"],
        ROOT / settings["parent_entry"] / "completion_manifest.json", ROOT / settings["parent_contribution"] / "completion_manifest.json",
        ROOT / config["case_embargo"], ROOT / "data/processed/cardiovascular_disease_genes.parquet"}
    existing_code = ["src/cardio_mechanism_system/simplified.py", "src/cardio_mechanism_system/mechanism.py",
        "src/phenotype_network_v0/models/rwr.py", "src/phenotype_network_v0/models/heat_kernel.py",
        "src/phenotype_network_v0/graph/graph_builder.py", "src/phenotype_network_v0/data/fold_builder.py",
        "src/phenotype_network_v0/data/background_expansion.py", "src/phenotype_network_v0/evaluation/ranking_metrics.py"]
    out.mkdir(parents=True)
    data.mkdir(parents=True)
    write_json(out / "protocol.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": settings, "new_predictions_read": False, "prior_development_results_exposed": True,
        "input_sha256": {str(path): file_hash(path) for path in sorted(input_paths)},
        "code_sha256": {str(ROOT / path): file_hash(ROOT / path) for path in NEW_CODE + existing_code},
        "extended_source_selection_qc": shared_qc, "independent_validation_records": 0})
    pd.DataFrame([{"source_group": name, "disease_id": disease} for name, values in groups.items() for disease in sorted(values)]).to_parquet(data / "source_groups.parquet", index=False)
    pd.DataFrame([{"source_group": name, "selected_disease_ids": sorted(values)} for name, values in groups.items()]).to_parquet(data / "source_group_inventory.parquet", index=False)
    candidates.to_parquet(data / "candidates.parquet", index=False)
    assignments = pd.read_parquet(ROOT / "data/folds/disease_fold_assignments.parquet")
    if len(assignments) != 451 or assignments.disease_id.duplicated().any():
        raise ValueError("Benchmark assignment mismatch")
    assignments.to_parquet(data / "benchmark_assignments.parquet", index=False)
    original_modules = pd.read_parquet(ROOT / "data/processed/cardio_node_contribution/contribution_20261027_v1/original_modules.parquet")
    original_modules.to_parquet(data / "original_modules.parquet", index=False)
    audit = []
    for fold in range(5):
        nodes, relations = original_relations(settings, fold)
        if nodes[nodes.node_type.eq("gene")].node_id.tolist() != candidates.gene_id.tolist():
            raise ValueError("Node/candidate order mismatch")
        source = sources_root / f"fold_{fold}/all_disease"
        p = pd.read_parquet(source / "phenotype_sources.parquet")
        g = pd.read_parquet(channel_data / f"fold_{fold}/gene_sources.parquet")
        allowed = set(pd.read_parquet(source / "allowed_diseases.parquet").disease_id)
        blocked = set(pd.read_parquet(ROOT / f"data/processed/background_expansion/fold_{fold}/embargo.parquet").disease_id)
        test = set((ROOT / f"data/folds/fold_{fold}/test_diseases.txt").read_text().split())
        val = set((ROOT / f"data/folds/fold_{fold}/val_diseases.txt").read_text().split())
        if allowed & blocked or not test | val <= blocked:
            raise ValueError("Fold source embargo violated")
        old_ic = pd.read_parquet(ROOT / f"data/processed/background_expansion/fold_{fold}/train_hpo_ic.parquet")
        recomputed = train_ic(fold, set(), queries, hpo, hierarchy)
        if not np.allclose(old_ic.set_index("hpo_id").loc[recomputed.hpo_id, "ic"], recomputed.ic, rtol=0, atol=1e-14):
            raise ValueError("Unmodified train IC does not reproduce parent")
        before, _, _ = build_background_edges(p, g, allowed, old_ic, set(candidates.gene_id), .99)
        a, _ = association_relations(nodes, before)
        diff = a - relations["hpo_gene"]
        if diff.nnz and np.abs(diff.data).max() > 1e-12:
            raise ValueError("Unmodified source rebuild does not reproduce parent")
        additional, pub_qc = shared_publication_sources(queries[queries.disease_id.isin(test | val)], p)
        fold_groups = {"benchmark": additional}
        if fold == 0:
            fold_groups.update(groups)
        for name, removed in fold_groups.items():
            retained = allowed - removed
            ic = train_ic(fold, removed, queries, hpo, hierarchy)
            edge, outside, qc = build_background_edges(p, g, retained, ic, set(candidates.gene_id), .99)
            contributors = {d for values in edge.contributing_disease_ids for d in values}
            if contributors & (removed | blocked) or not contributors <= retained:
                raise ValueError("Excluded source contributes to rebuilt associations")
            forward, reverse = association_relations(nodes, edge)
            folder = data / (f"benchmark/fold_{fold}" if name == "benchmark" else "case/" + name)
            folder.mkdir(parents=True)
            edge.to_parquet(folder / "phenotype_gene_edges.parquet", index=False)
            outside.to_parquet(folder / "outside_candidates.parquet", index=False)
            ic.to_parquet(folder / "train_hpo_ic.parquet", index=False)
            pd.DataFrame({"disease_id": sorted(removed), "was_allowed": [d in allowed for d in sorted(removed)]}).to_parquet(folder / "blocked_sources.parquet", index=False)
            save_npz(folder / "A_hpo_gene.npz", forward)
            save_npz(folder / "A_gene_hpo.npz", reverse)
            write_json(folder / "preparation_qc.json", {"source_group": name, "fold": fold,
                "rebuild": qc, "excluded_allowed_diseases": len(allowed & removed),
                "excluded_training_diseases": len(set((ROOT / f"data/folds/fold_{fold}/train_diseases.txt").read_text().split()) & removed),
                "publication_audit": pub_qc if name == "benchmark" else None,
                "parent_ic_reproduced": True, "parent_associations_reproduced": True,
                "remaining_contributors": len(contributors), "all_nodes_and_other_relations_preserved": True})
            audit.append({"fold": fold, "source_group": name, "removed_allowed_diseases": len(allowed & removed),
                "edges_before": len(before), "edges_after": len(edge), "outside_candidate_records": len(outside),
                "unresolved_identifiers": 0})
            configure_logger().info("stage=source_prepared fold=%s group=%s blocked=%s edges=%s", fold, name, len(allowed & removed), len(edge))
    pd.DataFrame(audit).to_parquet(data / "source_rebuild_audit.parquet", index=False)
    ancestor_edges = hierarchy.rename(columns={"child_hpo_id": "child", "parent_hpo_id": "parent"})
    hpo_family = ontology_closure({"HP:0001677"}, ancestor_edges)
    genes = {str(gene) for values in original_modules.gene_ids for gene in values}
    ancestor_audit = []
    for name in groups:
        edge = pd.read_parquet(data / "case" / name / "phenotype_gene_edges.parquet")
        selected = edge[edge.hpo_id.isin(hpo_family) & edge.gene_id.isin(genes)].copy()
        selected["source_group"] = name
        selected["is_direct_query"] = selected.hpo_id.eq("HP:0001677")
        ancestor_audit.append(selected)
    pd.concat(ancestor_audit, ignore_index=True).to_parquet(data / "remaining_query_family_gene_associations.parquet", index=False)
    write_json(out / "preparation_freeze.json", {"protocol_sha256": file_hash(out / "protocol.json"),
        "artifact_sha256": {str(path): file_hash(path) for path in data.rglob("*") if path.is_file()},
        "labels_read": False, "independent_validation_records": 0})


def solve(method: str, relations: dict[str, csr_matrix], seeds: np.ndarray,
          settings: dict[str, Any], config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    parameters = settings["parameters"]
    transition = compose_transition_matrix(relations, config["relation_budget"])
    if method == "clamped":
        return batched_clamped(harmonic_kernel(transition), seeds, continuation=parameters["continuation"],
            tolerance=parameters["tolerance"], max_iterations=parameters["max_iterations"])
    if method == "rwr":
        result = run_rwr(transition, seeds, alpha=parameters["restart"], tolerance=parameters["tolerance"], max_iterations=parameters["max_iterations"])
        if not result.converged:
            raise ValueError("RWR failed to converge")
        return result.scores, {"iterations": result.iterations, "maximum_final_difference": float(result.final_differences.max()),
            "maximum_mass_error": float(np.max(np.abs(result.scores.sum(axis=0) - 1))), "converged": True}
    if method != "heat":
        raise ValueError("Unknown comparison method")
    result = run_heat_kernel(transition, seeds, diffusion_time=parameters["heat_time"], batch_size=parameters["heat_batch_size"], seed=settings["seed"])
    return result.scores, {"maximum_mass_error": result.maximum_mass_error, "minimum_score": result.minimum_unclipped_score,
                           "clipped_roundoff_values": result.clipped_roundoff_values}


def relation_graph(settings: dict[str, Any], folder: Path, fold: int) -> tuple[pd.DataFrame, dict[str, csr_matrix]]:
    nodes, original = original_relations(settings, fold)
    original["hpo_gene"] = load_npz(folder / "A_hpo_gene.npz").tocsr()
    original["gene_hpo"] = load_npz(folder / "A_gene_hpo.npz").tocsr()
    return nodes, original


def case_paths(method: str, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
               seeds: np.ndarray, targets: list[str], settings: dict[str, Any], config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if method == "clamped":
        result = clamped_diffusion(relations, seeds, config["relation_budget"], **config["diffusion"])
        return current_paths(result, nodes, seeds, targets, maximum_edges=6)
    transition = compose_transition_matrix(relations, config["relation_budget"])
    coo = transition.tocoo()
    nonself = (coo.row != coo.col) & (coo.data > 0)
    lengths = csr_matrix((-np.log(np.clip(coo.data[nonself], 1e-300, 1.)) + 1e-12,
                         (coo.row[nonself], coo.col[nonself])), shape=transition.shape)
    anchor = int(np.flatnonzero(seeds > 0)[0])
    distance, predecessor = dijkstra(lengths, directed=True, indices=anchor, return_predecessors=True)
    genes = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
    found, missing = [], []
    for gene in targets:
        end = int(genes[gene])
        path, cursor = [end], end
        while cursor != anchor and len(path) <= 6 and np.isfinite(distance[end]):
            cursor = int(predecessor[cursor])
            if cursor < 0:
                break
            path.append(cursor)
        if cursor != anchor or len(path) - 1 > 6:
            missing.append({"gene_id": gene, "reason": "no_probability_support_path_within_six_edges"})
        else:
            path.reverse()
            found.append({"gene_id": gene, "node_indices": path, "node_ids": nodes.iloc[path].node_id.tolist(),
                "path_cost": float(distance[end]), "scope": "method_transition_support_not_causal_or_common_accuracy_metric"})
    return pd.DataFrame(found, columns=["gene_id", "node_indices", "node_ids", "path_cost", "scope"]), pd.DataFrame(missing, columns=["gene_id", "reason"])


def predict() -> None:
    settings, config, out, data = context()
    if (out / "prediction_freeze.json").exists():
        raise FileExistsError("Predictions already frozen")
    check_hashes(read(out / "protocol.json")["code_sha256"])
    check_hashes(read(out / "protocol.json")["input_sha256"])
    check_hashes(read(out / "preparation_freeze.json")["artifact_sha256"])
    queries = pd.read_parquet(ROOT / "data/processed/cardiovascular_disease_phenotypes.parquet")
    candidates = pd.read_parquet(data / "candidates.parquet")
    logger = configure_logger()
    # Save benchmark full-gene vectors before any evaluation-label reads.
    for fold in range(5):
        folder = data / f"benchmark/fold_{fold}"
        checkpoint = out / f"benchmark_fold_{fold}.json"
        if checkpoint.exists():
            check_hashes(read(checkpoint)["artifact_sha256"])
            continue
        nodes, relations = relation_graph(settings, folder, fold)
        genes = nodes[nodes.node_type.eq("gene")].node_index.to_numpy(int)
        disease_ids = sorted((ROOT / f"data/folds/fold_{fold}/test_diseases.txt").read_text().split())
        ic = pd.read_parquet(folder / "train_hpo_ic.parquet")
        rows, diagnostics, samples = [], [], []
        for offset in range(0, len(disease_ids), settings["parameters"]["benchmark_batch_size"]):
            batch = tuple(disease_ids[offset:offset + settings["parameters"]["benchmark_batch_size"]])
            seeds, seed_qc = build_seed_matrix(batch, queries, ic, nodes)
            methods: dict[str, np.ndarray] = {}
            for method in settings["methods"]:
                scores, qc = solve(method, relations, seeds, settings, config)
                methods[method] = scores[genes]
                diagnostics.append({"offset": offset, "disease_ids": list(batch), "method": method,
                    "solver_qc": json.dumps(qc), "seed_qc": json.dumps(seed_qc)})
                if offset == 0:
                    samples.append({"disease_id": batch[0], "method": method, "potentials": scores[:, 0].tolist(), "seeds": seeds[:, 0].tolist()})
            rows.extend({"disease_id": disease, **{method: methods[method][:, col].tolist() for method in settings["methods"]}}
                        for col, disease in enumerate(batch))
            logger.info("stage=benchmark_predict fold=%s queries=%s/%s labels_read=false", fold, min(offset + len(batch), len(disease_ids)), len(disease_ids))
        pd.DataFrame(rows).to_parquet(folder / "scores.parquet", index=False)
        pd.DataFrame(samples).to_parquet(folder / "verification_full_vectors.parquet", index=False)
        pd.DataFrame(diagnostics).to_parquet(folder / "solver_diagnostics.parquet", index=False)
        write_json(checkpoint, {"labels_read": False, "artifact_sha256": {str(folder / name): file_hash(folder / name)
            for name in ("scores.parquet", "verification_full_vectors.parquet", "solver_diagnostics.parquet")}})
    original = pd.read_parquet(data / "original_modules.parquet")
    targets = sorted({str(gene) for values in original.gene_ids for gene in values}, key=int)
    base_vectors: dict[str, np.ndarray] = {}
    for group in settings["source_groups"]:
        folder = data / "case" / group
        nodes, relations = relation_graph(settings, folder, 0)
        genes = nodes[nodes.node_type.eq("gene")].node_index.to_numpy(int)
        gene_index = nodes[nodes.node_type.eq("gene")].set_index("node_id").node_index
        ic = pd.read_parquet(folder / "train_hpo_ic.parquet")
        # The frozen coronary query has one disease-definition HPO, not a patient observation.
        seeds = np.zeros(len(nodes))
        seeds[int(nodes[nodes.node_type.eq("phenotype") & nodes.node_id.eq("HP:0001677")].node_index.iloc[0])] = 1.
        for method in settings["methods"]:
            result_folder = folder / method
            checkpoint = out / f"case_{group}_{method}.json"
            if checkpoint.exists():
                check_hashes(read(checkpoint)["artifact_sha256"])
                if group == "baseline":
                    base_vectors[method] = pd.read_parquet(result_folder / "node_potentials.parquet").potential.to_numpy()
                continue
            result_folder.mkdir(exist_ok=False)
            started = time.perf_counter()
            score_matrix, qc = solve(method, relations, seeds, settings, config)
            scores = score_matrix[:, 0]
            if group == "baseline":
                base_vectors[method] = scores
            found = partition_potentials(scores, relations, nodes, config["modules"], seed=settings["seed"])
            modules, matches, consensus, trials = assess_stability(found, relations, nodes, seeds, config["modules"], config["stability"],
                lambda graph, boundary: solve(method, graph, boundary, settings, config)[0][:, 0], seed=settings["seed"])
            for name, table in (("modules", modules), ("stability_matches", matches), ("membership_consensus", consensus), ("stability_trials", trials)):
                table.to_parquet(result_folder / (name + ".parquet"), index=False)
            pd.DataFrame({"node_index": nodes.node_index, "potential": scores}).to_parquet(result_folder / "node_potentials.parquet", index=False)
            rank = np.lexsort((candidates.gene_id.astype("int64").to_numpy(), -scores[genes]))
            pd.DataFrame({"gene_id": candidates.gene_id.iloc[rank].to_numpy(), "score": scores[genes][rank],
                          "rank": np.arange(1, len(genes) + 1)}).to_parquet(result_folder / "gene_ranking.parquet", index=False)
            paths, missing = case_paths(method, relations, nodes, seeds, targets, settings, config)
            paths.to_parquet(result_folder / "paths.parquet", index=False)
            missing.to_parquet(result_folder / "missing_paths.parquet", index=False)
            reference_rows = []
            for row in original.itertuples(index=False):
                indices = [int(gene_index[str(gene)]) for gene in row.gene_ids]
                before, after = float(base_vectors[method][indices].sum()), float(scores[indices].sum())
                reference_rows.append({"source_group": group, "method": method, "original_module": row.module_id,
                    "raw_signal_before": before, "raw_signal_after": after, "relative_raw_signal_drop": (before - after) / before if before else None,
                    **best_survivor_match(set(map(str, row.gene_ids)), modules, "__none__")})
            pd.DataFrame(reference_rows).to_parquet(result_folder / "original_module_comparison.parquet", index=False)
            write_json(result_folder / "summary.json", {"method": method, "source_group": group, "module_count": len(modules),
                "stable_module_count": int(modules.passes_stability_gate.sum()), "stable_core_genes": int(modules.loc[modules.passes_stability_gate, "stable_core_gene_count"].sum()),
                "all_module_mean_jaccard": float(modules.stability_mean_jaccard.mean()) if len(modules) else None,
                "paths": len(paths), "missing_paths": len(missing), "solver": qc, "elapsed_seconds": time.perf_counter() - started,
                "hpo_dropout_evaluable": False, "independent_validation_records": 0})
            files = list(result_folder.iterdir())
            write_json(checkpoint, {"labels_read": False, "artifact_sha256": {str(path): file_hash(path) for path in files}})
            logger.info("stage=case_predict group=%s method=%s stable=%s/%s seconds=%.1f", group, method, int(modules.passes_stability_gate.sum()), len(modules), time.perf_counter() - started)
    check_hashes(read(out / "protocol.json")["code_sha256"])
    write_json(out / "prediction_freeze.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_hash(out / "protocol.json"), "preparation_freeze_sha256": file_hash(out / "preparation_freeze.json"),
        "artifact_sha256": {str(path): file_hash(path) for path in data.rglob("*") if path.is_file()},
        "checkpoint_sha256": {str(path): file_hash(path) for path in out.glob("case_*.json")} | {str(path): file_hash(path) for path in out.glob("benchmark_fold_*.json")},
        "labels_read": False, "independent_validation_records": 0, "default_changed": False})


def evaluate() -> None:
    settings, config, out, data = context()
    if (out / "analysis_freeze.json").exists():
        raise FileExistsError("Analysis already frozen")
    frozen = read(out / "prediction_freeze.json")
    check_hashes(frozen["artifact_sha256"])
    label_file = ROOT / "data/processed/cardiovascular_disease_genes.parquet"
    if file_hash(label_file) != read(out / "protocol.json")["input_sha256"][str(label_file)]:
        raise ValueError("Evaluation label snapshot changed")
    labels = pd.read_parquet(label_file)
    catalogue = ROOT / "data/processed/cross_species_evidence/cross_species_20261023"
    lookup = identity_lookup(pd.read_parquet(catalogue / "candidates.parquet"), pd.read_parquet(catalogue / "gene_id_decisions.parquet"))
    labels["pre_scope_gene_id"] = labels.gene_id.astype(str)
    labels["resolved_gene_id"] = labels.pre_scope_gene_id.map(lookup)
    labels["evaluation_gene_id"] = labels.resolved_gene_id.fillna("UNRESOLVED:" + labels.pre_scope_gene_id)
    labels.to_parquet(data / "evaluation_label_identity_audit.parquet", index=False)
    known = {str(d): set(g.evaluation_gene_id) for d, g in labels.groupby("disease_id")}
    candidates = pd.read_parquet(data / "candidates.parquet")
    genes = candidates.gene_id.to_numpy()
    numbers = candidates.gene_id.astype("int64").to_numpy()
    assignments = pd.read_parquet(data / "benchmark_assignments.parquet").set_index("disease_id")
    records, positives = [], []
    for fold in range(5):
        for row in pd.read_parquet(data / f"benchmark/fold_{fold}/scores.parquet").itertuples(index=False):
            truth = known[row.disease_id]
            mask = np.isin(genes, list(truth))
            for method in settings["methods"]:
                scores = np.asarray(getattr(row, method))
                order = np.lexsort((numbers, -scores))
                ranks = np.empty(len(genes), dtype=int)
                ranks[order] = np.arange(1, len(genes) + 1)
                metric = evaluate_positive_ranks(ranks[mask], candidate_gene_count=len(genes), reference_positive_count=len(truth), recall_ks=(20, 100, 500))
                best_score = float(scores[mask].max()) if mask.any() else None
                optimistic = 1. / (1 + int((scores > best_score).sum())) if best_score is not None else 0.
                pessimistic = 1. / (int((scores >= best_score).sum()) - int((scores[mask] == best_score).sum()) + 1) if best_score is not None else 0.
                records.append({"fold": fold, "disease_id": row.disease_id, "family": assignments.loc[row.disease_id, "disease_family_id"],
                    "method": method, **metric, "reference_positives": len(truth), "candidate_positives": int(mask.sum()),
                    "positive_score_positives": int((scores[mask] > 0).sum()), "zero_score_candidates": int((scores == 0).sum()),
                    "mrr_exact_tie_optimistic": optimistic, "mrr_exact_tie_pessimistic": pessimistic})
                for gene in sorted(truth):
                    hits = np.flatnonzero(genes == gene)
                    positives.append({"fold": fold, "disease_id": row.disease_id, "method": method, "gene_id": gene,
                        "in_candidate_universe": bool(len(hits)), "rank": int(ranks[hits[0]]) if len(hits) else None,
                        "score": float(scores[hits[0]]) if len(hits) else None})
    metrics = pd.DataFrame(records)
    metrics.to_parquet(data / "benchmark_metrics.parquet", index=False)
    pd.DataFrame(positives).to_parquet(data / "positive_gene_diagnostics.parquet", index=False)
    columns = ["recall_at_20", "mrr", "recall_at_100", "recall_at_500", "hit_at_20", "mrr_exact_tie_optimistic", "mrr_exact_tie_pessimistic"]
    macro = metrics.groupby("method", as_index=False)[columns].mean()
    macro.to_parquet(data / "benchmark_summary.parquet", index=False)
    intervals = []
    for method in ("clamped", "heat"):
        pair = metrics[metrics.method.eq(method)].merge(metrics[metrics.method.eq("rwr")], on=["disease_id", "family", "fold"], suffixes=("_new", "_rwr"), validate="one_to_one")
        groups = [g for _, g in pair.groupby("family")]
        rng = np.random.default_rng(settings["seed"])
        deltas = np.array([[float((g[col + "_new"] - g[col + "_rwr"]).sum()) for col in columns[:4]] for g in groups])
        sizes = np.array([len(g) for g in groups])
        draws = rng.integers(0, len(groups), size=(settings["benchmark"]["bootstrap_family_repeats"], len(groups)))
        sampled = deltas[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None]
        for i, col in enumerate(columns[:4]):
            lower, upper = np.quantile(sampled[:, i], [.025, .975])
            intervals.append({"method": method, "reference": "rwr", "metric": col,
                "delta": float((pair[col + "_new"] - pair[col + "_rwr"]).mean()), "lower": float(lower), "upper": float(upper),
                "families": len(groups), "bootstrap_repeats": len(draws), "exploratory": True})
    pd.DataFrame(intervals).to_parquet(data / "paired_family_intervals.parquet", index=False)
    case = []
    for folder in sorted((data / "case").glob("*/*")):
        if folder.is_dir():
            info = read(folder / "summary.json")
            case.append({key: value for key, value in info.items() if key != "solver"})
    pd.DataFrame(case).to_parquet(data / "case_algorithm_summary.parquet", index=False)
    write_json(out / "analysis_summary.json", {"disease_count": metrics.disease_id.nunique(), "candidate_count": len(genes),
        "method_count": 3, "evaluation_rows": len(metrics), "positive_diagnostic_rows": len(positives),
        "input_label_rows": len(labels), "unresolved_label_rows": int(labels.resolved_gene_id.isna().sum()),
        "unlabelled_are_negatives": False, "cohort_previously_exposed": True, "independent_validation_records": 0,
        "clinical_measurements_used": False, "default_changed": False,
        "biomedical_accuracy_improvement_independently_established": False})
    write_json(out / "analysis_freeze.json", {"prediction_freeze_sha256": file_hash(out / "prediction_freeze.json"),
        "artifact_sha256": {str(path): file_hash(path) for path in list(data.glob("*.parquet")) + [out / "analysis_summary.json"]}})
    configure_logger().info("stage=source_comparison_evaluated rows=%s diseases=%s", len(metrics), metrics.disease_id.nunique())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "predict", "evaluate"])
    args = parser.parse_args()
    {"prepare": prepare, "predict": predict, "evaluate": evaluate}[args.stage]()


if __name__ == "__main__":
    main()
