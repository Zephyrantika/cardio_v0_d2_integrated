"""Nested lipid consensus experiment with disjoint construction/evaluation draws."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from cardio_mechanism_system.branch_modules import candidate_projection, conductance, match_trials, summarize_stability
from cardio_mechanism_system.consensus import coassignment_counts, complete_partition, consensus_modules
from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.mechanism import perturb_relations
from cardio_mechanism_system.simplified import clamped_diffusion, clamped_node_contributions, current_paths, partition_potentials

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
METHODS = ("weighted_leiden", "ensemble_consensus")


def seed_schedule(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-generate and reject overlapping graph draws before any prediction."""
    seeds = {key: np.random.default_rng(value) for key, value in config["seed_roots"].items()}
    construction = []
    for batch in range(-1, config["evaluation"]["algorithm_seed_runs"]):
        rng = seeds["construction"] if batch == -1 else seeds["construction_variations"]
        for mode in config["ensemble"]["modes"]:
            for run in range(config["ensemble"]["runs_per_mode"]):
                construction.append({"batch": batch, "mode": mode, "run": run,
                    "graph_seed": int(rng.integers(0,2**31-1))})
    evaluation = []
    for mode in config["evaluation"]["modes"] + ["algorithm_seed"]:
        repeats = config["evaluation"]["algorithm_seed_runs" if mode == "algorithm_seed" else "runs_per_mode"]
        for run in range(repeats):
            evaluation.append({"mode": mode, "run": run,
                "graph_seed": int(seeds["evaluation_graphs"].integers(0,2**31-1)) if mode != "algorithm_seed" else -1,
                "construction_batch": run if mode == "algorithm_seed" else -1,
                "partition_seed": int(seeds["evaluation_partition"].integers(0,2**31-1)) if mode == "algorithm_seed" else config["partition_seed"]})
    graph_seeds = [r["graph_seed"] for r in construction] + [r["graph_seed"] for r in evaluation if r["graph_seed"] >= 0]
    if len(set(graph_seeds)) != len(graph_seeds):
        raise ValueError("Overlapping construction/evaluation graph seeds")
    return pd.DataFrame(construction), pd.DataFrame(evaluation)


def main() -> None:
    path = ROOT / "configs/cardio_consensus.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ["processed", "output"]]
    if data.exists() or out.exists():
        raise FileExistsError("Use a new run; consensus predictions are preserved")
    data.mkdir(parents=True); out.mkdir(parents=True)
    logger, started = configure_logger(), time.perf_counter()
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    parent = ROOT / config["parent_branch"]
    for source_parent in [parent, ROOT / config["parent_diagnostics"]]:
        manifest = read(source_parent / "completion_manifest.json")
        if manifest["status"] != "complete":
            raise ValueError("Incomplete parent")
        for item in manifest["files"]:
            if file_hash(ROOT / item["path"]) != item["sha256"]:
                raise ValueError("Sealed parent changed: " + item["path"])
    graph_dir = ROOT / baseline["graph_dir"]
    parent_folder = parent / "branches" / config["branch"]
    inputs = [ROOT / config["baseline_config"], graph_dir / "node_map.parquet", graph_dir / "graph_qc.json"]
    inputs += [graph_dir / ("A_" + k + ".npz") for k in RELATIONS]
    inputs += [ROOT / baseline[k] for k in ["candidate_file", "hpo_nodes", "lineage_edges", "allowed_sources", "case_embargo"]]
    inputs += [ROOT / config[k] / "completion_manifest.json" for k in ["parent_branch", "parent_diagnostics"]]
    inputs += [parent_folder / p for p in ["node_potentials.parquet", "mechanism_support_ranking.parquet", "weighted_leiden/all_modules.parquet"]]
    source_paths = [path, Path(__file__), ROOT / "docs/cardio_consensus_plan.md", ROOT / "src/cardio_mechanism_system/consensus.py"]
    source_paths += [ROOT / "src/cardio_mechanism_system" / p for p in ["branch_modules.py", "simplified.py", "mechanism.py", "ranking.py", "io.py", "graph.py"]]
    source_paths += [ROOT / "src/phenotype_network_v0/graph/graph_builder.py"]
    construction, evaluation = seed_schedule(config)
    construction.to_parquet(out / "construction_schedule.parquet", index=False)
    evaluation.to_parquet(out / "evaluation_schedule.parquet", index=False)
    write_json(out / "protocol.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "input_sha256": {str(p): file_hash(p) for p in inputs}, "source_sha256": {str(p): file_hash(p) for p in source_paths},
        "schedule_sha256": {str(out / p): file_hash(out / p) for p in ["construction_schedule.parquet", "evaluation_schedule.parquet"]},
        "functional_outcomes_opened": False, "new_biological_holdout": False})
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    genes = nodes.loc[nodes.node_type.eq("gene")]
    candidates = pd.read_parquet(ROOT / baseline["candidate_file"])
    if genes.node_id.tolist() != candidates.gene_id.tolist() or not np.array_equal(nodes.node_index, np.arange(len(nodes))):
        raise ValueError("Candidate/node identity changed")
    hpo = pd.read_parquet(ROOT / baseline["hpo_nodes"]).set_index("hpo_id")
    term = config["hpo_id"]
    found = nodes.loc[nodes.node_type.eq("phenotype") & nodes.node_id.eq(term)]
    if term not in hpo.index or bool(hpo.loc[term, "is_obsolete"]) or len(found) != 1:
        raise ValueError("Unresolved/obsolete HPO")
    relations = {r: load_npz(graph_dir / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}
    qc = read(graph_dir / "graph_qc.json")
    if any(matrix_hash(a) != qc["relation_sha256"][k] for k, a in relations.items()):
        raise ValueError("Graph matrix mismatch")
    lineage = pd.read_parquet(ROOT / baseline["lineage_edges"])
    allowed = set(pd.read_parquet(ROOT / baseline["allowed_sources"]).disease_id)
    embargo = set(pd.read_parquet(ROOT / baseline["case_embargo"]).disease_id)
    if allowed & embargo or not all(set(x) <= allowed for x in lineage.contributing_disease_ids):
        raise ValueError("Disease source embargo violated")
    vector = np.zeros(len(nodes)); vector[int(found.node_index.iloc[0])] = 1.
    solve = lambda graph: clamped_diffusion(graph, vector, baseline["relation_budget"], **baseline["diffusion"])
    perturb = lambda graph, seed, mode: perturb_relations(graph, np.random.default_rng(seed), mode=mode,
        drop_fraction=baseline["stability"]["drop_fraction"], noise_sigma=baseline["stability"]["edge_noise_sigma"])
    attempts = []

    def build(center: dict, center_scores: np.ndarray, folder: Path, batch: int, partition_seed: int) -> pd.DataFrame:
        folder.mkdir(parents=True, exist_ok=False)
        selected, graph = candidate_projection(center_scores, center, nodes, baseline["modules"])
        pd.DataFrame({"node_index": selected}).to_parquet(folder / "center_candidates.parquet", index=False)
        rows = construction.loc[construction.batch.eq(batch)]
        labels, label_tables = [], []
        full_scores = pd.DataFrame({"node_index": nodes.node_index})
        for number, trial in enumerate(rows.itertuples(index=False)):
            changed = perturb(center, trial.graph_seed, trial.mode)
            result = solve(changed)
            vertices, weighted = candidate_projection(result.scores, changed, nodes, baseline["modules"])
            labeled = complete_partition(vertices, weighted, resolution=baseline["modules"]["resolution"], seed=partition_seed)
            label_tables.append(labeled)
            labels.append(labeled.assign(inner_trial=number, mode=trial.mode, run=trial.run))
            full_scores[f"trial_{number:02d}"] = result.scores
            attempts.append({"center": folder.name, "construction_batch": batch, "inner_trial": number,
                "mode": trial.mode, "run": trial.run, "graph_seed": trial.graph_seed, "partition_seed": partition_seed,
                "relation_sha256_json": json.dumps({k: matrix_hash(a) for k, a in changed.items()}, sort_keys=True),
                "candidate_graph_sha256": matrix_hash(weighted), "free_residual": result.diagnostics["free_equation_max_residual"]})
        full_scores.to_parquet(folder / "inner_node_potentials.parquet", index=False, compression="zstd")
        pd.concat(labels, ignore_index=True).to_parquet(folder / "inner_complete_partitions.parquet", index=False)
        same, joint = coassignment_counts(selected, label_tables)
        a,b = np.triu_indices(len(selected))
        pd.DataFrame({"left": selected[a], "right": selected[b], "coassigned_count": same[a,b],
            "jointly_present_count": joint[a,b], "total_runs": len(rows)}).to_parquet(folder / "coassignment_counts.parquet", index=False)
        modules, audit = consensus_modules(center_scores, selected, graph, nodes, same, len(rows), baseline["modules"],
            threshold=config["ensemble"]["threshold"], numeric_tolerance=config["ensemble"]["numeric_tolerance"])
        modules.to_parquet(folder / "ensemble_consensus_modules.parquet", index=False)
        audit.to_parquet(folder / "consensus_component_audit.parquet", index=False)
        return modules

    result = solve(relations)
    if not np.array_equal(result.scores, pd.read_parquet(parent_folder / "node_potentials.parquet").potential):
        raise ValueError("Frozen lipid scores not reproduced")
    base_folder = out / "centers" / "base"
    base = {"ensemble_consensus": build(relations, result.scores, base_folder, -1, config["partition_seed"]),
            "weighted_leiden": partition_potentials(result.scores, relations, nodes, baseline["modules"], seed=config["partition_seed"])}
    old = pd.read_parquet(parent_folder / "weighted_leiden/all_modules.parquet")
    if [list(x) for x in base["weighted_leiden"].node_indices] != [list(x) for x in old.node_indices]:
        raise ValueError("Old Leiden modules changed")
    base["weighted_leiden"].to_parquet(base_folder / "weighted_leiden_modules.parquet", index=False)
    pd.DataFrame({"node_index": nodes.node_index, "potential": result.scores}).to_parquet(base_folder / "node_potentials.parquet", index=False)
    frozen_base_files = [p for p in base_folder.rglob("*") if p.is_file()]
    write_json(out / "base_prediction_freeze.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
        "files": {str(p): file_hash(p) for p in frozen_base_files}, "evaluation_started": False})
    logger.info("stage=consensus_base modules=%s", len(base["ensemble_consensus"]))
    records, recoveries, trial_attempts = {m: [] for m in METHODS}, [], []
    for trial in evaluation.itertuples(index=False):
        center = relations if trial.mode == "algorithm_seed" else perturb(relations, trial.graph_seed, trial.mode)
        solved = result if trial.mode == "algorithm_seed" else solve(center)
        folder = out / "centers" / f"{trial.mode}_{trial.run:02d}"
        modules = {"ensemble_consensus": build(center, solved.scores, folder, trial.construction_batch, trial.partition_seed),
            "weighted_leiden": partition_potentials(solved.scores, center, nodes, baseline["modules"], seed=trial.partition_seed)}
        modules["weighted_leiden"].to_parquet(folder / "weighted_leiden_modules.parquet", index=False)
        pd.DataFrame({"node_index": nodes.node_index, "potential": solved.scores}).to_parquet(folder / "node_potentials.parquet", index=False)
        for method in METHODS:
            for row in match_trials(base[method], modules[method]):
                records[method].append({**row, "mode": trial.mode, "run": trial.run, "effective_perturbation": True})
            for row in match_trials(base["weighted_leiden"].head(1), modules[method]):
                recoveries.append({**row, "method": method, "mode": trial.mode, "run": trial.run})
        trial_attempts.append({"mode": trial.mode, "run": trial.run, "graph_seed": trial.graph_seed,
            "partition_seed": trial.partition_seed, "construction_batch": trial.construction_batch,
            "relation_sha256_json": json.dumps({k: matrix_hash(a) for k,a in center.items()},sort_keys=True)})
        logger.info("stage=consensus_evaluation mode=%s run=%s consensus_modules=%s seconds=%.1f", trial.mode, trial.run+1,
            len(modules["ensemble_consensus"]), time.perf_counter()-started)
    pd.DataFrame(attempts).to_parquet(data / "inner_attempts.parquet", index=False)
    pd.DataFrame(trial_attempts).to_parquet(data / "outer_attempts.parquet", index=False)
    pd.DataFrame(recoveries).to_parquet(data / "historical_M001_recovery.parquet", index=False)
    stability_settings = {"graph_modes": config["evaluation"]["modes"], "runs_per_mode": config["evaluation"]["runs_per_mode"],
        "random_seed_runs": config["evaluation"]["algorithm_seed_runs"], "minimum_core_genes": config["evaluation"]["minimum_core_genes"],
        "core_frequency": config["evaluation"]["core_frequency"], "threshold_mode_mean_jaccard": config["evaluation"]["mean_jaccard_gate"]}
    quality = []
    selected, projected = candidate_projection(result.scores, relations, nodes, baseline["modules"])
    _, full = candidate_projection(result.scores, relations, nodes, baseline["modules"], full=True)
    for method in METHODS:
        destination = out / method; destination.mkdir()
        matched = pd.DataFrame(records[method], columns=["module_id","matched_gene_jaccard","matched_module_id","matched_gene_ids",
            "primary_gene_jaccard","mode","run","effective_perturbation"])
        # Both algorithms have real random-seed/batch variation. Reuse the common
        # stochastic gate rather than the deterministic-local-method shortcut.
        modules, membership = summarize_stability(base[method], matched, stability_settings, method="weighted_leiden")
        modules["algorithm_seed_is_determinism_only"] = False
        modules.to_parquet(destination / "all_modules.parquet", index=False)
        matched.to_parquet(destination / "stability_matches.parquet", index=False)
        membership.to_parquet(destination / "membership_consensus.parquet", index=False)
        accepted = modules.loc[modules.passes_graph_and_seed_gate]
        accepted.to_parquet(destination / "accepted_structural_modules.parquet", index=False)
        sensitivity = clamped_node_contributions(result, relations, nodes, vector, accepted,
            baseline["relation_budget"], baseline["diffusion"], maximum_nodes=10)
        sensitivity.to_parquet(destination / "node_sensitivity.parquet", index=False)
        target_ids = list(dict.fromkeys(pd.read_parquet(parent_folder / "mechanism_support_ranking.parquet").head(10).gene_id.tolist()+sensitivity.gene_id.tolist()))
        paths, audit = current_paths(result, nodes, vector, target_ids)
        paths.to_parquet(destination / "explanation_paths.parquet", index=False)
        audit.to_parquet(destination / "path_audit.parquet", index=False)
        for row in modules.itertuples(index=False):
            overlap = set(map(str,row.gene_ids)) & set(map(str,base["weighted_leiden"].iloc[0].gene_ids))
            quality.append({"method": method,"module_id": row.module_id,"gene_count": row.gene_count,
                "original_M001_shared_gene_count":len(overlap),"original_M001_retained_fraction":len(overlap)/len(base["weighted_leiden"].iloc[0].gene_ids),
                **{"candidate_"+k:v for k,v in conductance(projected,np.searchsorted(selected,row.node_indices)).items()},
                **{"full_"+k:v for k,v in conductance(full,row.node_indices).items()}})
    pd.DataFrame(quality).to_parquet(data / "base_module_quality.parquet",index=False)
    write_json(out / "transformation_qc.json", {"candidate_genes":len(candidates),"source_graph_nodes":len(nodes),
        "centers":len(evaluation)+1,"inner_graph_propagations":len(attempts),"new_outer_propagations":40,
        "base_consensus_modules":len(base["ensemble_consensus"]),"base_leiden_modules":len(base["weighted_leiden"]),
        "unresolved_identifiers":0,"functional_tests":0,"source_disease_embargo_passed":True,
        "elapsed_seconds":time.perf_counter()-started,"runtime":runtime_versions()})
    files=[p for folder in [out / "centers",data,out / "weighted_leiden",out / "ensemble_consensus"] for p in folder.rglob("*") if p.is_file()]
    write_json(out / "prediction_freeze.json", {"frozen_utc":datetime.now(timezone.utc).isoformat(),"files":{str(p):file_hash(p) for p in files},
        "functional_outcomes_opened":False,"new_biological_holdout":False,"algorithm_default_promoted":False})
    logger.info("stage=consensus status=analyzed seconds=%.1f",time.perf_counter()-started)


if __name__ == "__main__":
    main()
