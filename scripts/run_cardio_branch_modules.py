"""Freeze and run three paired public-proxy module experiments."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
from scipy.stats import hypergeom
import yaml

from cardio_mechanism_system.branch_modules import candidate_projection, conductance, local_modules, match_trials, summarize_stability
from cardio_mechanism_system.functional_validation import assay_recovery, benjamini_hochberg
from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.mechanism import perturb_relations
from cardio_mechanism_system.ranking import rank_scores
from cardio_mechanism_system.simplified import clamped_diffusion, clamped_node_contributions, current_paths, partition_potentials

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
METHODS = ("weighted_leiden", "local_conductance")


def read(path: Path) -> dict:
    """Read JSON provenance."""
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    config_path = ROOT / "configs/cardio_branch_modules.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    if out.exists():
        raise FileExistsError("Use a new run; existing branch output is preserved")
    out.mkdir(parents=True)
    data.mkdir(parents=True, exist_ok=False)
    logger, started = configure_logger(), time.perf_counter()
    graph_dir = ROOT / baseline["graph_dir"]
    graph_paths = [graph_dir / "node_map.parquet", graph_dir / "graph_qc.json"] + [graph_dir / ("A_" + r + ".npz") for r in RELATIONS]
    parent = ROOT / config["parent_network"]
    parent_manifest = read(parent / "completion_manifest.json")
    if parent_manifest["status"] != "complete":
        raise ValueError("Parent run incomplete")
    for item in parent_manifest["files"]:
        if file_hash(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Parent changed: " + item["path"])
    assays = [ROOT / config["functional"]["data"] / (e + "_measured_universe.parquet") for e in config["functional"]["endpoints"]]
    functional_manifest = ROOT / config["functional"]["parent"] / "completion_manifest.json"
    expected_assays = {i["path"]: i["sha256"] for i in read(functional_manifest)["files"]}
    for path in assays:
        if file_hash(path) != expected_assays[path.relative_to(ROOT).as_posix()]:
            raise ValueError("Functional development source changed")
    inputs = graph_paths + assays + [ROOT / config["parent_profiles"], ROOT / config["baseline_config"],
        parent / "completion_manifest.json", functional_manifest]
    inputs += [ROOT / baseline[k] for k in ["candidate_file", "hpo_nodes", "lineage_edges", "allowed_sources", "case_embargo"]]
    historical = {"mixed_profile": parent / "profiles/I_111_continuous/mechanism_support_ranking.parquet",
                  "CAD_fusion_context": ROOT / "outputs/cardio_fusion/fusion_20261027_v1/primary_ranking.parquet"}
    inputs += list(historical.values())
    for branch in config["branches"]:
        inputs += [parent / "profiles" / branch["prior_profile"] / name for name in ["node_potentials.parquet", "mechanism_support_ranking.parquet"]]
    sources = [config_path, ROOT / "docs/cardio_branch_modules_plan.md", Path(__file__),
        ROOT / "src/cardio_mechanism_system/branch_modules.py"]
    sources += [ROOT / "src/cardio_mechanism_system" / name for name in ["simplified.py", "mechanism.py", "ranking.py", "functional_validation.py", "io.py", "graph.py"]]
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "inherited_modules": baseline["modules"], "inherited_stability": baseline["stability"],
        "input_sha256": {str(p): file_hash(p) for p in inputs},
        "source_sha256": {str(p): file_hash(p) for p in sources}, "functional_results_previously_exposed": True,
        "retuned_using_outcomes": False, "clinical_HPO_assertions": False, "new_blind_validation": False}
    write_json(out / "protocol.json", protocol)
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    candidates = pd.read_parquet(ROOT / baseline["candidate_file"])
    gene_nodes = nodes.loc[nodes.node_type.eq("gene")]
    if gene_nodes.node_id.tolist() != candidates.gene_id.tolist() or not np.array_equal(nodes.node_index, np.arange(len(nodes))):
        raise ValueError("Candidate/graph identity changed")
    relations = {r: load_npz(graph_dir / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}
    qc = read(graph_dir / "graph_qc.json")
    if any(matrix_hash(a) != qc["relation_sha256"][r] for r, a in relations.items()):
        raise ValueError("Graph digest mismatch")
    edges = pd.read_parquet(ROOT / baseline["lineage_edges"])
    allowed = set(pd.read_parquet(ROOT / baseline["allowed_sources"]).disease_id)
    blocked = set(pd.read_parquet(ROOT / baseline["case_embargo"]).disease_id)
    if allowed & blocked or not all(set(v) <= allowed for v in edges.contributing_disease_ids):
        raise ValueError("Source embargo violated")
    hpo = pd.read_parquet(ROOT / baseline["hpo_nodes"]).set_index("hpo_id")
    people = pd.read_parquet(ROOT / config["parent_profiles"])
    solve = lambda graph, vector: clamped_diffusion(graph, vector, baseline["relation_budget"], **baseline["diffusion"])
    all_summary, primary_records, active_counts, ranked, module_sets = [], [], [], {}, {}
    branch_seed = {}
    for branch in config["branches"]:
        name, term = branch["branch"], branch["hpo_id"]
        found = nodes.loc[nodes.node_type.eq("phenotype") & nodes.node_id.eq(term)]
        if len(found) != 1 or term not in hpo.index or bool(hpo.loc[term, "is_obsolete"]):
            raise ValueError("Unresolved/obsolete branch HPO")
        vector = np.zeros(len(nodes)); vector[int(found.node_index.iloc[0])] = 1.
        branch_seed[name] = int(found.node_index.iloc[0])
        folder = out / "branches" / name
        folder.mkdir(parents=True)
        result = solve(relations, vector)
        rank = rank_scores(gene_nodes.node_id.tolist(), result.scores[gene_nodes.node_index.to_numpy(int)])
        previous = parent / "profiles" / branch["prior_profile"]
        if not np.array_equal(result.scores, pd.read_parquet(previous / "node_potentials.parquet").potential):
            raise ValueError("Single-HPO scores not exactly reproduced")
        pd.testing.assert_frame_equal(rank, pd.read_parquet(previous / "mechanism_support_ranking.parquet"))
        ranked[name] = rank
        rank.to_parquet(folder / "mechanism_support_ranking.parquet", index=False)
        pd.DataFrame({"node_index": nodes.node_index, "potential": result.scores}).to_parquet(folder / "node_potentials.parquet", index=False)
        write_json(folder / "diffusion_diagnostics.json", result.diagnostics)
        selected, graph = candidate_projection(result.scores, relations, nodes, baseline["modules"])
        _, full_graph = candidate_projection(result.scores, relations, nodes, baseline["modules"], full=True)
        pd.DataFrame({"node_index": selected}).to_parquet(folder / "candidate_vertices.parquet", index=False)
        save_npz(folder / "candidate_graph.npz", graph)
        base = {"weighted_leiden": partition_potentials(result.scores, relations, nodes, baseline["modules"], seed=config["seed"])}
        base["local_conductance"], scan, metadata = local_modules(result.scores, selected, graph, nodes, baseline["modules"])
        scan.to_parquet(folder / "local_scan.parquet", index=False)
        write_json(folder / "local_selection.json", metadata)
        for method, modules in base.items():
            for row in modules.to_dict("records"):
                indices = np.searchsorted(selected, row["node_indices"])
                all_summary.append({"branch": name, "method": method, "module_id": row["module_id"],
                    "primary": row["module_id"] == "M001", "gene_count": row["gene_count"],
                    **{"candidate_" + k: v for k, v in conductance(graph, indices).items()},
                    **{"full_" + k: v for k, v in conductance(full_graph, row["node_indices"]).items()}})
        rng = np.random.default_rng(config["seed"])
        matches = {m: [] for m in METHODS}
        trials, attempts = [], []
        for mode in config["stability"]["graph_modes"] + ["algorithm_seed"]:
            repeats = config["stability"]["random_seed_runs" if mode == "algorithm_seed" else "runs_per_mode"]
            for run in range(repeats):
                graph_seed = int(rng.integers(0, 2**31 - 1))
                partition_seed = graph_seed if mode == "algorithm_seed" else config["seed"]
                if mode == "algorithm_seed":
                    changed, scores, effective = relations, result.scores, True
                else:
                    changed = perturb_relations(relations, np.random.default_rng(graph_seed), mode=mode,
                        drop_fraction=baseline["stability"]["drop_fraction"], noise_sigma=baseline["stability"]["edge_noise_sigma"])
                    scores = solve(changed, vector).scores
                    effective = any((changed[k] - relations[k]).nnz for k in relations)
                chosen, weighted = candidate_projection(scores, changed, nodes, baseline["modules"])
                trial_modules = {"weighted_leiden": partition_potentials(scores, changed, nodes, baseline["modules"], seed=partition_seed)}
                trial_modules["local_conductance"], _, _ = local_modules(scores, chosen, weighted, nodes, baseline["modules"])
                hashes = {key: matrix_hash(a) for key, a in changed.items()}
                trial_dir = folder / "trials" / f"{mode}_{run:02d}"
                trial_dir.mkdir(parents=True)
                pd.DataFrame({"node_index": nodes.node_index, "potential": scores}).to_parquet(trial_dir / "node_potentials.parquet", index=False)
                for method in METHODS:
                    trial_modules[method].to_parquet(trial_dir / (method + "_modules.parquet"), index=False)
                    for item in match_trials(base[method], trial_modules[method]):
                        matches[method].append({**item, "mode": mode, "run": run, "effective_perturbation": bool(effective)})
                attempts.append({"mode": mode, "run": run, "graph_seed": graph_seed, "partition_seed": partition_seed,
                                 "effective_perturbation": bool(effective), "candidate_graph_sha256": matrix_hash(weighted),
                                 "relation_sha256_json": json.dumps(hashes, sort_keys=True)})
            logger.info("stage=branch_stability branch=%s mode=%s runs=%s", name, mode, repeats)
        pd.DataFrame(attempts).to_parquet(folder / "stability_attempts.parquet", index=False)
        for method in METHODS:
            dest = folder / method; dest.mkdir()
            match = pd.DataFrame(matches[method], columns=["module_id", "matched_gene_jaccard", "matched_module_id", "matched_gene_ids",
                "primary_gene_jaccard", "mode", "run", "effective_perturbation"])
            modules, membership = summarize_stability(base[method], match, config["stability"], method=method)
            modules.to_parquet(dest / "all_modules.parquet", index=False)
            modules.loc[modules.passes_graph_gate].to_parquet(dest / "graph_stable_modules.parquet", index=False)
            match.to_parquet(dest / "stability_matches.parquet", index=False)
            membership.to_parquet(dest / "membership_consensus.parquet", index=False)
            module_sets[name, method] = modules
            primary = modules.head(1)
            primary_records.append({"branch": name, "method": method, "total_modules": len(modules),
                "primary_exists": bool(len(primary)), "primary_gene_count": int(primary.iloc[0].gene_count) if len(primary) else 0,
                "primary_graph_pass": bool(primary.iloc[0].passes_graph_gate) if len(primary) else False,
                "primary_extra_seed_pass": bool(primary.iloc[0].passes_graph_and_seed_gate) if len(primary) else False,
                "all_graph_pass_count": int(modules.passes_graph_gate.sum()),
                "primary_core_genes": int(primary.iloc[0].stable_core_gene_count) if len(primary) else 0})
            accepted = modules.loc[modules.passes_graph_and_seed_gate]
            sensitivity = clamped_node_contributions(result, relations, nodes, vector, accepted,
                baseline["relation_budget"], baseline["diffusion"], maximum_nodes=baseline["explanations"]["top_nodes"])
            sensitivity.to_parquet(dest / "node_sensitivity.parquet", index=False)
            targets = list(dict.fromkeys(rank.head(10).gene_id.tolist() + sensitivity.gene_id.tolist()))
            paths, audit = current_paths(result, nodes, vector, targets)
            paths.to_parquet(dest / "explanation_paths.parquet", index=False)
            audit.to_parquet(dest / "path_audit.parquet", index=False)
        for cycle, group in people.groupby("cycle"):
            active_counts.append({"branch": name, "cycle": cycle, "input_people": len(group),
                "active_proxy_people": int(group[branch["feature"]].gt(0).sum()),
                "inactive_proxy_people": int(group[branch["feature"]].le(0).sum()), "clinical_HPO_assertion": False})
        edges.loc[edges.hpo_id.eq(term)].to_parquet(folder / "direct_proxy_gene_source_audit.parquet", index=False)
    pd.DataFrame(all_summary).to_parquet(data / "module_quality.parquet", index=False)
    pd.DataFrame(primary_records).to_parquet(data / "primary_summary.parquet", index=False)
    pd.DataFrame(active_counts).to_parquet(data / "branch_population_counts.parquet", index=False)
    overlap = []
    names = [b["branch"] for b in config["branches"]]
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            for method in METHODS:
                a = set(map(str, module_sets[left, method].iloc[0].gene_ids)) if len(module_sets[left, method]) else set()
                b = set(map(str, module_sets[right, method].iloc[0].gene_ids)) if len(module_sets[right, method]) else set()
                topa, topb = set(ranked[left].head(100).gene_id), set(ranked[right].head(100).gene_id)
                overlap.append({"left_branch": left, "right_branch": right, "method": method,
                    "primary_shared_gene_ids": sorted(a & b, key=int), "primary_overlap": len(a & b),
                    "primary_jaccard": len(a & b) / len(a | b) if a | b else None, "top100_overlap": len(topa & topb),
                    "independent_experiments": False})
    pd.DataFrame(overlap).to_parquet(data / "cross_branch_overlap.parquet", index=False)
    frozen = [p for folder in [out / "branches", data] for p in folder.rglob("*") if p.is_file()]
    write_json(out / "prediction_freeze.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
        "files": {str(p): file_hash(p) for p in frozen}, "retuned_using_outcomes": False,
        "functional_results_previously_exposed": True, "new_blind_validation": False})
    metrics = []
    controls = {"lipid_branch": ranked["lipid"], **{key: pd.read_parquet(p) for key, p in historical.items()}}
    for endpoint, path in zip(config["functional"]["endpoints"], assays):
        assay = pd.read_parquet(path)
        hits = set(assay.loc[assay.assay_hit, "gene_id"].astype(str))
        measured = set(assay.gene_id.astype(str)); population, total = len(measured), len(hits)
        for label, ranking in controls.items():
            table, _ = assay_recovery(ranking, assay, label, config["functional"]["global_k"], config["functional"]["measured_k"])
            table["test_type"] = "ranking"; table["assay_endpoint"] = endpoint
            metrics += table.to_dict("records")
        for method in METHODS:
            modules = module_sets["lipid", method]
            genes = set(map(str, modules.iloc[0].gene_ids)) if len(modules) else set()
            selected, matched = genes & measured, genes & hits
            count, observed = len(selected), len(matched)
            metrics.append({"method": method, "scope": "lipid_primary_module", "k": len(genes),
                "test_type": "module", "assay_endpoint": endpoint, "measured_universe": population,
                "assay_hits_in_universe": total, "measured_selected": count, "unmeasured_selected": len(genes) - count,
                "assay_hits_selected": observed, "random_expected_hits": count * total / population,
                "assay_hit_fraction": observed / count if count else None, "assay_recall": observed / total,
                "enrichment": observed / count / (total / population) if count else None,
                "enrichment_p_nominal": float(hypergeom.sf(observed - 1, population, total, count)) if count else 1.,
                "selected_hit_gene_ids": sorted(matched, key=int), "disease_accuracy": False})
    table = pd.DataFrame(metrics)
    if len(table) != 33:
        raise ValueError("Predeclared family must contain 33 tests")
    table["enrichment_q_all_33"] = benjamini_hochberg(table.enrichment_p_nominal.to_numpy())
    table.to_parquet(data / "development_functional_tests.parquet", index=False)
    write_json(out / "transformation_qc.json", {"input_people": len(people), "branches": len(names),
        "methods": len(METHODS), "input_graph_nodes": len(nodes), "candidate_gene_count": len(candidates),
        "candidate_pool_per_branch": 380, "all_module_records": len(all_summary), "paired_graph_runs_per_branch": 40,
        "algorithm_seed_runs_per_branch": 10, "hpo_dropout_effective_runs": 0, "unresolved_HPO": 0,
        "source_disease_embargo_passed": True, "branch_seed_indices": branch_seed,
        "functional_tests": len(table), "elapsed_seconds": time.perf_counter() - started, "runtime": runtime_versions()})
    write_json(out / "analysis_status.json", {"status": "analyzed_pending_verification", "default_promoted": False,
        "gene_ranking_changed": False, "new_blind_validation": False, "accuracy_improvement_established": False})
    logger.info("stage=branch_modules status=analyzed seconds=%.2f", time.perf_counter() - started)


if __name__ == "__main__":
    main()
