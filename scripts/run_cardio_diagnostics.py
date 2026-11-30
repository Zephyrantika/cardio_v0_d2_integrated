"""Run frozen amplitude and paired edge-family diagnostics without functional labels."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from cardio_mechanism_system.branch_modules import candidate_projection
from cardio_mechanism_system.diagnostics import combine_boundary, diagnostic_matches, graph_change_audit, harmonic_basis, isolate_family
from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.mechanism import perturb_relations
from cardio_mechanism_system.ranking import rank_scores
from cardio_mechanism_system.simplified import clamped_diffusion, partition_potentials

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def main() -> None:
    path = ROOT / "configs/cardio_diagnostics.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ["processed", "output"]]
    if out.exists() or data.exists():
        raise FileExistsError("Use a new run; diagnostic outputs are preserved")
    data.mkdir(parents=True); out.mkdir(parents=True)
    logger, started = configure_logger(), time.perf_counter()
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    parent, network = [ROOT / config[k] for k in ["parent_branch", "parent_network"]]
    manifest = read(parent / "completion_manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Branch parent incomplete")
    for item in manifest["files"]:
        if file_hash(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Sealed parent changed: " + item["path"])
    graph_dir = ROOT / baseline["graph_dir"]
    inputs = [ROOT / config[k] for k in ["baseline_config", "participant_signals", "profiles"]]
    inputs += [parent / "completion_manifest.json", network / "completion_manifest.json", graph_dir / "node_map.parquet", graph_dir / "graph_qc.json"]
    inputs += [graph_dir / ("A_" + r + ".npz") for r in RELATIONS]
    inputs += [ROOT / baseline[k] for k in ["candidate_file", "hpo_nodes", "lineage_edges", "allowed_sources", "case_embargo"]]
    profiles = pd.read_parquet(ROOT / config["profiles"])
    for profile in profiles.profile_id:
        inputs += [network / "profiles" / profile / name for name in ["node_potentials.parquet", "mechanism_support_ranking.parquet"]]
    for branch in config["branches"]:
        folder = parent / "branches" / branch
        inputs += [folder / n for n in ["stability_attempts.parquet", "node_potentials.parquet", "candidate_vertices.parquet", "mechanism_support_ranking.parquet"]]
        inputs += [folder / "weighted_leiden/all_modules.parquet"]
        for run in range(20):
            inputs += [folder / "trials" / f"network_subsample_{run:02d}" / n for n in ["node_potentials.parquet", "weighted_leiden_modules.parquet"]]
    sources = [path, ROOT / "docs/cardio_diagnostics_plan.md", Path(__file__), ROOT / "src/cardio_mechanism_system/diagnostics.py"]
    sources += [ROOT / "src/cardio_mechanism_system" / n for n in ["branch_modules.py", "simplified.py", "mechanism.py", "ranking.py", "io.py", "graph.py"]]
    sources += [ROOT / "src/phenotype_network_v0/graph/graph_builder.py"]
    write_json(out / "protocol.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "input_sha256": {str(p): file_hash(p) for p in inputs}, "source_sha256": {str(p): file_hash(p) for p in sources},
        "functional_outcomes_opened": False, "accuracy_gain_from_scaling_claimed": False})
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    candidate_genes = pd.read_parquet(ROOT / baseline["candidate_file"])
    genes = nodes.loc[nodes.node_type.eq("gene")]
    gene_indices = genes.node_index.to_numpy(int)
    if not np.array_equal(nodes.node_index, np.arange(len(nodes))) or genes.node_id.tolist() != candidate_genes.gene_id.tolist():
        raise ValueError("Graph/candidate mapping changed")
    hpo = pd.read_parquet(ROOT / baseline["hpo_nodes"]).set_index("hpo_id")
    anchors = []
    for term in config["hpo_ids"]:
        found = nodes.loc[nodes.node_type.eq("phenotype") & nodes.node_id.eq(term)]
        if term not in hpo.index or bool(hpo.loc[term, "is_obsolete"]) or len(found) != 1:
            raise ValueError("Unresolved/obsolete research HPO")
        anchors.append(int(found.node_index.iloc[0]))
    relations = {r: load_npz(graph_dir / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}
    graph_qc = read(graph_dir / "graph_qc.json")
    if any(matrix_hash(a) != graph_qc["relation_sha256"][k] for k, a in relations.items()):
        raise ValueError("Graph digest mismatch")
    source_edges = pd.read_parquet(ROOT / baseline["lineage_edges"])
    allowed = set(pd.read_parquet(ROOT / baseline["allowed_sources"]).disease_id)
    embargo = set(pd.read_parquet(ROOT / baseline["case_embargo"]).disease_id)
    if allowed & embargo or not all(set(x) <= allowed for x in source_edges.contributing_disease_ids):
        raise ValueError("Disease source embargo violated")
    solve = lambda graph, vector: clamped_diffusion(graph, vector, baseline["relation_budget"], **baseline["diffusion"])
    base, bases, basis_rows, module_targets = {}, {}, [], []
    for branch, anchor in zip(config["branches"], anchors):
        folder = parent / "branches" / branch
        vector = np.zeros(len(nodes)); vector[anchor] = 1.
        solved = solve(relations, vector)
        expected = pd.read_parquet(folder / "node_potentials.parquet").potential.to_numpy()
        if not np.array_equal(solved.scores, expected):
            raise ValueError("Historical branch score mismatch")
        modules = pd.read_parquet(folder / "weighted_leiden/all_modules.parquet")
        for row in modules.loc[modules.passes_graph_and_seed_gate].itertuples(index=False):
            module_targets.append({"branch": branch, "module_id": row.module_id, "gene_ids": list(row.gene_ids),
                "core_gene_ids": list(row.stable_core_gene_ids), "scope": "preexisting_structural_candidate_not_biological_truth"})
        base[branch] = {"scores": expected, "vector": vector, "modules": modules,
            "top100": set(pd.read_parquet(folder / "mechanism_support_ranking.parquet").head(100).gene_id),
            "candidates": set(pd.read_parquet(folder / "candidate_vertices.parquet").node_index)}
    if len(module_targets) != 8:
        raise ValueError("Predeclared eight structural module targets changed")
    pd.DataFrame(module_targets).to_parquet(data / "fixed_module_targets.parquet", index=False)
    basis_dir = out / "boundary_bases"; basis_dir.mkdir()
    for pattern in config["amplitude"]["basis_patterns"]:
        active = [i for i, bit in enumerate(pattern) if bit == "1"]
        basis = harmonic_basis(solved.kernel, [anchors[i] for i in active], **baseline["diffusion"])
        bases[pattern] = basis
        frame = pd.DataFrame({"node_index": nodes.node_index})
        for i, feature in enumerate(config["features"]):
            frame[feature] = basis.responses[:, active.index(i)] if i in active else np.zeros(len(nodes))
        frame.to_parquet(basis_dir / (pattern + ".parquet"), index=False)
        basis_rows.append({"pattern": pattern, "active_anchor_indices": basis.anchors.tolist(), **basis.diagnostics})
    pd.DataFrame(basis_rows).to_parquet(data / "basis_diagnostics.parquet", index=False)
    equivalence = []
    for profile in profiles.itertuples(index=False):
        weights = np.asarray(profile.seed_weights, float)
        active = weights > 0
        normalized = combine_boundary(bases[profile.active_pattern], weights[active])
        old = pd.read_parquet(network / "profiles" / profile.profile_id / "node_potentials.parquet").potential.to_numpy()
        rank = rank_scores(genes.node_id.tolist(), normalized[gene_indices])
        previous_rank = pd.read_parquet(network / "profiles" / profile.profile_id / "mechanism_support_ranking.parquet")
        amplitude = float(profile.mean_raw_signal_total)
        raw = combine_boundary(bases[profile.active_pattern], weights[active] * amplitude)
        changed_rank = rank_scores(genes.node_id.tolist(), raw[gene_indices])
        selected, projection = candidate_projection(normalized, relations, nodes, baseline["modules"])
        selected_raw, projection_raw = candidate_projection(raw, relations, nodes, baseline["modules"])
        delta = (projection-projection_raw).tocsr()
        equivalence.append({"profile_id": profile.profile_id, "pattern": profile.active_pattern,
            "diagnostic_scale": amplitude, "scale_is_group_mean_reconstruction": False,
            "legacy_maximum_node_error": float(np.max(np.abs(normalized-old))),
            "raw_vs_scaled_maximum_error": float(np.max(np.abs(raw-amplitude*normalized))),
            "top100_overlap_old_vs_basis": len(set(rank.head(100).gene_id) & set(previous_rank.head(100).gene_id)),
            "top100_overlap_normalized_vs_raw": len(set(rank.head(100).gene_id) & set(changed_rank.head(100).gene_id)),
            "candidate_vertices_equal_after_scaling": bool(np.array_equal(selected, selected_raw)),
            "projection_maximum_weight_error_after_scaling": float(np.max(np.abs(delta.data))) if delta.nnz else 0.})
    pd.DataFrame(equivalence).to_parquet(data / "amplitude_equivalence.parquet", index=False)
    people = pd.read_parquet(ROOT / config["participant_signals"])
    raw_rows, module_rows, coefficient_rows = [], [], []
    gene_map = genes.set_index("node_id").node_index.to_dict()
    coefficients = {}
    for pattern, basis in bases.items():
        coefficients[pattern] = {"all_genes": basis.responses[gene_indices].sum(axis=0)}
        for target in module_targets:
            key = target["branch"] + ":" + target["module_id"]
            for scope, col in [("all", "gene_ids"), ("core", "core_gene_ids")]:
                coefficients[pattern][key + ":" + scope] = basis.responses[[gene_map[str(g)] for g in target[col]]].sum(axis=0)
        active_features = [f for f, bit in zip(config["features"], pattern) if bit == "1"]
        for key, values in coefficients[pattern].items():
            for feature, value in zip(active_features, values):
                coefficient_rows.append({"pattern": pattern, "support_target": key, "feature": feature, "unit_boundary_support": float(value)})
    for person in people.itertuples(index=False):
        values = np.array([getattr(person, f) for f in config["features"]], float)
        total = float(values.sum()); pattern = str(person.active_pattern)
        eligible = total > 0
        support = float(coefficients[pattern]["all_genes"] @ values[values > 0]) if eligible else None
        raw_rows.append({"participant_id": person.participant_id, "cycle": person.cycle, "SEQN": person.SEQN,
            "WTSAF2YR": person.WTSAF2YR, **dict(zip(config["features"], values)), "active_pattern": pattern,
            "signal_total": total, "network_evaluable": eligible, "raw_total_gene_potential": support,
            "normalized_total_gene_potential": support / total if eligible else None,
            "clinical_risk_score": False, "clinical_calibration_approved": False})
        for target in module_targets:
            key = target["branch"] + ":" + target["module_id"]
            selected_support = float(coefficients[pattern][key + ":all"] @ values[values > 0]) if eligible else None
            core_support = float(coefficients[pattern][key + ":core"] @ values[values > 0]) if eligible else None
            module_rows.append({"participant_id": person.participant_id, "cycle": person.cycle, "branch": target["branch"],
                "module_id": target["module_id"], "network_evaluable": eligible, "raw_module_gene_potential": selected_support,
                "raw_core_gene_potential": core_support, "normalized_module_gene_potential": selected_support / total if eligible else None,
                "scope": "model_support_not_clinical_severity_or_functional_validation"})
    pd.DataFrame(coefficient_rows).to_parquet(data / "support_coefficients.parquet", index=False)
    pd.DataFrame(raw_rows).to_parquet(data / "participant_amplitude_signatures.parquet", index=False)
    pd.DataFrame(module_rows).to_parquet(data / "participant_fixed_module_support.parquet", index=False)
    logger.info("stage=amplitude_preservation people=%s no_signal=%s profiles=%s", len(people), sum(not r["network_evaluable"] for r in raw_rows), len(equivalence))
    all_attempts, audits, matches = [], [], []
    trial_dir = out / "trials"; trial_dir.mkdir()
    parent_attempts = {b: pd.read_parquet(parent / "branches" / b / "stability_attempts.parquet") for b in config["branches"]}

    def record(branch: str, family: str, condition: str, run: int, scores: np.ndarray, graph: dict, modules: pd.DataFrame) -> None:
        selected, _ = candidate_projection(scores, graph, nodes, baseline["modules"])
        top100 = set(rank_scores(genes.node_id.tolist(), scores[gene_indices]).head(100).gene_id)
        for row in diagnostic_matches(base[branch]["modules"], modules, base[branch]["top100"], top100, base[branch]["candidates"], set(selected)):
            matches.append({"branch": branch, "family": family, "condition": condition, "run": run, **row})

    for run in range(config["edge_attribution"]["runs"]):
        attempts = [a.loc[a["mode"].eq("network_subsample") & a.run.eq(run)].iloc[0] for a in parent_attempts.values()]
        if len({int(a.graph_seed) for a in attempts}) != 1:
            raise ValueError("Expected paired graph seeds across historical branches")
        seed = int(attempts[0].graph_seed)
        full = perturb_relations(relations, np.random.default_rng(seed), mode="network_subsample",
            drop_fraction=baseline["stability"]["drop_fraction"], noise_sigma=baseline["stability"]["edge_noise_sigma"])
        digests = {k: matrix_hash(a) for k, a in full.items()}
        if any(digests != json.loads(a.relation_sha256_json) for a in attempts):
            raise ValueError("Reconstructed all-family perturbation differs from sealed parent")
        control_modules = []
        for branch in config["branches"]:
            previous = parent / "branches" / branch / "trials" / f"network_subsample_{run:02d}"
            scores = pd.read_parquet(previous / "node_potentials.parquet").potential.to_numpy()
            joint = pd.read_parquet(previous / "weighted_leiden_modules.parquet")
            record(branch, "all", "joint", run, scores, full, joint)
            for condition, potentials, graph in [("propagation_only", scores, relations), ("module_edges_only", base[branch]["scores"], full)]:
                modules = partition_potentials(potentials, graph, nodes, baseline["modules"], seed=config["seed"])
                record(branch, "all", condition, run, potentials, graph, modules)
                modules["branch"] = branch; modules["condition"] = condition
                control_modules.append(modules)
        pd.concat(control_modules, ignore_index=True).to_parquet(trial_dir / f"all_{run:02d}_control_modules.parquet", index=False)
        for family, keys in config["edge_attribution"]["families"].items():
            graph = isolate_family(relations, full, keys)
            audit = graph_change_audit(relations, graph); audit["family"] = family; audit["run"] = run; audits.append(audit)
            score_table = pd.DataFrame({"node_index": nodes.node_index})
            joint_modules = []
            for branch in config["branches"]:
                scores = solve(graph, base[branch]["vector"]).scores
                score_table[branch] = scores
                modules = partition_potentials(scores, graph, nodes, baseline["modules"], seed=config["seed"])
                record(branch, family, "joint", run, scores, graph, modules)
                modules["branch"] = branch; joint_modules.append(modules)
            score_table.to_parquet(trial_dir / f"{family}_{run:02d}_node_potentials.parquet", index=False)
            pd.concat(joint_modules, ignore_index=True).to_parquet(trial_dir / f"{family}_{run:02d}_modules.parquet", index=False)
            all_attempts.append({"family": family, "run": run, "graph_seed": seed,
                "relation_sha256_json": json.dumps({k: matrix_hash(a) for k, a in graph.items()}, sort_keys=True)})
        logger.info("stage=paired_family_diagnostic run=%s total=%s", run + 1, config["edge_attribution"]["runs"])
    pd.DataFrame(all_attempts).to_parquet(data / "family_attempts.parquet", index=False)
    pd.concat(audits, ignore_index=True).to_parquet(data / "edge_entry_audit.parquet", index=False)
    pd.DataFrame(matches).to_parquet(data / "module_sensitivity_matches.parquet", index=False)
    write_json(out / "transformation_qc.json", {"input_people": len(people), "output_people": len(raw_rows),
        "people_without_positive_proxy": sum(not r["network_evaluable"] for r in raw_rows), "removed_people": 0,
        "basis_patterns": len(bases), "legacy_profiles_checked": len(equivalence), "fixed_modules": len(module_targets),
        "person_module_records": len(module_rows), "family_graph_trials": len(all_attempts),
        "new_family_propagations": len(all_attempts)*3, "new_all_graph_propagations": 0,
        "unresolved_identifiers": 0, "functional_tests": 0, "source_embargo_passed": True,
        "clinical_prediction": False, "elapsed_seconds": time.perf_counter()-started, "runtime": runtime_versions()})
    files = [p for folder in [data, trial_dir, basis_dir] for p in folder.rglob("*") if p.is_file()]
    write_json(out / "prediction_freeze.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
        "files": {str(p): file_hash(p) for p in files}, "functional_outcomes_opened": False,
        "no_new_accuracy_claim": True, "new_blind_validation": False})
    logger.info("stage=diagnostics status=analyzed seconds=%.2f", time.perf_counter()-started)


if __name__ == "__main__":
    main()
