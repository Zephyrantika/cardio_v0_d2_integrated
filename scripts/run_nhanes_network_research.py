"""Run a frozen public research encoding comparison on the existing graph."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from cardio_mechanism_system.functional_validation import assay_recovery, benjamini_hochberg
from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.public_research_signal import (
    FEATURES, HPO, encode_measurements, group_profiles, match_modules,
    ranking_comparison, representative_profiles, seed_from_profile,
)
from cardio_mechanism_system.ranking import rank_scores
from cardio_mechanism_system.simplified import (
    assess_stability, clamped_diffusion, clamped_node_contributions, current_paths, partition_potentials,
)

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def read(path: Path) -> dict:
    """Read frozen JSON metadata."""
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/nhanes_network_research.yaml")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / settings["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / settings[k] for k in ("processed", "output")]
    if (out / "completion_manifest.json").exists() or (out / "prediction_freeze.json").exists():
        raise FileExistsError("Existing predictions are frozen; use a new run")
    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    parent = read(ROOT / settings["parent_input"] / "completion_manifest.json")
    if parent["status"] != "complete":
        raise ValueError("Incomplete measurement parent")
    for item in parent["files"]:
        if file_hash(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Measurement parent changed: " + item["path"])
    graph_manifest = read(ROOT / settings["graph_parent"])
    graph_folder = ROOT / baseline["graph_dir"]
    graph_files = [graph_folder / "node_map.parquet", graph_folder / "graph_qc.json"] + [graph_folder / ("A_" + r + ".npz") for r in RELATIONS]
    for path in graph_files:
        expected = graph_manifest["artifacts"][path.relative_to(ROOT).as_posix()]
        if file_hash(path) != expected["sha256"]:
            raise ValueError("Historical graph changed: " + str(path))
    functional_parent = read(ROOT / settings["functional_parent"] / "completion_manifest.json")
    functional_expected = {item["path"]: item["sha256"] for item in functional_parent["files"]}
    assay_paths = [ROOT / settings["functional_data"] / (endpoint + "_measured_universe.parquet") for endpoint in settings["evaluation"]["functional_endpoints"]]
    for path in assay_paths:
        if file_hash(path) != functional_expected[path.relative_to(ROOT).as_posix()]:
            raise ValueError("Prior functional development data changed")
    inputs = graph_files + assay_paths + [ROOT / settings[k] for k in ["measurements", "participant_context", "baseline_config", "graph_parent", "baseline_ranking"]]
    inputs += [ROOT / baseline["candidate_file"], ROOT / baseline["hpo_nodes"], ROOT / baseline["lineage_edges"],
        ROOT / baseline["allowed_sources"], ROOT / baseline["case_embargo"], ROOT / settings["parent_input"] / "completion_manifest.json",
        ROOT / settings["functional_parent"] / "completion_manifest.json"]
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "configuration": settings,
        "config_sha256": file_hash(args.config), "plan_sha256": file_hash(ROOT / "docs/nhanes_network_research_plan.md"),
        "input_sha256": {str(path): file_hash(path) for path in inputs},
        "inherited_parameters": {key: baseline[key] for key in ["relation_budget", "diffusion", "modules", "stability"]},
        "reference_and_comparison_individual_inputs_previously_downloaded": True,
        "prior_NHANES_summary_and_functional_results_seen": True, "new_blind_validation": False,
        "HPO_clinical_assertion": False, "clinical_calibration_approved": False,
        "functional_outcomes_used_for_encoding_or_parameters": False, "graph_modified": False,
        "historical_ranking_sha256": file_hash(ROOT / settings["baseline_ranking"]),
        "scope": "fixed_research_encoding_input_sensitivity_and_structural_stability"}
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        old = read(protocol_path)
        if old["config_sha256"] != protocol["config_sha256"] or old["input_sha256"] != protocol["input_sha256"]:
            raise ValueError("Frozen research policy or source inputs changed")
    else:
        write_json(protocol_path, protocol)
    logger = configure_logger()
    started = time.perf_counter()
    measurements = pd.read_parquet(ROOT / settings["measurements"])
    encoded, people, reference = encode_measurements(measurements, settings["encoding"]["reference_cycle"], epsilon=settings["encoding"]["numerical_epsilon"])
    encoded.to_parquet(data / "encoded_measurements.parquet", index=False)
    people.to_parquet(data / "participant_research_signals.parquet", index=False)
    reference.to_parquet(data / "reference_knots.parquet", index=False)
    profiles, counts = group_profiles(people, settings["profiles"]["primary_pattern"])
    primary = profiles.loc[profiles.primary]
    if len(primary) != 4 or not primary.n.ge(settings["profiles"]["minimum_primary_group_n"]).all():
        raise ValueError("Predeclared primary group lacks sufficient observations; no alternative group selected")
    profiles = pd.concat([profiles, representative_profiles(people)], ignore_index=True)
    profiles.to_parquet(data / "research_profiles.parquet", index=False)
    counts.to_parquet(data / "active_pattern_counts.parquet", index=False)
    context = pd.read_parquet(ROOT / settings["participant_context"])
    context_subset = context[["participant_id", "RIAGENDR", "BMXBMI", "pregnancy_unresolved_in_reporting_range", "cholesterol_medication_status"]]
    grouped_context = people.merge(context_subset, on="participant_id", how="left", validate="one_to_one")
    context_rows = []
    for (cycle, pattern), group in grouped_context.groupby(["cycle", "active_pattern"]):
        for variable in ["RIAGENDR", "cholesterol_medication_status", "pregnancy_unresolved_in_reporting_range"]:
            for category, n in group[variable].astype(str).value_counts().items():
                context_rows.append({"cycle": cycle, "active_pattern": pattern, "variable": variable, "category": category,
                    "n": int(n), "denominator_n": len(group), "not_adjusted_for_confounding": True})
    pd.DataFrame(context_rows).to_parquet(data / "group_context_not_predictor.parquet", index=False)
    context.loc[~context.triple_common_support, ["cycle", "participant_id", "first_exclusion_reason", "triple_complete", "hs_crp_harmonization_status"]].to_parquet(data / "input_exclusion_audit.parquet", index=False)
    write_json(out / "encoding_freeze.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
        "fit_cycle": settings["encoding"]["reference_cycle"], "reference_knots_sha256": file_hash(data / "reference_knots.parquet"),
        "profiles_sha256": file_hash(data / "research_profiles.parquet"), "clinical_HPO_assertion": False,
        "network_predictions_read": False, "outcomes_used": False})
    logger.info("stage=research_encoding participants=%s profiles=%s primary_group_n=%s", len(people), len(profiles), primary.n.tolist())
    nodes = pd.read_parquet(graph_folder / "node_map.parquet")
    candidates = pd.read_parquet(ROOT / baseline["candidate_file"])
    gene_nodes = nodes.loc[nodes.node_type.eq("gene")]
    if not np.array_equal(nodes.node_index, np.arange(len(nodes))) or gene_nodes.node_id.tolist() != candidates.gene_id.tolist():
        raise ValueError("Graph node/candidate identity changed")
    hpo = pd.read_parquet(ROOT / baseline["hpo_nodes"]).set_index("hpo_id")
    seed_indices = []
    for term in HPO:
        if term not in hpo.index or bool(hpo.loc[term, "is_obsolete"]):
            raise ValueError("Obsolete/unmapped HPO proxy")
        selected = nodes.loc[nodes.node_type.eq("phenotype") & nodes.node_id.eq(term)]
        if len(selected) != 1:
            raise ValueError("HPO proxy not uniquely in graph")
        seed_indices.append(int(selected.node_index.iloc[0]))
    relations = {r: load_npz(graph_folder / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}
    graph_qc = read(graph_folder / "graph_qc.json")
    if any(matrix_hash(matrix) != graph_qc["relation_sha256"][name] for name, matrix in relations.items()):
        raise ValueError("Graph matrix digest mismatch")
    edges = pd.read_parquet(ROOT / baseline["lineage_edges"])
    allowed = set(pd.read_parquet(ROOT / baseline["allowed_sources"]).disease_id)
    blocked = set(pd.read_parquet(ROOT / baseline["case_embargo"]).disease_id)
    if allowed & blocked or not all(set(values) <= allowed for values in edges.contributing_disease_ids):
        raise ValueError("Existing source embargo violated")
    edges.loc[edges.hpo_id.isin(HPO)].to_parquet(data / "direct_proxy_gene_source_audit.parquet", index=False)
    pd.DataFrame({"feature": FEATURES, "hpo_id": HPO, "node_index": seed_indices,
        "direct_gene_associations": [relations["hpo_gene"][i].nnz for i in seed_indices],
        "clinical_HPO_assertion": False}).to_parquet(data / "proxy_node_map.parquet", index=False)
    rankings, module_tables, summaries, exact_drops, drop_matches = {}, {}, [], [], []
    gene_indices = gene_nodes.node_index.to_numpy(int)
    solve = lambda graph, vector: clamped_diffusion(graph, vector, baseline["relation_budget"], **baseline["diffusion"])
    for profile in profiles.itertuples(index=False):
        folder = out / "profiles" / profile.profile_id
        folder.mkdir(parents=True, exist_ok=True)
        vector = seed_from_profile(np.asarray(profile.seed_weights), seed_indices, len(nodes))
        result = solve(relations, vector)
        ranking = rank_scores(gene_nodes.node_id.tolist(), result.scores[gene_indices])
        rankings[profile.profile_id] = ranking
        ranking.to_parquet(folder / "mechanism_support_ranking.parquet", index=False)
        pd.DataFrame({"node_index": nodes.node_index, "potential": result.scores}).to_parquet(folder / "node_potentials.parquet", index=False)
        modules = partition_potentials(result.scores, relations, nodes, baseline["modules"], seed=settings["seed"])
        modules["stability_evaluated"] = bool(profile.primary)
        if profile.primary:
            modules, matches, consensus, attempts = assess_stability(modules, relations, nodes, vector, baseline["modules"], baseline["stability"],
                lambda graph, seeds: solve(graph, seeds).scores, seed=settings["seed"])
            matches.to_parquet(folder / "stability_matches.parquet", index=False)
            consensus.to_parquet(folder / "membership_consensus.parquet", index=False)
            attempts.to_parquet(folder / "stability_attempts.parquet", index=False)
            accepted = modules.loc[modules.passes_stability_gate]
            contribution = clamped_node_contributions(result, relations, nodes, vector, accepted,
                baseline["relation_budget"], baseline["diffusion"], maximum_nodes=baseline["explanations"]["top_nodes"])
            contribution.to_parquet(folder / "node_sensitivity.parquet", index=False)
            targets = list(dict.fromkeys(ranking.head(10).gene_id.tolist() + contribution.gene_id.tolist()))
            paths, path_audit = current_paths(result, nodes, vector, targets)
            paths.to_parquet(folder / "explanation_paths.parquet", index=False)
            path_audit.to_parquet(folder / "path_audit.parquet", index=False)
            for feature, node in zip(FEATURES, seed_indices):
                ablated = vector.copy()
                ablated[node] = 0
                changed = solve(relations, ablated)
                changed_rank = rank_scores(gene_nodes.node_id.tolist(), changed.scores[gene_indices])
                changed_modules = partition_potentials(changed.scores, relations, nodes, baseline["modules"], seed=settings["seed"])
                changed_rank.to_parquet(folder / ("drop_" + feature + "_ranking.parquet"), index=False)
                changed_modules.to_parquet(folder / ("drop_" + feature + "_modules.parquet"), index=False)
                matched = match_modules(modules, changed_modules)
                matched["profile_id"], matched["removed_feature"] = profile.profile_id, feature
                drop_matches.append(matched)
                exact_drops.append({"profile_id": profile.profile_id, "removed_feature": feature,
                    "module_count_after": len(changed_modules), **ranking_comparison(ranking, changed_rank, settings["evaluation"]["top_k"])})
        else:
            modules["passes_stability_gate"] = False
            accepted = modules.iloc[:0]
        modules.to_parquet(folder / "all_modules.parquet", index=False)
        accepted.to_parquet(folder / "accepted_modules.parquet", index=False)
        module_tables[profile.profile_id] = modules
        write_json(folder / "diffusion_diagnostics.json", result.diagnostics)
        summaries.append({"profile_id": profile.profile_id, "primary": bool(profile.primary), "scope": profile.scope,
            "cycle": profile.cycle, "encoding": profile.encoding, "active_pattern": profile.active_pattern, "input_n": profile.n,
            "candidate_genes": len(ranking), "positive_gene_scores": int(ranking.score.gt(0).sum()),
            "module_count": len(modules), "stability_evaluated": bool(profile.primary), "accepted_module_count": len(accepted),
            "iterations": result.diagnostics["iterations"], "residual": result.diagnostics["free_equation_max_residual"],
            "accuracy_improvement_established": False})
        logger.info("stage=research_profile id=%s n=%s modules=%s accepted=%s", profile.profile_id, profile.n, len(modules), len(accepted))
    pd.DataFrame(summaries).to_parquet(data / "profile_summary.parquet", index=False)
    pd.DataFrame(exact_drops).to_parquet(data / "exact_feature_dropout.parquet", index=False)
    pd.concat(drop_matches, ignore_index=True).to_parquet(data / "exact_dropout_module_matches.parquet", index=False)
    comparisons, module_matches = [], []
    pairs = [("I_111_continuous", "I_111_equal"), ("J_111_continuous", "J_111_equal"),
             ("I_111_continuous", "J_111_continuous"), ("I_111_equal", "J_111_equal")]
    for a, b in pairs:
        comparisons.append({"left_profile": a, "right_profile": b, **ranking_comparison(rankings[a], rankings[b], settings["evaluation"]["top_k"])})
        matched = match_modules(module_tables[a], module_tables[b])
        matched["left_profile"], matched["right_profile"] = a, b
        module_matches.append(matched)
    pd.DataFrame(comparisons).to_parquet(data / "primary_ranking_comparisons.parquet", index=False)
    pd.concat(module_matches, ignore_index=True).to_parquet(data / "primary_module_comparisons.parquet", index=False)
    # Freeze predictions before opening any gene-level functional results.
    frozen = [path for path in (out / "profiles").rglob("*") if path.is_file()]
    write_json(out / "prediction_freeze.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
        "files": {str(path): file_hash(path) for path in frozen}, "encoding_reference_sha256": file_hash(data / "reference_knots.parquet"),
        "functional_results_previously_exposed": True, "new_blind_validation": False, "retuned_using_outcomes": False})
    metrics = []
    chosen = {key: rankings[key] for key in ["I_111_continuous", "I_111_equal", "J_111_continuous", "J_111_equal"]}
    chosen["historical_CAD_fusion_context"] = pd.read_parquet(ROOT / settings["baseline_ranking"])
    for endpoint, path in zip(settings["evaluation"]["functional_endpoints"], assay_paths):
        assay = pd.read_parquet(path)
        for name, ranking in chosen.items():
            recovery, _ = assay_recovery(ranking, assay, name, settings["evaluation"]["global_k"], settings["evaluation"]["measured_k"])
            recovery["assay_endpoint"] = endpoint
            recovery["evidence_role"] = "previously_exposed_development_functional_assay_not_CAD_truth"
            metrics.append(recovery)
    all_metrics = pd.concat(metrics, ignore_index=True)
    all_metrics["enrichment_q_all_45"] = benjamini_hochberg(all_metrics.enrichment_p_nominal.to_numpy())
    all_metrics.to_parquet(data / "development_functional_recovery.parquet", index=False)
    if len(all_metrics) != 45:
        raise ValueError("Predeclared multiplicity family changed")
    if file_hash(ROOT / settings["baseline_ranking"]) != protocol["historical_ranking_sha256"]:
        raise ValueError("Historical ranking changed")
    write_json(out / "transformation_qc.json", {"input_measurement_rows": len(measurements), "encoded_measurement_rows": len(encoded),
        "input_people": len(people), "people_without_positive_proxy": int((~people.network_evaluable).sum()),
        "profile_count": len(profiles), "primary_profiles": int(profiles.primary.sum()),
        "reference_people": int(people.cycle.eq(settings["encoding"]["reference_cycle"]).sum()),
        "comparison_people": int(people.cycle.eq(settings["encoding"]["comparison_cycle"]).sum()),
        "reference_refit_on_comparison": False, "missing_measurements_imputed": 0, "unresolved_HPO": 0,
        "functional_tests": len(all_metrics), "runtime": runtime_versions(), "elapsed_seconds": time.perf_counter() - started})
    write_json(out / "analysis_status.json", {"status": "analyzed_pending_verification", "research_signal_used_in_network": True,
        "clinically_approved_input": False, "HPO_clinical_assertion": False, "clinical_prediction": False,
        "new_blind_validation": False, "algorithm_replaced": False, "default_promoted": False,
        "accuracy_improvement_established": False, "historical_primary_ranking_preserved": True})
    logger.info("stage=nhanes_network status=analyzed profiles=%s functional_tests=%s seconds=%.2f", len(profiles), len(all_metrics), time.perf_counter() - started)


if __name__ == "__main__":
    main()
