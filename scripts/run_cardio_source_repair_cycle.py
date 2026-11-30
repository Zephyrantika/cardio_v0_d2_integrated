"""Execute P1-P6 as one resumable, frozen public-data research cycle."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
from scipy.stats import hypergeom
import yaml

from cardio_mechanism_system.branch_modules import candidate_projection, match_trials, summarize_stability
from cardio_mechanism_system.functional_validation import assay_recovery, benjamini_hochberg
from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.ranking import rank_scores
from cardio_mechanism_system.simplified import clamped_diffusion, clamped_node_contributions, current_paths, partition_potentials
from cardio_mechanism_system.source_compare import association_relations
from cardio_mechanism_system.source_repair import aggregate_contributions, disease_contributions, remap_assay, source_ledger
from phenotype_network_v0.data.background_expansion import _read_source, build_background_edges
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
STAGES = ("P1", "P2", "P3", "P4", "P5", "P6")


def read(path: Path) -> dict[str, Any]:
    """Read UTF-8 JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


class Cycle:
    """Freeze dependencies once; advance only with verified stage receipts."""

    def __init__(self, config: Path) -> None:
        self.config_path = config.resolve()
        self.c = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.b = yaml.safe_load((ROOT / self.c["baseline_config"]).read_text(encoding="utf-8"))
        self.br = yaml.safe_load((ROOT / self.c["branch_config"]).read_text(encoding="utf-8"))
        self.rk = yaml.safe_load((ROOT / self.c["ranking_config"]).read_text(encoding="utf-8"))
        self.data, self.graphs, self.out = [ROOT / self.c[k] for k in ("processed", "graphs", "output")]
        self.logger = configure_logger()

    def inputs(self) -> list[Path]:
        """Enumerate actual input bytes, including every reused stability trial."""
        paths = [self.config_path, ROOT / "AGENTS.md", ROOT / "CARDIO_CONTINUOUS_EXECUTION_PLAN.md",
                 Path(self.b["draft_file"])]
        paths += [ROOT / self.c[k] for k in ["baseline_config", "branch_config", "ranking_config", "phenotypes", "genes", "identity_audit", "raw_phenotypes", "raw_genes"]]
        paths += [ROOT / self.b[k] for k in ["candidate_file", "hpo_nodes", "ic_file", "case_embargo", "allowed_sources", "lineage_edges"]]
        paths += [ROOT / self.b["graph_dir"] / ("A_" + r + ".npz") for r in RELATIONS]
        paths += [ROOT / self.b["graph_dir"] / n for n in ["node_map.parquet", "graph_qc.json", "transition_matrix.npz"]]
        parent = ROOT / self.c["branch_parent"]
        paths += [parent / "completion_manifest.json", parent / "protocol.json"]
        for branch in self.br["branches"]:
            folder = parent / "branches" / branch["branch"]
            paths += [folder / n for n in ["node_potentials.parquet", "mechanism_support_ranking.parquet", "stability_attempts.parquet", "candidate_graph.npz", "candidate_vertices.parquet"]]
            paths += [folder / "weighted_leiden" / "all_modules.parquet"]
            paths += sorted((folder / "trials").glob("*/weighted_leiden_modules.parquet"))
        paths += [ROOT / v for v in self.rk["rankings"].values()]
        for endpoint in self.endpoints():
            paths += [self.assay_parent(endpoint) / (endpoint + suffix) for suffix in ["_all_source_rows.parquet", "_measured_universe.parquet"]]
        paths += [ROOT / self.c[k] / "source_registry.parquet" for k in ["functional_parent", "new_source_parent"]]
        # Raw assay bytes are included in the freeze and independently read at P6.
        raw1 = ROOT / "data/raw/cardio_functional_validation/functional_20261027_v1"
        raw2 = ROOT / "data/raw/cardio_new_sources/new_sources_20261027_v1"
        paths += [raw1 / n for n in ["neutral_lipid_primary.xlsx", "ldl_primary_table_S1.xlsx", "ldl_primary_table_S2.xlsx"]]
        paths += [raw2 / n for n in ["cholesterol_screen.xlsx", "lpa_preprint_supplements.zip"]]
        paths += list((ROOT / "src/cardio_mechanism_system").glob("*.py"))
        paths += [Path(__file__), ROOT / "scripts/verify_cardio_source_repair_cycle.py",
                  ROOT / "src/phenotype_network_v0/data/fold_builder.py", ROOT / "src/phenotype_network_v0/data/background_expansion.py",
                  ROOT / "src/phenotype_network_v0/graph/graph_builder.py"]
        return sorted(set(p.resolve() for p in paths))

    def endpoints(self) -> list[str]:
        """Return the frozen six endpoint names in a fixed order."""
        return self.c["evaluation"]["primary_endpoints"] + self.c["evaluation"]["supplemental_endpoints"]

    def assay_parent(self, endpoint: str) -> Path:
        """Resolve exposed data without conflating studies or endpoints."""
        return ROOT / self.c["functional_parent" if endpoint in ["LDL_rich", "LDL_depleted", "neutral_lipid_basal"] else "new_source_parent"]

    def freeze(self) -> None:
        """Reject changed dependencies and preserve completed runs."""
        protocol_path = self.out / "protocol.json"
        if protocol_path.exists():
            for name, expected in read(protocol_path)["inputs"].items():
                if file_hash(Path(name)) != expected:
                    raise ValueError(f"Frozen input changed: {name}")
            return
        if any(p.exists() for p in [self.out, self.data, self.graphs]):
            raise FileExistsError("Unregistered output directory exists; use another run ID")
        paths = self.inputs()
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        self.out.mkdir(parents=True)
        self.data.mkdir(parents=True)
        self.graphs.mkdir(parents=True)
        write_json(protocol_path, {"run_id": self.c["run_id"], "utc": datetime.now(timezone.utc).isoformat(),
            "config": self.c, "inputs": {p.as_posix(): file_hash(p) for p in paths},
            "outcomes_previously_exposed": True, "new_blind_holdout": False,
            "primary_task": "cellular_LDL_uptake_two_conditions_one_study",
            "ranking_family": "5_methods_6_endpoints_3_cutoffs_90_tests",
            "module_family": "2_frozen_lipid_secondary_modules_4_endpoints_8_tests",
            "multiplicity": "BH_joint98_descriptive_development_only",
            "A1_keys": ["max_frequency(disease,HPO)", "unique(disease,gene)"],
            "A2": "skip_if_gene_association_study_id_unknown",
            "provenance": "phenotype_PMID_is_not_gene_association_publication",
            "source_sensitivity": self.c["source_sensitivity"],
            "few_sample_training": "ineligible_without_separate_same_endpoint_studies",
            "automatic_background_schedule": False})

    def verify_receipt(self, stage: str) -> None:
        """Check exact artifacts before resuming past a completed stage."""
        receipt = read(self.out / (stage + "_receipt.json"))
        if receipt["status"] != "complete":
            raise ValueError(f"Stage not complete: {stage}")
        for name, expected in receipt["artifacts"].items():
            if file_hash(ROOT / name) != expected:
                raise ValueError(f"Stage artifact changed: {name}")

    def save_receipt(self, stage: str, artifacts: list[Path]) -> None:
        """Seal a stage's tables and record its dependencies."""
        write_json(self.out / (stage + "_receipt.json"), {"stage": stage, "status": "complete",
            "utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": file_hash(self.out / "protocol.json"),
            "depends_on": list(STAGES[:STAGES.index(stage)]),
            "artifacts": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in artifacts}})
        self.update_state(stage)

    def update_state(self, complete: str | None = None, failure: str | None = None) -> None:
        """Maintain the live state; historical program snapshots stay frozen."""
        path = ROOT / "CARDIO_PROJECT_STATE.json"
        state = read(path)
        for entry in state["stages"]:
            receipt = self.out / (entry["id"] + "_receipt.json")
            if receipt.exists():
                self.verify_receipt(entry["id"])
                entry.update(status="complete", completion_evidence=[receipt.relative_to(ROOT).as_posix()])
        pending = [s["id"] for s in state["stages"] if s["status"] != "complete"]
        state["current_stage"] = pending[0] if pending else "complete"
        state["next_stage"] = pending[0] if pending else None
        state["status"] = "execution_failed_resumable" if failure else "running" if pending else "public_research_cycle_complete_external_validation_pending"
        state["active_scientific_run"] = self.c["run_id"]
        state["next_action"] = {"task": pending[0] if pending else "new_source_ingestion_only_when_qualified_input_available",
            "scientific_run_already_started": True, "routine_continue_prompt_required": False}
        state["continuous_runner"] = {"path": "scripts/run_cardio_source_repair_cycle.py", "implements_P1_to_P6": True,
            "config": self.config_path.relative_to(ROOT).as_posix(), "resumable": True, "completed_runs_read_only": True}
        if complete == "P6":
            state["latest_completed_scientific_run"] = self.c["run_id"]
            state["latest_full_tests"] = read(self.out / "pytest_receipt.json")
            state["scientific_defaults"]["new_algorithms_implemented_by_this_plan"] = False
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        if failure:
            state["last_failure"] = failure
        else:
            state.pop("last_failure", None)
        write_json(path, state)

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set[str], set[str]]:
        """Load only frozen prediction inputs and assert source embargoes."""
        p, g, ic = [pd.read_parquet(ROOT / n) for n in [self.c["phenotypes"], self.c["genes"], self.b["ic_file"]]]
        candidates = set(pd.read_parquet(ROOT / self.b["candidate_file"]).gene_id)
        allowed = set(pd.read_parquet(ROOT / self.b["allowed_sources"]).disease_id)
        blocked = set(pd.read_parquet(ROOT / self.b["case_embargo"]).disease_id)
        if allowed & blocked or not set(p.disease_id) | set(g.disease_id) <= allowed:
            raise ValueError("Prediction disease embargo failed")
        return p, g, ic, candidates, allowed

    def p1(self) -> list[Path]:
        """Create source, task, identifier and aggregation ledgers."""
        p, g, ic, candidates, _ = self.tables()
        ledgers = []
        raw_audits = []
        for kind, frame, processed_key, raw_key, required in [
            ("phenotype", p, "phenotypes", "raw_phenotypes", {"database_id", "hpo_id"}),
            ("gene", g, "genes", "raw_genes", {"ncbi_gene_id", "disease_id"})]:
            raw, audit = _read_source(ROOT / self.c[raw_key], required)
            raw_audits.extend([{**a, "relation_kind": kind} for a in audit])
            ledgers.append(source_ledger(frame, kind=kind, artifact=self.c[processed_key],
                artifact_sha256=file_hash(ROOT / self.c[processed_key]), raw_artifact=self.c[raw_key],
                raw_sha256=file_hash(ROOT / self.c[raw_key]), raw=raw))
        ledger = pd.concat(ledgers, ignore_index=True)
        ledger.to_parquet(self.data / "source_ledger.parquet", index=False)
        pd.DataFrame(raw_audits, columns=["source_table", "source_row", "reason", "raw_record", "relation_kind"]).to_parquet(self.data / "raw_parse_audit.parquet", index=False)
        contributions = disease_contributions(p, g, ic, candidates)
        contributions.to_parquet(self.data / "disease_edge_contributions.parquet", index=False)
        identifiers = pd.read_parquet(ROOT / self.c["identity_audit"])
        identifiers["analysis_role"] = "all_precanonical_gene_records_including_quarantined"
        identifiers.to_parquet(self.data / "identifier_audit.parquet", index=False)
        tasks = []
        registry1 = pd.read_parquet(ROOT / self.c["functional_parent"] / "source_registry.parquet")
        registry2 = pd.read_parquet(ROOT / self.c["new_source_parent"] / "source_registry.parquet")
        studies = {"LDL_rich": ("LDL_2021", "33513160", "10.1371/journal.pgen.1009285", "Huh7_LDL_uptake"),
            "LDL_depleted": ("LDL_2021", "33513160", "10.1371/journal.pgen.1009285", "Huh7_LDL_uptake"),
            "neutral_lipid_basal": ("neutral_lipid_2026", "41741636", "10.1038/s41586-025-10064-4", "neutral_lipid_storage"),
            "Huh7_Lpa_uptake": ("Lpa_preprint_and_final_one_study", "38766193", "10.1101/2024.05.11.593568", "Lpa_uptake"),
            "HepG2_lovastatin_GI": ("lovastatin_2025", "40098013", "10.1186/s13059-025-03531-8", "cell_fitness"),
            "HeLa_lovastatin_GI": ("lovastatin_2025", "40098013", "10.1186/s13059-025-03531-8", "cell_fitness")}
        for endpoint in self.endpoints():
            unit, pmid, doi, target = studies[endpoint]
            tasks.append({"task": endpoint, "target": target, "research_unit": unit, "pmid": pmid, "doi": doi,
                "role": "exposed_development", "primary": endpoint in self.c["evaluation"]["primary_endpoints"],
                "assay_data": (self.assay_parent(endpoint) / (endpoint + "_all_source_rows.parquet")).relative_to(ROOT).as_posix(),
                "training_labels": False, "new_independent_holdout": False,
                "pretrained_source_disjointness": "unknown", "clinical_CAD_truth": False,
                "version_limit": "preprint_not_final_equivalence_verified" if endpoint == "Huh7_Lpa_uptake" else "published_primary_table"})
        for name in ["urate", "inflammation"]:
            tasks.append({"task": name, "target": "structural_mechanism_only", "role": "no_matched_functional_endpoint",
                          "primary": False, "training_labels": False, "new_independent_holdout": False, "clinical_CAD_truth": False})
        pd.DataFrame(tasks).to_parquet(self.data / "task_registry.parquet", index=False)
        pd.concat([registry1.assign(registry="functional"), registry2.assign(registry="new_sources")], ignore_index=True).to_parquet(self.data / "functional_source_registry.parquet", index=False)
        coverage = {"phenotype_rows": len(p), "gene_rows": len(g), "contribution_rows": len(contributions),
            "phenotype_duplicate_relation_rows_absorbed": int(p.duplicated(["disease_id", "hpo_id"]).sum()),
            "gene_duplicate_relation_rows_absorbed": int(g.duplicated(["disease_id", "gene_id"]).sum()),
            "source_records": len(ledger), "raw_link_status": ledger.groupby("relation_kind").raw_link_status.value_counts().to_dict(),
            "phenotype_records_with_explicit_PMID": int(ledgers[0].explicit_phenotype_pmids.map(bool).sum()),
            "gene_association_records_with_research_id": 0,
            "candidate_genes": len(candidates), "canonicalization_decisions": identifiers.identity_decision.value_counts().to_dict(),
            "quarantined_input_rows": int(identifiers.gene_id.isna().sum()),
            "gene_inputs_not_in_candidates": int((~g.gene_id.isin(candidates)).sum()),
            "A1": "audit_duplicate_relations_rebuild_existing_max_and_unique_rule",
            "A2": "skipped_missing_gene_association_publication_or_cohort_metadata",
            "phenotype_PMID_not_gene_association_source": True, "source_groups_assumed_independent": False,
            "raw_parse_exclusions": len(raw_audits), "raw_row_is_processed_ordinal": False}
        coverage["raw_link_status"] = {f"{kind}/{status}": int(n) for (kind, status), n in coverage["raw_link_status"].items()}
        write_json(self.out / "source_coverage.json", coverage)
        self.logger.info("stage=P1 records=%s contributions=%s A2=skipped_metadata_missing", len(ledger), len(contributions))
        return list(self.data.glob("*.parquet")) + [self.out / "source_coverage.json"]

    def p2(self) -> list[Path]:
        """Independently rebuild edges, A1, sparse graph and exact A0 scores."""
        p, g, ic, ids, allowed = self.tables()
        reference = pd.read_parquet(ROOT / self.b["lineage_edges"])
        rebuilt, _, qc = build_background_edges(p, g, allowed, ic, ids, self.c["clip_quantile"])
        # An independently vectorized implementation is also required to agree.
        contributions = pd.read_parquet(self.data / "disease_edge_contributions.parquet")
        vectorized, counts = aggregate_contributions(contributions, self.c["clip_quantile"])
        pd.testing.assert_frame_equal(rebuilt, reference)
        pd.testing.assert_frame_equal(vectorized[reference.columns], reference, check_exact=False, rtol=1e-13, atol=1e-15)
        a1p = p.groupby(["disease_id", "hpo_id"], as_index=False).frequency_weight.max()
        a1g = g[["disease_id", "gene_id"]].drop_duplicates()
        a1, _, _ = build_background_edges(a1p, a1g, allowed, ic, ids, self.c["clip_quantile"])
        pd.testing.assert_frame_equal(a1, reference)
        rebuilt.to_parquet(self.data / "A0_phenotype_gene_edges.parquet", index=False)
        a1.to_parquet(self.data / "A1_phenotype_gene_edges.parquet", index=False)
        pd.DataFrame(columns=["hpo_id", "gene_id", "old_raw_weight", "new_raw_weight", "reason"]).to_parquet(self.data / "edge_changes.parquet", index=False)
        graph_dir = ROOT / self.b["graph_dir"]
        nodes = pd.read_parquet(graph_dir / "node_map.parquet")
        relations = {r: load_npz(graph_dir / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}
        old_qc = read(graph_dir / "graph_qc.json")
        if any(matrix_hash(a) != old_qc["relation_sha256"][r] for r, a in relations.items()):
            raise ValueError("Historical relation checksum mismatch")
        hg, gh = association_relations(nodes, rebuilt)
        # Original CSR keeps explicit zero entries. Require exact numerical equality,
        # then preserve that original storage for bitwise A0 reproduction.
        if (hg - relations["hpo_gene"]).nnz or (gh - relations["gene_hpo"]).nnz:
            raise ValueError("Rebuilt graph association matrix differs")
        for r in RELATIONS:
            shutil.copy2(graph_dir / ("A_" + r + ".npz"), self.graphs / ("A_" + r + ".npz"))
        nodes.to_parquet(self.graphs / "node_map.parquet", index=False)
        transition = compose_transition_matrix(relations, self.b["relation_budget"])
        if matrix_hash(transition) != old_qc["transition_sha256"]:
            raise ValueError("A0 transition not reproduced")
        save_npz(self.graphs / "transition_matrix.npz", transition)
        rows = []
        for branch in self.br["branches"]:
            name = branch["branch"]
            folder = self.out / "branches" / name
            folder.mkdir(parents=True, exist_ok=True)
            vector = np.zeros(len(nodes)); vector[int(nodes.loc[nodes.node_id.eq(branch["hpo_id"]), "node_index"].iloc[0])] = 1.
            result = clamped_diffusion(relations, vector, self.b["relation_budget"], **self.b["diffusion"])
            parent = ROOT / self.c["branch_parent"] / "branches" / name
            if not np.array_equal(result.scores, pd.read_parquet(parent / "node_potentials.parquet").potential):
                raise ValueError("A0 potentials differ")
            genes = nodes.loc[nodes.node_type.eq("gene")]
            ranking = rank_scores(genes.node_id.tolist(), result.scores[genes.node_index.to_numpy(int)])
            pd.testing.assert_frame_equal(ranking, pd.read_parquet(parent / "mechanism_support_ranking.parquet"))
            ranking.to_parquet(folder / "mechanism_support_ranking.parquet", index=False)
            pd.DataFrame({"node_index": nodes.node_index, "potential": result.scores}).to_parquet(folder / "node_potentials.parquet", index=False)
            write_json(folder / "diffusion_diagnostics.json", result.diagnostics)
            rows.append({"branch": name, "scores_exactly_reproduced": True, "all_candidate_ranks_reproduced": True,
                         "A1_equals_A0": True, "candidate_genes": len(ranking), "new_graph_comparisons": 0})
        pd.DataFrame(rows).to_parquet(self.data / "graph_reproduction.parquet", index=False)
        write_json(self.out / "graph_decision.json", {"A0_reproduced": True, "A1_graph_equivalent": True,
            "changed_aggregate_edges": 0, "A1_additional_predictions_computed": False,
            "A2_status": "skipped_insufficient_research_group_provenance", "new_accuracy_improvement_claimed": False,
            "old_edges": qc, "vectorized_counts": counts, "relation_sha256": old_qc["relation_sha256"],
            "explicit_zero_edges_retained_in_A0_storage": int(reference.weight.eq(0).sum()),
            "original_grouping_correct": True})
        self.logger.info("stage=P2 A0=exact A1=equivalent changed_edges=0")
        return list(self.graphs.glob("*")) + [self.data / n for n in ["A0_phenotype_gene_edges.parquet", "A1_phenotype_gene_edges.parquet", "edge_changes.parquet", "graph_reproduction.parquet"]] + [self.out / "graph_decision.json"] + list((self.out / "branches").glob("*/*"))

    def graph(self) -> tuple[pd.DataFrame, dict]:
        """Load the reproduced dedicated graph."""
        return pd.read_parquet(self.graphs / "node_map.parquet"), {r: load_npz(self.graphs / ("A_" + r + ".npz")).tocsr() for r in RELATIONS}

    def p3(self) -> list[Path]:
        """Repartition A0; recompute all 150 old trial matches and stability gates."""
        nodes, relations = self.graph()
        parent = ROOT / self.c["branch_parent"]
        sealed = {r["path"]: r["sha256"] for r in read(parent / "completion_manifest.json")["files"]}
        used = [p for p in self.inputs() if p.is_relative_to(parent) and p.name != "completion_manifest.json"]
        for path in used:
            name = path.relative_to(ROOT).as_posix()
            if name not in sealed or file_hash(path) != sealed[name]:
                raise ValueError(f"Historical stability artifact is not sealed: {name}")
        summaries, matches, memberships, attempts, identity, candidates = [], [], [], [], [], []
        for branch in self.br["branches"]:
            name = branch["branch"]
            scores = pd.read_parquet(self.out / "branches" / name / "node_potentials.parquet").potential.to_numpy()
            base = partition_potentials(scores, relations, nodes, self.b["modules"], seed=self.c["seed"])
            old = pd.read_parquet(parent / "branches" / name / "weighted_leiden/all_modules.parquet")
            pd.testing.assert_frame_equal(base, old[base.columns])
            selected, graph = candidate_projection(scores, relations, nodes, self.b["modules"])
            if matrix_hash(graph) != matrix_hash(load_npz(parent / "branches" / name / "candidate_graph.npz")):
                raise ValueError("Candidate graph changed")
            candidates += [{"branch": name, "node_index": int(i), "candidate_pool": True} for i in selected]
            history = pd.read_parquet(parent / "branches" / name / "stability_attempts.parquet")
            if history.groupby("mode").size().to_dict() != {"edge_noise": 20, "network_subsample": 20, "algorithm_seed": 10}:
                raise ValueError("Incomplete historical perturbation schedule")
            records = []
            for attempt in history.to_dict("records"):
                trial = pd.read_parquet(parent / "branches" / name / "trials" / f"{attempt['mode']}_{attempt['run']:02d}" / "weighted_leiden_modules.parquet")
                records += [{**m, "mode": attempt["mode"], "run": attempt["run"], "effective_perturbation": bool(attempt["effective_perturbation"])} for m in match_trials(base, trial)]
            match = pd.DataFrame(records)
            modules, membership = summarize_stability(base, match, self.br["stability"], method="weighted_leiden")
            pd.testing.assert_frame_equal(modules, old, check_exact=False, rtol=1e-13, atol=1e-15)
            for row in match_trials(old, modules):
                identity.append({"branch": name, **row, "old_primary_restored": row["module_id"] == "M001" and bool(modules.iloc[0].passes_graph_and_seed_gate), "same_graph_reproduction": True})
            for frame, collection in [(modules, summaries), (match, matches), (membership, memberships), (history, attempts)]:
                frame["branch"] = name
                frame["trial_role"] = "hash_verified_frozen_trials_reused_not_new_experiments"
                collection.append(frame)
        for name, values in [("module_stability", summaries), ("paired_stability_matches", matches), ("module_membership", memberships), ("stability_attempts", attempts)]:
            pd.concat(values, ignore_index=True).to_parquet(self.data / (name + ".parquet"), index=False)
        pd.DataFrame(identity).to_parquet(self.data / "old_module_identity.parquet", index=False)
        pd.DataFrame(candidates).to_parquet(self.data / "candidate_coverage.parquet", index=False)
        all_modules = pd.concat(summaries, ignore_index=True)
        write_json(self.out / "stability_decision.json", {"modules": len(all_modules),
            "accepted_structural_modules": int(all_modules.passes_graph_and_seed_gate.sum()),
            "accepted_by_branch": all_modules.loc[all_modules.passes_graph_and_seed_gate].groupby("branch").size().to_dict(),
            "primary_modules_accepted": int(all_modules.loc[all_modules.module_id.eq("M001"), "passes_graph_and_seed_gate"].sum()),
            "historical_trial_files_verified": len(used), "reused_trials": 150, "fresh_perturbation_experiments": 0,
            "all_old_module_identities_preserved": True, "HPO_dropout": "not_evaluable_single_active_term",
            "biologically_validated_modules": 0})
        self.logger.info("stage=P3 modules=%s accepted=%s reused_trials=150 fresh_trials=0", len(all_modules), int(all_modules.passes_graph_and_seed_gate.sum()))
        return [self.data / (n + ".parquet") for n in ["module_stability", "paired_stability_matches", "module_membership", "stability_attempts", "old_module_identity", "candidate_coverage"]] + [self.out / "stability_decision.json"]

    def p4(self) -> list[Path]:
        """Compute node deletions, real paths and disease-lineage sensitivity."""
        nodes, relations = self.graph()
        contributions = pd.read_parquet(self.data / "disease_edge_contributions.parquet")
        cap = read(self.out / "graph_decision.json")["vectorized_counts"]["clip_cap"]
        modules = pd.read_parquet(self.data / "module_stability.parquet")
        all_effects, all_paths, all_audits, source_rows, removals, cards, path_lineage = [], [], [], [], [], [], []
        for branch in self.br["branches"]:
            name, hpo = branch["branch"], branch["hpo_id"]
            subset = modules.loc[modules.branch.eq(name) & modules.passes_graph_and_seed_gate].copy()
            vector = np.zeros(len(nodes)); vector[int(nodes.loc[nodes.node_id.eq(hpo), "node_index"].iloc[0])] = 1.
            result = clamped_diffusion(relations, vector, self.b["relation_budget"], **self.b["diffusion"])
            effects = clamped_node_contributions(result, relations, nodes, vector, subset,
                self.b["relation_budget"], self.b["diffusion"], maximum_nodes=self.b["explanations"]["top_nodes"])
            ranking = pd.read_parquet(self.out / "branches" / name / "mechanism_support_ranking.parquet")
            targets = list(dict.fromkeys(ranking.head(10).gene_id.tolist() + effects.gene_id.tolist()))
            paths, audit = current_paths(result, nodes, vector, targets)
            for frame, collection in [(effects, all_effects), (paths, all_paths), (audit, all_audits)]:
                frame["branch"] = name; collection.append(frame)
            for path in paths.itertuples(index=False):
                for left, right in zip(path.node_ids[:-1], path.node_ids[1:]):
                    if str(left).startswith("HP:") and str(right).isdigit():
                        support = contributions.loc[contributions.hpo_id.eq(left) & contributions.gene_id.eq(right)]
                        path_lineage += [{"branch": name, "target_gene": path.gene_id, "from_id": left, "to_id": right,
                            "disease_id": r.disease_id, "contribution": r.contribution,
                            "phenotype_record_ids": r.phenotype_record_ids, "gene_record_ids": r.gene_record_ids,
                            "independent_study_proven": False} for r in support.itertuples(index=False)]
                    else:
                        path_lineage.append({"branch": name, "target_gene": path.gene_id, "from_id": left, "to_id": right,
                            "disease_id": None, "relation_source": "frozen_HPO_STRING_or_Reactome_database_only",
                            "independent_study_proven": False})
            for module in subset.itertuples(index=False):
                genes = set(map(str, module.gene_ids))
                direct = contributions.loc[contributions.hpo_id.eq(hpo) & contributions.gene_id.isin(genes)]
                by_disease = direct.groupby("disease_id", as_index=False).contribution.sum().sort_values(["contribution", "disease_id"], ascending=[False, True])
                total = float(by_disease.contribution.sum())
                dominant = str(by_disease.iloc[0].disease_id) if len(by_disease) and total > 0 else None
                top_share = float(by_disease.iloc[0].contribution / total) if dominant else None
                for r in by_disease.itertuples(index=False):
                    source_rows.append({"branch": name, "module_id": module.module_id, "disease_id": r.disease_id,
                        "raw_direct_query_support": r.contribution, "share_of_direct_support": float(r.contribution / total) if total else 0.,
                        "disease_is_independent_study": False})
                sensitive = None
                if dominant:
                    reduced = contributions.loc[~contributions.disease_id.eq(dominant)]
                    edges, _ = aggregate_contributions(reduced, self.c["clip_quantile"], fixed_cap=cap)
                    hg, gh = association_relations(nodes, edges)
                    changed = {**relations, "hpo_gene": hg, "gene_hpo": gh}
                    after = clamped_diffusion(changed, vector, self.b["relation_budget"], **self.b["diffusion"])
                    after_modules = partition_potentials(after.scores, changed, nodes, self.b["modules"], seed=self.c["seed"])
                    match = match_trials(pd.DataFrame([module._asdict()]), after_modules)[0]
                    indices = nodes.loc[nodes.node_type.eq("gene") & nodes.node_id.isin(genes), "node_index"].to_numpy(int)
                    before_mass, after_mass = float(result.scores[indices].sum()), float(after.scores[indices].sum())
                    change = (after_mass - before_mass) / before_mass if before_mass else 0.
                    sensitive = bool(match["matched_gene_jaccard"] < self.c["source_sensitivity"]["jaccard_flag_below"] or abs(change) > self.c["source_sensitivity"]["absolute_support_change_flag_above"])
                    removal_dir = self.out / "disease_removals" / name / module.module_id
                    removal_dir.mkdir(parents=True, exist_ok=True)
                    after_modules.to_parquet(removal_dir / "modules.parquet", index=False)
                    pd.DataFrame({"node_index": nodes.node_index, "potential": after.scores}).to_parquet(removal_dir / "node_potentials.parquet", index=False)
                    removals.append({"branch": name, "module_id": module.module_id, "removed_disease": dominant,
                        "removed_contributions": int(contributions.disease_id.eq(dominant).sum()), "top_direct_disease_share": top_share,
                        "same_module_genes_support_before": before_mass, "same_module_genes_support_after": after_mass,
                        "relative_support_change": change, "matched_gene_jaccard": match["matched_gene_jaccard"],
                        "matched_module_id": match["matched_module_id"], "flagged_source_sensitive": sensitive,
                        "fixed_A0_clip_cap": cap, "IC_refitted": False, "independent_source_validation": False,
                        "intervention_scope": "disease_HPO_gene_contributions_only_HPO_STRING_Reactome_retained"})
                cards.append({"branch": name, "module_id": module.module_id, "gene_count": module.gene_count,
                    "stable_core_gene_count": module.stable_core_gene_count, "gene_ids": list(module.gene_ids),
                    "structural_gate_passed": True, "source_sensitive_flag": sensitive,
                    "direct_query_support_diseases": len(by_disease), "dominant_direct_support_disease": dominant,
                    "dominant_direct_support_share": top_share,
                    "direct_support_absent": dominant is None,
                    "source_study_independence": "unknown", "biological_validation_status": "not_established",
                    "clinical_effect_status": "no_patient_or_IVUS_data", "hpo_input": hpo})
            self.logger.info("stage=P4 branch=%s structural_candidates=%s node_deletions=%s", name, len(subset), len(effects))
        for name, values in [("node_contributions", all_effects), ("explanation_paths", all_paths), ("path_audit", all_audits)]:
            pd.concat(values, ignore_index=True).to_parquet(self.data / (name + ".parquet"), index=False)
        for name, rows in [("module_direct_source_dependence", source_rows), ("disease_removal_sensitivity", removals), ("candidate_evidence_cards", cards), ("path_source_lineage", path_lineage)]:
            pd.DataFrame(rows).to_parquet(self.data / (name + ".parquet"), index=False)
        write_json(self.out / "research_entry.json", {"default_research_gene_ranking": self.rk["rankings"]["hiphive_pops"],
            "ranking_task": "historical_CAD_knowledge_assisted_reference_not_LDL_trained_model",
            "mechanism_propagation": "persistent_positive_HPO_boundary_regularized_harmonic_extension",
            "mechanism_modules": "weighted_Leiden_with_unchanged_stability_gates",
            "candidate_cards": (self.data / "candidate_evidence_cards.parquet").relative_to(ROOT).as_posix(),
            "source_lineage": (self.data / "source_ledger.parquet").relative_to(ROOT).as_posix(),
            "historical_CLI_default_unified": False, "clinical_prediction": False,
            "new_queries_require_actual_HiPhive_execution": True, "frozen_scores_reused_for_new_queries": False})
        return [self.data / (n + ".parquet") for n in ["node_contributions", "explanation_paths", "path_audit", "module_direct_source_dependence", "disease_removal_sensitivity", "candidate_evidence_cards", "path_source_lineage"]] + [self.out / "research_entry.json"] + list((self.out / "disease_removals").rglob("*.parquet"))

    def p5(self) -> list[Path]:
        """Evaluate every frozen development endpoint; never fit the exposed outcomes."""
        catalogue = pd.read_parquet(ROOT / self.b["candidate_file"])
        assays, qcs, audit = {}, {}, []
        assay_dir = self.data / "assays"; assay_dir.mkdir(exist_ok=True)
        for endpoint in self.endpoints():
            frame = pd.read_parquet(self.assay_parent(endpoint) / (endpoint + "_all_source_rows.parquet"))
            if endpoint == "neutral_lipid_basal":
                values = pd.to_numeric(frame["casTLE p-value"], errors="coerce").to_numpy(float)
                frame["assay_q"] = benjamini_hochberg(values)
                frame["assay_hit"] = frame.assay_q.lt(.05).astype("boolean")
                frame["numeric_valid"] = np.isfinite(frame.assay_q) & np.isfinite(pd.to_numeric(frame["casTLE Effect"], errors="coerce"))
                symbol, ensembl = "Symbol", "#GeneID"
            elif endpoint in ["LDL_rich", "LDL_depleted", "Huh7_Lpa_uptake"]:
                neg = pd.to_numeric(frame["neg|fdr"], errors="coerce"); pos = pd.to_numeric(frame["pos|fdr"], errors="coerce")
                frame["numeric_valid"] = np.isfinite(neg) & np.isfinite(pos) & neg.between(0, 1) & pos.between(0, 1)
                frame["assay_hit"] = (neg.lt(.05) | pos.lt(.05)).astype("boolean")
                symbol, ensembl = "id", None
            else:
                vehicle, treated, delta = [pd.to_numeric(frame[k], errors="coerce") for k in ["Vehicle", "Lovastatin", "Lovastatin - Vehicle"]]
                frame["numeric_valid"] = np.isfinite(vehicle) & np.isfinite(treated) & np.isfinite(delta) & np.isclose(delta, treated-vehicle, rtol=0, atol=1e-8)
                frame["assay_hit"] = (treated.le(-.3) & delta.le(-.2)).astype("boolean")
                symbol, ensembl = "Gene", None
            frame["numeric_exclusion"] = np.where(frame.numeric_valid, "", "invalid_or_missing_assay_numeric")
            frame.loc[~frame.numeric_valid, "assay_hit"] = pd.NA
            full, selected, counts = remap_assay(frame, catalogue, symbol, ensembl_column=ensembl)
            old = pd.read_parquet(self.assay_parent(endpoint) / (endpoint + "_measured_universe.parquet"))
            counts.update(previous_measured_genes=len(old), previous_hits=int(old.assay_hit.sum()),
                          measured_gene_change=len(selected)-len(old), endpoint=endpoint, previously_exposed=True)
            qcs[endpoint] = counts
            full.to_parquet(assay_dir / (endpoint + "_all_rows.parquet"), index=False)
            selected.to_parquet(assay_dir / (endpoint + "_measured.parquet"), index=False)
            assays[endpoint] = selected
            audit.append(full.loc[~full.eligible_assay].assign(task=endpoint))
        pd.concat(audit, ignore_index=True).to_parquet(self.data / "functional_identifier_audit.parquet", index=False)
        metrics = []
        for method, path in self.rk["rankings"].items():
            ranking = pd.read_parquet(ROOT / path)
            for endpoint, assay in assays.items():
                table, _ = assay_recovery(ranking, assay, method, self.c["evaluation"]["global_top_k"], self.c["evaluation"]["measured_top_k"])
                table["task"], table["test_type"] = endpoint, "ranking"
                metrics.append(table)
        table = pd.concat(metrics, ignore_index=True)
        if len(table) != self.c["evaluation"]["expected_ranking_tests"]:
            raise ValueError("Ranking family incomplete")
        modules = pd.read_parquet(self.data / "module_stability.parquet")
        extra = []
        for module_id in self.c["evaluation"]["lipid_module_ids"]:
            module = modules.loc[modules.branch.eq("lipid") & modules.module_id.eq(module_id)]
            if len(module) != 1 or not bool(module.iloc[0].passes_graph_and_seed_gate):
                raise ValueError("Frozen secondary module identity/gate changed")
            genes = set(map(str, module.iloc[0].gene_ids))
            for endpoint in self.c["evaluation"]["module_endpoints"]:
                assay = assays[endpoint]; measured = set(assay.gene_id); hits = set(assay.loc[assay.assay_hit, "gene_id"])
                count, observed = len(genes & measured), len(genes & hits)
                extra.append({"method": "lipid_" + module_id, "scope": "fixed_secondary_module", "k": len(genes),
                    "task": endpoint, "test_type": "module", "measured_universe": len(measured),
                    "assay_hits_in_universe": len(hits), "measured_selected": count, "unmeasured_selected": len(genes)-count,
                    "assay_hits_selected": observed, "assay_recall": observed/len(hits) if hits else None,
                    "enrichment_p_nominal": float(hypergeom.sf(observed-1, len(measured), len(hits), count)) if count else 1.,
                    "selected_hit_gene_ids": sorted(genes & hits, key=int), "disease_accuracy": False})
        if len(extra) != self.c["evaluation"]["expected_module_tests"]:
            raise ValueError("Module family incomplete")
        combined = pd.concat([table, pd.DataFrame(extra)], ignore_index=True)
        combined["enrichment_q_joint98"] = benjamini_hochberg(combined.enrichment_p_nominal.to_numpy())
        combined["analysis_role"] = "repeated_exposed_development_not_new_holdout"
        combined.to_parquet(self.data / "endpoint_method_tests.parquet", index=False)
        combined.to_csv(self.out / "endpoint_method_tests.csv", index=False, encoding="utf-8-sig")
        fusion = table.loc[table.method.eq("hiphive_pops"), ["task", "scope", "k", "assay_hits_selected"]].rename(columns={"assay_hits_selected": "fusion_hits"})
        comparison = table.merge(fusion, on=["task", "scope", "k"], validate="many_to_one")
        comparison["hit_difference_vs_fusion"] = comparison.assay_hits_selected - comparison.fusion_hits
        comparison["independent_study_superiority_CI"] = "not_estimable_one_matched_LDL_study_conditions_are_dependent"
        comparison.to_parquet(self.data / "algorithm_comparison.parquet", index=False)
        write_json(self.out / "functional_mapping_qc.json", qcs)
        write_json(self.out / "algorithm_decision.json", {"current_experimental_primary": "HiPhive_PoPS_equal_RRF60",
            "default_replaced": False, "accuracy_gain_from_graph_repair": False,
            "reason": "A1_equivalent_A2_unjustified_no_new_independent_same_endpoint_study",
            "supervised_few_sample_model_fitted": False, "outcomes_used_for_tuning": False,
            "development_LDL_studies": 1, "LDL_conditions": 2, "new_independent_holdout_studies": 0,
            "tests_reported": len(combined), "statistical_family": "joint_BH98",
            "significant_enrichment_is_pairwise_method_superiority": False,
            "clinical_effect_proven": False, "graph_structural_pass_is_functional_validation": False})
        self.logger.info("stage=P5 tasks=6 ranking_tests=90 module_tests=8 default=retained")
        return list(assay_dir.glob("*.parquet")) + [self.data / n for n in ["functional_identifier_audit.parquet", "endpoint_method_tests.parquet", "algorithm_comparison.parquet"]] + [self.out / n for n in ["endpoint_method_tests.csv", "functional_mapping_qc.json", "algorithm_decision.json"]]

    def report(self) -> Path:
        """Write a Chinese research report with actual results and draft boundaries."""
        coverage = read(self.out / "source_coverage.json")
        stable = read(self.out / "stability_decision.json")
        mapping = read(self.out / "functional_mapping_qc.json")
        tests = pd.read_parquet(self.data / "endpoint_method_tests.parquet")
        removal = pd.read_parquet(self.data / "disease_removal_sensitivity.parquet")
        pytest = read(self.out / "pytest_receipt.json")
        lines = ["# 心血管公开数据持续执行周期报告", "", f"运行：{self.c['run_id']}。P1—P6已执行；数据与既有终点均为开发材料。", "",
            "本轮查明：原图已正确吸收重复关系，去重处理不会改变预测。没有新增精度提升证据，保留HiPhive＋PoPS等权RRF(k=60)实验主排名、固定HPO边界传播及加权Leiden。", "",
            "## 实际完成", "", f"逐行登记{coverage['source_records']:,}条来源记录，重建{coverage['contribution_rows']:,}条疾病—HPO—基因贡献，并核对272,014条聚合边。重复疾病—HPO关系{coverage['phenotype_duplicate_relation_rows_absorbed']:,}行、重复疾病—基因关系{coverage['gene_duplicate_relation_rows_absorbed']:,}行已分别由最大频率和集合规则吸收。重复关系记录不代表重复实验。", "",
            "A0三分支的全节点势值与全候选排名精确复现。A1聚合边、权重及图与A0等价；未重复运行等价图。A2因基因关联来源没有论文/队列层级标识而跳过；表型记录的PMID不能充当基因关联的研究来源。", "",
            "## 稳定性与来源敏感性", "", f"重新计算旧试验的全部匹配与门槛：{stable['modules']}个Leiden模块中{stable['accepted_structural_modules']}个次级候选通过结构门槛，分支计数为{stable['accepted_by_branch']}；三个首要M001均未通过。150次历史扰动已核验散列并复用，不是150次新实验。单HPO删除后无输入，不能记为稳健性通过。", "",
            "新增诊断对每个通过结构门槛的候选，选择直接查询支持最多的疾病，删除其全部HPO—基因贡献后重新传播、划分。固定原图IC及全局裁剪尺度，保留其他数据库边；这只是疾病关联谱系删除，不是独立研究删除。", "",
            "| 分支/模块 | 主导疾病 | 直接支持占比 | 原成员支持变化 | 最佳成员Jaccard | 依赖标记 |", "| --- | --- | ---: | ---: | ---: | --- |"]
        for row in removal.itertuples(index=False):
            lines.append(f"| {row.branch}/{row.module_id} | {row.removed_disease} | {row.top_direct_disease_share:.1%} | {row.relative_support_change:+.1%} | {row.matched_gene_jaccard:.3f} | {row.flagged_source_sensitive} |")
        lines += ["", "没有直接查询支持的候选不运行上述删除，不能记为来源独立或稳健。基因/通路贡献、实际路径和逐边来源链接均已输出；STRING/Reactome只能追至数据库层级的边明确保留限制。节点删除贡献是网络敏感性，不是生物调控或因果效应。", "", "## 功能终点与算法取舍", "",
            "统一采用当前官方符号优先、唯一NCBI别名补充、标识冲突及重复当前基因排除的规则。以下变化是验证覆盖变化，不能称算法精度提升。", "",
            "| 终点 | 旧可评估基因 | 本轮可评估基因 | 本轮实验命中 |", "| --- | ---: | ---: | ---: |"]
        for endpoint, counts in mapping.items():
            lines.append(f"| {endpoint} | {counts['previous_measured_genes']} | {counts['output_measured_genes']} | {counts['output_assay_hits']} |")
        lines += ["", "预定比较90项排名检验及8项固定脂质次级模块检验，统一BH校正98项；它们重复使用已暴露研究，不新增独立证据。富脂/缺脂LDL是同一研究的两个条件；中性脂质、Lp(a)、洛伐他汀细胞存活分别报告，不能合并成冠心病准确率。Lp(a)来自预印本附表，未核实与正式版完全一致，且只有两个阳性。", "",
            "| 终点 | 方法 | 全局前100实验命中/全部阳性 | 98项校正q |", "| --- | --- | ---: | ---: |"]
        chosen = tests.loc[tests.test_type.eq("ranking") & tests.scope.eq("global_top") & tests.method.isin(["hiphive", "hiphive_pops", "lipid_mechanism"])]
        for row in chosen.itertuples(index=False):
            lines.append(f"| {row.task} | {row.method} | {int(row.assay_hits_selected)}/{int(row.assay_hits_in_universe)} | {row.enrichment_q_joint98:.4g} |")
        lines += ["", "富集q表示某方法的实验命中超过随机抽取期望，不能证明它优于另一方法。只有一个匹配LDL研究，无法给出可信的独立研究层优效区间；HiPhive完整预训练来源仍未知。本轮不训练小样本融合，也不据已看过的结果改权重。", "",
            "## draft要求对应", "", "| draft要求 | 已实现产物 | 科学缺口 |", "| --- | --- | --- |",
            "| 表型结构化、连续信号 | 复用NHANES单位/缺失审计及三分支HPO输入 | 无目标临床人群校准 |",
            "| 表型全程约束异质传播 | 三分支固定正HPO边界，每步保持约束 | 未证明动态生物机制或表型协同 |",
            "| 稳定机制模块 | 全部模块、核心、150次冻结扰动复核及旧身份表 | 首要模块失败；次级模块仅结构候选 |",
            "| 节点贡献、解释路径 | 节点删除、真实电流路径、谱系及来源删除诊断 | 无干预/因果证明 |",
            "| 外部功能评价 | 六终点、98项开发检验、完整测量总体与排除审计 | 无未见同终点独立研究 |",
            "| IVUS与临床效果 | 标注待外部条件 | 无患者/IVUS结局，不输出临床准确率 |", "",
            "## 运行、复核与接续", "", f"全项目pytest：{pytest['tests_passed']}项通过。另有独立原始表重读、统计重算、图/模块/路径复核，见independent_verification.json；软件测试数量不代表生物学精度。", "",
            "统一研究入口为research_entry.json；原历史CLI默认未统一。新查询必须实际运行HiPhive，不会复用其他查询的冻结分数。", "",
            "执行命令：`.venv/python.exe scripts/run_cardio_source_repair_cycle.py`。中断后相同命令先校验输入和完成回执，再从未完成阶段接续；完成后相同命令只读核验。执行状态写入CARDIO_PROJECT_STATE.json。", "",
            "下一周期只在有合格新数据或具体新诊断时启动：优先获得同终点、完整基因测量总体的另一LDL摄取研究，或补齐基因关联的论文/队列谱系。满足研究隔离后才比较简单正则化融合与当前参照；不凭不同终点或两个阳性训练小样本模型。暂无临床数据不阻塞本次交付。", "",
            "本轮未配置定时后台任务。运行器完成本次全部可执行阶段；后续可凭新输入另建run_id，不需要逐阶段询问继续。"]
        path = self.out / "研究结果与后续执行说明.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def p6(self) -> list[Path]:
        """Independently verify results, run required full tests and seal delivery."""
        verification = subprocess.run([sys.executable, str(ROOT / "scripts/verify_cardio_source_repair_cycle.py"), "--config", str(self.config_path)], cwd=ROOT, check=False)
        if verification.returncode:
            raise RuntimeError("Independent verification failed")
        self.logger.info("stage=P6 verification=passed full_pytest=running")
        log = self.out / "pytest.log"
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        import re
        passed = re.findall(r"(\d+) passed", log.read_text(encoding="utf-8"))
        write_json(self.out / "pytest_receipt.json", {"exit_code": result.returncode, "tests_passed": int(passed[-1]) if passed else 0,
            "utc": datetime.now(timezone.utc).isoformat(), "log_sha256": file_hash(log), "scope": "full_project_pytest_q"})
        if result.returncode or not passed:
            raise RuntimeError("Full pytest failed; inspect pytest.log")
        report = self.report()
        docs = ROOT / "docs/cardio_source_repair_cycle_results.md"
        shutil.copy2(report, docs)
        return [self.out / n for n in ["independent_verification.json", "pytest.log", "pytest_receipt.json"]] + [report, docs]

    def seal(self) -> None:
        """Create an immutable manifest and verified member-by-member archive."""
        self.update_state("P6")
        shutil.copy2(ROOT / "CARDIO_PROJECT_STATE.json", self.out / "project_state_snapshot.json")
        generated = [p for directory in [self.out, self.data, self.graphs] for p in directory.rglob("*") if p.is_file()]
        codes = [self.config_path, Path(__file__), ROOT / "scripts/verify_cardio_source_repair_cycle.py",
                 ROOT / "src/cardio_mechanism_system/source_repair.py", ROOT / "tests/cardio_system/test_source_repair.py",
                 ROOT / "docs/cardio_source_repair_cycle_results.md"]
        files = [{"path": p.relative_to(ROOT).as_posix(), "sha256": file_hash(p), "bytes": p.stat().st_size} for p in sorted(set(generated + codes))]
        write_json(self.out / "completion_manifest.json", {"run_id": self.c["run_id"], "status": "complete",
            "utc": datetime.now(timezone.utc).isoformat(), "files": files, "input_protocol_sha256": file_hash(self.out / "protocol.json"),
            "P1_to_P6_executed": True, "algorithm_upgrade_proven": False, "clinical_effect_proven": False})
        package = self.out.parent / (self.c["run_id"] + ".zip")
        with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for entry in files:
                archive.write(ROOT / entry["path"], entry["path"])
            archive.write(self.out / "completion_manifest.json", (self.out / "completion_manifest.json").relative_to(ROOT).as_posix())
        self.verify_seal()
        self.logger.info("stage=P6 sealed=%s package=%s", len(files), package)

    def verify_seal(self) -> None:
        """Read-only integrity check; do not rewrite a completed receipt."""
        self.freeze()
        for stage in STAGES:
            self.verify_receipt(stage)
        manifest = read(self.out / "completion_manifest.json")
        package = self.out.parent / (self.c["run_id"] + ".zip")
        import hashlib
        with zipfile.ZipFile(package) as archive:
            expected = {e["path"] for e in manifest["files"]} | {(self.out / "completion_manifest.json").relative_to(ROOT).as_posix()}
            if set(archive.namelist()) != expected or archive.testzip() is not None:
                raise ValueError("Archive member list or CRC mismatch")
            for entry in manifest["files"]:
                if file_hash(ROOT / entry["path"]) != entry["sha256"] or hashlib.sha256(archive.read(entry["path"])).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Sealed artifact changed: {entry['path']}")

    def run(self) -> None:
        """Advance all authorized stages without routine user prompts."""
        self.freeze()
        if (self.out / "completion_manifest.json").exists():
            self.verify_seal()
            self.logger.info("completed_run=verified_read_only run_id=%s", self.c["run_id"])
            return
        for stage, action in [(s, getattr(self, s.lower())) for s in STAGES]:
            if (self.out / (stage + "_receipt.json")).exists():
                self.verify_receipt(stage)
                self.logger.info("stage=%s receipt=verified action=resume_next", stage)
                continue
            self.update_state()
            try:
                artifacts = action()
                self.save_receipt(stage, artifacts)
            except Exception as error:
                write_json(self.out / "last_failure.json", {"stage": stage, "error": repr(error), "utc": datetime.now(timezone.utc).isoformat()})
                self.update_state(failure=f"{stage}: {error}")
                raise
        self.seal()


def main() -> None:
    """Execute a frozen new cycle or verify a completed one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_source_repair_cycle.yaml")
    args = parser.parse_args()
    Cycle(args.config).run()


if __name__ == "__main__":
    main()
