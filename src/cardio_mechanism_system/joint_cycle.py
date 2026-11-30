"""One resumable, portable, finite cycle for the draft-aligned joint model."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import average_precision_score
import yaml

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_model import (
    JointOperator, JointResult, phenotype_boundary, sparse_components,
    sparse_graph_solve, validate_evidence_roles,
)
from cardio_mechanism_system.mechanism import delete_node, perturb_relations
from cardio_mechanism_system.mechanism_cohorts import paired_tissue_test, partial_spearman
from cardio_mechanism_system.program_repair import score_fixed_members
from cardio_mechanism_system.public_background import assert_pool_separation, empirical_upper_p
from cardio_mechanism_system.simplified import ClampedResult, current_paths, partition_potentials
from cardio_mechanism_system.statistics import benjamini_hochberg
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")
METHODS = ("C0_clamped_Leiden", "J1_joint_sparse", "J0_no_sparse", "J2_no_pathway", "N0_neutral")
PRIMARY = (METHODS[0], METHODS[1], METHODS[3])


def relative_hashes(root: Path, files: list[Path]) -> dict[str, str]:
    """Portable paths; no external absolute paths enter a completed manifest."""
    return {p.resolve().relative_to(root.resolve()).as_posix(): file_hash(p) for p in sorted(set(files))}


def verify_hashes(root: Path, hashes: dict[str, str]) -> None:
    """Fail closed on path escape, missing files, or changed bytes."""
    for name, sha in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_hash(path) != sha:
            raise ValueError("Registered artifact changed or unsafe path: " + name)


def finite_bh(values: pd.Series) -> np.ndarray:
    result = np.full(len(values), np.nan)
    valid = values.notna().to_numpy()
    if valid.any():
        result[valid] = benjamini_hochberg(values.loc[valid].to_numpy(float))
    return result


def ranking_metrics(genes: np.ndarray, labels: np.ndarray, scores: np.ndarray, top_k: list[int]) -> dict[str, Any]:
    """Full measured universe, deterministic NCBI ties, no disease-negative claim."""
    y = np.asarray(labels, bool)
    x = np.asarray(scores, float)
    if len(y) != len(genes) or x.shape != y.shape or not np.isfinite(x).all():
        raise ValueError("Invalid common-universe functional scores")
    order = np.lexsort((genes.astype(np.int64), -x))
    hits = np.flatnonzero(y[order]) + 1
    result: dict[str, Any] = {"measured_genes": len(y), "assay_hits": int(y.sum()),
        "hit_prevalence": float(y.mean()), "AP": float(average_precision_score(y, x)) if y.any() else None,
        "first_hit_rank": int(hits[0]) if len(hits) else None,
        "positive_scored_hits": int((y & (x > 0)).sum()), "positive_scored_genes": int((x > 0).sum())}
    for k in top_k:
        actual = min(k, len(y))
        n = int(y[order[:actual]].sum())
        result.update({f"top{k}_actual_k": actual, f"top{k}_hits": n,
                       f"recall_at_{k}": n / int(y.sum()) if y.any() else None})
    return result


class JointCycle:
    """Stage receipts preserve partial work; a sealed run only verifies."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root = root.resolve()
        self.config_path = config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        if self.c["schema_version"] != 1:
            raise ValueError("Expected joint configuration schema 1")
        self.out, self.proc = [self.root / self.c[key] for key in ("output", "processed")]
        for folder in (self.out, self.proc):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("Output paths must remain in workspace outside data/raw")
            folder.mkdir(parents=True, exist_ok=True)
        self.b = yaml.safe_load((self.root / self.c["baseline_config"]).read_text(encoding="utf-8"))
        self.graph_dir = self.root / self.b["graph_dir"]
        self.nodes = pd.read_parquet(self.graph_dir / "node_map.parquet")
        if self.nodes.node_index.tolist() != list(range(len(self.nodes))):
            raise ValueError("Canonical node index order required")
        self.graph = {r: load_npz(self.graph_dir / f"A_{r}.npz").tocsr() for r in RELATIONS}
        self.genes = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        self.hpos = self.nodes.loc[self.nodes.node_type.eq("phenotype"), "node_index"].to_numpy(int)
        self.penalized = self.nodes.node_type.isin(["gene", "pathway"]).to_numpy()
        self.ontology = pd.read_parquet(self.root / self.c["ontology_edges"])
        self.pools = {q["name"]: pd.read_parquet(self.root / self.c["pool_dir"] / (q["name"] + ".parquet"))
                      for q in self.c["queries"]}
        self.operators: dict[str, JointOperator] = {}
        self.thresholds: dict[tuple[str, str], float] = {}
        self.profile_seeds: dict[str, np.ndarray] = {}
        self.input_audits: list[pd.DataFrame] = []
        self.boundary_cache: dict[tuple[tuple[str, float], ...], tuple[np.ndarray, np.ndarray]] = {}

    def save(self, name: str, table: pd.DataFrame) -> Path:
        path = self.proc / (name + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        return path

    def done(self, stage: str) -> bool:
        path = self.out / (stage + "_complete.json")
        if not path.exists():
            return False
        receipt = json.loads(path.read_text(encoding="utf-8"))
        verify_hashes(self.root, receipt["outputs"])
        return True

    def complete(self, stage: str, files: list[Path], **details: Any) -> None:
        write_json(self.out / (stage + "_complete.json"), {
            "status": "complete", "outputs": relative_hashes(self.root, files), **details})
        LOGGER.info("stage_complete stage=%s files=%d", stage, len(files))

    def boundary(self, hpos: list[str], weights: list[float], label: str) -> np.ndarray:
        key = tuple((str(h), float(w)) for h, w in zip(hpos, weights, strict=True))
        if key in self.boundary_cache:
            indices, values = self.boundary_cache[key]
            vector = np.zeros(len(self.nodes))
            vector[indices] = values
            return vector
        records = [{"hpo_id": h, "weight": w, "source": "frozen_public_research_scenario_or_matched_pool"}
                   for h, w in zip(hpos, weights, strict=True)]
        vector, audit, counts = phenotype_boundary(records, self.nodes, self.ontology)
        audit["profile"] = label
        self.input_audits.append(audit)
        if counts["unresolved_count"] or vector.sum() <= 0:
            self.save("rejected_input_audit", pd.concat(self.input_audits, ignore_index=True))
            raise ValueError("Invalid research input; inspect rejected_input_audit: " + label)
        indices = np.flatnonzero(vector)
        self.boundary_cache[key] = (indices, vector[indices].copy())
        return vector

    def graph_variant(self, method: str, graph: dict[str, csr_matrix] | None = None) -> dict[str, csr_matrix]:
        original = self.graph if graph is None else graph
        if method != "J2_no_pathway":
            return original
        return {key: csr_matrix(value.shape) if key in {"gene_pathway", "pathway_gene", "pathway_pathway"}
                else value for key, value in original.items()}

    def operator(self, method: str) -> JointOperator:
        key = "no_pathway" if method == "J2_no_pathway" else "original"
        if key not in self.operators:
            self.operators[key] = JointOperator.from_relations(self.graph_variant(method), self.b["relation_budget"])
        return self.operators[key]

    def penalty(self, query: str, method: str, factor: float | None = None) -> np.ndarray:
        if method in {"C0_clamped_Leiden", "J0_no_sparse"}:
            return np.zeros(len(self.nodes))
        key = "J2_no_pathway" if method == "J2_no_pathway" else "J1_joint_sparse"
        return self.penalized.astype(float) * self.thresholds[(query, key)] * (
            self.c["sparse"]["primary_factor"] if factor is None else factor)

    def solve(self, operator: JointOperator, seeds: np.ndarray, penalty: np.ndarray) -> JointResult:
        return sparse_graph_solve(operator, seeds, penalty, **self.c["solver"])

    def readout(self, result: JointResult, method: str, graph: dict[str, csr_matrix] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        relations = self.graph_variant(method, graph)
        if method == "C0_clamped_Leiden":
            modules = partition_potentials(result.scores, relations, self.nodes, self.b["modules"], seed=self.c["seed"])
            modules["module_statistic"] = [float(result.scores[self.nodes.loc[self.nodes.node_id.isin(g) & self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)].sum()
                                                  / np.sqrt(len(g))) for g in modules.gene_ids]
            modules["eligible"] = True
            modules["reason"] = "eligible_top300_top80_Leiden_baseline"
            return modules, modules.copy()
        molecular = relations["gene_gene"] + relations["gene_pathway"] + relations["pathway_gene"] + relations["pathway_pathway"]
        return sparse_components(result.scores, molecular, self.nodes, **self.c["modules"])

    def stage_prepare(self) -> None:
        if self.done("prepare"):
            return
        for name, pool in self.pools.items():
            cal = pool.loc[pool.role.eq("calibration")]
            eva = pool.loc[pool.role.eq("evaluation")]
            if len(cal) != self.c["sparse"]["calibration_draws"] or len(eva) != self.c["nulls"]["draws"]:
                raise ValueError("Unexpected fixed matched pool size: " + name)
            assert_pool_separation([list(x) for x in cal.hpo_ids], [list(x) for x in eva.hpo_ids])
        calibration = {h for p in self.pools.values() for xs in p.loc[p.role.eq("calibration"), "hpo_ids"] for h in xs}
        evaluation = {h for p in self.pools.values() for xs in p.loc[p.role.eq("evaluation"), "hpo_ids"] for h in xs}
        actual = {h for q in self.c["queries"] for h in q["hpo_ids"]}
        if calibration & evaluation or actual & (calibration | evaluation):
            raise ValueError("Observed/calibration/evaluation HPO leakage")
        files = [self.config_path, self.root / self.c["plan"], self.root / self.c["baseline_config"],
                 self.root / self.c["ontology_edges"], self.graph_dir / "node_map.parquet"]
        files += [self.graph_dir / f"A_{r}.npz" for r in RELATIONS]
        files += [self.root / self.c["pool_dir"] / (q["name"] + ".parquet") for q in self.c["queries"]]
        files += [self.root / p for p in ["src/cardio_mechanism_system/joint_model.py", "src/cardio_mechanism_system/joint_cycle.py",
                    "scripts/run_cardio_joint_cycle.py", "src/cardio_mechanism_system/mechanism.py", "src/cardio_mechanism_system/simplified.py",
                    "src/phenotype_network_v0/graph/graph_builder.py"]]
        files += [self.root / "src/cardio_mechanism_system" / (name + ".py") for name in
                  ["io", "program_repair", "mechanism_cohorts", "public_background", "statistics", "trait_cells"]]
        files += [self.root / self.c["historical_rankings"], self.root / self.c["candidate_catalog"],
                  self.root / self.c["cohort_config"], self.root / "tests/cardio_system/test_joint_model.py"]
        protocol = self.out / "scientific_protocol.json"
        write_json(protocol, {"created_utc": datetime.now(timezone.utc).isoformat(), "inputs": relative_hashes(self.root, files),
            "config": self.c, "runtime": runtime_versions(), "external_outcomes_used_for_selection": False,
            "null_matching": "historical_degree_matched_approximation_not_perfect_exchangeability",
            "clinical_scenarios_are_real_patients": False, "blind_external_validation": False})
        audits = []
        for q in self.c["queries"]:
            self.boundary(q["hpo_ids"], q["weights"], q["name"])
            for row in self.pools[q["name"]].itertuples():
                self.boundary(list(row.hpo_ids), list(row.weights), f"{q['name']}|{row.role}|{row.draw}")
            audits.append({"query": q["name"], "input_count": len(self.pools[q["name"]]),
                           "output_count": len(self.pools[q["name"]]), "removed_count": 0, "unresolved_count": 0})
        self.complete("prepare", [protocol, self.save("input_audit", pd.concat(self.input_audits, ignore_index=True)),
                       self.save("pool_counts", pd.DataFrame(audits))])

    def calibrate_scale(self, operator: JointOperator, query: str) -> tuple[float, list[dict[str, Any]]]:
        pool = self.pools[query].loc[lambda x: x.role.eq("calibration")]
        rows = []
        batch = self.c["nulls"]["batch_size"]
        for start in range(0, len(pool), batch):
            part = pool.iloc[start:start + batch]
            seeds = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights), "calibration") for r in part.itertuples()])
            result = self.solve(operator, seeds, np.zeros(len(self.nodes)))
            for j, row in enumerate(part.itertuples()):
                values = result.scores[self.genes, j]
                positive = values[values > 0]
                quantile = float(np.quantile(positive, self.c["sparse"]["positive_gene_quantile"])) if len(positive) else 0.
                rows.append({"draw": int(row.draw), "positive_genes": len(positive), "quantile": quantile})
        scale = float(np.median([r["quantile"] for r in rows]))
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError("No usable unlabeled calibration scale")
        return scale, rows

    def stage_calibrate(self) -> None:
        if not self.done("calibrate"):
            rows, scales = [], []
            for q in self.c["queries"]:
                for method in ("J1_joint_sparse", "J2_no_pathway"):
                    scale, detail = self.calibrate_scale(self.operator(method), q["name"])
                    rows.extend({**r, "query": q["name"], "method": method} for r in detail)
                    scales.append({"query": q["name"], "method": method, "scale": scale,
                                   "tau": scale * self.c["sparse"]["primary_factor"], "label_inputs": 0})
                    LOGGER.info("calibrated query=%s method=%s tau=%.6g", q["name"], method, scales[-1]["tau"])
            self.complete("calibrate", [self.save("calibration_draws", pd.DataFrame(rows)), self.save("thresholds", pd.DataFrame(scales))])
        table = pd.read_parquet(self.proc / "thresholds.parquet")
        self.thresholds = {(r.query, r.method): float(r.scale) for r in table.itertuples()}

    def stage_candidates(self) -> None:
        for q in self.c["queries"]:
            self.profile_seeds[q["name"]] = self.boundary(q["hpo_ids"], q["weights"], q["name"])
        if self.done("candidates"):
            return
        paths, rows, components, diagnostics, checks, sensitivity = [], [], [], [], [], []
        for q in self.c["queries"]:
            query = q["name"]
            baseline = None
            for method in METHODS:
                seeds = self.profile_seeds[query]
                if method == "N0_neutral":
                    seeds = np.zeros(len(self.nodes)); seeds[self.hpos] = 1. / len(self.hpos)
                result = self.solve(self.operator(method), seeds, self.penalty(query, method))
                modules, audit = self.readout(result, method)
                modules["query"], modules["method"] = query, method
                modules["module_key"] = query + "|" + method + "|" + modules.module_id
                audit["query"], audit["method"] = query, method
                rows.append(modules); components.append(audit)
                diagnostics.append({"query": query, "method": method, **result.diagnostics,
                                    "active_genes": int((result.scores[self.genes] > 0).sum()), "modules": len(modules),
                                    "all_molecular_components": len(audit)})
                paths.append(self.save(f"potentials/{query}/{method}", pd.DataFrame({"node_index": self.nodes.node_index,
                    "score": result.scores, "trajectory_support": result.trajectory_support})))
                if method == METHODS[0]:
                    baseline = result.scores
                    historical = pd.read_parquet(self.root / self.c["historical_rankings"])
                    old = historical.loc[historical["query"].eq(query)].set_index("gene_id").N0_original
                    expected = self.nodes.iloc[self.genes].node_id.map(old).to_numpy(float)
                    err = float(np.max(np.abs(expected - result.scores[self.genes])))
                    if not np.isfinite(err) or err > 1e-9:
                        raise ValueError("Historical baseline reproduction failed")
                    checks.append({"query": query, "check": "historical_clamped_scores", "maximum_error": err})
                if method == "J0_no_sparse":
                    err = float(np.max(np.abs(baseline - result.scores)))
                    checks.append({"query": query, "check": "zero_sparse_same_propagation", "maximum_error": err})
                    if err > 1e-12:
                        raise ValueError("Zero-penalty ablation equivalence failed")
            for factor in self.c["sparse"]["sensitivity_factors"]:
                result = self.solve(self.operator("J1_joint_sparse"), self.profile_seeds[query], self.penalty(query, "J1_joint_sparse", factor))
                modules, audit = self.readout(result, "J1_joint_sparse")
                sensitivity.append({"query": query, "factor": factor, "active_genes": int((result.scores[self.genes] > 0).sum()),
                                    "eligible_modules": len(modules), "all_components": len(audit), "parameter_selected_from_outcomes": False})
                paths.append(self.save(f"sensitivity/{query}_{factor}", pd.DataFrame({"node_index": self.nodes.node_index, "score": result.scores})))
            LOGGER.info("candidates_frozen query=%s", query)
        paths += [self.save("base_modules", pd.concat(rows, ignore_index=True)), self.save("component_audit", pd.concat(components, ignore_index=True)),
                  self.save("solver_diagnostics", pd.DataFrame(diagnostics)), self.save("baseline_checks", pd.DataFrame(checks)),
                  self.save("sparse_sensitivity", pd.DataFrame(sensitivity))]
        self.complete("candidates", paths, ranking_and_members_frozen_before_outcomes=True)

    def stage_nulls(self) -> None:
        if self.done("nulls"):
            return
        files, frames = [], []
        for q in self.c["queries"]:
            query = q["name"]
            pool = self.pools[query].loc[lambda x: x.role.eq("evaluation")].reset_index(drop=True)
            batch = self.c["nulls"]["batch_size"]
            for start in range(0, len(pool), batch):
                name = f"null_batches/{query}_{start:03d}"
                path = self.proc / (name + ".parquet")
                if path.exists():
                    table = pd.read_parquet(path)
                else:
                    part = pool.iloc[start:start + batch]
                    seeds = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights), "evaluation") for r in part.itertuples()])
                    records = []
                    for method in PRIMARY:
                        result = self.solve(self.operator(method), seeds, self.penalty(query, method))
                        for j, row in enumerate(part.itertuples()):
                            one = JointResult(result.scores[:, j], result.trajectory_support[:, j], result.diagnostics)
                            modules, _ = self.readout(one, method)
                            records.append({"query": query, "method": method, "draw": int(row.draw),
                                "maximum_statistic": float(modules.module_statistic.max()) if len(modules) else 0.,
                                "modules": len(modules), "residual": result.diagnostics["fixed_point_max_residual"]})
                    table = pd.DataFrame(records)
                    self.save(name, table)
                files.append(path); frames.append(table)
                if start % 32 == 0:
                    LOGGER.info("matched_null query=%s completed=%d/%d", query, min(start + batch, len(pool)), len(pool))
        nulls = pd.concat(frames, ignore_index=True)
        base = pd.read_parquet(self.proc / "base_modules.parquet")
        tests, registries = [], []
        for query in [q["name"] for q in self.c["queries"]]:
            for method in PRIMARY:
                draws = nulls.loc[nulls["query"].eq(query) & nulls.method.eq(method), "maximum_statistic"].to_numpy(float)
                if len(draws) != self.c["nulls"]["draws"]:
                    raise ValueError("Incomplete matched null family")
                modules = base.loc[base["query"].eq(query) & base.method.eq(method)].copy()
                observed = float(modules.module_statistic.max()) if len(modules) else 0.
                tests.append({"query": query, "method": method, "module_count": len(modules),
                              "observed_max_statistic": observed, "p_value": empirical_upper_p(observed, draws), "null_draws": len(draws)})
                modules["selection_adjusted_p"] = [empirical_upper_p(float(s), draws) for s in modules.module_statistic]
                registries.append(modules)
        test = pd.DataFrame(tests)
        test["q_value"] = benjamini_hochberg(test.p_value)
        registry = pd.concat(registries, ignore_index=True)
        registry["module_q"] = benjamini_hochberg(registry.selection_adjusted_p.to_numpy(float))
        registry = registry.merge(test[["query", "method", "q_value"]].rename(columns={"q_value": "profile_q"}), on=["query", "method"], validate="many_to_one")
        registry["passes_phenotype_gate"] = registry.module_q.le(.05) & registry.profile_q.le(.05)
        files += [self.save("matched_nulls", nulls), self.save("phenotype_tests", test), self.save("tested_modules", registry)]
        self.complete("nulls", files, main_hypotheses=len(test), complete_selection_nulls=len(nulls))

    def stage_stability(self) -> None:
        if self.done("stability"):
            return
        base = pd.read_parquet(self.proc / "tested_modules.parquet")
        settings = self.c["stability"]
        records, component_records = [], []
        for mode_number, mode in enumerate(["edge_noise", "network_subsample"]):
            for run in range(settings["runs_per_mode"]):
                name = f"stability_trials/{mode}_{run:02d}"
                path = self.proc / (name + ".parquet")
                if path.exists():
                    records.extend(pd.read_parquet(path).to_dict("records"))
                    continue
                rng = np.random.default_rng(self.c["seed"] + mode_number * 1000 + run)
                graph = perturb_relations(self.graph, rng, mode=mode, drop_fraction=settings["drop_fraction"], noise_sigma=settings["edge_noise_sigma"])
                trial_records = []
                for method in PRIMARY:
                    op = JointOperator.from_relations(self.graph_variant(method, graph), self.b["relation_budget"])
                    for q in self.c["queries"]:
                        query = q["name"]
                        penalty = np.zeros(len(self.nodes))
                        if method != PRIMARY[0]:
                            scale, _ = self.calibrate_scale(op, query)
                            penalty = self.penalized * scale * self.c["sparse"]["primary_factor"]
                        result = self.solve(op, self.profile_seeds[query], penalty)
                        found, _ = self.readout(result, method, graph)
                        choices = [set(g) for g in found.gene_ids]
                        for row in base.loc[base["query"].eq(query) & base.method.eq(method)].itertuples():
                            genes = set(row.gene_ids)
                            overlaps = [len(genes & g) / len(genes | g) for g in choices]
                            best = int(np.argmax(overlaps)) if overlaps else None
                            trial_records.append({"module_key": row.module_key, "query": query, "method": method,
                                "mode": mode, "run": run, "jaccard": overlaps[best] if best is not None else 0.,
                                "matched_gene_ids": sorted(choices[best], key=int) if best is not None else []})
                part = pd.DataFrame(trial_records, columns=["module_key", "query", "method", "mode", "run", "jaccard", "matched_gene_ids"])
                self.save(name, part)
                records.extend(trial_records)
                LOGGER.info("stability mode=%s run=%d/%d", mode, run + 1, settings["runs_per_mode"])
        trials = pd.DataFrame(records, columns=["module_key", "query", "method", "mode", "run", "jaccard", "matched_gene_ids"])
        summary = []
        for row in base.to_dict("records"):
            subset = trials.loc[trials.module_key.eq(row["module_key"])]
            core = set(row["gene_ids"])
            passed = True
            for mode in ["edge_noise", "network_subsample"]:
                group = subset.loc[subset["mode"].eq(mode)]
                mean = float(group.jaccard.mean()) if len(group) else 0.
                row[mode + "_mean_jaccard"] = mean
                retained = {g for g in row["gene_ids"] if len(group) and sum(g in set(x) for x in group.matched_gene_ids) / len(group) >= settings["core_frequency"]}
                core &= retained
                passed &= len(group) == settings["runs_per_mode"] and mean >= settings["minimum_mean_jaccard"]
            row["stable_core_genes"] = sorted(core, key=int)
            row["passes_stability_gate"] = bool(passed and len(core) >= self.c["modules"]["minimum_genes"])
            row["passes_both_gates"] = bool(row["passes_stability_gate"] and row["passes_phenotype_gate"])
            summary.append(row)
        columns = list(base.columns) + ["edge_noise_mean_jaccard", "network_subsample_mean_jaccard", "stable_core_genes", "passes_stability_gate", "passes_both_gates"]
        files = list((self.proc / "stability_trials").glob("*.parquet"))
        files += [self.save("stability_matches", trials), self.save("module_registry", pd.DataFrame(summary, columns=columns))]
        # A multi-HPO deletion tests dependence, not invariance to changing the question.
        dropout = []
        for q in self.c["queries"]:
            for hpo in q["hpo_ids"]:
                seed = self.profile_seeds[q["name"]].copy()
                index = self.nodes.index[self.nodes.node_id.eq(hpo)][0]
                seed[index] = 0.
                if seed.sum() <= 0:
                    dropout.append({"query": q["name"], "removed_hpo": hpo, "status": "not_evaluable_single_HPO", "remaining_HPOs": 0})
                else:
                    result = self.solve(self.operator("J1_joint_sparse"), seed, self.penalty(q["name"], "J1_joint_sparse"))
                    found, _ = self.readout(result, "J1_joint_sparse")
                    dropout.append({"query": q["name"], "removed_hpo": hpo, "status": "dependence_not_stability_gate", "remaining_HPOs": int((seed > 0).sum()), "modules": len(found)})
        files.append(self.save("phenotype_dropout", pd.DataFrame(dropout)))
        self.complete("stability", files, biological_validation=False)

    def load_result(self, query: str, method: str) -> JointResult:
        frame = pd.read_parquet(self.proc / f"potentials/{query}/{method}.parquet")
        return JointResult(frame.score.to_numpy(float), frame.trajectory_support.to_numpy(float), {"continuation": self.c["solver"]["continuation"]})

    def stage_explain(self) -> None:
        if self.done("explain"):
            return
        base = pd.read_parquet(self.proc / "module_registry.parquet")
        deletions, cards, paths, path_audits, joint_rows, weight_rows = [], [], [], [], [], []
        for q in self.c["queries"]:
            query = q["name"]
            for method in PRIMARY:
                result = self.load_result(query, method)
                op = self.operator(method)
                modules = base.loc[base["query"].eq(query) & base.method.eq(method)]
                members = {str(g) for gs in modules.gene_ids for g in gs}
                eligible = self.nodes.loc[self.nodes.node_id.isin(members) & self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
                order = sorted(eligible, key=lambda i: (-result.trajectory_support[i], int(i)))[:self.c["contribution"]["nodes_per_query_method"]]
                for index in order:
                    gene = str(self.nodes.iloc[index].node_id)
                    related = modules.loc[modules.gene_ids.map(lambda gs: gene in gs)]
                    targets = sorted({int(i) for xs in related.node_indices for i in xs if int(i) != index and self.nodes.iloc[int(i)].node_type == "gene"})
                    graph = delete_node(self.graph_variant(method), int(index))
                    changed_op = JointOperator.from_relations(graph, self.b["relation_budget"])
                    changed = self.solve(changed_op, self.profile_seeds[query], self.penalty(query, method))
                    original_mass = float(result.scores[targets].sum())
                    new_mass = float(changed.scores[targets].sum())
                    row = {"query": query, "method": method, "gene_id": gene,
                           "score": float(result.scores[index]), "trajectory_support": float(result.trajectory_support[index]),
                           "weighted_degree": float(op.degrees[index]), "other_module_genes": len(targets),
                           "original_other_mass": original_mass, "deleted_other_mass": new_mass,
                           "other_mass_relative_change": (new_mass - original_mass) / original_mass if original_mass > 0 else None,
                           "recomputed_graph_normalization": True, "threshold_refit_after_deletion": False,
                           "biological_causal_claim": False}
                    deletions.append(row)
                    cards.append({**row, "module_keys": related.module_key.tolist(),
                                  "passes_any_both_gates": bool(related.passes_both_gates.any()),
                                  "path_scope": "real_undirected_knowledge_support_not_regulatory_direction"})
                targets = [str(self.nodes.iloc[i].node_id) for i in order]
                wrapped = ClampedResult(result.scores, result.trajectory_support, op.affinity, op.kernel, {"continuation": self.c["solver"]["continuation"]})
                found, audit = current_paths(wrapped, self.nodes, self.profile_seeds[query], targets,
                                             maximum_edges=self.c["contribution"]["maximum_path_edges"])
                found["query"], found["method"] = query, method
                found["scope"] = "real_joint_model_conductance_support_not_biological_direction_or_causality"
                audit["query"], audit["method"] = query, method
                for r in found.itertuples():
                    if any(op.affinity[a, b] <= 0 for a, b in zip(r.node_indices, r.node_indices[1:])):
                        raise ValueError("Explanation edge not in model graph")
                paths.append(found); path_audits.append(audit)
        # Joint-versus-additive comparisons exclude clamped phenotype coordinates.
        free_molecular = self.penalized
        for method in PRIMARY:
            a, b, joint = [self.load_result(q, method).scores for q in ["lipid", "inflammation", "lipid_inflammation"]]
            expected = .5 * a + .5 * b
            delta = joint - expected
            joint_rows.append({"method": method, "molecular_l1_difference": float(np.abs(delta[free_molecular]).sum()),
                               "additive_molecular_mass": float(expected[free_molecular].sum()),
                               "joint_molecular_mass": float(joint[free_molecular].sum()),
                               "biological_synergy_demonstrated": False,
                               "different_anchor_sets_also_change_linear_boundary_problem": True})
        for lipid_weight in [.25, .75]:
            seed = self.boundary(["HP:0003141", "HP:0011227"], [lipid_weight, 1 - lipid_weight], "joint_weight_sensitivity")
            result = self.solve(self.operator("J1_joint_sparse"), seed, self.penalty("lipid_inflammation", "J1_joint_sparse"))
            found, _ = self.readout(result, "J1_joint_sparse")
            weight_rows.append({"lipid_weight": lipid_weight, "inflammation_weight": 1-lipid_weight,
                                "eligible_modules": len(found), "active_genes": int((result.scores[self.genes] > 0).sum()),
                                "clinical_calibration": False})
        files = [self.save("node_contributions", pd.DataFrame(deletions)), self.save("node_cards", pd.DataFrame(cards)),
                 self.save("explanation_paths", pd.concat(paths, ignore_index=True)),
                 self.save("explanation_path_audit", pd.concat(path_audits, ignore_index=True)),
                 self.save("joint_vs_additive", pd.DataFrame(joint_rows)), self.save("joint_weight_sensitivity", pd.DataFrame(weight_rows))]
        self.complete("explain", files, fixed_trajectory_steps=self.c["solver"]["trajectory_steps"])

    def stage_evaluate(self) -> None:
        if self.done("evaluate"):
            return
        # Freeze scientific outputs and validation input bytes before reading labels.
        config = json.loads((self.root / self.c["cohort_config"]).read_text(encoding="utf-8"))
        source_files = [self.root / self.c["functional_data"] / (a + "_measured.parquet") for a in self.c["evaluation"]["assays"]]
        source_files += [self.root / self.c["perturbation_data"] / "endothelial_perturbation_universe.parquet"]
        source_files += list((self.root / config["cohort_data"] / "cohort").glob("*.parquet"))
        source_files += [self.root / config["public_cohort_data"] / "mesa_expression_by_gene.parquet",
                         self.root / config["pilot_data"] / "folds.parquet"]
        protocol = self.out / "evaluation_protocol.json"
        if not protocol.exists():
            write_json(protocol, {"inputs": relative_hashes(self.root, source_files),
                "frozen_candidates": relative_hashes(self.root, [self.out / "candidates_complete.json", self.out / "explain_complete.json"]),
                "all_outcomes_previously_exposed": True, "new_blind_validation": False,
                "outcomes_used_in_model_fitting": False})
        else:
            record = json.loads(protocol.read_text(encoding="utf-8"))
            verify_hashes(self.root, record["inputs"]); verify_hashes(self.root, record["frozen_candidates"])
        metrics, audit_rows, enrichment, differences = [], [], [], []
        rank_cache = {(q, m): self.load_result(q, m).scores[self.genes] for q in self.c["evaluation"]["queries"] for m in METHODS}
        ids = self.nodes.iloc[self.genes].node_id.astype(str).to_numpy()
        modules = pd.read_parquet(self.proc / "module_registry.parquet")
        all_sources = []
        for assay in self.c["evaluation"]["assays"]:
            table = pd.read_parquet(self.root / self.c["functional_data"] / (assay + "_measured.parquet"))
            all_sources.append((assay, table, table.eligible_assay & table.gene_id.notna()))
        table = pd.read_parquet(self.root / self.c["perturbation_data"] / "endothelial_perturbation_universe.parquet")
        table["assay_hit"] = table.transcriptome_effect_FDR.le(.05)
        all_sources.append(("endothelial_transcriptome_response", table,
                            table.gene_id.notna() & ~table.gene_id.duplicated(keep=False) & table.transcriptome_effect_FDR.notna()))
        for assay, table, eligible in all_sources:
            include = eligible & table.gene_id.astype(str).isin(ids)
            audit = table[["gene_id"]].copy()
            audit["assay"], audit["included"] = assay, include
            audit["reason"] = np.where(include, "included_full_measured_universe", np.where(~eligible, "source_contract_exclusion", "outside_graph"))
            audit_rows.append(audit)
            target = table.loc[include, ["gene_id", "assay_hit"]].copy()
            target["gene_id"] = target.gene_id.astype(str)
            if target.gene_id.duplicated().any():
                raise ValueError("Duplicate measured canonical gene")
            for query in self.c["evaluation"]["queries"]:
                scores_for_bootstrap = {}
                for method in METHODS:
                    score = target.gene_id.map(pd.Series(rank_cache[(query, method)], index=ids)).to_numpy(float)
                    if method in PRIMARY:
                        scores_for_bootstrap[method] = score
                    metrics.append({"query": query, "method": method, "assay": assay,
                                    **ranking_metrics(target.gene_id.to_numpy(), target.assay_hit.to_numpy(), score, self.c["evaluation"]["top_k"]),
                                    "disease_negative_labels": False, "new_blind_validation": False})
                difference = paired_ap_bootstrap(target.assay_hit.to_numpy(int), scores_for_bootstrap,
                    seed=self.c["seed"], draws=self.c["evaluation"]["bootstrap_draws"], baseline=PRIMARY[0])
                difference["query"], difference["assay"] = query, assay
                differences.append(difference)
            universe, hits = set(target.gene_id), set(target.loc[target.assay_hit, "gene_id"])
            for row in modules.itertuples():
                genes = set(row.gene_ids) & universe
                enough = len(genes) >= 5 and len(genes) / len(row.gene_ids) >= .5
                enrichment.append({"module_key": row.module_key, "assay": assay, "measured_module_genes": len(genes),
                    "module_genes": len(row.gene_ids), "hits": len(genes & hits), "assay_hits": len(hits), "assay_universe": len(universe),
                    "p_value": float(hypergeom.sf(len(genes & hits)-1, len(universe), len(hits), len(genes))) if enough else None,
                    "status": "evaluable" if enough else "insufficient_measured_coverage", "new_independent_validation": False})
        enrichment_table = pd.DataFrame(enrichment)
        if len(enrichment_table):
            enrichment_table["q_value"] = finite_bh(enrichment_table.p_value)
        files = [protocol, self.save("functional_metrics", pd.DataFrame(metrics)), self.save("functional_audit", pd.concat(audit_rows, ignore_index=True)),
                 self.save("module_functional_support", enrichment_table), self.save("functional_paired_differences", pd.concat(differences, ignore_index=True))]
        files += self.evaluate_cohorts(config, modules)
        ledger = pd.DataFrame([dict(source_id=source, role="development_functional_or_association_review",
            used_in_graph=source == "Reactome", used_in_calibration=False, used_in_selection=False,
            previously_exposed=True, endpoint_matched=source in self.c["evaluation"]["assays"],
            complete_measured_universe=source in self.c["evaluation"]["assays"], source_isolated=False)
            for source in [*self.c["evaluation"]["assays"], "endothelial_transcriptome_response", "PESA", "MESA", "GSE43292", "Reactome"]])
        files.append(self.save("validation_role_ledger", validate_evidence_roles(ledger)))
        self.complete("evaluate", files, approved_new_independent_validation=0, clinical_validation=False)

    def evaluate_cohorts(self, config: dict[str, Any], modules: pd.DataFrame) -> list[Path]:
        """Fixed members, original patient splits and adjustments, no classifier fitting."""
        unique = modules.copy()
        unique["signature"] = unique.gene_ids.map(lambda gs: "|".join(sorted(gs, key=int)))
        alias = unique[["module_key", "signature"]].copy()
        unique = unique.drop_duplicates("signature")
        membership = pd.DataFrame([{"module_key": r.module_key, "gene_id": str(g)} for r in unique.itertuples() for g in r.gene_ids],
                                  columns=["module_key", "gene_id"])
        files = [self.save("cohort_module_aliases", alias), self.save("fixed_membership", membership)]
        estimates, coverage, all_scores = [], [], []
        store = self.root / config["cohort_data"] / "cohort"
        folds = pd.read_parquet(self.root / config["pilot_data"] / "folds.parquet")
        train_ids = folds.loc[folds.fold.ne(0), "sample_id"].tolist()
        for cohort, path, prefix in [("PESA", store / "pesa_expression_by_gene.parquet", "pesa"),
            ("MESA", self.root / config["public_cohort_data"] / "mesa_expression_by_gene.parquet", "mesa"),
            ("GSE43292", store / "tissue_expression_by_gene.parquet", "tissue")]:
            expression = pd.read_parquet(path)
            expression["gene_id"] = expression.gene_id.astype(str)
            scores, audit = score_fixed_members(expression, membership, train_samples=train_ids if cohort == "PESA" else None)
            scores["cohort_id"] = cohort; audit["cohort_id"] = cohort
            coverage.append(audit); all_scores.append(scores)
            if cohort == "GSE43292":
                samples = pd.read_parquet(store / "tissue_samples.parquet")
                for key, group in scores.groupby("module_key"):
                    result, _ = paired_tissue_test(group, samples)
                    estimates.append({"cohort_id": cohort, "module_key": key, "endpoint_id": "plaque_vs_adjacent_early_lesion",
                                      "analysis_role": "paired_tissue_exposed", **result})
            else:
                covariates = pd.read_parquet(store / (prefix + "_covariates.parquet"))
                outcomes = pd.read_parquet(store / (prefix + "_outcomes.parquet"))
                for endpoint, values in outcomes.groupby("endpoint_id"):
                    samples = covariates.merge(values[["sample_id", "value"]], on="sample_id", validate="one_to_one")
                    if cohort == "PESA":
                        samples = samples.merge(folds, on="sample_id", validate="one_to_one")
                        roles = [("development_folds", samples.loc[samples.fold.ne(0)]),
                                 ("previously_exposed_fold0", samples.loc[samples.fold.eq(0)])]
                        numeric, categorical = ["age"], ["sex"]
                    else:
                        roles = [("descriptive_timing_not_verified", samples)]
                        numeric, categorical = ["age_numeric", "bcell_numeric", "tcell_numeric", "nkcell_numeric", "neutro_numeric"], ["racegendersite"]
                    for role, sample in roles:
                        for key, group in scores.groupby("module_key"):
                            joined = group.merge(sample, on="sample_id", validate="one_to_one")
                            complete = joined[["score", "value", *numeric, *categorical]].notna().all(axis=1)
                            data = joined.loc[complete]
                            design = pd.concat([data[numeric].rank(), pd.get_dummies(data[categorical].astype(str), drop_first=True, dtype=float)], axis=1)
                            estimate = partial_spearman(data.score.to_numpy(float), data.value.to_numpy(float), design.to_numpy(float))
                            if estimate["n"] < 20:
                                estimate.update(effect=None, p_value=None, status="insufficient_people")
                            estimates.append({"cohort_id": cohort, "module_key": key, "endpoint_id": endpoint, "analysis_role": role,
                                              "n_input": len(joined), "n_missing": int((~complete).sum()), **estimate})
            LOGGER.info("cohort_review cohort=%s unique_modules=%d", cohort, scores.module_key.nunique())
        tests = pd.DataFrame(estimates)
        if len(tests):
            tests["q_value"] = finite_bh(tests.p_value)
            tests["new_independent_validation"] = False
        files += [self.save("cohort_associations", tests), self.save("cohort_coverage_audit", pd.concat(coverage, ignore_index=True)),
                  self.save("cohort_scores", pd.concat(all_scores, ignore_index=True))]
        return files

    def stage_report(self) -> None:
        if self.done("report"):
            return
        metrics = pd.read_parquet(self.proc / "functional_metrics.parquet")
        modules = pd.read_parquet(self.proc / "module_registry.parquet")
        diagnostics = pd.read_parquet(self.proc / "solver_diagnostics.parquet")
        tests = pd.read_parquet(self.proc / "phenotype_tests.parquet")
        cohort = pd.read_parquet(self.proc / "cohort_associations.parquet")
        summary = {"software_cycle": "implemented_and_executed", "nodes": len(self.nodes), "genes": len(self.genes),
                   "main_HPO_tests": len(tests), "HPO_q_pass": int(tests.q_value.le(.05).sum()),
                   "stable_modules": int(modules.passes_stability_gate.sum()), "both_gate_modules": int(modules.passes_both_gates.sum()),
                   "new_independent_validation": 0, "clinical_validation": 0,
                   "maximum_fixed_point_residual": float(diagnostics.fixed_point_max_residual.max()),
                   "default_algorithm_promoted": False}
        write_json(self.out / "scientific_summary.json", summary)
        lines = ["# 表型约束与模块共同求解版本实际结果", "", "本轮完成独立算法实现与固定公开数据比较。是否提升以以下实际结果判断，未自动替换旧默认算法。", "",
                 "## 核心科研结果", "", f"主检验{len(tests)}项，q≤0.05为{summary['HPO_q_pass']}项；结构稳定模块{summary['stable_modules']}条；同时通过表型与结构门槛{summary['both_gate_modules']}条。",
                 "新增独立验证0，临床验证0。既有功能及队列材料均为已暴露开发复核。", "",
                 "| 查询 | 方法 | 活跃基因 | 候选模块 | 最大固定点残差 |", "|---|---|---:|---:|---:|"]
        for r in diagnostics.itertuples():
            lines.append(f"| {r.query} | {r.method} | {r.active_genes} | {r.modules} | {r.fixed_point_max_residual:.3g} |")
        lines += ["", "## 表型针对性完整结果", "", "| 查询 | 方法 | 模块数 | p | q |", "|---|---|---:|---:|---:|"]
        for r in tests.itertuples():
            lines.append(f"| {r.query} | {r.method} | {r.module_count} | {r.p_value:.4f} | {r.q_value:.4f} |")
        lines += ["", "## 全实测背景功能排序", "", "AP为平均精确率，不是患者准确率；未命中不代表疾病真阴性。Top-k以NCBI编号确定并列次序。", "",
                  "| 输入 | 实验 | 方法 | 实测数 | 命中数 | AP | Top10 | Top20 | Top100 | Top500 | 首命中排名 |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in metrics.itertuples():
            lines.append(f"| {r.query} | {r.assay} | {r.method} | {r.measured_genes} | {r.assay_hits} | {r.AP:.8f} | {r.top10_hits} | {r.top20_hits} | {r.top100_hits} | {r.top500_hits} | {r.first_hit_rank} |")
        lines += ["", "## 队列、贡献和解释", "", f"固定模块队列/组织关联共{len(cohort)}项；数值、样本数、缺失及调整见cohort_associations.parquet。",
                  "PESA按原开发折拟合缩放；MESA时序未核实；GSE43292为斑块与邻近早期病变配对，不冒充健康冠脉。",
                  "节点贡献使用固定20次数值迭代及删点后其余模块成员变化；路径均核验真实图边，不能当作生物调控方向或因果证明。", "",
                  "## draft对应与仍需的证据", "", "已实现结构化表型审计、每轮持续约束、稀疏活跃区域共同求解、连通模块读出、匹配表型检验、扰动稳定性、贡献和路径及外部复核。",
                  "蛋白仍以基因代理；没有同人化验/组学/IVUS数据，未完成临床校准。未通过门槛的模块完整保留。",
                  "后续以本轮门槛和独立证据决定方法是否升级；不围绕暴露结果反复挑阈值。", "",
                  "## 运行与迁移", "", "Python3.11，复用现有NumPy/SciPy/Pandas等CPU依赖。运行python scripts/run_cardio_joint_cycle.py；完成后同命令只读核验。",
                  "配置与清单使用仓库相对路径，支持--root迁移。完整方案见docs/cardio_joint_mechanism_plan_20261114.md。", ""]
        report = self.out / "report_zh.md"
        report.write_text("\n".join(lines), encoding="utf-8")
        metrics.to_csv(self.out / "functional_comparison.csv", index=False, encoding="utf-8-sig")
        tests.to_csv(self.out / "phenotype_tests.csv", index=False, encoding="utf-8-sig")
        self.complete("report", [report, self.out / "scientific_summary.json", self.out / "functional_comparison.csv", self.out / "phenotype_tests.csv"])

    def stage_test(self) -> None:
        if self.done("test"):
            return
        log = self.out / "pytest_full.log"
        with log.open("w", encoding="utf-8") as stream:
            run = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=self.root,
                                 stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        if run.returncode:
            raise RuntimeError("Full test suite failed; inspect " + str(log))
        match = re.search(r"(\d+) passed", log.read_text(encoding="utf-8", errors="replace"))
        if not match:
            raise ValueError("Missing full pytest completion count")
        self.complete("test", [log], tests_passed=int(match.group(1)), exit_code=0,
                      source_hashes=relative_hashes(self.root, list((self.root / "src").rglob("*.py")) + list((self.root / "tests").rglob("*.py"))))

    def seal(self) -> None:
        protocol = json.loads((self.out / "scientific_protocol.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, protocol["inputs"])
        summary = json.loads((self.out / "scientific_summary.json").read_text(encoding="utf-8"))
        entry = self.root / "CARDIO_JOINT_MECHANISM_ENTRY.md"
        entry.write_text("# 心血管表型与模块共同求解版本\n\n"
            f"运行：{self.c['run_id']}。实现、实验和测试已完成。\n\n"
            f"[完整方案]({self.c['plan']}) · [实际结果]({self.c['output']}/report_zh.md)\n\n"
            f"表型主检验通过{summary['HPO_q_pass']}/{summary['main_HPO_tests']}；同时通过结构与表型的模块{summary['both_gate_modules']}；新增独立验证0。\n\n"
            "运行 `python scripts/run_cardio_joint_cycle.py`；完成后只读核验。迁移及私有接口见 docs/cardio_joint_usage.md。\n", encoding="utf-8")
        files = list(self.proc.rglob("*")) + list(self.out.rglob("*")) + [entry, self.root / "docs/cardio_joint_usage.md"]
        files = [p for p in files if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out / "completion_manifest.json", {"status": "complete", "run_id": self.c["run_id"],
            "created_utc": datetime.now(timezone.utc).isoformat(), "inputs": protocol["inputs"],
            "outputs": relative_hashes(self.root, files), "scientific_summary": summary,
            "portable_relative_paths": True, "default_algorithm_promoted": False})
        LOGGER.info("cycle_sealed run_id=%s", self.c["run_id"])

    def run(self, stage: str = "all") -> None:
        seal = self.out / "completion_manifest.json"
        if seal.exists():
            value = json.loads(seal.read_text(encoding="utf-8"))
            verify_hashes(self.root, value["inputs"]); verify_hashes(self.root, value["outputs"])
            LOGGER.info("sealed_cycle_verified_read_only run_id=%s", self.c["run_id"])
            return
        if stage == "verify":
            raise ValueError("Run is not sealed yet")
        stages = [("prepare", self.stage_prepare), ("calibrate", self.stage_calibrate), ("candidates", self.stage_candidates),
                  ("nulls", self.stage_nulls), ("stability", self.stage_stability), ("explain", self.stage_explain),
                  ("evaluate", self.stage_evaluate), ("report", self.stage_report), ("test", self.stage_test)]
        protocol = self.out / "scientific_protocol.json"
        if protocol.exists():
            verify_hashes(self.root, json.loads(protocol.read_text(encoding="utf-8"))["inputs"])
        for name, function in stages:
            function()
            if stage == name:
                return
        self.seal()
