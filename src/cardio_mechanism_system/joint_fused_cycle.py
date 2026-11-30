"""Finite TV extension; preserve the first sparse run as a registered control."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cardio_mechanism_system.joint_cycle as common
from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.joint_cycle import JointCycle, relative_hashes, verify_hashes
from cardio_mechanism_system.joint_fused import FusedOperator, FusedResult, fused_components, fused_solve
from cardio_mechanism_system.joint_model import JointOperator, JointResult
from cardio_mechanism_system.mechanism import delete_node, perturb_relations
from cardio_mechanism_system.public_background import empirical_upper_p
from cardio_mechanism_system.simplified import ClampedResult, current_paths
from cardio_mechanism_system.statistics import benjamini_hochberg

METHOD = "J3_joint_fused"


def configure_methods() -> None:
    """Extend only this process; the original sealed run is never rewritten."""
    common.METHODS = ("C0_clamped_Leiden", "J1_joint_sparse", "J0_no_sparse", "J2_no_pathway", "N0_neutral", METHOD)
    common.PRIMARY = ("C0_clamped_Leiden", "J1_joint_sparse", "J2_no_pathway", METHOD)


def null_worker(root: str, config: str, query: str) -> list[str]:
    configure_methods()
    with threadpool_limits(limits=1):
        cycle = FusedCycle(Path(root), Path(config))
        cycle.stage_calibrate()
        return [str(p) for p in cycle.null_query(query)]


def stability_worker(root: str, config: str, mode: str, run: int) -> str:
    configure_methods()
    with threadpool_limits(limits=1):
        cycle = FusedCycle(Path(root), Path(config))
        cycle.stage_calibrate()
        cycle.set_observed_seeds()
        return str(cycle.stability_trial(mode, run))


class FusedCycle(JointCycle):
    """Shared evaluation contracts, new prospective optimization and module model."""

    def __init__(self, root: Path, config: Path) -> None:
        super().__init__(root, config)
        self.parent_proc = self.root / self.c["parent_processed"]
        self.parent_out = self.root / self.c["parent_output"]
        self.tv_operator: FusedOperator | None = None

    def set_observed_seeds(self) -> None:
        for q in self.c["queries"]:
            self.profile_seeds[q["name"]] = self.boundary(q["hpo_ids"], q["weights"], q["name"])

    def tv(self) -> FusedOperator:
        if self.tv_operator is None:
            self.tv_operator = FusedOperator.build(self.operator(METHOD), self.penalized)
        return self.tv_operator

    def fit_fused(
        self, operator: FusedOperator, seeds: np.ndarray, query: str, *,
        scale: float | None = None, beta_factor: float | None = None,
    ) -> FusedResult:
        reference = self.thresholds[(query, "J1_joint_sparse")] if scale is None else scale
        penalty = self.penalized.astype(float) * reference * self.c["sparse"]["primary_factor"]
        warm = self.solve(operator.base, seeds, penalty)
        return fused_solve(operator, seeds, penalty, initial=warm.scores,
            beta=reference * (self.c["fused"]["beta_factor"] if beta_factor is None else beta_factor),
            continuation=self.c["solver"]["continuation"], tolerance=self.c["fused"]["tolerance"],
            max_iterations=self.c["fused"]["max_iterations"], trajectory_steps=self.c["solver"]["trajectory_steps"])

    def stage_prepare(self) -> None:
        if self.done("prepare"):
            return
        for stage in ["prepare", "calibrate", "candidates"]:
            receipt = json.loads((self.parent_out / (stage + "_complete.json")).read_text(encoding="utf-8"))
            verify_hashes(self.root, receipt["outputs"])
        previous = json.loads((self.parent_out / "scientific_protocol.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, previous["inputs"])
        files = [self.config_path, self.root / self.c["plan"], self.root / "docs/cardio_joint_mechanism_plan_20261114.md",
                 self.root / "src/cardio_mechanism_system/joint_fused.py", self.root / "src/cardio_mechanism_system/joint_fused_cycle.py",
                 self.root / "scripts/run_cardio_joint_fused_cycle.py", self.root / "tests/cardio_system/test_joint_fused.py",
                 self.parent_out / "scientific_protocol.json", self.parent_out / "candidates_complete.json",
                 self.parent_out / "calibrate_complete.json"]
        protocol = self.out / "scientific_protocol.json"
        write_json(protocol, {"inputs": {**previous["inputs"], **relative_hashes(self.root, files)}, "config": self.c,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "extension_trigger": "sparse_positive_support_is_one_giant_component_not_usable_module_partition",
            "extension_selected_on_functional_outcomes": False,
            "architecture_pilot_lipid_modules": 26, "architecture_pilot_is_validation": False})
        self.complete("prepare", [protocol])

    def stage_calibrate(self) -> None:
        if not self.done("calibrate"):
            files = []
            for name in ["thresholds", "calibration_draws", "input_audit", "pool_counts"]:
                table = pd.read_parquet(self.parent_proc / (name + ".parquet"))
                files.append(self.save(name, table))
            self.complete("calibrate", files, labels_used=0, inherited_frozen_32_input_scales=True)
        table = pd.read_parquet(self.proc / "thresholds.parquet")
        self.thresholds = {(r.query, r.method): float(r.scale) for r in table.itertuples()}

    def stage_candidates(self) -> None:
        self.set_observed_seeds()
        if self.done("candidates"):
            return
        files, modules, audits, diagnostics, sensitivity = [], [], [], [], []
        for path in sorted((self.parent_proc / "potentials").rglob("*.parquet")):
            target = self.proc / path.relative_to(self.parent_proc)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            files.append(target)
        for q in self.c["queries"]:
            query = q["name"]
            result = self.fit_fused(self.tv(), self.profile_seeds[query], query)
            found, audit = fused_components(result, self.tv(), self.nodes, **self.c["modules"])
            found["query"], found["method"] = query, METHOD
            found["module_key"] = query + "|" + METHOD + "|" + found.module_id
            audit["query"], audit["method"] = query, METHOD
            modules.append(found); audits.append(audit)
            diag = result.result.diagnostics
            diagnostics.append({"query": query, "method": METHOD, **diag,
                "fixed_point_max_residual": max(diag["primal_KKT_residual"], diag["dual_KKT_residual"]),
                "active_genes": int((result.result.scores[self.genes] > 0).sum()), "modules": len(found),
                "all_molecular_components": len(audit)})
            files.append(self.save(f"potentials/{query}/{METHOD}", pd.DataFrame({"node_index": self.nodes.node_index,
                "score": result.result.scores, "trajectory_support": result.result.trajectory_support})))
            files.append(self.save(f"fusion_edges/{query}", pd.DataFrame({"row": self.tv().edge_rows, "col": self.tv().edge_cols,
                "dual": result.dual, "beta": result.beta,
                "score_gap": np.abs(result.result.scores[self.tv().edge_rows] - result.result.scores[self.tv().edge_cols])})))
            for factor in self.c["fused"]["sensitivity_factors"]:
                extra = self.fit_fused(self.tv(), self.profile_seeds[query], query, beta_factor=factor)
                f, a = fused_components(extra, self.tv(), self.nodes, **self.c["modules"])
                sensitivity.append({"query": query, "beta_factor": factor, "eligible_modules": len(f),
                    "active_genes": int((extra.result.scores[self.genes] > 0).sum()), "all_components": len(a),
                    "selected_on_assay_hits": False})
            common.LOGGER.info("fused_candidates query=%s modules=%d iterations=%d", query, len(found), diag["iterations"])
        parent_modules = pd.read_parquet(self.parent_proc / "base_modules.parquet")
        files += [self.save("base_modules", pd.concat([parent_modules, *modules], ignore_index=True)),
                  self.save("component_audit", pd.concat([pd.read_parquet(self.parent_proc / "component_audit.parquet"), *audits], ignore_index=True)),
                  self.save("solver_diagnostics", pd.concat([pd.read_parquet(self.parent_proc / "solver_diagnostics.parquet"), pd.DataFrame(diagnostics)], ignore_index=True)),
                  self.save("fused_sensitivity", pd.DataFrame(sensitivity))]
        self.complete("candidates", files, architecture_pilot_not_blind=True, frozen_before_current_outcome_read=True)

    def null_query(self, query: str) -> list[Path]:
        pool = self.pools[query].loc[lambda x: x.role.eq("evaluation")].reset_index(drop=True)
        files = []
        batch = self.c["nulls"]["batch_size"]
        for start in range(0, len(pool), batch):
            name = f"null_batches/{query}_{start:03d}"
            path = self.proc / (name + ".parquet")
            if not path.exists():
                part = pool.iloc[start:start + batch]
                seeds = np.column_stack([self.boundary(list(r.hpo_ids), list(r.weights), "TV_evaluation_pool") for r in part.itertuples()])
                result = self.fit_fused(self.tv(), seeds, query)
                rows = []
                for j, row in enumerate(part.itertuples()):
                    one = FusedResult(JointResult(result.result.scores[:, j], result.result.trajectory_support[:, j], result.result.diagnostics),
                                      result.dual[:, j], result.beta)
                    found, _ = fused_components(one, self.tv(), self.nodes, **self.c["modules"])
                    rows.append({"query": query, "method": METHOD, "draw": int(row.draw),
                        "maximum_statistic": float(found.module_statistic.max()) if len(found) else 0., "modules": len(found),
                        "primal_residual": result.result.diagnostics["primal_KKT_residual"], "dual_residual": result.result.diagnostics["dual_KKT_residual"]})
                self.save(name, pd.DataFrame(rows))
            files.append(path)
            common.LOGGER.info("fused_null query=%s complete=%d/%d", query, min(start + batch, len(pool)), len(pool))
        return files

    def stage_nulls(self) -> None:
        if self.done("nulls"):
            return
        with ProcessPoolExecutor(max_workers=self.c["fused"]["workers"]) as executor:
            jobs = [executor.submit(null_worker, str(self.root), str(self.config_path), q["name"]) for q in self.c["queries"]]
            files = [Path(p) for job in as_completed(jobs) for p in job.result()]
        controls = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        parent_tests = pd.read_parquet(self.parent_proc / "phenotype_tests.parquet")
        parent_modules = pd.read_parquet(self.parent_proc / "tested_modules.parquet")
        actual = pd.read_parquet(self.proc / "base_modules.parquet")
        tests, registry = [], []
        for q in self.c["queries"]:
            query = q["name"]
            null = controls.loc[controls["query"].eq(query), "maximum_statistic"].to_numpy(float)
            if len(null) != self.c["nulls"]["draws"]:
                raise ValueError("Incomplete fused null profile")
            found = actual.loc[actual["query"].eq(query) & actual.method.eq(METHOD)].copy()
            observed = float(found.module_statistic.max()) if len(found) else 0.
            tests.append({"query": query, "method": METHOD, "module_count": len(found), "observed_max_statistic": observed,
                          "p_value": empirical_upper_p(observed, null), "null_draws": len(null)})
            found["selection_adjusted_p"] = [empirical_upper_p(float(x), null) for x in found.module_statistic]
            registry.append(found)
        test = pd.concat([parent_tests.drop(columns="q_value"), pd.DataFrame(tests)], ignore_index=True)
        test["q_value"] = benjamini_hochberg(test.p_value)
        combined = pd.concat([parent_modules.drop(columns=["module_q", "profile_q", "passes_phenotype_gate"]), *registry], ignore_index=True)
        combined["module_q"] = benjamini_hochberg(combined.selection_adjusted_p.to_numpy(float))
        combined = combined.merge(test[["query", "method", "q_value"]].rename(columns={"q_value": "profile_q"}), on=["query", "method"], validate="many_to_one")
        combined["passes_phenotype_gate"] = combined.module_q.le(.05) & combined.profile_q.le(.05)
        files += [self.save("matched_nulls_fused", controls), self.save("phenotype_tests", test), self.save("tested_modules", combined)]
        self.complete("nulls", files, combined_main_hypotheses=len(test), new_fused_nulls=len(controls))

    def stability_trial(self, mode: str, run: int) -> Path:
        name = f"stability_trials/{mode}_{run:02d}"
        path = self.proc / (name + ".parquet")
        if path.exists():
            return path
        settings = self.c["stability"]
        rng = np.random.default_rng(self.c["seed"] + (1000 if mode == "network_subsample" else 0) + run)
        graph = perturb_relations(self.graph, rng, mode=mode, drop_fraction=settings["drop_fraction"], noise_sigma=settings["edge_noise_sigma"])
        operator = FusedOperator.build(JointOperator.from_relations(graph, self.b["relation_budget"]), self.penalized)
        modules = pd.read_parquet(self.proc / "tested_modules.parquet")
        rows = []
        for q in self.c["queries"]:
            query = q["name"]
            scale, _ = self.calibrate_scale(operator.base, query)
            result = self.fit_fused(operator, self.profile_seeds[query], query, scale=scale)
            found, _ = fused_components(result, operator, self.nodes, **self.c["modules"])
            choices = [set(g) for g in found.gene_ids]
            for row in modules.loc[modules["query"].eq(query) & modules.method.eq(METHOD)].itertuples():
                genes = set(row.gene_ids)
                overlaps = [len(genes & other) / len(genes | other) for other in choices]
                best = int(np.argmax(overlaps)) if overlaps else None
                rows.append({"module_key": row.module_key, "query": query, "method": METHOD, "mode": mode, "run": run,
                             "jaccard": overlaps[best] if best is not None else 0.,
                             "matched_gene_ids": sorted(choices[best], key=int) if best is not None else []})
        self.save(name, pd.DataFrame(rows))
        common.LOGGER.info("fused_stability mode=%s run=%d/%d", mode, run+1, settings["runs_per_mode"])
        return path

    def stage_stability(self) -> None:
        if self.done("stability"):
            return
        settings = self.c["stability"]
        with ProcessPoolExecutor(max_workers=self.c["fused"]["workers"]) as executor:
            jobs = [executor.submit(stability_worker, str(self.root), str(self.config_path), mode, run)
                    for mode in ["edge_noise", "network_subsample"] for run in range(settings["runs_per_mode"])]
            files = [Path(job.result()) for job in as_completed(jobs)]
        trials = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        tested = pd.read_parquet(self.proc / "tested_modules.parquet")
        parent = pd.read_parquet(self.parent_proc / "module_registry.parquet").set_index("module_key")
        summaries = []
        for row in tested.to_dict("records"):
            if row["method"] != METHOD:
                old = parent.loc[row["module_key"]]
                for key in ["edge_noise_mean_jaccard", "network_subsample_mean_jaccard", "stable_core_genes", "passes_stability_gate"]:
                    row[key] = old[key]
            else:
                subset = trials.loc[trials.module_key.eq(row["module_key"])]
                core, passed = set(row["gene_ids"]), True
                for mode in ["edge_noise", "network_subsample"]:
                    group = subset.loc[subset["mode"].eq(mode)]
                    mean = float(group.jaccard.mean()) if len(group) else 0.
                    row[mode + "_mean_jaccard"] = mean
                    core &= {g for g in row["gene_ids"] if len(group) and sum(g in set(gs) for gs in group.matched_gene_ids) / len(group) >= settings["core_frequency"]}
                    passed &= len(group) == settings["runs_per_mode"] and mean >= settings["minimum_mean_jaccard"]
                row["stable_core_genes"] = sorted(core, key=int)
                row["passes_stability_gate"] = bool(passed and len(core) >= self.c["modules"]["minimum_genes"])
            row["passes_both_gates"] = bool(row["passes_phenotype_gate"] and row["passes_stability_gate"])
            summaries.append(row)
        files += [self.save("module_registry", pd.DataFrame(summaries)), self.save("stability_matches_fused", trials)]
        self.complete("stability", files, inherited_parent_stability=True, recalibrated_on_each_graph=True)

    def stage_explain(self) -> None:
        if self.done("explain"):
            return
        modules = pd.read_parquet(self.proc / "module_registry.parquet")
        rows, paths, audits = [], [], []
        for q in self.c["queries"]:
            query = q["name"]
            result = self.load_result(query, METHOD)
            found = modules.loc[modules["query"].eq(query) & modules.method.eq(METHOD)]
            members = {g for gs in found.gene_ids for g in gs}
            indices = self.nodes.loc[self.nodes.node_type.eq("gene") & self.nodes.node_id.isin(members), "node_index"].to_numpy(int)
            order = sorted(indices, key=lambda i: (-result.trajectory_support[i], int(i)))[:self.c["contribution"]["nodes_per_query_method"]]
            for index in order:
                gene = str(self.nodes.iloc[index].node_id)
                related = found.loc[found.gene_ids.map(lambda gs: gene in gs)]
                others = sorted({int(i) for xs in related.node_indices for i in xs if int(i) != index and self.nodes.iloc[int(i)].node_type == "gene"})
                graph = delete_node(self.graph, int(index))
                operator = FusedOperator.build(JointOperator.from_relations(graph, self.b["relation_budget"]), self.penalized)
                changed = self.fit_fused(operator, self.profile_seeds[query], query)
                mass = float(result.scores[others].sum())
                new_mass = float(changed.result.scores[others].sum())
                rows.append({"query": query, "method": METHOD, "gene_id": gene, "score": float(result.scores[index]),
                    "trajectory_support": float(result.trajectory_support[index]), "weighted_degree": float(self.tv().base.degrees[index]),
                    "other_module_genes": len(others), "original_other_mass": mass, "deleted_other_mass": new_mass,
                    "other_mass_relative_change": (new_mass - mass) / mass if mass else None,
                    "module_keys": related.module_key.tolist(), "passes_any_both_gates": bool(related.passes_both_gates.any()),
                    "biological_causal_claim": False})
            targets = [str(self.nodes.iloc[i].node_id) for i in order]
            op = self.tv().base
            wrap = ClampedResult(result.scores, result.trajectory_support, op.affinity, op.kernel, {"continuation": self.c["solver"]["continuation"]})
            p, audit = current_paths(wrap, self.nodes, self.profile_seeds[query], targets,
                                     maximum_edges=self.c["contribution"]["maximum_path_edges"])
            p["query"], p["method"] = query, METHOD
            p["scope"] = "real_graph_support_of_fused_model_not_causal_direction"
            audit["query"], audit["method"] = query, METHOD
            paths.append(p); audits.append(audit)
        files = []
        for name, additions in [("node_contributions", [pd.DataFrame(rows)]), ("node_cards", [pd.DataFrame(rows)]),
                                ("explanation_paths", paths), ("explanation_path_audit", audits)]:
            previous = pd.read_parquet(self.parent_proc / (name + ".parquet"))
            files.append(self.save(name, pd.concat([previous, *additions], ignore_index=True)))
        self.complete("explain", files, numerical_trajectory_not_biological_time=True)

    def stage_report(self) -> None:
        if self.done("report"):
            return
        super().stage_report()
        registry = pd.read_parquet(self.proc / "module_registry.parquet")
        method = registry.loc[registry.method.eq(METHOD)]
        note = ("\n## 图总变差共同求解补充\n\n"
            f"J3产生{len(method)}个候选模块；结构稳定{int(method.passes_stability_gate.sum())}个；同时通过结构和表型门槛{int(method.passes_both_gates.sum())}个。\n\n"
            "原稀疏支持形成大连通块，故在读取本轮功能结果前另立TV模型协议。16项主检验合并BH，未单独挑选新增方法的有利结果。\n"
            "TV平台来自共同优化的原始/对偶变量；并非生物学调控单元的自动证明。阈值敏感性、全部小/大平台和双KKT残差完整保存。\n\n"
            "完整方案：docs/cardio_joint_mechanism_plan_20261114.md；补充：docs/cardio_joint_fused_extension_20261114.md。\n"
            "最终入口：python scripts/run_cardio_joint_fused_cycle.py；首次会接续必要的原稀疏对照周期，完成后同命令只读核验。\n")
        report = self.out / "report_zh.md"
        report.write_text(report.read_text(encoding="utf-8") + note, encoding="utf-8")
        self.complete("report", [report, self.out / "scientific_summary.json", self.out / "functional_comparison.csv", self.out / "phenotype_tests.csv"])

    def seal(self) -> None:
        parent_seal = self.parent_out / "completion_manifest.json"
        parent = json.loads(parent_seal.read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"]); verify_hashes(self.root, parent["outputs"])
        protocol = json.loads((self.out / "scientific_protocol.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, protocol["inputs"])
        summary = json.loads((self.out / "scientific_summary.json").read_text(encoding="utf-8"))
        entry = self.root / "CARDIO_JOINT_FUSED_ENTRY.md"
        entry.write_text("# 心血管表型与模块共同求解最终入口\n\n"
            "本轮完整执行方案与结果：\n\n"
            "- [总方案](docs/cardio_joint_mechanism_plan_20261114.md)\n"
            "- [图总变差补充](docs/cardio_joint_fused_extension_20261114.md)\n"
            f"- [最终实际结果]({self.c['output']}/report_zh.md)\n"
            "- [运行与迁移](docs/cardio_joint_usage.md)\n\n"
            "运行 `python scripts/run_cardio_joint_fused_cycle.py`，完成后只读核验。\n\n"
            f"16项表型主检验通过{summary['HPO_q_pass']}项；同时通过结构和表型的模块{summary['both_gate_modules']}个。新增独立及临床验证均为0。\n", encoding="utf-8")
        files = [p for folder in [self.proc, self.out] for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        files += [entry, self.root / "docs/cardio_joint_usage.md"]
        write_json(self.out / "completion_manifest.json", {"status": "complete", "run_id": self.c["run_id"],
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {**protocol["inputs"], **relative_hashes(self.root, [parent_seal])},
            "outputs": relative_hashes(self.root, files), "scientific_summary": summary, "portable_relative_paths": True})
        common.LOGGER.info("fused_cycle_sealed run_id=%s", self.c["run_id"])
