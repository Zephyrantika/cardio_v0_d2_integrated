"""Finite integration/reproduction cycle; frozen historical runs stay read-only."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cardio_mechanism_system.joint_cycle as common
from cardio_mechanism_system.integrated import IntegratedResult, fit_integrated
from cardio_mechanism_system.io import write_json, runtime_versions
from cardio_mechanism_system.joint_cycle import JointCycle, relative_hashes, verify_hashes
from cardio_mechanism_system.mechanism import delete_node, perturb_relations
from cardio_mechanism_system.public_background import empirical_upper_p
from cardio_mechanism_system.simplified import ClampedResult, current_paths
from cardio_mechanism_system.statistics import benjamini_hochberg

BASELINE = "C0_clamped_Leiden"
FEEDBACK = "I1_module_feedback"
METHODS = (BASELINE, FEEDBACK)


@contextmanager
def evaluation_methods() -> Iterator[None]:
    """Use the existing evaluator without changing historical configuration files."""
    old = common.METHODS, common.PRIMARY
    common.METHODS = common.PRIMARY = METHODS
    try:
        yield
    finally:
        common.METHODS, common.PRIMARY = old


def integrated_worker(root: str, config: str, stage: str, key: str, run: int = 0) -> list[str]:
    """Bound numerical threads in each independent CPU process."""
    with threadpool_limits(limits=1):
        cycle = IntegratedCycle(Path(root), Path(config))
        if stage == "nulls":
            return [str(p) for p in cycle.null_query(key)]
        return [str(cycle.stability_trial(key, run))]


def require_exact_reproduction(
    observed: IntegratedResult, reference_scores: pd.DataFrame, reference_modules: pd.DataFrame,
) -> dict[str, Any]:
    """Fail closed on any score/trajectory/member/order change in the old core."""
    score_error = float(np.max(np.abs(observed.result.scores - reference_scores.score.to_numpy(float))))
    if not np.array_equal(observed.result.scores, reference_scores.score.to_numpy(float)):
        raise ValueError("C0 scores differ from the sealed reference")
    if not np.array_equal(observed.result.trajectory_support, reference_scores.trajectory_support.to_numpy(float)):
        raise ValueError("C0 trajectory differs from the sealed reference")
    for name in ["module_id", "node_indices", "gene_ids", "pathway_ids", "gene_count", "signal_mass", "module_statistic"]:
        left = observed.modules[name].tolist()
        right = reference_modules[name].tolist()
        if name in {"node_indices", "gene_ids", "pathway_ids"}:
            left, right = [list(x) for x in left], [list(x) for x in right]
        if left != right:
            raise ValueError("C0 module reproduction differs: " + name)
    return {"maximum_score_error": score_error, "scores_exact": True, "trace_exact": True,
        "module_order_and_members_exact": True, "modules": len(observed.modules)}


class IntegratedCycle(JointCycle):
    """Old C0 as main model, optional feedback, modern audits and evaluation."""

    def set_seeds(self) -> None:
        for q in self.c["queries"]:
            self.profile_seeds[q["name"]] = self.boundary(q["hpo_ids"], q["weights"], q["name"])

    def fit(self, seeds: np.ndarray, method: str, graph: dict | None = None) -> IntegratedResult:
        if method not in METHODS:
            raise ValueError("Unknown integrated method")
        return fit_integrated(self.graph if graph is None else graph, self.nodes, seeds,
            self.b["relation_budget"], self.b["modules"], self.c["solver"], seed=self.c["seed"],
            feedback_strength=self.c["feedback"]["strength"] if method == FEEDBACK else 0.,
            maximum_updates=self.c["feedback"]["maximum_updates"])

    def stage_prepare(self) -> None:
        if self.done("prepare"):
            return
        history_inputs: dict[str, str] = {}
        for key in ["parent_output", "history_output"]:
            seal = self.root / self.c[key] / "completion_manifest.json"
            value = json.loads(seal.read_text(encoding="utf-8"))
            verify_hashes(self.root, value["inputs"])
            verify_hashes(self.root, value["outputs"])
            history_inputs.update(value["inputs"])
            history_inputs.update(relative_hashes(self.root, [seal]))
        # Reuse the audited observed/calibration/evaluation separation checks.
        super().stage_prepare()
        protocol = self.out / "scientific_protocol.json"
        record = json.loads(protocol.read_text(encoding="utf-8"))
        files = [self.root / name for name in [
            "src/cardio_mechanism_system/integrated.py", "src/cardio_mechanism_system/integrated_cycle.py",
            "scripts/run_cardio_integrated.py", "scripts/query_cardio_integrated.py", "scripts/package_cardio_integrated.py",
            "tests/cardio_system/test_integrated.py", "tests/cardio_system/test_integrated_cycle.py",
            "examples/cardio_integrated_query.json", "CARDIO_INTEGRATED_GUIDE.md"]]
        record.update(inputs={**history_inputs, **record["inputs"], **relative_hashes(self.root, files)},
            architecture="frozen_C0_core_plus_new_contracts_explanations_validation",
            inference_uses_assay_outcomes=False, default_method=BASELINE,
            feedback_strength_from_legacy_config=True, runtime=runtime_versions())
        write_json(protocol, record)
        self.complete("prepare", [protocol, self.proc / "input_audit.parquet", self.proc / "pool_counts.parquet"])

    def stage_calibrate(self) -> None:
        if not self.done("calibrate"):
            self.complete("calibrate", [], score_thresholds_fitted=0, reason="C0_and_feedback_have_no_hard_score_threshold")

    def stage_candidates(self) -> None:
        self.set_seeds()
        if self.done("candidates"):
            return
        old = pd.read_parquet(self.root / self.c["parent_processed"] / "base_modules.parquet")
        files, modules, audits, selections, diagnostics, checks, rounds, counts = [], [], [], [], [], [], [], []
        for q in self.c["queries"]:
            query = q["name"]
            for method in METHODS:
                value = self.fit(self.profile_seeds[query], method)
                if method == BASELINE:
                    reference = pd.read_parquet(self.root / self.c["parent_processed"] / f"potentials/{query}/{BASELINE}.parquet")
                    checks.append({"query": query, **require_exact_reproduction(value, reference,
                        old.loc[old["query"].eq(query) & old.method.eq(BASELINE)])})
                found = value.modules.copy()
                found["query"], found["method"] = query, method
                found["module_key"] = query + "|" + method + "|" + found.module_id
                found["outer_fixed_point"] = value.result.diagnostics["outer_fixed_point"]
                modules.append(found)
                for frame, collection in [(value.component_audit, audits), (value.selection_audit, selections), (value.rounds, rounds)]:
                    frame = frame.copy(); frame["query"], frame["method"] = query, method
                    collection.append(frame)
                diagnostics.append({"query": query, "method": method, **value.result.diagnostics,
                    "active_genes": int((value.result.scores[self.genes] > 0).sum()), "modules": len(found)})
                files.append(self.save(f"potentials/{query}/{method}", pd.DataFrame({"node_index": self.nodes.node_index,
                    "score": value.result.scores, "trajectory_support": value.result.trajectory_support})))
                for update, score in enumerate(value.round_scores):
                    files.append(self.save(f"round_potentials/{query}/{method}_{update}", pd.DataFrame({
                        "node_index": self.nodes.node_index, "score": score})))
                counts += [dict(query=query, method=method, name="module_size_selection", input_count=len(value.component_audit),
                    output_count=len(found), removed_count=len(value.component_audit)-len(found), unresolved_count=0),
                    dict(query=query, method=method, name="module_node_cap", input_count=len(value.selection_audit),
                    output_count=int(value.selection_audit.included.sum()), removed_count=int((~value.selection_audit.included).sum()), unresolved_count=0)]
                common.LOGGER.info("integrated_candidate query=%s method=%s modules=%d outer=%s", query, method, len(found), value.result.diagnostics["outer_stop"])
        files += [self.save("base_modules", pd.concat(modules, ignore_index=True)),
            self.save("component_audit", pd.concat(audits, ignore_index=True)), self.save("selection_audit", pd.concat(selections, ignore_index=True)),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics)), self.save("baseline_checks", pd.DataFrame(checks)),
            self.save("feedback_rounds", pd.concat(rounds, ignore_index=True)), self.save("transformation_counts", pd.DataFrame(counts))]
        knowledge = pd.DataFrame([dict(query=q["name"], engine="HiPhive", role="optional_legacy_knowledge_assistance",
            status="not_recomputed_for_current_scenario", merged_into_mechanism_score=False) for q in self.c["queries"]])
        files.append(self.save("knowledge_assistance_status", knowledge))
        self.complete("candidates", files, exact_baseline_profiles=len(checks), default_method=BASELINE,
            feedback_model_selected_on_functional_results=False)

    def null_query(self, query: str) -> list[Path]:
        pool = self.pools[query].loc[lambda x: x.role.eq("evaluation")].reset_index(drop=True)
        paths, batch = [], self.c["nulls"]["batch_size"]
        for start in range(0, len(pool), batch):
            path = self.proc / f"null_batches/{query}_{start:03d}.parquet"
            if not path.exists():
                rows = []
                for row in pool.iloc[start:start+batch].itertuples():
                    boundary = self.boundary(list(row.hpo_ids), list(row.weights), "evaluation")
                    for method in METHODS:
                        value = self.fit(boundary, method)
                        rows.append(dict(query=query, method=method, draw=int(row.draw),
                            maximum_statistic=float(value.modules.module_statistic.max()) if len(value.modules) else 0.,
                            modules=len(value.modules), residual=value.result.diagnostics["fixed_point_max_residual"],
                            outer_fixed_point=value.result.diagnostics["outer_fixed_point"]))
                self.save(f"null_batches/{query}_{start:03d}", pd.DataFrame(rows))
            paths.append(path)
        return paths

    def stage_nulls(self) -> None:
        if self.done("nulls"):
            return
        with ProcessPoolExecutor(max_workers=self.c["feedback"]["workers"]) as executor:
            jobs = [executor.submit(integrated_worker, str(self.root), str(self.config_path), "nulls", q["name"]) for q in self.c["queries"]]
            files = [Path(p) for job in as_completed(jobs) for p in job.result()]
        nulls = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        base = pd.read_parquet(self.proc / "base_modules.parquet")
        records, members = [], []
        for q in self.c["queries"]:
            for method in METHODS:
                group = nulls.loc[nulls["query"].eq(q["name"]) & nulls.method.eq(method)]
                if len(group) != self.c["nulls"]["draws"] or group.draw.duplicated().any():
                    raise ValueError("Incomplete/duplicated integrated null family")
                values = group.maximum_statistic.to_numpy(float)
                found = base.loc[base["query"].eq(q["name"]) & base.method.eq(method)].copy()
                observed = float(found.module_statistic.max()) if len(found) else 0.
                records.append(dict(query=q["name"], method=method, module_count=len(found),
                    observed_max_statistic=observed, p_value=empirical_upper_p(observed, values), null_draws=len(values)))
                found["selection_adjusted_p"] = [empirical_upper_p(float(s), values) for s in found.module_statistic]
                members.append(found)
        history = self.root / self.c["history_processed"]
        old_tests = pd.read_parquet(history / "phenotype_tests.parquet").drop(columns="q_value")
        tests = pd.concat([old_tests.loc[~old_tests.method.eq(BASELINE)], pd.DataFrame(records)], ignore_index=True)
        tests["q_value"] = benjamini_hochberg(tests.p_value)
        old_members = pd.read_parquet(history / "tested_modules.parquet").drop(columns=["module_q", "profile_q", "passes_phenotype_gate"])
        family = pd.concat([old_members.loc[~old_members.method.eq(BASELINE)], *members], ignore_index=True)
        family["module_q"] = benjamini_hochberg(family.selection_adjusted_p.to_numpy(float))
        family = family.merge(tests[["query", "method", "q_value"]].rename(columns={"q_value":"profile_q"}), on=["query", "method"], validate="many_to_one")
        family["passes_phenotype_gate"] = family.module_q.le(.05) & family.profile_q.le(.05)
        current = family.loc[family.method.isin(METHODS)].reset_index(drop=True)
        files += [self.save("matched_nulls", nulls), self.save("phenotype_tests", tests),
            self.save("family_modules", family), self.save("tested_modules", current)]
        self.complete("nulls", files, main_hypotheses=len(tests), current_draws=len(nulls), historical_family_preserved=True)

    def stability_trial(self, mode: str, run: int) -> Path:
        path = self.proc / f"stability_trials/{mode}_{run:02d}.parquet"
        if path.exists():
            return path
        self.set_seeds()
        s = self.c["stability"]
        rng = np.random.default_rng(self.c["seed"] + (1000 if mode == "network_subsample" else 0) + run)
        graph = perturb_relations(self.graph, rng, mode=mode, drop_fraction=s["drop_fraction"], noise_sigma=s["edge_noise_sigma"])
        base = pd.read_parquet(self.proc / "tested_modules.parquet")
        records = []
        for q in self.c["queries"]:
            for method in METHODS:
                value = self.fit(self.profile_seeds[q["name"]], method, graph)
                choices = [set(xs) for xs in value.modules.gene_ids]
                for row in base.loc[base["query"].eq(q["name"]) & base.method.eq(method)].itertuples():
                    genes = set(row.gene_ids)
                    overlap = [len(genes & xs) / len(genes | xs) for xs in choices]
                    best = int(np.argmax(overlap)) if overlap else None
                    records.append(dict(module_key=row.module_key, query=q["name"], method=method, mode=mode, run=run,
                        jaccard=overlap[best] if best is not None else 0.,
                        matched_gene_ids=sorted(choices[best], key=int) if best is not None else [],
                        outer_fixed_point=value.result.diagnostics["outer_fixed_point"]))
        self.save(f"stability_trials/{mode}_{run:02d}", pd.DataFrame(records))
        return path

    def stage_stability(self) -> None:
        if self.done("stability"):
            return
        with ProcessPoolExecutor(max_workers=self.c["feedback"]["workers"]) as executor:
            jobs = [executor.submit(integrated_worker, str(self.root), str(self.config_path), "stability", mode, run)
                for mode in ["edge_noise", "network_subsample"] for run in range(self.c["stability"]["runs_per_mode"])]
            files = [Path(job.result()[0]) for job in as_completed(jobs)]
        trials = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        base = pd.read_parquet(self.proc / "tested_modules.parquet")
        settings, records = self.c["stability"], []
        for row in base.to_dict("records"):
            subset = trials.loc[trials.module_key.eq(row["module_key"])]
            core, passed = set(row["gene_ids"]), True
            for mode in ["edge_noise", "network_subsample"]:
                group = subset.loc[subset["mode"].eq(mode)]
                mean = float(group.jaccard.mean()) if len(group) else 0.
                row[mode+"_mean_jaccard"] = mean
                core &= {g for g in row["gene_ids"] if len(group) and sum(g in set(gs) for gs in group.matched_gene_ids)/len(group) >= settings["core_frequency"]}
                passed &= len(group) == settings["runs_per_mode"] and mean >= settings["minimum_mean_jaccard"]
            row["stable_core_genes"] = sorted(core, key=int)
            row["passes_stability_gate"] = bool(passed and len(core) >= self.c["modules"]["minimum_genes"])
            row["outer_fixed_fraction"] = float(subset.outer_fixed_point.mean()) if len(subset) else 0.
            row["passes_both_gates"] = bool(row["passes_stability_gate"] and row["passes_phenotype_gate"] and row["outer_fixed_point"])
            records.append(row)
        files += [self.save("stability_matches", trials), self.save("module_registry", pd.DataFrame(records))]
        self.complete("stability", files, runs_per_mode=settings["runs_per_mode"], inherited_pass_counts=False)

    def stage_explain(self) -> None:
        if self.done("explain"):
            return
        base = pd.read_parquet(self.proc / "module_registry.parquet")
        records, paths, audits, dependencies = [], [], [], []
        for q in self.c["queries"]:
            query = q["name"]
            for method in METHODS:
                value = self.fit(self.profile_seeds[query], method)
                found = base.loc[base["query"].eq(query) & base.method.eq(method)]
                members = {g for gs in found.gene_ids for g in gs}
                ix = self.nodes.loc[self.nodes.node_type.eq("gene") & self.nodes.node_id.isin(members), "node_index"].to_numpy(int)
                order = sorted(ix, key=lambda i: (-value.result.trajectory_support[i], int(i)))[:self.c["contribution"]["nodes_per_query_method"]]
                for index in order:
                    gene = str(self.nodes.iloc[index].node_id)
                    related = found.loc[found.gene_ids.map(lambda gs: gene in gs)]
                    others = sorted({int(i) for xs in related.node_indices for i in xs if int(i) != index and self.nodes.iloc[int(i)].node_type == "gene"})
                    changed = self.fit(self.profile_seeds[query], method, delete_node(self.graph, int(index)))
                    mass, new_mass = float(value.result.scores[others].sum()), float(changed.result.scores[others].sum())
                    records.append(dict(query=query, method=method, gene_id=gene, score=float(value.result.scores[index]),
                        trajectory_support=float(value.result.trajectory_support[index]), weighted_degree=float(value.operator.degrees[index]),
                        other_module_genes=len(others), original_other_mass=mass, deleted_other_mass=new_mass,
                        other_mass_relative_change=(new_mass-mass)/mass if mass else None,
                        module_keys=related.module_key.tolist(), passes_any_both_gates=bool(related.passes_both_gates.any()),
                        deleted_outer_fixed_point=changed.result.diagnostics["outer_fixed_point"], biological_causal_claim=False))
                wrapped = ClampedResult(value.result.scores, value.result.trajectory_support, value.operator.affinity, value.operator.kernel,
                    {"continuation":self.c["solver"]["continuation"]})
                p, a = current_paths(wrapped, self.nodes, self.profile_seeds[query], [str(self.nodes.iloc[i].node_id) for i in order],
                    maximum_edges=self.c["contribution"]["maximum_path_edges"])
                for row in p.itertuples():
                    if any(value.operator.affinity[i,j] <= 0 for i,j in zip(row.node_indices,row.node_indices[1:])):
                        raise ValueError("Explanation edge absent from actual fitted graph")
                for frame in [p, a]:
                    frame["query"], frame["method"] = query, method
                paths.append(p); audits.append(a)
                for hpo in q["hpo_ids"]:
                    seed = self.profile_seeds[query].copy()
                    seed[int(self.nodes.loc[self.nodes.node_id.eq(hpo), "node_index"].iloc[0])] = 0.
                    if seed.sum() <= 0:
                        dependencies.append(dict(query=query, method=method, removed_hpo=hpo, status="not_evaluable_single_HPO"))
                    else:
                        changed = self.fit(seed, method)
                        dependencies.append(dict(query=query, method=method, removed_hpo=hpo, status="dependence_not_stability",
                            modules=len(changed.modules), molecular_l1_change=float(np.abs(value.result.scores[self.penalized]-changed.result.scores[self.penalized]).sum())))
        files = [self.save("node_contributions", pd.DataFrame(records)), self.save("node_cards", pd.DataFrame(records)),
            self.save("explanation_paths", pd.concat(paths, ignore_index=True)), self.save("explanation_path_audit", pd.concat(audits, ignore_index=True)),
            self.save("phenotype_dependence", pd.DataFrame(dependencies))]
        # Source and causal scope are explicit in a portable machine-readable card.
        cards = self.out / "node_cards.json"
        write_json(cards, {"trajectory_scope":"20_numeric_steps_in_final_conditioned_graph", "causal_claim":False, "cards":records})
        self.complete("explain", [*files, cards], all_paths_checked_against_fitted_graph=True)

    def stage_evaluate(self) -> None:
        with evaluation_methods():
            super().stage_evaluate()

    def stage_report(self) -> None:
        if self.done("report"):
            return
        modules = pd.read_parquet(self.proc / "module_registry.parquet")
        metrics = pd.read_parquet(self.proc / "functional_metrics.parquet")
        tests = pd.read_parquet(self.proc / "phenotype_tests.parquet")
        diagnostics = pd.read_parquet(self.proc / "solver_diagnostics.parquet")
        checks = pd.read_parquet(self.proc / "baseline_checks.parquet")
        cohort = pd.read_parquet(self.proc / "cohort_associations.parquet")
        old = pd.read_parquet(self.root / self.c["parent_processed"] / "functional_metrics.parquet")
        compare = metrics.loc[metrics.method.eq(BASELINE)].merge(old.loc[old.method.eq(BASELINE)], on=["query","method","assay"], suffixes=("_new","_old"), validate="one_to_one")
        fields = ["AP","top10_hits","top20_hits","top100_hits","top500_hits","first_hit_rank","positive_scored_hits","measured_genes","assay_hits"]
        for field in fields:
            if not np.array_equal(compare[field+"_new"].to_numpy(), compare[field+"_old"].to_numpy()):
                raise ValueError("Integrated C0 functional metrics changed: "+field)
        rows = []
        for method, group in modules.groupby("method"):
            rows.append(dict(method=method, candidates=len(group), stable=int(group.passes_stability_gate.sum()),
                phenotype=int(group.passes_phenotype_gate.sum()), both=int(group.passes_both_gates.sum())))
        summary = dict(run_id=self.c["run_id"], software_integration_complete=True, baseline_exact_profiles=len(checks),
            baseline_metrics_exact_groups=len(compare), main_hypotheses=len(tests), main_q_pass=int(tests.q_value.le(.05).sum()),
            method_results=rows, feedback_fixed_profiles=int(diagnostics.loc[diagnostics.method.eq(FEEDBACK),"outer_fixed_point"].sum()),
            default_method=BASELINE, automatic_default_promotion=False, new_independent_validation=0, clinical_validation=0,
            tests_receipt="test_complete.json")
        write_json(self.out / "scientific_summary.json", summary)
        ledger = pd.DataFrame([
            dict(requirement="带权重结构化表型及来源",status="implemented",evidence="input_audit.parquet"),
            dict(requirement="持续表型约束",status="implemented",evidence="solver_diagnostics.parquet"),
            dict(requirement="模块参与传播",status="optional_feedback_comparison_not_established_benefit",evidence="feedback_rounds.parquet"),
            dict(requirement="稳定且表型针对的机制模块",status="assess_actual_gate_columns",evidence="module_registry.parquet"),
            dict(requirement="节点贡献与真实知识路径",status="implemented_not_causal",evidence="node_contributions.parquet;explanation_paths.parquet"),
            dict(requirement="独立外部验证",status="not_completed_existing_material_exposed",evidence="validation_role_ledger.parquet"),
            dict(requirement="同人临床组学与IVUS",status="interface_only_no_private_data",evidence="public_HPO_JSON_interface")])
        files = [self.save("draft_requirements", ledger)]
        lines = ["# 心血管整合版实际结果", "", "旧C0核心＋新版输入、解释与验收。反馈单列实验组件，原TV版保留。", "",
            f"四情景分数、轨迹和模块逐项精确复现：{len(checks)}/4；完整背景功能指标精确复现：{len(compare)}/8。",
            f"主检验{len(tests)}项统一校正，q≤0.05为{int(tests.q_value.le(.05).sum())}项。新增独立验证0，临床验证0。", "",
            "## 模块与反馈", "", "| 方法 | 候选记录 | 结构稳定 | 表型通过 | 双门槛且外层固定 |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {r['method']} | {r['candidates']} | {r['stable']} | {r['phenotype']} | {r['both']} |" for r in rows]
        lines += ["", "| 输入 | 方法 | 反馈更新数 | 外层状态 | 数值残差 |", "|---|---|---:|---|---:|"]
        lines += [f"| {r.query} | {r.method} | {r.feedback_updates} | {r.outer_stop} | {r.fixed_point_max_residual:.3g} |" for r in diagnostics.itertuples()]
        lines += ["", "## 完整实测背景的绝对结果", "", "AP不是患者准确率；功能未命中不等于疾病真阴性。", "",
            "| 输入 | 实验 | 方法 | 实测 | 命中 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中排名 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| {r.query} | {r.assay} | {r.method} | {r.measured_genes} | {r.assay_hits} | {r.AP:.8f} | {r.top10_hits} | {r.top20_hits} | {r.top100_hits} | {r.top500_hits} | {r.recall_at_500:.6f} | {r.first_hit_rank} |" for r in metrics.itertuples()]
        lines += ["", "## 表型检验及来源", "", "| 输入 | 方法 | p | 全家族q |", "|---|---|---:|---:|"]
        lines += [f"| {r.query} | {r.method} | {r.p_value:.4f} | {r.q_value:.4f} |" for r in tests.itertuples()]
        lines += ["", "## 科研与工程边界", "", f"固定成员队列/组织比较{len(cohort)}项；完整效应、样本数及缺失见cohort_associations.parquet。",
            "PESA仅开发折拟合缩放，MESA时序未核实，组织为斑块与邻近早期病变；全部属于已暴露开发复核。",
            "模块反馈来自原始边的有限重加权，内层数值收敛不保证外层模块固定。未固定状态完整保留。",
            "HiPhive保留旧系统知识辅助入口，本轮未重算四情景官方结果；未使用旧查询缓存冒充当前结果。",
            "新模块检验与旧16项共同组成20项家族，原封存结果不改写；不把同名C0重复计数。",
            "单HPO删除不可评价；联合输入删除是问题变化诊断。路径是实际图支持，删点不是敲除，数值轨迹不是生物时间。",
            "本轮整合收益是功能完整、输入可审计和结果可追溯；算法是否改善以绝对结果与配对差异表判断，默认C0保持。", "",
            "## 使用", "", "运行python scripts/run_cardio_integrated.py；封存后同命令只读核验。",
            "新查询：python scripts/query_cardio_integrated.py --input examples/cardio_integrated_query.json --output outputs/cardio_integrated_query/example。",
            "方案：docs/cardio_integrated_plan_20261114.md；使用及迁移：CARDIO_INTEGRATED_GUIDE.md。", ""]
        report = self.out / "report_zh.md"
        report.write_text("\n".join(lines), encoding="utf-8")
        # A portable browser view needs no service, GPU or external web assets.
        html = self.out / "report.html"
        html.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>心血管整合版结果</title>'
            '<style>body{max-width:1250px;margin:32px auto;padding:0 24px;font:16px/1.6 system-ui}table{border-collapse:collapse;font-size:13px}th,td{padding:6px;border:1px solid #ccd}pre{white-space:pre-wrap}h1,h2{color:#17445c}</style>'
            '<h1>心血管整合版结果</h1><p>旧C0核心＋输入、解释与验收；详见同目录Markdown和Parquet。</p>'
            + pd.DataFrame(rows).to_html(index=False,escape=True) + '<h2>完整功能指标</h2>'
            + metrics[["query","assay","method","measured_genes","assay_hits","AP","top10_hits","top20_hits","top100_hits","top500_hits","first_hit_rank"]].to_html(index=False,escape=True)
            + '<h2>完整说明</h2><pre>' + escape("\n".join(lines)) + '</pre></html>', encoding="utf-8")
        metrics.to_csv(self.out / "functional_comparison.csv", index=False, encoding="utf-8-sig")
        tests.to_csv(self.out / "phenotype_tests.csv", index=False, encoding="utf-8-sig")
        files += [report, html, self.out / "scientific_summary.json", self.out / "functional_comparison.csv", self.out / "phenotype_tests.csv"]
        self.complete("report", files, baseline_functional_results_exact=True)

    def seal(self) -> None:
        protocol = json.loads((self.out / "scientific_protocol.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, protocol["inputs"])
        tests = json.loads((self.out / "test_complete.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, tests["source_hashes"])
        summary = json.loads((self.out / "scientific_summary.json").read_text(encoding="utf-8"))
        entry = self.root / "CARDIO_INTEGRATED_ENTRY.md"
        entry.write_text("# 心血管整合版当前入口\n\n"
            f"运行{self.c['run_id']}已完成。C0四情景精确复现；旧默认核心保持，反馈单列实验。\n\n"
            f"[实际结果]({self.c['output']}/report_zh.md) · [浏览器报告]({self.c['output']}/report.html) · "
            "[方案](docs/cardio_integrated_plan_20261114.md) · [使用迁移](CARDIO_INTEGRATED_GUIDE.md)\n\n"
            f"完整测试{tests['tests_passed']}项通过。新增独立及临床验证0。\n\n"
            "执行 `python scripts/run_cardio_integrated.py`；封存后只读核验。\n", encoding="utf-8")
        files = [p for folder in [self.out,self.proc] for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"] + [entry]
        write_json(self.out / "completion_manifest.json", dict(status="complete",run_id=self.c["run_id"],
            created_utc=datetime.now(timezone.utc).isoformat(), inputs=protocol["inputs"], outputs=relative_hashes(self.root,files),
            scientific_summary=summary, portable_relative_paths=True, tests_passed=tests["tests_passed"]))
        common.LOGGER.info("integrated_cycle_sealed run_id=%s",self.c["run_id"])
