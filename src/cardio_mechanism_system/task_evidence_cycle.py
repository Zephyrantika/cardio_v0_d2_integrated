"""Finite factorial diagnosis of task evidence versus propagation."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics import average_precision_score
import yaml

from cardio_mechanism_system.context_effect import complete_metrics
from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle
from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS, relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.statistics import benjamini_hochberg
from cardio_mechanism_system.task_evidence import (
    METHODS, borrowed_positives, first_step, matched_pathway_controls,
    paired_contrasts, pathway_features, task_boundary,
)

LOGGER = logging.getLogger(__name__)
FOCUS = (("LDL_rich", "any"), ("goedeke2021", "decrease"))


class TaskEvidenceCycle(ContextEffectCycle):
    """Each stage verifies previous bytes; completed runs become read-only."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proc, self.out = (self.root/self.c[k] for k in ("processed", "output"))
        for path in (self.proc, self.out):
            if not path.resolve().is_relative_to(self.root) or path.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe task diagnosis output")
            path.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def freeze(self) -> None:
        """Lock the finite design without reading any functional outcome rows."""
        if self.done("freeze"):
            return
        for name in [self.config_path, self.c["plan"], "AGENTS.md", "CARDIO_TASK_EVIDENCE_ENTRY.md",
                "scripts/run_cardio_task_evidence.py", "src/cardio_mechanism_system/task_evidence.py",
                "src/cardio_mechanism_system/task_evidence_cycle.py", "tests/cardio_system/test_task_evidence.py"]:
            self.input(name)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"])
        verify_hashes(self.root, parent["outputs"])
        self.inputs.update(parent["inputs"])
        self.inputs.update(parent["outputs"])
        # Register source code too: moving a script must not silently change the operator.
        for name in ["joint_model", "context_effect", "context_effect_cycle", "joint_cycle", "statistics", "data_optimization", "io"]:
            self.input("src/cardio_mechanism_system/"+name+".py")
        self.input("src/phenotype_network_v0/graph/graph_builder.py")
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, methods=list(METHODS),
            created_utc=datetime.now(timezone.utc).isoformat(), outcomes_used_to_select_features=False,
            previous_outcomes_exposed=True, source_independence_established=False, new_blind_validation=False))
        self.count("frozen_parent_assets", len(parent["inputs"])+len(parent["outputs"]), len(parent["inputs"])+len(parent["outputs"]))
        self.complete("freeze", [path])

    def prepare(self) -> None:
        """Construct audited memberships and random controls only from allowed inputs."""
        if self.done("prepare"):
            return
        nodes = self.read(self.c["graph"]+"/node_map.parquet")
        members = self.read(self.c["reactome"]+"/gene_pathway.parquet")
        metadata = self.read(self.c["reactome"]+"/pathways.parquet")
        hierarchy = self.read(self.c["reactome"]+"/hierarchy.parquet")
        features = self.read(self.c["features"])
        self.input(self.c["reactome_raw"])
        selected = [p["id"] for p in self.c["task_pathways"]]
        summary, audit = pathway_features(members, metadata, features,
            nodes.loc[nodes.node_type.eq("pathway"), "node_id"].tolist())
        controls, pools = matched_pathway_controls(summary, hierarchy, selected,
            pool_size=self.c["controls"]["pool_size"], draws=self.c["controls"]["draws"], seed=self.c["seed"])
        # Source tables carry original IDs and raw line locators, but no per-association PMID.
        evidence = audit.loc[audit.pathway_id.isin(selected)].copy()
        evidence["raw_source"] = self.c["reactome_raw"]
        evidence["url"] = "https://reactome.org/PathwayBrowser/#/"+evidence.pathway_id
        evidence["role"] = "existing_background_task_representation"
        evidence["cell_context"] = "unknown"
        evidence["perturbation_condition"] = "unknown"
        evidence["publication_isolation"] = "unknown_no_association_PMID_in_archived_mapping"
        evidence["new_independent_experiment"] = False
        evidence["functional_labels_used_for_prediction"] = False
        selected_summary = summary.loc[summary.pathway_id.isin(selected)].copy()
        selected_summary["boundary_mass"] = self.c["task_mass"]/len(selected)
        source = self.read(self.c["reactome"]+"/gene_pathway_decisions.parquet")
        source_audit = source.loc[source.pathway_id.isin(selected)].copy()
        source_audit["used_as_task_membership"] = list(zip(source_audit.gene_id, source_audit.pathway_id))
        pairs = set(zip(evidence.loc[evidence.used, "gene_id"], evidence.loc[evidence.used, "pathway_id"]))
        source_audit["used_as_task_membership"] = source_audit.used_as_task_membership.map(lambda p:p in pairs)
        ledger = pd.DataFrame([
            dict(source_id="Reactome_v97", role="existing_graph_task_representation", used_for_prediction=True,
                independent_new_experiments=0, publication_isolation="unknown_aggregated_archived_mapping"),
            dict(source_id="HPO_STRING_frozen", role="existing_graph", used_for_prediction=True,
                independent_new_experiments=0, publication_isolation="inherited_unknown_full_publication_overlap"),
            dict(source_id="CCLE_HuH7", role="control_matching_only", used_for_prediction=False,
                independent_new_experiments=0, publication_isolation="background_reference"),
            dict(source_id="functional_assays", role="evaluation_only_after_freeze", used_for_prediction=False,
                independent_new_experiments=0, publication_isolation="previously_exposed_development_endpoints"),
        ])
        paths = [self.save("pathway_features", summary), self.save("membership_audit", audit),
            self.save("task_evidence", evidence, readable=True), self.save("task_source_record_audit", source_audit),
            self.save("task_pathways", selected_summary, readable=True), self.save("matched_controls", controls, readable=True),
            self.save("matching_pools", pools), self.save("source_roles", ledger, readable=True)]
        self.count("Reactome_membership_features", len(members), int(audit.used.sum()), int((~audit.feature_known).sum()))
        self.count("task_raw_source_rows", len(source_audit), int(source_audit.used_as_task_membership.sum()), int(source_audit.gene_id.isna().sum()))
        self.count("selected_existing_memberships", len(audit), int(evidence.used.sum()))
        self.count("matched_control_draws", self.c["controls"]["draws"], controls.draw.nunique())
        self.complete("prepare", paths, new_studies=0, task_source_independence="unknown")

    def graph(self) -> tuple[pd.DataFrame, JointOperator]:
        """Reconstruct the original sparse operator and relation budgets."""
        nodes = self.read(self.c["graph"]+"/node_map.parquet")
        relations = {r:load_npz(self.input(self.c["graph"]+"/A_"+r+".npz")).tocsr() for r in RELATIONS}
        if any(m.shape != (len(nodes), len(nodes)) for m in relations.values()):
            raise ValueError("Relation/node dimensions differ")
        baseline = yaml.safe_load(self.input(self.c["baseline_config"]).read_text(encoding="utf-8"))
        operator = JointOperator.from_relations(relations, baseline["relation_budget"])
        sums = np.asarray(operator.kernel.sum(axis=1)).ravel()
        if not np.allclose(sums[operator.degrees>0], 1., atol=1e-12):
            raise ValueError("Non-normalized original operator")
        return nodes, operator

    def predict(self) -> None:
        """Freeze every real and null gene score before reading assay outcomes."""
        if self.done("predict"):
            return
        nodes, operator = self.graph()
        gi = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        genes = nodes.loc[nodes.node_type.eq("gene"), "node_id"].to_numpy()
        selected = [p["id"] for p in self.c["task_pathways"]]
        controls = self.read(self.proc/"matched_controls.parquet")
        integrated = json.loads(self.input(self.c["integrated_config"]).read_text(encoding="utf-8"))
        records, checks, diagnostics, paths = [], [], [], []
        for query in self.c["queries"]:
            name = query["name"]
            b0 = task_boundary(nodes, query["hpo_ids"], query["weights"])
            b1 = task_boundary(nodes, query["hpo_ids"], query["weights"], selected, task_mass=self.c["task_mass"])
            r0 = sparse_graph_solve(operator, b0, np.zeros(len(nodes)), **self.c["solver"])
            r1 = sparse_graph_solve(operator, b1, np.zeros(len(nodes)), **self.c["solver"])
            reference = self.read(integrated["processed"]+"/potentials/"+name+"/C0_clamped_Leiden.parquet")
            if not np.array_equal(reference.node_index, nodes.node_index) or not np.array_equal(reference.score, r0.scores):
                raise ValueError("Original C0 scores failed exact reproduction")
            checks.append(dict(query=name, exact_node_scores=True, nodes=len(nodes)))
            scores = dict(zip(METHODS, [first_step(operator.kernel, b0, continuation=self.c["solver"]["continuation"])[gi],
                r0.scores[gi], first_step(operator.kernel, b1, continuation=self.c["solver"]["continuation"])[gi], r1.scores[gi]], strict=True))
            for method, values in scores.items():
                records.append(pd.DataFrame(dict(query=name, method=method, gene_id=genes, score=values)))
            for method, result in [(METHODS[1], r0), (METHODS[3], r1)]:
                diagnostics.append(dict(query=name, method=method, **result.diagnostics))
            paths.append(self.save("node_scores/"+name, pd.DataFrame(dict(node_index=nodes.node_index,
                D0_boundary=b0, D1_boundary=b1, B_C0_score=r0.scores, D_task_score=r1.scores))))
            # Only the primary lipid query needs 199 matched nulls. Secondary query remains complete.
            if name != "lipid":
                continue
            null_direct, null_propagated = {}, {}
            draws, batch = self.c["controls"]["draws"], self.c["controls"]["batch_size"]
            for start in range(0, draws, batch):
                ids = list(range(start, min(draws, start+batch)))
                boundaries = np.column_stack([task_boundary(nodes, query["hpo_ids"], query["weights"],
                    controls.loc[controls.draw.eq(d), "control_pathway_id"].tolist(), task_mass=self.c["task_mass"]) for d in ids])
                direct = first_step(operator.kernel, boundaries, continuation=self.c["solver"]["continuation"])[gi]
                result = sparse_graph_solve(operator, boundaries, np.zeros(len(nodes)), **self.c["solver"])
                for column, draw in enumerate(ids):
                    null_direct[f"draw_{draw:03d}"] = direct[:, column]
                    null_propagated[f"draw_{draw:03d}"] = result.scores[gi, column]
                diagnostics.append(dict(query=name, method="matched_null_batch", first_draw=start, **result.diagnostics))
                LOGGER.info("task_null_prediction query=%s completed=%d total=%d", name, ids[-1]+1, draws)
            paths += [self.save("null_direct", pd.DataFrame(dict(gene_id=genes, **null_direct))),
                self.save("null_propagated", pd.DataFrame(dict(gene_id=genes, **null_propagated)))]
        paths += [self.save("gene_scores", pd.concat(records, ignore_index=True)),
            self.save("baseline_reproduction", pd.DataFrame(checks), readable=True),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics), readable=True)]
        marker = self.out/"predictions_frozen.json"
        write_json(marker, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths),
            created_utc=datetime.now(timezone.utc).isoformat(), functional_outcomes_read=False,
            cell_specific_task_evidence=False, strict_source_independence_established=False))
        self.count("complete_gene_scores", len(genes), len(genes)*len(METHODS)*len(self.c["queries"]))
        self.complete("predict", [*paths, marker], outcomes_read=False)

    def evaluate(self) -> None:
        """Preserve whole universes and evaluate all methods and directions."""
        if self.done("evaluate"):
            return
        frozen = json.loads(self.input(self.out/"predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, frozen["inputs"])
        verify_hashes(self.root, frozen["outputs"])
        facts = self.read(self.c["recovery"]+"/repaired_facts.parquet")
        registry = self.read(self.c["recovery"]+"/assay_registry.parquet")
        if facts.duplicated(["assay_id", "gene_id"]).any() or registry.assay_id.duplicated().any():
            raise ValueError("Nonunique repaired functional identity")
        all_scores = self.read(self.proc/"gene_scores.parquet")
        evidence = self.read(self.proc/"task_evidence.parquet")
        task_genes = set(evidence.loc[evidence.used, "gene_id"])
        features = self.read(self.c["features"]).set_index("gene_id")
        null_tables = {METHODS[2]:self.read(self.proc/"null_direct.parquet").set_index("gene_id"),
            METHODS[3]:self.read(self.proc/"null_propagated.parquet").set_index("gene_id")}
        metrics, continuous, intervals, positives, coverage, nulls = [], [], [], [], [], []
        for query in self.c["queries"]:
            name = query["name"]
            table = all_scores.loc[all_scores["query"].eq(name)].pivot(index="gene_id", columns="method", values="score")
            for assay in registry.itertuples(index=False):
                target_all = facts.loc[facts.assay_id.eq(assay.assay_id)].copy().reset_index(drop=True)
                borrowed = borrowed_positives(facts, assay.study_id)
                for scope in ["all_measured", "no_borrowed_positive"]:
                    target = target_all if scope == "all_measured" else target_all.loc[~target_all.gene_id.isin(borrowed)].reset_index(drop=True)
                    aligned = table.reindex(target.gene_id)
                    if aligned.isna().any().any() or target.empty:
                        raise ValueError("Missing complete-universe gene score")
                    scores = {m:aligned[m].to_numpy(float) for m in METHODS}
                    meta = dict(query=name, assay=assay.assay_id, study_id=assay.study_id,
                        scope=scope, universe="repaired_full", cell_context=assay.cell_context,
                        previously_exposed=True, source_independence_established=False)
                    if assay.binary_kind == "none":
                        for method, score in scores.items():
                            continuous.append(dict(**meta, method=method, measured_genes=len(target),
                                signed_effect_spearman=rank_correlation(pd.Series(score), target.effect),
                                absolute_effect_spearman=rank_correlation(pd.Series(score), target.effect.abs()), binary_rule_created=False))
                        continue
                    for direction in ["any", "increase", "decrease"]:
                        labels = ((target.detected_increase.fillna(False)|target.detected_decrease.fillna(False)) if direction == "any"
                            else target["detected_"+direction].fillna(False)).to_numpy(bool)
                        for method, score in scores.items():
                            metrics.append(dict(**meta, direction=direction, method=method,
                                **complete_metrics(target.gene_id.to_numpy(), labels, score, top_k=self.c["evaluation"]["top_k"])))
                        if (assay.assay_id, direction) not in FOCUS or name != "lipid":
                            continue
                        if 0 < labels.sum() < len(labels):
                            intervals.append(paired_contrasts(labels, scores, draws=self.c["evaluation"]["bootstrap_draws"],
                                seed=self.c["seed"]).assign(**meta, direction=direction))
                        supported = target.gene_id.isin(task_genes).to_numpy()
                        for label, ymask in [("author_detected", labels), ("measured_not_detected", ~labels)]:
                            coverage.append(dict(**meta, direction=direction, outcome_group=label,
                                genes=int(ymask.sum()), direct_task_supported=int((ymask&supported).sum()),
                                direct_HPO_supported=int((ymask&(scores[METHODS[0]]>0)).sum()),
                                total_task_genes=len(task_genes), biological_negative_claim=False))
                        if scope != "all_measured":
                            continue
                        audit = target.loc[labels, ["gene_id", "source_symbol", "source_record"]].copy()
                        audit["direct_task_supported"] = audit.gene_id.isin(task_genes)
                        audit["other_study_known_hit"] = audit.gene_id.isin(borrowed)
                        audit["PPI_degree"] = audit.gene_id.map(features.PPI_degree)
                        for method, score in scores.items():
                            order = np.lexsort((target.gene_id.to_numpy().astype(np.int64), -score))
                            ranks = pd.Series(np.argsort(order)+1, index=target.gene_id)
                            audit[method+"_rank"] = audit.gene_id.map(ranks)
                            audit[method+"_score"] = audit.gene_id.map(pd.Series(score, index=target.gene_id))
                        audit["diagnostic_category"] = np.select([
                            audit[METHODS[3]+"_rank"].le(500), ~audit.direct_task_supported,
                            audit[METHODS[2]+"_rank"].le(500)&audit[METHODS[3]+"_rank"].gt(500)],
                            ["D_top500", "no_direct_selected_task_membership", "direct_top500_lost_after_propagation"],
                            default="task_evidence_present_but_rank_beyond500")
                        positives.append(audit.assign(**meta, direction=direction, category_is_causal=False))
                        for method, null_table in null_tables.items():
                            values = null_table.reindex(target.gene_id).to_numpy(float)
                            for draw in range(values.shape[1]):
                                score = values[:, draw]
                                order = np.lexsort((target.gene_id.to_numpy().astype(np.int64), -score))
                                nulls.append(dict(**meta, direction=direction, method=method, draw=draw,
                                    AP=float(average_precision_score(labels, score)),
                                    top500_hits=int(labels[order[:500]].sum())))
                LOGGER.info("task_evaluated query=%s assay=%s", name, assay.assay_id)
        metric_table = pd.DataFrame(metrics)
        reference = self.read(self.c["reference_metrics"])
        old = reference.loc[reference.method.eq("C0_baseline")&reference.universe.eq("repaired_full")]
        new = metric_table.loc[metric_table.method.eq(METHODS[1])&metric_table.scope.eq("all_measured")]
        comparison = new.merge(old, on=["query", "assay", "direction"], suffixes=("", "_old"), validate="one_to_one")
        checks = pd.DataFrame([dict(metric=k, groups=len(comparison), exact=np.array_equal(comparison[k], comparison[k+"_old"], equal_nan=True))
            for k in ["AP", "measured_genes", "assay_hits", "top500_hits", "first_hit_rank", "positive_rank_median"]])
        if len(comparison) != 66 or not checks.exact.all():
            raise ValueError("Repaired baseline functional metrics differ")
        paths = [self.save("functional_metrics", metric_table, readable=True),
            self.save("continuous_metrics", pd.DataFrame(continuous), readable=True),
            self.save("paired_contrasts", pd.concat(intervals, ignore_index=True), readable=True),
            self.save("positive_gene_diagnosis", pd.concat(positives, ignore_index=True), readable=True),
            self.save("evidence_coverage", pd.DataFrame(coverage), readable=True),
            self.save("null_metrics", pd.DataFrame(nulls), readable=True), self.save("baseline_metric_checks", checks, readable=True)]
        self.count("repaired_functional_facts", len(facts), len(facts), int(facts.gene_id.isna().sum()))
        self.count("all_binary_metric_groups", len(metrics), len(metrics))
        self.complete("evaluate", paths, baseline_exact_groups=66, new_independent_validation=False)

    def decide(self) -> None:
        """Record every planned contrast; no selection by the most favorable endpoint."""
        if self.done("decision"):
            return
        metrics = self.read(self.proc/"functional_metrics.parquet")
        contrasts = self.read(self.proc/"paired_contrasts.parquet")
        null = self.read(self.proc/"null_metrics.parquet")
        focus = metrics.loc[metrics["query"].eq("lipid")&metrics.scope.eq("all_measured")]
        rows = []
        for assay, direction in FOCUS:
            observed = focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].set_index("method")
            for method in [METHODS[2], METHODS[3]]:
                part = null.loc[null.assay.eq(assay)&null.direction.eq(direction)&null.method.eq(method)]
                if len(part) != self.c["controls"]["draws"]:
                    raise ValueError("Incomplete matched controls")
                rows.append(dict(assay=assay, direction=direction, method=method,
                    observed_AP=float(observed.loc[method, "AP"]), null_median_AP=float(part.AP.median()),
                    AP_p=float((1+part.AP.ge(observed.loc[method, "AP"]).sum())/(len(part)+1)),
                    observed_top500=int(observed.loc[method, "top500_hits"]), null_median_top500=float(part.top500_hits.median()),
                    top500_p=float((1+part.top500_hits.ge(observed.loc[method, "top500_hits"]).sum())/(len(part)+1)),
                    draws=len(part), exchangeability="approximate_pathway_features_only"))
        null_summary = pd.DataFrame(rows)
        null_summary["AP_q"] = benjamini_hochberg(null_summary.AP_p.to_numpy(float))
        gates = []
        for method in [METHODS[2], METHODS[3]]:
            rules = {}
            for assay, direction in FOCUS:
                part = focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].set_index("method")
                rules[assay+"_AP_above_C0"] = bool(part.loc[method, "AP"]>part.loc[METHODS[1], "AP"])
                rules[assay+"_Top500_not_lower"] = bool(part.loc[method, "top500_hits"]>=part.loc[METHODS[1], "top500_hits"])
                rules[assay+"_matched_q_at_most_005"] = bool(null_summary.loc[null_summary.assay.eq(assay)&null_summary.method.eq(method), "AP_q"].item()<=.05)
            primary = contrasts.loc[contrasts.assay.eq("LDL_rich")&contrasts.scope.eq("all_measured")]
            if method == METHODS[3]:
                low = primary.loc[primary.contrast.eq(METHODS[3]+"__minus__"+METHODS[1]), "difference_ci_low"].item()
            else:
                # C-B is not a factorial main contrast: compute it explicitly with the same frozen resampling.
                facts = self.read(self.c["recovery"]+"/repaired_facts.parquet")
                target = facts.loc[facts.assay_id.eq("LDL_rich")]
                labels = (target.detected_increase.fillna(False)|target.detected_decrease.fillna(False)).to_numpy(bool)
                table = self.read(self.proc/"gene_scores.parquet")
                scores = table.loc[table["query"].eq("lipid")].pivot(index="gene_id", columns="method", values="score").reindex(target.gene_id)
                from cardio_mechanism_system.trait_cells import paired_ap_bootstrap
                extra = paired_ap_bootstrap(labels.astype(int), {m:scores[m].to_numpy() for m in [METHODS[1], method]},
                    draws=self.c["evaluation"]["bootstrap_draws"], seed=self.c["seed"], baseline=METHODS[1])
                low = extra.difference_ci_low.item()
                extra_path = self.save("C_vs_C0_bootstrap", extra, readable=True)
            rules["Emmer_AP_difference_lower_positive"] = bool(low>0)
            gates.extend(dict(method=method, rule=k, passed=v) for k,v in rules.items())
            gates.append(dict(method=method, rule="all_gates", passed=all(rules.values())))
        gate_table = pd.DataFrame(gates)
        qualified = gate_table.loc[gate_table.rule.eq("all_gates")&gate_table.passed, "method"].tolist()
        diagnostic_rows = []
        for assay, direction in FOCUS:
            part = focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].set_index("method")
            ap = part.AP.to_dict()
            diagnostic_rows.append(dict(assay=assay, direction=direction,
                evidence_gain_without_iteration=ap[METHODS[2]]-ap[METHODS[0]],
                evidence_gain_with_iteration=ap[METHODS[3]]-ap[METHODS[1]],
                iteration_gain_old_evidence=ap[METHODS[1]]-ap[METHODS[0]],
                iteration_gain_task_evidence=ap[METHODS[3]]-ap[METHODS[2]],
                interaction=(ap[METHODS[3]]-ap[METHODS[2]])-(ap[METHODS[1]]-ap[METHODS[0]]),
                causal_fraction_identified=False))
        decision = self.out/"decision.json"
        write_json(decision, dict(default_changed=False, qualified_ranking_candidates=qualified,
            mechanism_modules_retested=False, module_retest_required=bool(qualified),
            source_independence_established=False, independent_studies_added=0, new_blind_validation=False,
            next_action="separate_frozen_module_retest_and_source_audit" if qualified else "retain_C0_use_factorial_diagnosis_do_not_search_weights"))
        self.count("ranking_candidates_checked", 2, len(qualified))
        self.complete("decision", [self.save("null_summary", null_summary, readable=True),
            self.save("decision_rules", gate_table, readable=True), self.save("factorial_diagnosis", pd.DataFrame(diagnostic_rows), readable=True),
            extra_path, decision], default_changed=False)

    def report(self) -> None:
        """Deliver absolute outcomes, controls, sources and an actionable diagnosis."""
        if self.done("report"):
            return
        metrics = self.read(self.proc/"functional_metrics.parquet")
        contrasts = self.read(self.proc/"paired_contrasts.parquet")
        null = self.read(self.proc/"null_summary.parquet")
        coverage = self.read(self.proc/"evidence_coverage.parquet")
        paths = self.read(self.proc/"task_pathways.parquet")
        positives = self.read(self.proc/"positive_gene_diagnosis.parquet")
        decision = json.loads(self.input(self.out/"decision.json").read_text(encoding="utf-8"))
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        focus = metrics.loc[metrics["query"].eq("lipid")&metrics.scope.eq("all_measured")]
        names = dict(zip(METHODS, ["A 原表型一次入流", "B 原C0", "C 任务知识一次入流", "D 任务知识持续传播"], strict=True))
        lines = ["# LDL摄取：任务相关证据与传播的对照结果", "", f"运行：{self.c['run_id']}。本轮为已暴露数据的开发诊断，默认不变；不是新增独立验证。", "",
            "## 具体实现", "", "四组固定原图、关系预算与求解器。A/C为alpha*Q*b的一次基因入流，B/D为相同Q上的持续边界求解；A/C仍使用同一网络归一化，不称纯查表。D0边界全为原HPO；D1为0.5原HPO＋0.5均分六个Reactome任务通路。没有把功能标签放入预测。",
            "任务通路来自已在图中的Reactome v97，属于重新利用背景知识，新增独立研究0。没有训练模型或调整权重。两个查询、13条件、三个既定二元方向和连续读数完整保留。", "",
            "| 任务过程 | ID | 原图成员 |", "| --- | --- | ---: |"]
        for row in paths.itertuples(index=False):
            lines.append(f"| {row.pathway_name.strip()} | {row.pathway_id} | {row.members} |")
        for assay, direction in FOCUS:
            lines += ["", f"## 完整修复总体：{assay}/{direction}", "", "| 方法 | 受测 | 阳性 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中 | 阳性排名中位数 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for row in focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].itertuples(index=False):
                lines.append(f"| {names[row.method]} | {row.measured_genes} | {row.assay_hits} | {row.AP:.8f} | {row.top10_hits} | {row.top20_hits} | {row.top100_hits} | {row.top500_hits} | {row.recall_at_500:.5f} | {row.first_hit_rank} | {row.positive_rank_median} |")
        lines += ["", "## 哪一部分起作用", "", "| 终点 | AP对比 | 差值 | 95%描述区间 |", "| --- | --- | ---: | --- |"]
        for row in contrasts.loc[contrasts.scope.eq("all_measured")].itertuples(index=False):
            lines.append(f"| {row.assay}/{row.direction} | {row.contrast} | {row.AP_difference:+.8f} | [{row.difference_ci_low:+.8f}, {row.difference_ci_high:+.8f}] |")
        lines += ["", "500次成对基因bootstrap没有消除基因相关性，不是独立研究置信区间；相互作用不是数据/算法的因果占比。", "",
            "## 199组匹配随机任务对照", "", "排除目标通路及祖先/后代；近似匹配成员数、成员PPI连接度、HuH7表达和表达缺失比例。实际距离、匹配池和每次种子均交付；通路生物学不完全可交换。四项AP检验统一BH。", "",
            "| 终点 | 方法 | 实际AP | 随机AP中位数 | AP p | AP q | 实际Top500 | 随机Top500中位数 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in null.itertuples(index=False):
            lines.append(f"| {row.assay} | {row.method} | {row.observed_AP:.8f} | {row.null_median_AP:.8f} | {row.AP_p:.4f} | {row.AP_q:.4f} | {row.observed_top500} | {row.null_median_top500} |")
        lines += ["", "## 证据覆盖和逐阳性诊断", "", "| 终点 | 分组 | 基因 | 直接任务支持 | 直接HPO支持 |", "| --- | --- | ---: | ---: | ---: |"]
        for row in coverage.loc[coverage.scope.eq("all_measured")].itertuples(index=False):
            lines.append(f"| {row.assay} | {row.outcome_group} | {row.genes} | {row.direct_task_supported} | {row.direct_HPO_supported} |")
        for assay, group in positives.groupby("assay", sort=False):
            counts = group.diagnostic_category.value_counts().to_dict()
            lines += ["", f"{assay}逐阳性失分类别：{counts}。类别是描述性定位，不分配因果贡献。"]
        lines += ["", "排除其他研究已知阳性范围单列于完整指标和paired_contrasts，不能与完整总体直接比较AP。实测未检出只代表该实验未检出；无注释和未测不当确认阴性。TopK并列期望命中与实际数值GeneID破同分结果一并保存。", "",
            "## 来源与结论边界", "", "逐关联保留原基因ID、原始行号、证据码、通路URL、角色和缺失条件。归档映射缺逐关联PMID，因此D1与背景的完整论文独立性未知；没有读取评价标签生成预测，不等于排除了数据库间知识重叠。未借此声称严格无泄漏的新发现。所有来源不明记录仍在审计表，未伪造独立来源过滤。",
            "当前任务证据不是HuH7特异干预证据；高血清LDL、摄取方向、受体丰度与CAD保持分层。未知来源和条件不因指标变化自动消失。", "",
            "## 决策、测试和迁移", "", f"通过全部排序门槛的候选：{decision['qualified_ranking_candidates']}。默认改变=False；本轮模块重验=False。",
            "排序门槛要求两终点AP都超过C0、Top500均不下降、Emmer差值描述区间下界>0且两终点匹配AP q<=0.05。未通过不再调权重或挑通路。通过只允许进入另行冻结的模块稳定性/表型特异性复验和来源核查，不继承历史模块结论。",
            f"全套测试：{tests['summary']}。原C0两查询逐节点及66组功能指标精确复现。",
            "完整文件：functional_metrics.csv、continuous_metrics.csv、paired_contrasts.csv、null_summary.csv、factorial_diagnosis.csv、positive_gene_diagnosis.csv、evidence_coverage.csv。Parquet包含完整预测、199组随机预测、证据来源行和匹配池。",
            "执行python scripts/run_cardio_task_evidence.py；--stage verify只读核验。封存后同命令只读；迁移需复制completion_manifest中登记的相对路径文件。CPU/Python3.11，无新安装和下载。", ""]
        path = self.out/"report_zh.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        self.complete("report", [path])

    def seal(self) -> None:
        """Seal only after all finite stages complete successfully."""
        for stage in ["freeze", "prepare", "predict", "evaluate", "decision", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Incomplete task evidence stage: "+stage)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), runtime=runtime_versions(), default_changed=False,
            new_independent_studies=0, new_blind_validation=False, strict_source_independence_established=False))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Run or resume the fixed design, then make subsequent calls read-only."""
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        actions = dict(freeze=self.freeze, prepare=self.prepare, predict=self.predict, evaluate=self.evaluate,
            decision=self.decide, test=self.tests, report=self.report)
        if stage != "all" and stage not in actions:
            raise ValueError("Unknown task diagnosis stage")
        for name, action in actions.items():
            action()
            if stage == name:
                return
        self.seal()
