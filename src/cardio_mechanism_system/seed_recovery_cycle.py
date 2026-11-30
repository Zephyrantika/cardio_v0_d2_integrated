"""Finite, audited label-assisted network recoverability diagnostics."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cardio_mechanism_system.context_effect import complete_metrics
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator
from cardio_mechanism_system.network_methods_cycle import NetworkMethodsCycle
from cardio_mechanism_system.seed_recovery import (
    METHODS, RECOVERY_METHODS, evaluation_indices, matched_seed_sets, receiving_ppi, split_hits,
)
from cardio_mechanism_system.typed_graph import typed_solve

LOGGER = logging.getLogger(__name__)


class SeedRecoveryCycle(NetworkMethodsCycle):
    """Functional labels enter temporary seed vectors, never graph construction."""

    def __init__(self, root: Path, config: Path) -> None:
        super().__init__(root, config)
        self.nodes, self.relations, self.settings = self.graph()
        self.gi = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        self.gene_ids = self.nodes.iloc[self.gi].node_id.astype(str).to_numpy()
        self.lookup = dict(zip(self.gene_ids, self.gi, strict=True))
        self.ppi = receiving_ppi(self.relations["gene_gene"])
        self.kernel_c0 = JointOperator.from_relations(self.relations, self.settings["relation_budget"]).kernel
        reference = self.read(self.c["typed_processed"]+"/potentials/lipid/C0.parquet")
        if len(reference) != len(self.nodes) or not np.array_equal(reference.node_index, self.nodes.node_index):
            raise ValueError("Reference node axis differs")
        self.hpo_scores = reference.score.to_numpy(float)

    def freeze(self) -> None:
        """Freeze source bytes, seed fractions and matching before diagnostics."""
        if self.done("freeze"):
            return
        for name in [self.config_path, self.c["plan"], "AGENTS.md", "CARDIO_SEED_RECOVERY_ENTRY.md",
                "scripts/run_cardio_seed_recovery.py", "src/cardio_mechanism_system/seed_recovery.py",
                "src/cardio_mechanism_system/seed_recovery_cycle.py", "tests/cardio_system/test_seed_recovery.py"]:
            self.input(name)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        for key in ["inputs", "outputs"]:
            verify_hashes(self.root, parent[key])
            self.inputs.update(parent[key])
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, methods=list(METHODS), created_utc=datetime.now(timezone.utc).isoformat(),
            diagnostic_uses_known_functional_labels=True, phenotype_model_benchmark=False,
            default_changed=False, graph_modified=False, new_independent_validation=False))
        self.count("frozen_endpoints", len(self.c["endpoints"]), len(self.c["endpoints"]))
        self.complete("freeze", [path])

    @staticmethod
    def hit_labels(frame: pd.DataFrame, direction: str) -> np.ndarray:
        """Keep each author's direction; no new thresholds or negative labels."""
        if direction not in {"any", "increase", "decrease"} or not frame.binary_defined.fillna(False).all():
            raise ValueError("Unsupported diagnostic endpoint labels")
        if direction == "any":
            values = frame.detected_increase.fillna(False)|frame.detected_decrease.fillna(False)
        else:
            values = frame["detected_"+direction].fillna(False)
        return values.to_numpy(bool)

    def ledger(self) -> None:
        """Record distinct evidence classes and keep original fact references."""
        if self.done("ledger"):
            return
        features = self.read(self.t["features"])
        facts = self.read(self.t["recovery"]+"/repaired_facts.parquet")
        lineage = self.read(self.c["lineage"])
        historical = self.read(self.c["historical_ledger"])
        programs = self.read(self.c["programs"])
        task = self.read(self.t["processed"]+"/task_evidence.parquet")
        if (features.gene_id.duplicated().any() or historical.gene_id.duplicated().any()
                or facts.duplicated(["assay_id", "gene_id"]).any()):
            raise ValueError("Duplicate canonical evidence identity")
        audit = []
        for name, table in [("features", features), ("functional", facts), ("lineage", lineage),
                ("historical", historical), ("programs", programs), ("task_membership", task)]:
            unknown = table.loc[~table.gene_id.isin(self.gene_ids)].copy()
            for row in unknown.to_dict("records"):
                audit.append(dict(source=name, original_gene_id=str(row["gene_id"]), reason="outside_graph_gene_axis"))
        paths = [self.save("identifier_audit", pd.DataFrame(audit, columns=["source", "original_gene_id", "reason"]))]
        self.count("evidence_source_identifiers", sum(len(v) for v in [features, facts, lineage, historical, programs, task]),
            sum(len(v) for v in [features, facts, lineage, historical, programs, task])-len(audit), len(audit))
        if audit or set(features.gene_id) != set(self.gene_ids):
            raise ValueError("Unresolved evidence identifiers; inspect identifier_audit")
        ledger = features.set_index("gene_id").loc[self.gene_ids, ["gene_symbol", "type_of_gene", "PPI_degree", "expression_percentile_HuH7", "expression_percentile_HepG2"]].copy()
        actual_degree = np.diff(self.relations["gene_gene"].indptr)[self.gi]
        if not np.array_equal(ledger.PPI_degree, actual_degree):
            raise ValueError("Archived degree feature differs from actual PPI")
        ledger["molecular_degree"] = actual_degree+np.diff(self.relations["gene_pathway"].indptr)[self.gi]
        total = sum(np.diff(a.indptr)[self.gi] for a in self.relations.values())
        ledger["graph_isolated"] = total == 0
        ledger["Reactome_memberships"] = np.diff(self.relations["gene_pathway"].indptr)[self.gi]
        ledger["HPO_associations"] = np.diff(self.relations["gene_hpo"].indptr)[self.gi]
        ledger["HPO_association_direct_experiment_resolved"] = False
        ledger["direct_LDL_HPO"] = ledger.index.isin(lineage.loc[lineage.hpo_id.eq("HP:0003141"), "gene_id"])
        source = lineage.loc[lineage.hpo_id.eq("HP:0003141")].set_index("gene_id")
        ledger["LDL_HPO_contributing_disease_ids"] = [list(source.loc[g, "contributing_disease_ids"]) if g in source.index else [] for g in ledger.index]
        ledger["LDL_HPO_contributing_disease_count"] = ledger.LDL_HPO_contributing_disease_ids.map(len)
        ledger["selected_task_Reactome_member"] = ledger.index.isin(task.loc[task.used, "gene_id"])
        ledger["positive_HPO_C0_score"] = self.hpo_scores[self.gi] > 0
        for column in [v for v in historical if v.startswith("eligible_L2G_source_") or v.startswith("direct_RNA_target_")]:
            ledger["historical_"+column] = historical.set_index("gene_id")[column].reindex(ledger.index).astype(bool)
        qualified = programs.loc[programs.evaluable.fillna(False)&programs.culture_condition_verified.fillna(False)]
        unknown_culture = programs.loc[programs.evaluable.fillna(False)&~programs.culture_condition_verified.fillna(False)]
        ledger["GSE229650_evaluable_known_culture_target"] = ledger.index.isin(qualified.gene_id)
        ledger["GSE229650_evaluable_unknown_culture_target"] = ledger.index.isin(unknown_culture.gene_id)
        for name, frame in [("functional_measured_studies", facts),
                ("functional_detected_studies", facts.loc[facts.detected_increase.fillna(False)|facts.detected_decrease.fillna(False)])]:
            mapping = frame.groupby("gene_id").study_id.agg(lambda values: sorted(set(values)))
            ledger[name] = [list(mapping[g]) if g in mapping.index else [] for g in ledger.index]
        ledger["functional_labels_role"] = "diagnostic_only_not_added_to_graph"
        ledger["L2G_is_colocalization"] = False
        ledger["RNA_response_is_LDL_uptake"] = False
        ledger["unlabelled_is_negative"] = False
        ledger = ledger.reset_index()
        records, splits, endpoint_summary = [], [], []
        for endpoint_number, endpoint in enumerate(self.c["endpoints"]):
            assay, direction = endpoint["assay"], endpoint["direction"]
            frame = facts.loc[facts.assay_id.eq(assay)].copy()
            y = self.hit_labels(frame, direction)
            frame["diagnostic_hit"] = y
            frame["diagnostic_direction"] = direction
            frame["diagnostic_endpoint"] = assay+"/"+direction
            records.append(frame)
            split = split_hits(frame.loc[y, "gene_id"].tolist(), **self.c["split"], seed=self.c["seed"]+100*endpoint_number)
            split["assay"], split["direction"] = assay, direction
            splits.append(split)
            aligned = ledger.set_index("gene_id").loc[frame.gene_id].copy()
            aligned["hit"] = y
            for hit in [True, False]:
                part = aligned.loc[aligned.hit.eq(hit)]
                endpoint_summary.append(dict(assay=assay, direction=direction, author_detected=hit, genes=len(part),
                    isolated_genes=int(part.graph_isolated.sum()), direct_HPO=int(part.direct_LDL_HPO.sum()),
                    selected_task_members=int(part.selected_task_Reactome_member.sum()),
                    positive_HPO_scores=int(part.positive_HPO_C0_score.sum()),
                    expressed_reference_available=int(part.expression_percentile_HuH7.notna().sum()),
                    known_culture_RNA_targets=int(part.GSE229650_evaluable_known_culture_target.sum())))
        registry = []
        for role, path, meaning in [
            ("disease_projected_HPO_association", self.c["lineage"], "Disease-projected association; individual experimental directness unknown"),
            ("PPI_functional_network", self.t["graph"]+"/A_gene_gene.npz", "STRING combined support; not same-cell direct physical interaction"),
            ("Reactome_membership", self.t["processed"]+"/task_evidence.parquet", "Existing process membership; not measured pathway activity"),
            ("expression_background", self.t["features"], "Cell line background; expression is not functional perturbation"),
            ("historical_L2G_and_target_coverage", self.c["historical_ledger"], "Historical source-qualified flags; not new colocalization or new experiments"),
            ("direct_target_RNA_program", self.c["programs"], "Target perturbation program response; culture qualification separate; not mediation"),
            ("functional_diagnostic_labels", self.t["recovery"]+"/repaired_facts.parquet", "Previously exposed author functional endpoints; diagnostic seeds and evaluation only")]:
            self.input(path)
            registry.append(dict(evidence_class=role, source_path=path, interpretation=meaning,
                newly_added_to_graph=False, new_independent_validation=False))
        paths += [self.save("gene_evidence_ledger", ledger), self.save("functional_source_records", facts),
            self.save("diagnostic_endpoint_records", pd.concat(records, ignore_index=True)),
            self.save("split_assignments", pd.concat(splits, ignore_index=True)),
            self.save("endpoint_evidence_summary", pd.DataFrame(endpoint_summary), readable=True),
            self.save("source_role_registry", pd.DataFrame(registry), readable=True),
            self.save("RNA_program_qualification", programs)]
        self.count("canonical_gene_ledger", len(self.gene_ids), len(ledger))
        self.count("original_functional_facts_preserved", len(facts), len(facts))
        self.count("direct_target_program_records", len(programs), len(programs))
        self.complete("ledger", paths, labels_in_graph=False, new_evidence_downloads=0)

    def seed_boundary(self, genes: list[str]) -> np.ndarray:
        """Only explicitly supplied temporary gene seeds can enter this solver."""
        if not genes or len(set(genes)) != len(genes) or not set(genes) <= set(self.lookup):
            raise ValueError("Invalid functional seed identities")
        b = np.zeros(len(self.nodes))
        b[[self.lookup[g] for g in genes]] = 1/len(genes)
        return b

    def predict_seeds(self, boundaries: np.ndarray) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        """Run fixed one-step and full solvers without accepting outcome labels."""
        b = np.asarray(boundaries, float)
        if b.ndim != 2:
            raise ValueError("Expected batch of seed vectors")
        scores, diagnostics = {}, []
        for name, k in [("PPI", self.ppi), ("C0", self.kernel_c0)]:
            scores[name+"_neighbor"] = self.c["solver"]["continuation"]*(k@b)
            result = typed_solve(k, b, np.zeros(len(self.nodes)), **self.c["solver"])
            scores[name+"_clamped"] = result.scores
            diagnostics.append(dict(kernel=name, batch_columns=b.shape[1], **result.diagnostics))
        scores["HPO_C0"] = np.broadcast_to(self.hpo_scores[:, None], b.shape)
        return scores, diagnostics

    def metric_rows(
        self, genes: np.ndarray, y: np.ndarray, ix: np.ndarray, scores: dict[str, np.ndarray],
        indices: np.ndarray, column: int, meta: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Evaluate all methods on an identical complete measured subset."""
        return [dict(**meta, method=method, **complete_metrics(genes[ix], y[ix], values[indices[ix], column],
            top_k=self.c["evaluation"]["top_k"])) for method, values in scores.items()]

    def trials(self) -> None:
        """Recover held-out author hits and rerun all matched seed controls."""
        if self.done("trials"):
            return
        records = self.read(self.proc/"diagnostic_endpoint_records.parquet")
        assignments = self.read(self.proc/"split_assignments.parquet")
        features = self.read(self.proc/"gene_evidence_ledger.parquet")
        absolute, paired, matches, diagnostics, hidden, paths = [], [], [], [], [], []
        for endpoint_number, endpoint in enumerate(self.c["endpoints"]):
            assay, direction = endpoint["assay"], endpoint["direction"]
            frame = records.loc[records.assay_id.eq(assay)].reset_index(drop=True)
            genes, y = frame.gene_id.to_numpy(str), frame.diagnostic_hit.to_numpy(bool)
            indices = np.array([self.lookup[g] for g in genes])
            all_hits = set(genes[y])
            measured_features = features.set_index("gene_id").loc[genes].reset_index()
            selected_splits = assignments.loc[assignments.assay.eq(assay)]
            for (fraction, repeat), split in selected_splits.groupby(["fraction", "repeat"], sort=True):
                meta = dict(assay=assay, direction=direction, fraction=float(fraction), repeat=int(repeat),
                    diagnostic_label_assistance=True, independent_validation=False)
                known = split.loc[split.role.eq("diagnostic_seed"), "gene_id"].tolist()
                match = matched_seed_sets(measured_features, known, all_hits,
                    draws=self.c["matching"]["draws"], pool_size=self.c["matching"]["pool_size"],
                    seed=self.c["seed"]+10000*endpoint_number+1000*int(round(fraction*100))+int(repeat))
                for key, value in meta.items():
                    match[key] = value
                matches.append(match)
                actual, diag = self.predict_seeds(self.seed_boundary(known)[:, None])
                diagnostics.extend(dict(**meta, source="known", batch_start=0, **v) for v in diag)
                ix = evaluation_indices(genes, y, known, [])
                absolute.extend(self.metric_rows(genes, y, ix, actual, indices, 0,
                    dict(**meta, scope="all_measured_minus_known_seeds", source="known", seed_count=len(known))))
                pred = pd.DataFrame(dict(gene_id=self.gene_ids))
                for method, values in actual.items():
                    pred[method] = values[self.gi, 0]
                pred["diagnostic_seed"] = pred.gene_id.isin(known)
                paths.append(self.save(f"known_predictions/{assay}_{fraction}_{repeat}", pred))
                for method, values in actual.items():
                    order = np.lexsort((genes[ix].astype(np.int64), -values[indices[ix], 0]))
                    ranks = np.empty(len(ix), int); ranks[order] = np.arange(1, len(ix)+1)
                    for local in np.flatnonzero(y[ix]):
                        i = ix[local]
                        hidden.append(dict(**meta, method=method, gene_id=genes[i], rank=int(ranks[local]),
                            score=float(values[indices[i], 0]), positive_score=bool(values[indices[i], 0] > 0),
                            PPI_neighbors_in_seed=int(self.relations["gene_gene"][indices[i], [self.lookup[g] for g in known]].getnnz())))
                for start in range(0, self.c["matching"]["draws"], self.c["matching"]["batch_size"]):
                    draws = list(range(start, min(start+self.c["matching"]["batch_size"], self.c["matching"]["draws"])))
                    control_sets = [match.loc[match.draw.eq(draw), "control_gene"].tolist() for draw in draws]
                    b = np.column_stack([self.seed_boundary(gs) for gs in control_sets])
                    null, diag = self.predict_seeds(b)
                    diagnostics.extend(dict(**meta, source="matched_control", batch_start=start, **v) for v in diag)
                    for column, (draw, controls) in enumerate(zip(draws, control_sets, strict=True)):
                        ix = evaluation_indices(genes, y, known, controls)
                        common = dict(**meta, scope="common_measured_minus_both_seed_sets", draw=draw,
                            seed_count=len(known), close_match_fraction=float(match.loc[match.draw.eq(draw), "close_match"].mean()))
                        paired.extend(self.metric_rows(genes, y, ix, actual, indices, 0, dict(**common, source="known")))
                        paired.extend(self.metric_rows(genes, y, ix, null, indices, column, dict(**common, source="matched_control")))
                LOGGER.info("seed_recovery_split_complete assay=%s fraction=%s repeat=%d seeds=%d controls=%d",
                    assay, fraction, repeat, len(known), self.c["matching"]["draws"])
        paths += [self.save("absolute_metrics", pd.DataFrame(absolute), readable=True),
            self.save("paired_control_metrics", pd.DataFrame(paired)), self.save("matched_seed_pairs", pd.concat(matches, ignore_index=True)),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics)), self.save("hidden_hit_diagnosis", pd.DataFrame(hidden))]
        self.count("split_recovery_evaluations", len(absolute), len(absolute))
        self.count("paired_control_evaluations", len(paired), len(paired))
        self.count("audited_matching_pairs", sum(len(v) for v in matches), sum(len(v) for v in matches))
        self.complete("trials", paths, diagnostic_seeds_excluded=True, graph_unchanged=True, seed_scope="functional_label_assisted")

    def summarize(self) -> None:
        """Keep absolute counts, matching quality and paired control uncertainty."""
        if self.done("summarize"):
            return
        a = self.read(self.proc/"absolute_metrics.parquet")
        paired = self.read(self.proc/"paired_control_metrics.parquet")
        matches = self.read(self.proc/"matched_seed_pairs.parquet")
        rows, control_rows = [], []
        group = ["assay", "direction", "fraction", "method"]
        for keys, frame in a.groupby(group, sort=True):
            row = dict(zip(group, keys, strict=True))
            row["splits"] = len(frame)
            for column in ["AP", "top10_hits", "top20_hits", "top100_hits", "top500_hits", "recall_at_500", "measured_genes", "assay_hits", "positive_scored_hits", "positive_scored_genes", "positive_rank_median", "top500_tie_expected_hits"]:
                row[column+"_mean"] = float(frame[column].mean())
                row[column+"_min"] = float(frame[column].min())
                row[column+"_max"] = float(frame[column].max())
            rows.append(row)
        for keys, frame in paired.groupby(group, sort=True):
            meta = dict(zip(group, keys, strict=True))
            point = frame.pivot(index=["repeat", "draw"], columns="source", values="AP")
            delta = (point.known-point.matched_control).groupby("draw").mean()
            tm = frame.groupby("source").AP.mean()
            hits = frame.groupby("source").top500_hits.mean()
            control_rows.append(dict(**meta, known_AP_mean=float(tm.known), matched_AP_mean=float(tm.matched_control),
                AP_difference_mean=float(delta.mean()), paired_difference_draw_q025=float(delta.quantile(.025)),
                paired_difference_draw_q975=float(delta.quantile(.975)),
                descriptive_nonpositive_tail=float((1+int(delta.le(0).sum()))/(1+len(delta))),
                known_top500_mean=float(hits.known), matched_top500_mean=float(hits.matched_control),
                interpretation="matched_draw_distribution_dependent_splits_not_formal_p_or_study_CI"))
        balance = matches.groupby(["assay", "fraction", "repeat"]).agg(pairs=("control_gene", "size"),
            close_match_fraction=("close_match", "mean"), log2_degree_difference_mean=("absolute_log2_degree_ratio", "mean"),
            expression_difference_mean=("expression_absolute_difference", "mean"), maximum_distance_squared=("distance_squared", "max")).reset_index()
        summary = pd.DataFrame(rows)
        decisions = []
        for endpoint in self.c["endpoints"]:
            part = summary.loc[summary.assay.eq(endpoint["assay"])&summary.fraction.eq(.2)].set_index("method")
            control = pd.DataFrame(control_rows)
            control = control.loc[control.assay.eq(endpoint["assay"])&control.fraction.eq(.2)].set_index("method")
            better = [m for m in RECOVERY_METHODS if part.loc[m, "AP_mean"] > part.loc["HPO_C0", "AP_mean"]
                and part.loc[m, "top500_hits_mean"] > part.loc["HPO_C0", "top500_hits_mean"]
                and control.loc[m, "paired_difference_draw_q025"] > 0]
            decisions.append(dict(**endpoint, methods_above_HPO_and_matched_control=better,
                diagnostic_neighborhood_signal=bool(better), inference_scope="supports_followup_not_exclusive_cause"))
        paths = [self.save("absolute_summary", summary, readable=True), self.save("control_summary", pd.DataFrame(control_rows), readable=True),
            self.save("matching_balance", balance, readable=True)]
        path = self.out/"diagnostic_decision.json"
        write_json(path, dict(run_id=self.c["run_id"], endpoints=decisions, default_changed=False, draft_complete=False,
            graph_modified=False, new_independent_studies=0, formal_phenotype_model_performance=False))
        self.count("summarized_arms", len(a), len(summary))
        self.complete("summarize", [*paths, path])

    def report(self) -> None:
        """Explain the diagnostic, including all failed and successful arms."""
        if self.done("report"):
            return
        a = self.read(self.proc/"absolute_summary.parquet")
        control = self.read(self.proc/"control_summary.parquet")
        evidence = self.read(self.proc/"endpoint_evidence_summary.parquet")
        balance = self.read(self.proc/"matching_balance.parquet")
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        decision = json.loads(self.input(self.out/"diagnostic_decision.json").read_text(encoding="utf-8"))
        lines = ["# 有效种子恢复诊断与证据分层：实际结果", "", f"运行：{self.c['run_id']}。部分作者功能命中作为输入；不是正式表型模型成绩，也不是独立验证。原图、默认C0与历史结果保留。", "",
            "## 能力诊断", "", "每个终点5个随机划分，20%/50%已知命中作为固定边界。隐藏命中仅评价。绝对结果只排除已输入有效种子；以下为5划分均值，范围和每次整数命中见absolute_summary.csv/absolute_metrics.csv。重复共享基因，均值不是独立重复实验。", "",
            "PPI_neighbor和PPI_clamped使用同一接收行归一化PPI；C0_neighbor和C0_clamped使用同一冻结异质核。前者一次入流、后者持续固定功能种子。HPO_C0不接收功能标签，作参考。功能种子绕过HPO入口，不替代draft的持续表型模型。", "",
            "| 终点 | 种子比例 | 方法 | 评价基因 | 隐藏命中 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 正分隐藏命中 |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in a.itertuples(index=False):
            lines.append(f"| {r.assay}/{r.direction} | {r.fraction:.0%} | {r.method} | {r.measured_genes_mean:.0f} | {r.assay_hits_mean:.0f} | {r.AP_mean:.8f} | {r.top10_hits_mean:.2f} | {r.top20_hits_mean:.2f} | {r.top100_hits_mean:.2f} | {r.top500_hits_mean:.2f} | {r.recall_at_500_mean:.6f} | {r.positive_scored_hits_mean:.2f} |")
        lines += ["", "## 配对随机种子对照", "", "每划分99组，每组两种种子都从相同评价背景排除；控制来自受测未检出基因，并非确认生物阴性。精确匹配蛋白编码类别、PPI零度、全图孤立和表达可用性；连续连接度/表达近邻匹配不是完全可交换。", "",
            "| 终点 | 种子比例 | 方法 | 有效种子AP | 匹配种子AP | AP差均值 | 差值draw分布2.5%–97.5% | 非正差尾比例 | 有效/随机Top500 |",
            "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |"]
        for r in control.itertuples(index=False):
            lines.append(f"| {r.assay} | {r.fraction:.0%} | {r.method} | {r.known_AP_mean:.8f} | {r.matched_AP_mean:.8f} | {r.AP_difference_mean:.8f} | [{r.paired_difference_draw_q025:.8f}, {r.paired_difference_draw_q975:.8f}] | {r.descriptive_nonpositive_tail:.4f} | {r.known_top500_mean:.2f}/{r.matched_top500_mean:.2f} |")
        lines += ["", "这些区间是99个匹配控制draw的差值分布，先在5个相关划分上取平均；不是独立研究置信区间。尾比例不是正式可交换检验p，不做显著性宣称。HPO对照差为0是相同预测和相同评价名单的必然结果。", "",
            f"近邻匹配质量：各划分close_match比例范围{balance.close_match_fraction.min():.4f}–{balance.close_match_fraction.max():.4f}。所有不理想匹配保留，未按效果排除。close要求log2(1+PPI度)差≤1，且有表达时百分位差≤0.2。完整匹配和距离见matched_seed_pairs.parquet。", "",
            "## 全候选证据分层", "", "gene_evidence_ledger.parquet覆盖全部候选；functional_source_records保留原研究、PMID/DOI、原标识/源行及作者规则。HPO为疾病投影关联，不能按名字视为直接实验；表达是背景；L2G历史资格不等于共定位；RNA直接靶点与被测响应基因分开。没有把任何功能标签加入图。", "",
            "| 终点 | 作者命中 | 基因数 | 全图孤立 | 直接LDL-HPO | 六过程成员 | C0正分 | HuH7表达可用 | 合格已知培养条件RNA靶点 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in evidence.itertuples(index=False):
            lines.append(f"| {r.assay}/{r.direction} | {r.author_detected} | {r.genes} | {r.isolated_genes} | {r.direct_HPO} | {r.selected_task_members} | {r.positive_HPO_scores} | {r.expressed_reference_available} | {r.known_culture_RNA_targets} |")
        lines += ["", "## 诊断决策", ""]
        for e in decision["endpoints"]:
            lines.append(f"- {e['assay']}/{e['direction']}：主20%种子下，同时超过HPO的均值AP/Top500且匹配控制差值分布下界>0的方法：{e['methods_above_HPO_and_matched_control']}。")
        lines += ["", "有效种子成功恢复隐藏命中，只支持现图存在部分功能邻域、入口值得补强；不证明数据是唯一原因。一次邻域强、稳态弱时检查传播稀释；两者都弱时考虑缺失功能边、任务异质性及对照质量。不同研究、方向、细胞条件的结果不得直接合并为因果责任百分比。", "",
            "本轮不训练新模型，不新增独立研究，不重跑模块或宣布机制验证。已暴露功能研究仍属于开发资料。下一步应根据本表决定有针对性的证据增量和单因素传播实验，而非按最好一个结果直接部署。", "",
            "## 验收与复现", "", f"完整测试：{tests['summary']}。",
            "python scripts/run_cardio_seed_recovery.py；--stage verify只读核验。CPU/Python3.11，相对路径哈希可迁移；无安装、无下载，原raw不写入。", ""]
        p = self.out/"report_zh.md"
        p.write_text("\n".join(lines), encoding="utf-8")
        self.count("reported_endpoint_arms", len(a), len(a))
        self.complete("report", [p])

    def seal(self) -> None:
        """Bind source ledger, diagnostics, code, tests and report together."""
        for stage in ["freeze", "ledger", "trials", "summarize", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Incomplete diagnostic stage " + stage)
        outputs = [p for folder in [self.proc, self.out] for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        hashes = relative_hashes(self.root, outputs)
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"],
            inputs={p:h for p,h in self.inputs.items() if p not in hashes}, outputs=hashes, software=runtime_versions(),
            diagnostic_label_assistance=True, default_changed=False, graph_modified=False, new_independent_validation=False,
            relative_paths_only=True))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Resume verified stages or verify a sealed run without rewriting it."""
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify(); return
        stages = dict(freeze=self.freeze, ledger=self.ledger, trials=self.trials,
            summarize=self.summarize, test=self.tests, report=self.report)
        if stage != "all" and stage not in stages:
            raise ValueError("Unknown seed recovery stage")
        for name, action in stages.items():
            action()
            if stage == name:
                return
        self.seal()
