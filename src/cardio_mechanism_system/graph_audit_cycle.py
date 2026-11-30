"""Finite evidence-gap, weighting and relation-mask diagnostics."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
import yaml

from cardio_mechanism_system.context_effect import complete_metrics
from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle
from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.graph_audit import (
    MASKS, coverage_ledger, effective_relation_mass, gene_inflows, mask_operator,
    ppi_support_audit, relation_support,
)
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS, relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.task_evidence import borrowed_positives, task_boundary
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)
FOCUS = (("LDL_rich", "any"), ("goedeke2021", "decrease"))


class GraphAuditCycle(ContextEffectCycle):
    """Keep masks outcome-free and persist complete diagnostic comparisons."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.t = json.loads((self.root/self.c["task_config"]).read_text(encoding="utf-8"))
        self.proc, self.out = (self.root/self.c[k] for k in ("processed", "output"))
        for path in (self.proc, self.out):
            if not path.resolve().is_relative_to(self.root) or path.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe graph audit output")
            path.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def graph(self) -> tuple[pd.DataFrame, dict[str, Any], JointOperator]:
        """Load original relations and original symmetrized operator."""
        nodes = self.read(self.t["graph"]+"/node_map.parquet")
        relations = {r:load_npz(self.input(self.t["graph"]+"/A_"+r+".npz")).tocsr() for r in RELATIONS}
        settings = yaml.safe_load(self.input(self.t["baseline_config"]).read_text(encoding="utf-8"))
        return nodes, relations, JointOperator.from_relations(relations, settings["relation_budget"])

    def freeze(self) -> None:
        """Register inherited assets and the fixed interventions before new results."""
        if self.done("freeze"):
            return
        for path in [self.config_path, self.c["task_config"], self.c["plan"], "AGENTS.md", "CARDIO_GRAPH_AUDIT_ENTRY.md",
                "scripts/run_cardio_graph_audit.py", "src/cardio_mechanism_system/graph_audit.py",
                "src/cardio_mechanism_system/graph_audit_cycle.py", "tests/cardio_system/test_graph_audit.py",
                "src/phenotype_network_v0/data/fold_builder.py", "src/phenotype_network_v0/data/string_parser.py",
                "src/phenotype_network_v0/data/reactome_snapshot.py", "configs/graph.yaml"]:
            self.input(path)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"])
        verify_hashes(self.root, parent["outputs"])
        self.inputs.update(parent["inputs"])
        self.inputs.update(parent["outputs"])
        self.input("src/cardio_mechanism_system/trait_cells.py")
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, masks=list(MASKS), created_utc=datetime.now(timezone.utc).isoformat(),
            outcome_selected_edges=False, renormalize_after_mask=False, default_changed=False,
            previous_results_exposed=True, strict_source_independence_established=False))
        self.count("frozen_parent_assets", len(parent["inputs"])+len(parent["outputs"]), len(parent["inputs"])+len(parent["outputs"]))
        self.complete("freeze", [path])

    def prepare(self) -> None:
        """Locate coverage gaps and measure actual relation weights without outcomes."""
        if self.done("prepare"):
            return
        nodes, relations, operator = self.graph()
        features = self.read(self.t["features"])
        raw = self.read(self.t["reactome"]+"/gene_pathway_decisions.parquet")
        task = self.read(self.t["processed"]+"/task_evidence.parquet")
        ledger, audit = coverage_ledger(features, nodes, relations, raw, task)
        ppi, weak_support, ppi_summary = ppi_support_audit(self.read(self.c["canonical_PPI"]), nodes, relations["gene_gene"])
        supports = relation_support(nodes, operator.kernel)
        masks = dict(zip(MASKS, [supports["PPI"], supports["gene_pathway"], supports["HPO_hierarchy"],
            supports["pathway_hierarchy"], weak_support], strict=True))
        paths = [self.save("candidate_coverage", ledger), self.save("Reactome_source_decisions", audit),
            self.save("PPI_channel_audit", ppi)]
        for name, support in masks.items():
            path = self.proc/"masks"/(name+".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            save_npz(path, support)
            paths.append(path)
            self.count(name+"_directed_entries", operator.kernel.nnz, operator.kernel.nnz-operator.kernel.multiply(support).nnz)
        actual = effective_relation_mass(operator, nodes)
        actual["active"] = actual.total_mass.gt(0)
        summaries = []
        columns = [c for c in actual.columns if c.endswith("_mass") and c != "total_mass"]
        for kind in ["phenotype", "gene", "pathway"]:
            for active_only in [False, True]:
                part = actual.loc[actual.node_type.eq(kind)&(actual.active if active_only else True)]
                for column in columns:
                    summaries.append(dict(node_type=kind, active_only=active_only, nodes=len(part), relation=column,
                        mean=float(part[column].mean()), median=float(part[column].median()),
                        minimum=float(part[column].min()), maximum=float(part[column].max())))
        weights = self.out/"weighting_rules.json"
        baseline = yaml.safe_load(self.input(self.t["baseline_config"]).read_text(encoding="utf-8"))
        write_json(weights, dict(relation_budget=baseline["relation_budget"], PPI=ppi_summary,
            HPO_gene="sum_d(frequency*IC/(phenotypes_per_disease*genes_per_disease));log1p;quantile99_clip;max_scale",
            gene_pathway="1/sqrt(pathway_member_count);same_pathway_row_normalization_cancels_common_factor",
            hierarchy_edge_weight=1., original_PPI_threshold=700, original_PPI_weight="combined_score/1000",
            C0_operator="P=relation_normalize_then_budget;W=(P+P.T)/2;remove_self;Q=diag(1/W_row_sum)*W",
            configured_budgets_equal_effective_Q_mass=False, weights_learned_from_current_functional_labels=False))
        paths += [self.save("effective_relation_mass", actual), self.save("relation_mass_summary", pd.DataFrame(summaries), readable=True), weights]
        self.count("candidate_gap_ledger", len(features), len(ledger), int(ledger.node_index.isna().sum()))
        self.count("Reactome_source_classification", len(raw), len(audit), int(audit.gene_id.isna().sum()))
        self.count("canonical_PPI_records", len(ppi), int(ppi.in_default_graph.sum()))
        self.complete("prepare", paths, channel_summary=ppi_summary, outcomes_read=False)

    def predict(self) -> None:
        """Compute all masks using fixed loss of mass, with no parameter searches."""
        if self.done("predict"):
            return
        nodes, _, operator = self.graph()
        gi = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        genes = nodes.loc[nodes.node_type.eq("gene"), "node_id"].to_numpy()
        selected = [p["id"] for p in self.t["task_pathways"]]
        operators = {"original":operator, **{m:mask_operator(operator, load_npz(self.input(self.proc/"masks"/(m+".npz")))) for m in MASKS}}
        records, checks, diagnostics, paths, inflow_tables = [], [], [], [], []
        for query in self.t["queries"]:
            name = query["name"]
            old = self.read(self.t["processed"]+"/node_scores/"+name+".parquet")
            for boundary in ["B", "D"]:
                b = task_boundary(nodes, query["hpo_ids"], query["weights"], selected if boundary=="D" else (), task_mass=self.t["task_mass"])
                for mask_name, current in operators.items():
                    result = sparse_graph_solve(current, b, np.zeros(len(nodes)), **self.c["solver"])
                    method = boundary+"__"+mask_name
                    if mask_name == "original":
                        key = "B_C0_score" if boundary=="B" else "D_task_score"
                        if not np.array_equal(result.scores, old[key]):
                            raise ValueError("Frozen boundary baseline does not reproduce exactly")
                        checks.append(dict(query=name, boundary=boundary, nodes=len(nodes), exact=True))
                        inf = gene_inflows(current, nodes, result.scores, continuation=self.c["solver"]["continuation"])
                        if inf.reconstruction_error.abs().max()>self.c["solver"]["tolerance"]:
                            raise ValueError("Gene inflow decomposition residual too large")
                        inf["query"], inf["boundary"] = name, boundary
                        inflow_tables.append(inf)
                    records.append(pd.DataFrame(dict(query=name, boundary=boundary, mask=mask_name, method=method,
                        gene_id=genes, score=result.scores[gi])))
                    diagnostics.append(dict(query=name, method=method, renormalized=False, diagnostic_not_production=True,
                        masked_kernel_nnz=current.kernel.nnz, maximum_row_sum=float(np.asarray(current.kernel.sum(axis=1)).max()), **result.diagnostics))
                    paths.append(self.save("potentials/"+name+"/"+method,
                        pd.DataFrame(dict(node_index=nodes.node_index, score=result.scores))))
                    LOGGER.info("graph_audit_prediction query=%s method=%s", name, method)
        paths += [self.save("gene_scores", pd.concat(records, ignore_index=True)), self.save("gene_inflows", pd.concat(inflow_tables, ignore_index=True)),
            self.save("baseline_reproduction", pd.DataFrame(checks), readable=True), self.save("solver_diagnostics", pd.DataFrame(diagnostics), readable=True)]
        frozen = self.out/"predictions_frozen.json"
        write_json(frozen, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths),
            created_utc=datetime.now(timezone.utc).isoformat(), functional_outcomes_read=False,
            masks_selected_from_outcomes=False, operator_mass_redistributed=False))
        self.count("fixed_mask_prediction_rows", len(genes), len(genes)*len(operators)*2*len(self.t["queries"]))
        self.complete("predict", [*paths, frozen], source_independence_established=False)

    def evaluate(self) -> None:
        """Read labels only after all predictions; keep all 13 assay conditions."""
        if self.done("evaluate"):
            return
        frozen = json.loads(self.input(self.out/"predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, frozen["outputs"])
        verify_hashes(self.root, frozen["inputs"])
        facts = self.read(self.t["recovery"]+"/repaired_facts.parquet")
        registry = self.read(self.t["recovery"]+"/assay_registry.parquet")
        if facts.duplicated(["assay_id", "gene_id"]).any() or registry.assay_id.duplicated().any():
            raise ValueError("Duplicate assay identity")
        predictions = self.read(self.proc/"gene_scores.parquet")
        coverage = self.read(self.proc/"candidate_coverage.parquet").set_index("gene_id")
        inflows = self.read(self.proc/"gene_inflows.parquet")
        old = self.read(self.t["processed"]+"/gene_scores.parquet")
        metrics, continuous, intervals, positives, summaries, losses = [], [], [], [], [], []
        for query in self.t["queries"]:
            name = query["name"]
            table = predictions.loc[predictions["query"].eq(name)].pivot(index="gene_id", columns="method", values="score")
            previous = old.loc[old["query"].eq(name)].pivot(index="gene_id", columns="method", values="score")
            for assay in registry.itertuples(index=False):
                target_all = facts.loc[facts.assay_id.eq(assay.assay_id)].copy().reset_index(drop=True)
                borrowed = borrowed_positives(facts, assay.study_id)
                for scope in ["all_measured", "no_borrowed_positive"]:
                    target = target_all if scope=="all_measured" else target_all.loc[~target_all.gene_id.isin(borrowed)].reset_index(drop=True)
                    aligned = table.reindex(target.gene_id)
                    if target.empty or aligned.isna().any().any():
                        raise ValueError("Incomplete full candidate evaluation")
                    meta = dict(query=name, assay=assay.assay_id, study_id=assay.study_id, scope=scope,
                        universe="repaired_full", previously_exposed=True, source_independence_established=False)
                    if assay.binary_kind == "none":
                        for method in aligned.columns:
                            score = aligned[method].to_numpy(float)
                            continuous.append(dict(**meta, method=method, measured_genes=len(target),
                                signed_effect_spearman=rank_correlation(pd.Series(score), target.effect),
                                absolute_effect_spearman=rank_correlation(pd.Series(score), target.effect.abs()), binary_rule_created=False))
                        continue
                    for direction in ["any", "increase", "decrease"]:
                        labels = ((target.detected_increase.fillna(False)|target.detected_decrease.fillna(False)) if direction=="any"
                            else target["detected_"+direction].fillna(False)).to_numpy(bool)
                        for method in aligned.columns:
                            metrics.append(dict(**meta, direction=direction, method=method,
                                **complete_metrics(target.gene_id.to_numpy(), labels, aligned[method].to_numpy(), top_k=self.c["evaluation"]["top_k"])))
                        if scope!="all_measured" or name!="lipid" or (assay.assay_id, direction) not in FOCUS:
                            continue
                        annotation = coverage.reindex(target.gene_id).reset_index()
                        annotation["author_detected"] = labels
                        annotation["other_study_known_hit"] = target.gene_id.isin(borrowed).to_numpy()
                        for group, part in annotation.groupby(["author_detected", "curation_gap"], dropna=False):
                            summaries.append(dict(**meta, direction=direction, author_detected=bool(group[0]),
                                curation_gap=group[1], genes=len(part), HPO_supported=int(part.HPO_degree.gt(0).sum()),
                                isolated=int(part.isolated.sum()), expression_unknown=int(part.expression_unknown.sum())))
                        positive = annotation.loc[labels].copy()
                        for boundary in ["B", "D"]:
                            subset = {m:aligned[m].to_numpy() for m in aligned.columns if m.startswith(boundary+"__")}
                            intervals.append(paired_ap_bootstrap(labels.astype(int), subset, draws=self.c["evaluation"]["bootstrap_draws"],
                                seed=self.c["seed"], baseline=boundary+"__original").assign(**meta, direction=direction, boundary=boundary))
                            flow = inflows.loc[inflows["query"].eq(name)&inflows.boundary.eq(boundary)].set_index("gene_id")
                            for kind in ["phenotype", "gene", "pathway"]:
                                positive[boundary+"_"+kind+"_inflow"] = positive.gene_id.map(flow[kind+"_inflow"])
                        for method in aligned.columns:
                            score = aligned[method].to_numpy(float)
                            order = np.lexsort((target.gene_id.to_numpy().astype(np.int64), -score))
                            rank = pd.Series(np.argsort(order)+1, index=target.gene_id)
                            positive[method+"_rank"] = positive.gene_id.map(rank)
                        positives.append(positive.assign(**meta, direction=direction))
                        before = previous.reindex(target.gene_id)["C_D1_direct"].to_numpy()
                        after = aligned["D__original"].to_numpy()
                        before_rank = np.argsort(np.lexsort((target.gene_id.to_numpy().astype(np.int64), -before)))+1
                        after_rank = np.argsort(np.lexsort((target.gene_id.to_numpy().astype(np.int64), -after)))+1
                        loss = annotation.loc[(before_rank<=500)&(after_rank>500)].copy()
                        loss["C_rank"] = before_rank[(before_rank<=500)&(after_rank>500)]
                        loss["D_rank"] = after_rank[(before_rank<=500)&(after_rank>500)]
                        loss["C_score"] = before[(before_rank<=500)&(after_rank>500)]
                        loss["D_score"] = after[(before_rank<=500)&(after_rank>500)]
                        loss["score_increased_but_relative_rank_fell"] = loss.D_score.gt(loss.C_score)
                        flow = inflows.loc[inflows["query"].eq(name)&inflows.boundary.eq("D")].set_index("gene_id")
                        for kind in ["phenotype", "gene", "pathway"]:
                            loss[kind+"_inflow"] = loss.gene_id.map(flow[kind+"_inflow"])
                        losses.append(loss.assign(**meta, direction=direction))
                LOGGER.info("graph_audit_evaluated query=%s assay=%s", name, assay.assay_id)
        result = pd.DataFrame(metrics)
        previous_metrics = self.read(self.t["processed"]+"/functional_metrics.parquet")
        a = result.loc[result.method.eq("B__original")&result.scope.eq("all_measured")]
        b = previous_metrics.loc[previous_metrics.method.eq("B_D0_C0")&previous_metrics.scope.eq("all_measured")]
        comparison = a.merge(b, on=["query", "assay", "direction", "scope"], suffixes=("", "_old"), validate="one_to_one")
        checks = pd.DataFrame([dict(metric=k, groups=len(comparison), exact=np.array_equal(comparison[k], comparison[k+"_old"], equal_nan=True))
            for k in ["AP", "assay_hits", "measured_genes", "top500_hits", "positive_rank_median"]])
        if len(comparison)!=66 or not checks.exact.all():
            raise ValueError("C0 functional metric reproduction failed")
        paths = [self.save("functional_metrics", result, readable=True), self.save("continuous_metrics", pd.DataFrame(continuous), readable=True),
            self.save("paired_bootstrap", pd.concat(intervals, ignore_index=True), readable=True),
            self.save("positive_gap_diagnosis", pd.concat(positives, ignore_index=True), readable=True),
            self.save("gap_summary", pd.DataFrame(summaries), readable=True),
            self.save("direct_top500_losses", pd.concat(losses, ignore_index=True), readable=True),
            self.save("baseline_metric_checks", checks, readable=True)]
        self.count("repaired_endpoint_facts", len(facts), len(facts), int(facts.gene_id.isna().sum()))
        self.count("full_binary_metric_groups", len(metrics), len(metrics))
        self.complete("evaluate", paths, original_C0_exact_groups=66)

    def report(self) -> None:
        """Separate evidence gaps, score redistribution and noise hypotheses."""
        if self.done("report"):
            return
        summary = self.read(self.proc/"gap_summary.parquet")
        metrics = self.read(self.proc/"functional_metrics.parquet")
        intervals = self.read(self.proc/"paired_bootstrap.parquet")
        losses = self.read(self.proc/"direct_top500_losses.parquet")
        mass = self.read(self.proc/"relation_mass_summary.parquet")
        weights = json.loads(self.input(self.out/"weighting_rules.json").read_text(encoding="utf-8"))
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        focus = metrics.loc[metrics["query"].eq("lipid")&metrics.scope.eq("all_measured")]
        decision_rows = []
        for boundary in ["B", "D"]:
            for mask in MASKS:
                method = boundary+"__"+mask
                checks = []
                for assay, direction in FOCUS:
                    part = focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].set_index("method")
                    ci = intervals.loc[intervals.assay.eq(assay)&intervals.arm.eq(method)].iloc[0]
                    checks.append(dict(assay=assay, AP_above_original=bool(part.loc[method,"AP"]>part.loc[boundary+"__original","AP"]),
                        Top500_not_lower=bool(part.loc[method,"top500_hits"]>=part.loc[boundary+"__original","top500_hits"]),
                        AP_difference_lower_positive=bool(ci.difference_ci_low>0)))
                decision_rows.append(dict(boundary=boundary, mask=mask, diagnostic_both_endpoints_positive=all(
                    c["AP_above_original"] and c["Top500_not_lower"] and c["AP_difference_lower_positive"] for c in checks), endpoints=checks))
        decision_path = self.out/"decision.json"
        write_json(decision_path, dict(default_changed=False, masks=decision_rows, independent_validation=False,
            diagnostic_not_production=True, source_independence_established=False, no_false_edge_fraction_claim=True))
        lines = ["# 异质图构造、证据缺口与传播失位诊断", "", f"运行：{self.c['run_id']}。已有数据的开发复核；未改变默认。", "",
            "## 最初如何建图、如何赋权", "", "建图是基于数据库的规则化知识整合：统一标识、过滤、去重复，将HPO、基因、Reactome通路及七类有向存储关系构成SciPy稀疏矩阵；没有从功能筛选学习边或权重。初版RWR是图上的推理算法，建图本身不是RWR。现行C0改为持续边界传播。", "",
            "| 关系 | 原始边权与筛选 |", "| --- | --- |",
            "| HPO层级 | 双向，权重1 |",
            "| HPO—gene | 允许训练疾病投影：frequency×IC/(疾病表型数×疾病基因数)，同边求和，log1p、99%截断、缩放 |",
            "| PPI | 人类STRING，综合分≥700；权重combined_score/1000；映射同基因对取max、去自环 |",
            "| gene—Reactome | 通路5–500基因；成员边1/sqrt(n)，原ID和源行保留 |",
            "| Reactome层级 | 双向，权重1 |", "",
            "原始P在各关系内行归一化后分配预算：HPO为本体40%/基因60%；基因为HPO15%/PPI60%/通路25%；通路为基因70%/层级30%。缺某关系则剩余预算重分。当前C0进一步W=(P+P.T)/2，去自环，再按W行和归一化得到Q。因此配置预算并非最终Q的固定比例，更不是独立生物贡献。",
            "Reactome的1/sqrt(n)在通路→成员行中是共同因子，归一化后抵消成1/n；在基因选择多个通路的方向仍可影响相对权重。原图没有细胞条件、干预方向，也没有用当前终点学习最优预算。", "",
            "## 当前实际关系质量", "", "以下为非孤立基因节点Q行质量的均值/中位数，并非某个候选的得分贡献。", "",
            "| 关系 | 平均 | 中位数 | 最小 | 最大 |", "| --- | ---: | ---: | ---: | ---: |"]
        for row in mass.loc[mass.node_type.eq("gene")&mass.active_only].itertuples(index=False):
            lines.append(f"| {row.relation} | {row.mean:.5f} | {row.median:.5f} | {row.minimum:.5f} | {row.maximum:.5f} |")
        ppi = weights["PPI"]
        lines += ["", f"默认PPI {ppi['default_pairs']:,}对，其中非转移experiments=0的有{ppi['without_nontransferred_experiments']:,}对，占{ppi['without_nontransferred_experiments']/ppi['default_pairs']:.2%}。这只是通道支持缺失，不能当假边率；数据库、文本、共表达及转移实验仍可能提供真实知识。", "",
            "## 阳性到底缺什么", "", "| 终点 | 分类 | 阳性 | 实测未检出 |", "| --- | --- | ---: | ---: |"]
        for assay, direction in FOCUS:
            part = summary.loc[summary.assay.eq(assay)&summary.direction.eq(direction)]
            for kind in sorted(part.curation_gap.unique()):
                positive = part.loc[part.curation_gap.eq(kind)&part.author_detected, "genes"].sum()
                other = part.loc[part.curation_gap.eq(kind)&~part.author_detected, "genes"].sum()
                lines.append(f"| {assay} | {kind} | {positive} | {other} |")
        lines += ["", "该分类只覆盖已解析到规范基因的人类Reactome记录，无记录不等于生物学未知。全目录、源记录排除、HPO/PPI/表达和阳性台账在candidate_coverage、Reactome_source_decisions及positive_gap_diagnosis中。", "",
            "## 任务直接前500为何在传播后失位", "", "统计全部直接前500且传播后超500的受测基因；未检出不称确定阴性。"]
        for assay, group in losses.groupby("assay", sort=False):
            lines += ["", f"{assay}失位{len(group)}个，其中作者检出{int(group.author_detected.sum())}个；得分增加但相对名次下降{int(group.score_increased_but_relative_rank_fell.sum())}个。"]
            for row in group.loc[group.author_detected].itertuples(index=False):
                lines.append(f"- {row.gene_symbol} ({row.gene_id})：{row.C_rank}→{row.D_rank}，分数{row.C_score:.8g}→{row.D_score:.8g}，基因邻居入流{row.gene_inflow:.8g}、通路邻居入流{row.pathway_inflow:.8g}。")
        lines += ["", "分数上升仍失位说明其他候选的增幅更大；不能把降名次解释成这个基因被网络扣分。邻居类型入流之和已核对固定点残差，是数值分解，不是因果贡献。", "",
            "## 固定关系屏蔽的完整主结果", "", "屏蔽后保留其他Q项原值，丢失质量不重分；这是次随机算子诊断，不是重新归一化后的生产图。每项屏蔽预先固定，功能标签不参与选边。"]
        for assay, direction in FOCUS:
            lines += ["", f"### {assay}/{direction}", "", "| 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for row in focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].itertuples(index=False):
                lines.append(f"| {row.method} | {row.AP:.8f} | {row.top10_hits} | {row.top20_hits} | {row.top100_hits} | {row.top500_hits} | {row.recall_at_500:.5f} |")
        lines += ["", "### 配对差值", "", "| 终点 | 屏蔽方法 | AP差 | 95%描述区间 |", "| --- | --- | ---: | --- |"]
        for row in intervals.itertuples(index=False):
            lines.append(f"| {row.assay} | {row.arm} | {row.AP_difference:+.8f} | [{row.difference_ci_low:+.8f}, {row.difference_ci_high:+.8f}] |")
        candidates = [r["boundary"]+"__"+r["mask"] for r in decision_rows if r["diagnostic_both_endpoints_positive"]]
        lines += ["", "## 结论与后续边界", "", f"两主终点同时AP提高、Top500不下降且描述区间下界均大于0的屏蔽候选：{candidates}。这是完整诊断家族，未做多重比较推断，不能声称确立最佳算法或错误边。",
            "若单终点或指标互相矛盾，保留条件依赖；若没有一致收益，停止这组删边探索。任何潜在收益须重新冻结、在来源独立的新研究验证，并重新检查模块稳定性与表型特异性；本轮不自动升级默认。",
            "PPI综合分包含多证据，疾病投影不是细胞干预，双向层级、重复层级成员及固定关系预算均可能稀释特定任务信号。上述事实提供可检查的噪声风险，屏蔽结果只能定位当前设置下的关系依赖，不能给全图分配假边比例。",
            "现有来源聚合仍缺逐关联PMID/肝细胞条件；新增独立研究0。借用阳性排除范围及全部13条件、连续读数分别保留，不池化AP。", "",
            "## 验收与复现", "", f"全套测试：{tests['summary']}。B/D两输入的逐节点分数精确复现；原C0全部66组二元指标精确复现。",
            "运行python scripts/run_cardio_graph_audit.py；完成后同命令及--stage verify均只读核验。相对路径封存清单支持服务器迁移，无新增GPU、安装和下载。", ""]
        path = self.out/"report_zh.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        self.complete("report", [path, decision_path], default_changed=False)

    def seal(self) -> None:
        """Freeze every output after all checks succeed."""
        for stage in ["freeze", "prepare", "predict", "evaluate", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Incomplete graph audit stage: "+stage)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name!="completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), runtime=runtime_versions(), default_changed=False,
            new_independent_studies=0, new_blind_validation=False, diagnostic_not_production=True))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Execute once with resumable stages; sealed runs only verify."""
        if stage=="verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        actions = dict(freeze=self.freeze, prepare=self.prepare, predict=self.predict, evaluate=self.evaluate,
            test=self.tests, report=self.report)
        if stage!="all" and stage not in actions:
            raise ValueError("Unknown graph audit stage")
        for name, action in actions.items():
            action()
            if stage==name:
                return
        self.seal()
