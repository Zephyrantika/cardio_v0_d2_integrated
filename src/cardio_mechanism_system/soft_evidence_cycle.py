"""Finite four-arm comparison of genetic evidence integration, without tuning."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from cardio_mechanism_system.data_chain import assert_evidence_roles
from cardio_mechanism_system.data_chain_cycle import DataChainCycle
from cardio_mechanism_system.integrated import audited_partition, fit_integrated
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS, ranking_metrics, relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator, phenotype_boundary
from cardio_mechanism_system.soft_evidence import bounded_gene_input, original_gene_drive_budget, solve_soft_evidence
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)
BASELINE = "C0_original_data"
LEGACY = "C0_genetic_extension"
PRIOR = "genetic_only_same63"
SOFT = "C0_bounded_soft_input"
METHODS = (BASELINE, LEGACY, PRIOR, SOFT)


class SoftEvidenceCycle(DataChainCycle):
    """Reuse portable receipts and testing; keep all scientific changes local."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.p = json.loads((self.root / self.c["parent_config"]).read_text(encoding="utf-8"))
        self.i = json.loads((self.root / self.p["integrated_config"]).read_text(encoding="utf-8"))
        self.b = yaml.safe_load((self.root / self.i["baseline_config"]).read_text(encoding="utf-8"))
        self.proc, self.out = (self.root / self.c[k] for k in ("processed", "output"))
        for folder in (self.proc, self.out):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("Unsafe soft-evidence output path")
            folder.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def prepare(self) -> None:
        """Freeze exact source selection and verify sealed prerequisites before inference."""
        if self.done("prepare"):
            return
        for name in (self.c["plan"], self.c["parent_config"], self.p["integrated_config"],
                self.i["baseline_config"], "AGENTS.md", self.config_path.relative_to(self.root).as_posix()):
            self.path(name)
        parent = json.loads(self.path(self.p["output"] + "/completion_manifest.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"])
        verify_hashes(self.root, parent["outputs"])
        self.inputs.update(parent["inputs"])
        pairs = self.read(self.p["processed"] + "/genetic_edge_audit.parquet")
        if int(pairs.included.sum()) != 63 or pairs.duplicated(["hpo_id", "gene_id"]).any():
            raise ValueError("Frozen parent pair selection changed")
        facts = self.read(self.p["processed"] + "/genetic_source_audit.parquet")
        used = {str(f) for ids in pairs.loc[pairs.included, "source_fact_ids"] for f in ids}
        facts["used_as_soft_input"] = facts.fact_id.isin(used)
        if not used <= set(facts.fact_id) or not facts.loc[facts.used_as_soft_input, "graph_priority_eligible"].all():
            raise ValueError("Soft source violates frozen parent source eligibility")
        facts["soft_selection_reason"] = np.where(facts.used_as_soft_input,
            "frozen_novel_pair_max_L2G", "not_selected_by_frozen_parent_novel_pair_rule")
        roles = self.read(self.p["processed"] + "/source_role_ledger.parquet")
        assert_evidence_roles(roles)
        roles["used_as_soft_input"] = roles.used_to_extend_graph
        versions = self.out / "runtime_versions.json"
        write_json(versions, runtime_versions())
        self.count("source_facts_with_selection_audit", len(facts), len(facts), int(facts.gene_id.isna().sum()))
        self.count("frozen_novel_genetic_pairs", len(pairs), int(pairs.included.sum()))
        self.complete("prepare", [self.save("source_fact_audit", facts), self.save("fixed_pairs", pairs),
            self.save("source_role_ledger", roles), versions])

    def infer(self) -> None:
        """Freeze all predictions before reading any functional endpoint values."""
        if self.done("infer"):
            return
        self.prepare()
        nodes = self.read(self.b["graph_dir"] + "/node_map.parquet")
        catalog = self.read(self.i["candidate_catalog"])
        genes = nodes.loc[nodes.node_type.eq("gene")].copy()
        gene_ix = genes.node_index.to_numpy(int)
        gene_mask = nodes.node_type.eq("gene").to_numpy()
        symbols = catalog.set_index("gene_id").gene_symbol
        graph = {rel: load_npz(self.path(self.b["graph_dir"] + f"/A_{rel}.npz")).tocsr() for rel in RELATIONS}
        extended = {rel: load_npz(self.path(self.p["graph"] + f"/A_{rel}.npz")).tocsr() for rel in RELATIONS}
        operator = JointOperator.from_relations(graph, self.b["relation_budget"])
        original_kernel = operator.kernel.copy()
        old_operator = JointOperator.from_relations(extended, self.b["relation_budget"])
        ontology = self.read(self.i["ontology_edges"])
        pairs = self.read(self.c["processed"] + "/fixed_pairs.parquet")
        settings = self.c["soft_input"]
        files: list[Path] = []
        ranks, modules, diagnostics, gene_diagnostics, input_audits = [], [], [], [], []
        for query in self.i["queries"]:
            name = query["name"]
            seeds, audit, counts = phenotype_boundary([dict(hpo_id=h, weight=w, source="frozen_public_scenario")
                for h, w in zip(query["hpo_ids"], query["weights"], strict=True)], nodes, ontology)
            if counts["unresolved_count"]:
                raise ValueError("Unresolved original phenotype query")
            audit["query"] = name; input_audits.append(audit)
            matching = nodes.node_id.isin(pairs.hpo_id.unique()).to_numpy() & (seeds > 0)
            budget, drive = original_gene_drive_budget(operator, seeds, gene_mask,
                continuation=self.i["solver"]["continuation"], fraction=settings["total_budget_fraction"],
                matching_anchors=matching)
            query_pairs = pairs.copy()
            if not matching.any():
                query_pairs["included"] = False
            source, aggregate, source_audit, source_counts = bounded_gene_input(nodes, query_pairs,
                total_budget=budget, maximum_gene_fraction=settings["maximum_gene_budget_fraction"])
            aggregate["query"] = name; source_audit["query"] = name
            files += [self.save(f"inputs/{name}_bounded_genes", aggregate), self.save(f"inputs/{name}_record_audit", source_audit)]
            self.count("bounded_input_" + name, len(query_pairs), len(aggregate),
                int(source_counts["unresolved_identifiers"]), **{k:v for k,v in source_counts.items()
                    if k not in {"input_count", "output_count", "unresolved_identifiers"}})
            fits = {method: fit_integrated(relations, nodes, seeds, self.b["relation_budget"],
                self.b["modules"], self.i["solver"], seed=self.c["seed"], feedback_strength=0.)
                for method, relations in ((BASELINE, graph), (LEGACY, extended))}
            for method, fit in fits.items():
                reference = self.read(self.p["processed"] + f"/potentials/{name}/{method}.parquet")
                if (not np.array_equal(reference.score.to_numpy(float), fit.result.scores)
                        or not np.array_equal(reference.trajectory_support.to_numpy(float), fit.result.trajectory_support)):
                    raise ValueError("Parent scores/trajectory not reproduced exactly: " + method)
            soft = solve_soft_evidence(operator, seeds, source, **self.i["solver"])
            soft_modules, component_audit, selection_audit = audited_partition(soft.scores, graph, nodes,
                self.b["modules"], seed=self.c["seed"])
            files += [self.save(f"partition/{name}_components", component_audit),
                self.save(f"partition/{name}_selection", selection_audit)]
            delta = soft.scores - fits[BASELINE].result.scores
            bound = soft.diagnostics["maximum_increment_bound"]
            if delta.min() < -1e-8 or delta.max() > bound + 1e-8:
                raise ValueError("Soft input violated monotonicity or increment bound")
            if not source.any() and not np.array_equal(soft.scores, fits[BASELINE].result.scores):
                raise ValueError("No matching trait must reproduce C0 exactly")
            for method in (BASELINE, LEGACY, SOFT):
                result = soft if method == SOFT else fits[method].result
                found = soft_modules.copy() if method == SOFT else fits[method].modules.copy()
                found["query"], found["method"] = name, method
                found["module_key"] = name + "|" + method + "|" + found.module_id
                found["phenotype_test_status"] = "not_retested_no_inherited_significance"
                found["stability_test_status"] = "not_retested_no_inherited_stability"
                modules.append(found)
                files.append(self.save(f"potentials/{name}/{method}", pd.DataFrame(dict(
                    node_index=nodes.node_index, score=result.scores, trajectory_support=result.trajectory_support))))
                row = dict(query=name, method=method, **result.diagnostics)
                if method == SOFT:
                    row.update(reference_gene_drive=drive, available_input_budget=budget,
                        observed_max_increment=float(delta.max()), observed_min_increment=float(delta.min()))
                diagnostics.append(row)
                rank = genes[["node_id", "node_index"]].rename(columns={"node_id": "gene_id"})
                rank["gene_symbol"] = rank.gene_id.map(symbols)
                rank["score"] = result.scores[gene_ix]
                rank["scored"] = True
                rank["query"], rank["method"] = name, method
                rank["gene_integer"] = rank.gene_id.astype(np.int64)
                rank = rank.sort_values(["score", "gene_integer"], ascending=[False, True]).drop(columns="gene_integer")
                rank["rank"] = np.arange(1, len(rank) + 1)
                ranks.append(rank)
            prior = genes[["node_id", "node_index"]].rename(columns={"node_id": "gene_id"})
            confidence = aggregate.set_index("gene_id").confidence
            prior["gene_symbol"] = prior.gene_id.map(symbols)
            prior["score"] = prior.gene_id.map(confidence).fillna(0.) * float(seeds[matching].sum() / seeds.sum())
            prior["scored"] = prior.gene_id.isin(confidence.index)
            prior["query"], prior["method"] = name, PRIOR
            prior["gene_integer"] = prior.gene_id.astype(np.int64)
            prior = prior.sort_values(["score", "gene_integer"], ascending=[False, True]).drop(columns="gene_integer")
            prior["rank"] = np.arange(1, len(prior) + 1); ranks.append(prior)
            gd = genes[["node_id", "node_index"]].rename(columns={"node_id": "gene_id"})
            gd["query"] = name; gd["gene_symbol"] = gd.gene_id.map(symbols)
            gd["original_score"] = fits[BASELINE].result.scores[gene_ix]
            gd["legacy_score"] = fits[LEGACY].result.scores[gene_ix]
            gd["soft_score"] = soft.scores[gene_ix]; gd["bounded_input"] = source[gene_ix]
            gd["score_increment"] = delta[gene_ix]
            gd["genetic_confidence"] = gd.gene_id.map(confidence)
            gd["PPI_degree"] = graph["gene_gene"].getnnz(axis=1)[gene_ix]
            gd["pathway_degree"] = graph["gene_pathway"].getnnz(axis=1)[gene_ix]
            gd["molecular_isolate"] = (gd.PPI_degree + gd.pathway_degree).eq(0)
            gd["original_boundary_drive"] = (self.i["solver"]["continuation"] * (operator.kernel @ (seeds/seeds.sum())))[gene_ix]
            gd["legacy_boundary_drive"] = (self.i["solver"]["continuation"] * (old_operator.kernel @ (seeds/seeds.sum())))[gene_ix]
            gene_diagnostics.append(gd)
            LOGGER.info("soft_evidence_inference query=%s budget=%.8g max_input=%.8g max_increment=%.8g", name, budget, source.max(), delta.max())
        if (operator.kernel != original_kernel).nnz:
            raise ValueError("Original kernel changed during inference")
        files += [self.save("gene_rankings", pd.concat(ranks, ignore_index=True)),
            self.save("modules", pd.concat(modules, ignore_index=True)),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics)),
            self.save("integration_diagnostics", pd.concat(gene_diagnostics, ignore_index=True)),
            self.save("input_audit", pd.concat(input_audits, ignore_index=True))]
        self.count("inference_gene_records", len(genes) * len(self.i["queries"]) * len(METHODS), sum(len(x) for x in ranks))
        freeze = self.out / "predictions_frozen.json"
        write_json(freeze, dict(outputs=relative_hashes(self.root, files), functional_outcomes_used_to_fit=False,
            original_kernel_unchanged=True, old_methods_exact_profiles=4, new_blind_validation=False,
            prediction_implementation=relative_hashes(self.root, [self.root / "src/cardio_mechanism_system/soft_evidence.py",
                self.config_path, self.root / self.c["plan"]])))
        self.complete("infer", files + [freeze])

    def evaluate(self) -> None:
        """Use identical full measured backgrounds and retain continuous-only assays."""
        if self.done("evaluate"):
            return
        self.infer()
        freeze = json.loads(self.path(self.c["output"] + "/predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, freeze["outputs"]); verify_hashes(self.root, freeze["prediction_implementation"])
        ranks = self.read(self.c["processed"] + "/gene_rankings.parquet")
        facts = self.read(self.p["endpoints"] + "/endpoint_facts.parquet")
        registry = self.read(self.p["endpoints"] + "/assay_registry.parquet")
        diagnostic = self.read(self.c["processed"] + "/integration_diagnostics.parquet")
        metrics, continuous, differences, changes = [], [], [], []
        for query in self.c["evaluation"]["queries"]:
            methods = {m: g.set_index("gene_id") for m, g in ranks.loc[ranks["query"].eq(query)].groupby("method")}
            for assay in registry.itertuples(index=False):
                target = facts.loc[facts.assay_id.eq(assay.assay_id)].copy()
                if target.empty or target.gene_id.duplicated().any():
                    raise ValueError("Empty or nonunique measured functional identity")
                target["hit"] = target.detected_increase.fillna(False) | target.detected_decrease.fillna(False)
                for method in METHODS:
                    selected = methods[method].reindex(target.gene_id)
                    if selected.score.isna().any():
                        raise ValueError("Measured gene missing from full candidate ranking")
                    base = dict(query=query, method=method, assay=assay.assay_id, study_id=assay.study_id,
                        cell_context=assay.cell_context, condition=assay.condition, endpoint=assay.endpoint,
                        scope="all_measured", measured_genes=len(target), scored_measured_genes=int(selected.scored.sum()),
                        new_blind_validation=False, unscored_policy="zero_retained_missing_evidence_not_negative")
                    if assay.binary_kind != "none":
                        for direction in ("any", "increase", "decrease"):
                            labels = target["hit"] if direction == "any" else target["detected_" + direction].fillna(False)
                            result = ranking_metrics(target.gene_id.to_numpy(), labels.to_numpy(bool),
                                selected.score.to_numpy(float), self.c["evaluation"]["top_k"])
                            order = np.lexsort((target.gene_id.astype(np.int64), -selected.score.to_numpy(float)))
                            hit_ranks = np.flatnonzero(labels.to_numpy(bool)[order]) + 1
                            result["positive_gene_rank_median"] = float(np.median(hit_ranks)) if len(hit_ranks) else None
                            metrics.append({**base, "direction": direction, **result})
                    else:
                        ordered = selected.assign(tie=selected.index.astype(np.int64)).sort_values(["score", "tie"], ascending=[False, True])
                        effects = target.set_index("gene_id").effect
                        continuous.append({**base, "binary_rule_created": False, "background_median_effect": effects.median(),
                            **{f"top{k}_median_effect": effects.reindex(ordered.head(k).index).median() for k in self.c["evaluation"]["top_k"]}})
                if assay.assay_id in {"LDL_rich", "LDL_depleted"}:
                    values = {m: methods[m].reindex(target.gene_id).score.to_numpy(float) for m in METHODS}
                    table = paired_ap_bootstrap(target["hit"].to_numpy(int), values, seed=self.c["seed"],
                        draws=self.c["evaluation"]["bootstrap_draws"], baseline=BASELINE)
                    table["query"], table["assay"] = query, assay.assay_id; differences.append(table)
                    changed = target[["gene_id", "hit", "effect"]].copy().set_index("gene_id")
                    for method in METHODS:
                        order = methods[method].reindex(target.gene_id).assign(tie=target.gene_id.astype(np.int64).to_numpy())
                        order = order.sort_values(["score", "tie"], ascending=[False, True])
                        order["measured_rank"] = np.arange(1, len(order) + 1)
                        changed[method + "_rank"] = order.measured_rank
                    changed["query"], changed["assay"] = query, assay.assay_id
                    changed = changed.reset_index().merge(diagnostic, on=["query", "gene_id"], validate="many_to_one")
                    changes.append(changed)
        result = pd.DataFrame(metrics)
        # A reproducibility check uses parent metrics only after new predictions are frozen.
        parent = self.read(self.p["processed"] + "/functional_metrics.parquet")
        parent = parent.loc[parent.scope.eq("all_measured") & parent.method.isin([BASELINE, LEGACY])]
        keys = ["query", "method", "assay", "direction"]
        check = result.merge(parent, on=keys, suffixes=("_new", "_parent"), validate="one_to_one")
        for field in ("AP", "top10_hits", "top20_hits", "top100_hits", "top500_hits", "first_hit_rank"):
            if not np.allclose(check[field + "_new"], check[field + "_parent"], rtol=0, atol=0, equal_nan=True):
                raise ValueError("Parent absolute functional metric differs: " + field)
        self.count("functional_metric_rows", len(result), len(result))
        self.count("functional_fact_rows_retained", len(facts), len(facts))
        self.complete("evaluate", [self.save("functional_metrics", result, csv=True),
            self.save("continuous_endpoint_metrics", pd.DataFrame(continuous), csv=True),
            self.save("functional_paired_differences", pd.concat(differences, ignore_index=True), csv=True),
            self.save("functional_gene_changes", pd.concat(changes, ignore_index=True), csv=True)])

    def report(self) -> None:
        """Report numerical correction separately from endpoint ranking benefit."""
        if self.done("report"):
            return
        self.evaluate()
        metrics = self.read(self.c["processed"] + "/functional_metrics.parquet")
        differences = self.read(self.c["processed"] + "/functional_paired_differences.parquet")
        genes = self.read(self.c["processed"] + "/functional_gene_changes.parquet")
        solvers = self.read(self.c["processed"] + "/solver_diagnostics.parquet")
        main = metrics.loc[metrics["query"].eq("lipid") & metrics.assay.eq("LDL_rich") & metrics.direction.eq("any")].set_index("method").reindex(METHODS)
        old, new = float(main.loc[BASELINE, "AP"]), float(main.loc[SOFT, "AP"])
        difference = differences.loc[differences["query"].eq("lipid") & differences.assay.eq("LDL_rich") & differences.arm.eq(SOFT)].iloc[0]
        point_status = "上升" if new > old else "下降" if new < old else "持平"
        lines = ["# 遗传证据软接入：实际结果", "", f"运行：`{self.c['run_id']}`。", "",
            f"修正单关系节点的放大问题，原图与持续HPO约束保留。LDL-rich脂质AP从{old:.8f}到{new:.8f}，点估计{point_status}；本轮不自动更改默认。", "",
            "## 预先固定的比较", "", "四组遗传证据均来自同一父实验：单通道和软输入仅使用相同63个新增基因、相同max-L2G。7个原有关系不再次增强；其余来源事实完整保留。没有新增下载、训练模型或搜索权重。", "",
            "原图Q不变，每步保持HPO边界。遗传输入预算为原图对应HPO第一步基因输入总量的10%；单基因最多占预算5%；置信度不按总和重新归一化。联合查询只使用其0.5脂质输入份额。", "",
            "## 完整实测背景的绝对结果", "", "脂质输入、LDL-rich，同一19,314个实测基因、75个命中。Top列为命中数，阳性排名中位数指全部75个功能命中，不是疾病基准的首阳性排名中位数。", "",
            "| 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 阳性排名中位数 | 有证据/有计算分 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for method, r in main.iterrows():
            lines.append(f"| {method} | {r.AP:.8f} | {int(r.top10_hits)} | {int(r.top20_hits)} | {int(r.top100_hits)} | {int(r.top500_hits)} | {r.recall_at_500:.6f} | {r.first_hit_rank:g} | {r.positive_gene_rank_median:g} | {int(r.scored_measured_genes)} |")
        lines += ["", f"软输入减原C0的AP差为{difference.AP_difference:+.8f}，500次成对基因bootstrap描述区间[{difference.difference_ci_low:+.8f}, {difference.difference_ci_high:+.8f}]。基因相关、研究间差异和开发选择未纳入，不用该区间宣称独立泛化。", "",
            "遗传单通道的无支持基因保留零分和缺证据标记；全部方法的评价分母相同，不把未报告支持的基因当确认阴性。零分并列使用数值GeneID确定Top-k，AP使用原分数。", "",
            "## 放大问题与重点基因", "", "| 基因 | 原C0分数 | 旧加边分数 | 软输入分数 | 实际软输入 | 原/旧加边/软输入排名 | 当前图分子连接 |", "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
        focus = genes.loc[genes["query"].eq("lipid") & genes.assay.eq("LDL_rich") & genes.gene_symbol.isin(["OSGIN1", "LDLR", "VMA12", "WDR7", "ATP6V1H"])]
        for r in focus.itertuples():
            ranks = "/".join(str(int(getattr(r, m + "_rank"))) for m in (BASELINE, LEGACY, SOFT))
            lines.append(f"| {r.gene_symbol} | {r.original_score:.8g} | {r.legacy_score:.8g} | {r.soft_score:.8g} | {r.bounded_input:.8g} | {ranks} | PPI={r.PPI_degree}, pathway={r.pathway_degree} |")
        lines += ["", "OSGIN1在当前图无PPI/通路连接；软输入不为它伪造分子关系。其有界直接证据与网络机制支持分别保存。该基因未达到当前实验命中标准，不代表已证明无生物学作用。", "",
            "## 数值验收", "", "| 查询 | 原对应HPO基因输入 | 软输入预算 | 实际总软输入 | 最大分数增量 | 增量理论上界 | HPO误差 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in solvers.loc[solvers.method.eq(SOFT)].itertuples():
            lines.append(f"| {r.query} | {r.reference_gene_drive:.8g} | {r.available_input_budget:.8g} | {r.total_soft_input:.8g} | {r.observed_max_increment:.8g} | {r.maximum_increment_bound:.8g} | {r.boundary_error:.3g} |")
        lines += ["", "原C0与旧加边C0的四情景分数/固定步数轨迹、全背景功能指标逐项精确复现。软输入原Q保持不变，增量非负且未超过理论上界。尿酸及CRP情景没有匹配脂质输入，软方法精确复现原C0。", "",
            "## 其余条件与边界", "", "| 输入 | 条件 | 原C0 AP | 旧加边 AP | 单通道 AP | 软输入 AP |", "| --- | --- | ---: | ---: | ---: | ---: |"]
        subset = metrics.loc[metrics.direction.eq("any")]
        for (q, assay), group in subset.groupby(["query", "assay"], sort=True):
            values = group.set_index("method").AP
            lines.append(f"| {q} | {assay} | " + " | ".join(f"{values[m]:.8f}" if pd.notna(values[m]) else "不可评价" for m in METHODS) + " |")
        lines += ["", "全部方向、Top-k、Recall及连续终点分别见functional_metrics.csv和continuous_endpoint_metrics.csv。LDL-rich与LDL-depleted是同研究不同条件，不能计为独立重复。", "",
            "本轮修正证据接入并完成固定对照。新软输入模块未重做匹配HPO、位点/家族对照或结构稳定性，不继承旧模块的检验结果；没有新增合格机制、临床或因果验证。", "",
            "观察到某个开发指标变好也不自动升级默认；后续依据同端点、来源隔离的独立资料评价。新增GTEx QTL及GLGC区域统计未参与本轮建图或调权，共定位仍有原协议的输入缺口。", "",
            "## 运行与迁移", "", "执行`python scripts/run_cardio_soft_evidence.py`完成有限周期；封存后相同命令只读核验，`--stage verify`单独核验。所有数据路径相对仓库根目录，沿用Python3.11及现有CPU依赖。迁移需同时带上completion_manifest.json列出的输入与输出，不能只复制代码。"]
        report = self.out / "report_zh.md"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary = self.out / "scientific_summary.json"
        write_json(summary, dict(run_id=self.c["run_id"], baseline_AP=old, soft_AP=new,
            AP_difference=float(difference.AP_difference), point_estimate_status=point_status,
            difference_interval=[float(difference.difference_ci_low), float(difference.difference_ci_high)],
            numerical_amplification_corrected=True, default_changed=False, new_blind_validation=False,
            new_qualified_mechanisms=0, clinical_validation=False))
        self.complete("report", [report, summary])

    def seal(self) -> None:
        """Freeze implementation, complete tests and portable artifact dependencies."""
        for stage in ("prepare", "infer", "evaluate", "report", "test"):
            if not self.done(stage):
                raise ValueError("Unfinished soft-evidence stage: " + stage)
        implementation = [self.config_path, self.root / self.c["plan"], self.root / "CARDIO_SOFT_EVIDENCE_ENTRY.md",
            self.root / "scripts/run_cardio_soft_evidence.py", self.root / "src/cardio_mechanism_system/soft_evidence.py",
            self.root / "src/cardio_mechanism_system/soft_evidence_cycle.py", self.root / "tests/cardio_system/test_soft_evidence.py"]
        self.inputs.update(relative_hashes(self.root, implementation))
        outputs = [f for folder in (self.proc, self.out) for f in folder.rglob("*")
            if f.is_file() and f.name != "completion_manifest.json"]
        write_json(self.out / "completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, outputs), default_changed=False, new_blind_validation=False))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Resume finite work, with read-only verification after completion."""
        if stage == "verify" or (self.out / "completion_manifest.json").exists():
            self.verify(); return
        actions = dict(prepare=self.prepare, infer=self.infer, evaluate=self.evaluate,
            report=self.report, test=self.test, seal=self.seal)
        if stage == "all":
            for action in actions.values():
                action()
        else:
            actions[stage]()
