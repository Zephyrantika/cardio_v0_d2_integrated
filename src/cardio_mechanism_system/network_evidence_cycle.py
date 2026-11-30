"""Finite source-channel repair of the heterogeneous graph, with fixed C0."""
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
from cardio_mechanism_system.integrated import fit_integrated
from cardio_mechanism_system.integrated_cycle import require_exact_reproduction
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS, relative_hashes, verify_hashes
from cardio_mechanism_system.network_evidence import (
    METHODS, canonical_evidence, evidence_variants, graph_coverage, molecular_matrix,
)
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)


class NetworkEvidenceCycle(ContextEffectCycle):
    """Source-only graph construction precedes all functional-outcome reads."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proc, self.out, self.graph_out = (self.root/self.c[k] for k in ["processed", "output", "graph_output"])
        for path in (self.proc, self.out, self.graph_out):
            if not path.resolve().is_relative_to(self.root) or path.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe network repair output")
            path.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def settings(self) -> tuple[dict[str, Any], dict[str, Any]]:
        integrated = json.loads(self.input(self.c["integrated_config"]).read_text(encoding="utf-8"))
        baseline = yaml.safe_load(self.input(integrated["baseline_config"]).read_text(encoding="utf-8"))
        return integrated, baseline

    def original_graph(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        nodes = self.read(self.c["graph"]+"/node_map.parquet")
        if not np.array_equal(nodes.node_index, np.arange(len(nodes))) or nodes.node_id.duplicated().any():
            raise ValueError("Invalid frozen graph identity")
        graph = {r:load_npz(self.input(self.c["graph"]+"/A_"+r+".npz")).tocsr() for r in RELATIONS}
        if any(m.shape != (len(nodes), len(nodes)) for m in graph.values()):
            raise ValueError("Frozen relation dimensions differ")
        return nodes, graph

    def freeze(self) -> None:
        """Freeze inputs and channels without looking up any assay outcomes."""
        if self.done("freeze"):
            return
        names = [self.config_path, self.c["plan"], "AGENTS.md", "CARDIO_NETWORK_EVIDENCE_ENTRY.md",
            "scripts/run_cardio_network_evidence.py", "src/cardio_mechanism_system/network_evidence.py",
            "src/cardio_mechanism_system/network_evidence_cycle.py", "tests/cardio_system/test_network_evidence.py"]
        for name in names:
            self.input(name)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"])
        verify_hashes(self.root, parent["outputs"])
        self.inputs.update(parent["inputs"])
        self.inputs.update(parent["outputs"])
        qc = json.loads(self.input(self.c["string_qc"]).read_text(encoding="utf-8"))
        for key, source in [("string_raw", "links"), ("string_aliases", "aliases")]:
            if file_hash(self.input(self.c[key])) != qc["sources"][source]["sha256"]:
                raise ValueError("Original STRING source differs from cleaning QC")
        self.input(self.c["string400"])
        self.settings()
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, methods=list(METHODS), created_utc=datetime.now(timezone.utc).isoformat(),
            previously_exposed=True, new_blind_validation=False, functional_labels_for_graph=False,
            external_only_resources_for_graph=False, parameter_search=False, default_changed=False))
        self.count("frozen_parent_assets", len(parent["inputs"])+len(parent["outputs"]), len(parent["inputs"])+len(parent["outputs"]))
        self.complete("freeze", [path])

    def prepare(self) -> None:
        """Audit every source row; preserve old non-PPI layers and old edge weights."""
        if self.done("prepare"):
            return
        nodes, graph = self.original_graph()
        catalog, mapping = self.read(self.c["catalog"]), self.read(self.c["mapping"])
        source = self.read(self.c["string400"])
        edges, audit = canonical_evidence(source, catalog, mapping)
        expected = molecular_matrix(edges.loc[edges.combined_score.ge(700)], nodes, weight_column="weight")
        if (expected-graph["gene_gene"]).nnz:
            raise ValueError("Source channel table does not reproduce original PPI")
        variants, edge_audit = evidence_variants(edges, nodes, graph["gene_gene"],
            high=self.c["experimental_high"], medium=self.c["experimental_medium"])
        paths = [self.save("source_record_audit", audit), self.save("canonical_source_edges", edges),
            self.save("edge_decisions", edge_audit)]
        topology, coverage = [], []
        for method, matrix in variants.items():
            current = {**graph, "gene_gene":matrix}
            genes, summary = graph_coverage(current, nodes, catalog)
            topology.append(dict(method=method, **summary))
            coverage.append(genes.assign(method=method))
            folder = self.graph_out/method
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/"A_gene_gene.npz"
            save_npz(path, matrix)
            paths.append(path)
            self.count("PPI_pairs_"+method, graph["gene_gene"].nnz//2, matrix.nnz//2)
        ledger = pd.DataFrame([
            dict(source_id="STRING12", role="existing_background", used_for_graph=True, used_for_evaluation=False,
                publication_isolation="not_verifiable_from_aggregated_STRING_channels"),
            dict(source_id="HPO_Reactome_frozen", role="existing_background", used_for_graph=True, used_for_evaluation=False,
                publication_isolation="inherited_frozen_source_audits"),
            dict(source_id="BioGRID_GO_GTEx_external_only", role="external_only_preserved", used_for_graph=False, used_for_evaluation=False,
                publication_isolation="not_loaded_in_this_cycle"),
            dict(source_id="functional_assays", role="retrospective_evaluation_only", used_for_graph=False, used_for_evaluation=True,
                publication_isolation="all_previously_exposed_no_new_blind_validation"),
        ])
        manifest = self.graph_out/"graph_manifest.json"
        write_json(manifest, dict(node_map=self.c["graph"]+"/node_map.parquet", unchanged_relations={r:self.c["graph"]+"/A_"+r+".npz" for r in RELATIONS if r != "gene_gene"},
            variant_relations={m:(self.graph_out/m/"A_gene_gene.npz").relative_to(self.root).as_posix() for m in METHODS},
            functional_labels_used=False, external_only_used=False, candidate_filter_applied=False))
        paths += [manifest, self.save("graph_coverage", pd.concat(coverage, ignore_index=True)),
            self.save("graph_summary", pd.DataFrame(topology), readable=True), self.save("source_roles", ledger, readable=True)]
        self.count("source_rows", len(source), len(edges), int(audit.reason.eq("unresolved_or_outside_catalog").sum()))
        self.count("graph_candidate_rows", len(catalog)*len(METHODS), sum(len(x) for x in coverage))
        self.complete("prepare", paths, original_PPI_exact=True, labels_read=False)

    def predict(self) -> None:
        """Rerun identical C0 on each graph, not a new ranking algorithm."""
        if self.done("predict"):
            return
        integrated, baseline = self.settings()
        nodes, graph = self.original_graph()
        gene_nodes = nodes.loc[nodes.node_type.eq("gene")]
        old_modules = self.read(integrated["processed"]+"/base_modules.parquet")
        gene_ranks, module_frames, diagnostics, checks, paths = [], [], [], [], []
        for method in METHODS:
            matrix = load_npz(self.input(self.graph_out/method/"A_gene_gene.npz")).tocsr()
            current = {**graph, "gene_gene":matrix}
            for query in integrated["queries"]:
                seeds = np.zeros(len(nodes))
                for term, weight in zip(query["hpo_ids"], query["weights"], strict=True):
                    ix = nodes.loc[nodes.node_type.eq("phenotype")&nodes.node_id.eq(term), "node_index"]
                    if len(ix) != 1 or not np.isfinite(weight) or weight <= 0:
                        raise ValueError("Invalid frozen phenotype query")
                    seeds[ix.item()] += weight
                value = fit_integrated(current, nodes, seeds, baseline["relation_budget"], baseline["modules"],
                    integrated["solver"], seed=integrated["seed"], feedback_strength=0., maximum_updates=3)
                if method == METHODS[0]:
                    reference = self.read(integrated["processed"]+"/potentials/"+query["name"]+"/C0_clamped_Leiden.parquet")
                    checks.append(dict(query=query["name"], **require_exact_reproduction(value, reference,
                        old_modules.loc[old_modules["query"].eq(query["name"])&old_modules.method.eq("C0_clamped_Leiden")])) )
                frame = pd.DataFrame(dict(node_index=nodes.node_index, score=value.result.scores,
                    trajectory_support=value.result.trajectory_support))
                paths.append(self.save("potentials/"+query["name"]+"/"+method, frame))
                scores = frame.score.to_numpy()[gene_nodes.node_index.to_numpy(int)]
                ranks = pd.DataFrame(dict(gene_id=gene_nodes.node_id.to_numpy(), score=scores))
                order = np.lexsort((ranks.gene_id.to_numpy().astype(np.int64), -scores))
                ranks["rank"] = np.argsort(order)+1
                gene_ranks.append(ranks.assign(query=query["name"], method=method))
                module_frames.append(value.modules.assign(query=query["name"], method=method,
                    retested_structure=False, retested_phenotype=False))
                diagnostics.append(dict(query=query["name"], method=method, **value.result.diagnostics,
                    positive_genes=int((scores>0).sum()), modules=len(value.modules)))
                LOGGER.info("network_prediction method=%s query=%s positive_genes=%d", method, query["name"], int((scores>0).sum()))
        paths += [self.save("gene_rankings", pd.concat(gene_ranks, ignore_index=True)),
            self.save("candidate_modules", pd.concat(module_frames, ignore_index=True)),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics), readable=True),
            self.save("baseline_reproduction", pd.DataFrame(checks), readable=True)]
        frozen = self.out/"predictions_frozen.json"
        write_json(frozen, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths),
            created_utc=datetime.now(timezone.utc).isoformat(), outcomes_for_prediction=False,
            methods=list(METHODS), parameter_search=False))
        self.count("full_gene_predictions", len(gene_nodes)*len(METHODS)*len(integrated["queries"]), sum(len(x) for x in gene_ranks))
        self.complete("predict", [*paths, frozen], original_queries_exact=len(checks), functional_labels_read=False)

    def evaluate(self) -> None:
        """Fixed measured universes; keep repaired denominators separate."""
        if self.done("evaluate"):
            return
        frozen = json.loads(self.input(self.out/"predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, frozen["inputs"])
        verify_hashes(self.root, frozen["outputs"])
        old, new = (self.read(self.c["recovery"]+"/"+name+"_facts.parquet") for name in ["historical", "repaired"])
        registry = self.read(self.c["recovery"]+"/assay_registry.parquet")
        rankings = self.read(self.proc/"gene_rankings.parquet")
        nodes, graph = self.original_graph()
        coverage = self.read(self.proc/"graph_coverage.parquet")
        metrics, continuous, hit_audits, intervals = [], [], [], []
        for query in self.c["evaluation_queries"]:
            tables = {method:rankings.loc[rankings["query"].eq(query)&rankings.method.eq(method)].set_index("gene_id") for method in METHODS}
            integrated, _ = self.settings()
            q = next(x for x in integrated["queries"] if x["name"] == query)
            anchors = nodes.loc[nodes.node_id.isin(q["hpo_ids"]), "node_index"].to_numpy(int)
            direct = np.asarray(graph["hpo_gene"][anchors].sum(axis=0)).ravel()>0
            direct_ids = set(nodes.loc[direct&nodes.node_type.eq("gene").to_numpy(), "node_id"])
            for assay in registry.itertuples(index=False):
                before, after = (f.loc[f.assay_id.eq(assay.assay_id)].copy().reset_index(drop=True) for f in [old, new])
                common = before.loc[before.gene_id.isin(after.gene_id)].reset_index(drop=True)
                for universe, target in [("historical_full", before), ("repaired_full", after), ("paired_common", common)]:
                    if target.empty or target.gene_id.duplicated().any():
                        raise ValueError("Empty or duplicate assay universe")
                    scores = {m:t.reindex(target.gene_id).score.to_numpy(float) for m, t in tables.items()}
                    if any(not np.isfinite(v).all() for v in scores.values()):
                        raise ValueError("Functional gene missing from complete predictions")
                    meta = dict(query=query, assay=assay.assay_id, study_id=assay.study_id,
                        universe=universe, cell_context=assay.cell_context, previously_exposed=True,
                        new_blind_validation=False, outcome_used_for_graph=False)
                    if assay.binary_kind != "none":
                        for direction in ["any", "increase", "decrease"]:
                            labels = (target.detected_increase|target.detected_decrease) if direction == "any" else target["detected_"+direction]
                            for method in METHODS:
                                metrics.append(dict(**meta, method=method, direction=direction,
                                    **complete_metrics(target.gene_id.to_numpy(), labels.to_numpy(bool), scores[method], top_k=self.c["evaluation"]["top_k"])))
                            focus = query == "lipid" and universe == "historical_full" and ((assay.assay_id == "LDL_rich" and direction == "any") or (assay.assay_id == "goedeke2021" and direction == "decrease"))
                            if focus:
                                delta = paired_ap_bootstrap(labels.to_numpy(int), scores, seed=self.c["seed"],
                                    draws=self.c["evaluation"]["bootstrap_draws"], baseline=METHODS[0])
                                intervals.append(delta.assign(assay=assay.assay_id, direction=direction))
                                audit = target.loc[labels, ["gene_id", "assay_id", "source_symbol", "source_record"]].copy()
                                audit["direct_input_HPO_support"] = audit.gene_id.isin(direct_ids)
                                for method in METHODS:
                                    aligned = tables[method].reindex(target.gene_id)
                                    rank_order = np.lexsort((target.gene_id.to_numpy().astype(np.int64), -scores[method]))
                                    assay_ranks = pd.Series(np.argsort(rank_order)+1, index=target.gene_id)
                                    audit[method+"_rank"] = audit.gene_id.map(assay_ranks)
                                    audit[method+"_score"] = audit.gene_id.map(aligned.score)
                                    c = coverage.loc[coverage.method.eq(method)].set_index("gene_id")
                                    audit[method+"_PPI_degree"] = audit.gene_id.map(c.PPI_degree)
                                    audit[method+"_isolated"] = audit.gene_id.map(c.isolated)
                                audit["baseline_gap_category"] = np.where(audit.C0_baseline_isolated, "no_graph_relation", np.where(
                                    audit.C0_baseline_score.le(0), "no_positive_propagation", np.where(
                                    ~audit.direct_input_HPO_support, "reachable_without_direct_HPO_support", "reachable_with_direct_HPO_support")))
                                hit_audits.append(audit.assign(query=query, direction=direction, universe=universe,
                                    category_is_causal_attribution=False))
                    else:
                        for method, score in scores.items():
                            continuous.append(dict(**meta, method=method, measured_genes=len(target),
                                signed_effect_spearman=rank_correlation(pd.Series(score), target.effect),
                                absolute_effect_spearman=rank_correlation(pd.Series(score), target.effect.abs()),
                                binary_rule_created=False))
                LOGGER.info("network_evaluated query=%s assay=%s", query, assay.assay_id)
        result = pd.DataFrame(metrics)
        prior = self.read(self.c["recovery"]+"/functional_metrics.parquet")
        expected = prior.loc[prior.data_version.eq("historical")&prior.scope.eq("all_measured")&prior.method.eq("C0_reference")]
        checked = result.loc[result.method.eq(METHODS[0])].merge(expected, on=["query", "assay", "direction", "universe"], suffixes=("", "_old"), validate="one_to_one")
        checks = pd.DataFrame([dict(metric=key, groups=len(checked), exact=np.array_equal(checked[key], checked[key+"_old"], equal_nan=True)) for key in
            ["AP", "measured_genes", "assay_hits", "top10_hits", "top20_hits", "top100_hits", "top500_hits", "recall_at_500", "first_hit_rank", "positive_rank_median"]])
        if len(checked) != 198 or not checks.exact.all():
            raise ValueError("Full historical baseline metric reproduction differs")
        paths = [self.save("functional_metrics", result, readable=True), self.save("continuous_metrics", pd.DataFrame(continuous), readable=True),
            self.save("positive_gene_diagnosis", pd.concat(hit_audits, ignore_index=True), readable=True),
            self.save("paired_bootstrap", pd.concat(intervals, ignore_index=True), readable=True),
            self.save("baseline_metric_checks", checks, readable=True)]
        self.count("binary_evaluation_rows", len(result), len(result))
        self.complete("evaluate", paths, baseline_exact_groups=198)

    def decide(self) -> None:
        """Do not upgrade a graph based on coverage alone or one favorable endpoint."""
        if self.done("decision"):
            return
        metrics = self.read(self.proc/"functional_metrics.parquet")
        primary = metrics.loc[metrics["query"].eq("lipid")&metrics.universe.eq("historical_full")]
        boot = self.read(self.proc/"paired_bootstrap.parquet")
        records = []
        for method in METHODS[1:]:
            rules = {}
            for assay, direction in [("LDL_rich", "any"), ("goedeke2021", "decrease")]:
                part = primary.loc[primary.assay.eq(assay)&primary.direction.eq(direction)].set_index("method")
                rules[assay+"_AP_above_C0"] = bool(part.loc[method, "AP"] > part.loc[METHODS[0], "AP"])
                rules[assay+"_Top500_not_lower"] = bool(part.loc[method, "top500_hits"] >= part.loc[METHODS[0], "top500_hits"])
            ci = boot.loc[boot.assay.eq("LDL_rich")&boot.arm.eq(method), "difference_ci_low"].item()
            rules["LDL_rich_AP_difference_lower_positive"] = bool(ci>0)
            records += [dict(method=method, rule=k, passed=v) for k, v in rules.items()]
            records.append(dict(method=method, rule="all_gates", passed=all(rules.values())))
        frame = pd.DataFrame(records)
        path = self.out/"decision.json"
        qualified = frame.loc[frame.rule.eq("all_gates")&frame.passed, "method"].tolist()
        write_json(path, dict(default_changed=False, qualification_passed=qualified, parameter_search=False,
            new_independent_studies=0, new_blind_validation=False, mechanism_retest_required=bool(qualified),
            next_action="retest_modules_in_separate_protocol" if qualified else "retain_C0_record_evidence_and_input_endpoint_gaps"))
        self.complete("decision", [self.save("decision_rules", frame, readable=True), path], default_changed=False)

    def report(self) -> None:
        """Separate data quality, graph coverage and measured prediction effects."""
        if self.done("report"):
            return
        topology = self.read(self.proc/"graph_summary.parquet")
        audit = self.read(self.proc/"source_record_audit.parquet")
        edges = self.read(self.proc/"edge_decisions.parquet")
        metrics = self.read(self.proc/"functional_metrics.parquet")
        positives = self.read(self.proc/"positive_gene_diagnosis.parquet")
        intervals = self.read(self.proc/"paired_bootstrap.parquet")
        decision = json.loads(self.input(self.out/"decision.json").read_text(encoding="utf-8"))
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        lines = ["# 数据整合与异质图：固定算法修复实验", "", "本轮只改变STRING互作层，固定原C0算法、四个表型输入、完整候选、关系预算和模块读出。原图/历史/raw保持不变；全部现有终点已暴露，结果属于开发复核。", "",
            "## 主要问题与执行方案", "", "当前基因目录不等于有效网络覆盖；脂质表型入口知识与细胞摄取终点不完全匹配；STRING总分也不等于同细胞直接物理互作。本轮将来源筛选和补边分开，检验它们能否改善排序，不将候选功能标签补进背景图。",
            "C0_baseline保留原图；G1_experimental700使用非转移experiments≥700重建PPI、权重为experiments/1000；G2_novel_experimental400仅补experiments≥400且原图没有的基因对，原边权不变。所有其他关系相同。", "",
            f"实际审计STRING400处理行{len(audit):,}；规范关系{len(edges):,}；未解析/目录外源行{int(audit.reason.eq('unresolved_or_outside_catalog').sum()):,}；自环源行{int(audit.reason.eq('canonical_self_edge').sum()):,}。G1保留关系{int(edges.G1_included.sum()):,}，G2实际新关系{int(edges.G2_new_pair.sum()):,}。重复规范关系max聚合，不将多来源收录当独立实验。", "",
            "## 图覆盖前后", "", "| 图版本 | 候选基因 | 蛋白编码 | PPI基因 | PPI蛋白编码 | 全关系孤立基因 | 孤立蛋白编码 | 无向PPI对 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in topology.itertuples(index=False):
            lines.append(f"| {r.method} | {r.candidate_genes} | {r.protein_coding_genes} | {r.PPI_genes} | {r.PPI_protein_coding} | {r.isolated_genes} | {r.isolated_protein_coding} | {r.unique_PPI_pairs} |")
        focus = metrics.loc[metrics["query"].eq("lipid")&metrics.universe.eq("historical_full")]
        for assay, direction in [("LDL_rich", "any"), ("goedeke2021", "decrease")]:
            lines += ["", f"## 固定历史总体：{assay} / {direction}", "", "| 方法 | 实测 | 作者命中 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中 | 阳性排名中位数 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for r in focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].itertuples(index=False):
                lines.append(f"| {r.method} | {r.measured_genes} | {r.assay_hits} | {r.AP:.8f} | {r.top10_hits} | {r.top20_hits} | {r.top100_hits} | {r.top500_hits} | {r.recall_at_500:.5f} | {r.first_hit_rank} | {r.positive_rank_median} |")
        lines += ["", "Goedeke历史降低方向的C0=13，表达重排=15；Emmer任一方向C0=9。这里没有叠加表达重排，分别报告两个终点，不能解释成同一实验退步。", "", "## 配对差值与阳性缺口", "",
            "| 终点 | 图版本 | AP差 | 95%描述区间 |", "| --- | --- | ---: | --- |"]
        for r in intervals.itertuples(index=False):
            lines.append(f"| {r.assay}/{r.direction} | {r.arm} | {r.AP_difference:+.8f} | [{r.difference_ci_low:+.8f}, {r.difference_ci_high:+.8f}] |")
        lines += ["", "500次基因成对bootstrap没有建模相关基因簇，不是独立论文或患者置信区间，也未用于调阈值。", ""]
        for assay, group in positives.groupby("assay_id", sort=False):
            lines.append(f"{assay}主方向阳性{len(group)}个：原图孤立{int(group.C0_baseline_isolated.sum())}个、原图正分{int(group.C0_baseline_score.gt(0).sum())}个、直接输入HPO支持{int(group.direct_input_HPO_support.sum())}个。类别用于定位，不分配因果贡献；完整排名变化见positive_gene_diagnosis.csv。")
        lines += ["", "## 决策与边界", "", f"通过全部预设门槛的图版本：{decision['qualification_passed']}；默认改变={decision['default_changed']}。",
            "只有两个主终点AP都高于C0、Top500均不下降且Emmer差值描述区间下界>0，才进入后续模块重验。本轮不自动升级默认，不因覆盖上升宣布推理改善；未通过就结束本支线，不继续调阈值。",
            "STRING实验通道不是严格同细胞/干预证据，缺逐论文出处，不能证明其与所有功能研究独立。BioGRID/GO/GTEx原external-only资产未进入图。功能表只在预测封存后读取，不参与选边、权重、候选或种子。",
            "保留历史完整、修复完整、共同总体的所有5研究/13条件/两个脂质输入/方向指标，连续终点没有新增阈值。新增独立研究及临床验证为0。新图模块只是候选，没有继承旧结构稳定性或表型特异性结论。", "",
            "## 交付与复现", "", f"完整测试：{tests['summary']}。原C0四情景分数/轨迹/模块精确复现，198组基线功能指标精确复现。",
            "执行python scripts/run_cardio_network_evidence.py；--stage verify只读核验。封存后同命令只读。完整预测、覆盖、源行账、规范边、图矩阵及来源角色均注册相对路径哈希，可在CPU/Python3.11服务器迁移。", ""]
        path = self.out/"report_zh.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        self.complete("report", [path])

    def seal(self) -> None:
        for stage in ["freeze", "prepare", "predict", "evaluate", "decision", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Unfinished graph experiment: "+stage)
        paths = [p for folder in (self.proc, self.out, self.graph_out) for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), runtime=runtime_versions(), default_changed=False,
            parameter_search=False, new_blind_validation=False, functional_labels_for_graph=False))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Complete the fixed experiment once; sealed runs are read-only."""
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        actions = dict(freeze=self.freeze, prepare=self.prepare, predict=self.predict, evaluate=self.evaluate,
            decision=self.decide, test=self.tests, report=self.report)
        if stage != "all" and stage not in actions:
            raise ValueError("Unknown graph experiment stage")
        for name, action in actions.items():
            action()
            if stage == name:
                return
        self.seal()
