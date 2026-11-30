"""Condition-qualified evidence delivery and a bounded broad-to-task pilot."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.complex_background import complex_kernel, select_task_complexes
from cardio_mechanism_system.complex_sources import acquire_complexes, hgnc_uniprot_map, parse_complexes
from cardio_mechanism_system.condition_evidence import build_condition_evidence_tables
from cardio_mechanism_system.context_effect import complete_metrics
from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.disease_scope_audit import audit_disease_scope, build_shared_pretraining_tables
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import JointOperator
from cardio_mechanism_system.network_methods_cycle import NetworkMethodsCycle
from cardio_mechanism_system.task_evidence import task_boundary
from cardio_mechanism_system.typed_graph import typed_solve

LOGGER = logging.getLogger(__name__)


class BroadEvidenceCycle(NetworkMethodsCycle):
    """Use new raw data only, and keep all previously sealed runs unchanged."""

    def freeze(self) -> None:
        if self.done("freeze"):
            return
        for path in [self.config_path, self.c["plan"], "AGENTS.md", "CARDIO_BROAD_EVIDENCE_ENTRY.md",
                "docs/cardio_public_resource_review_20261124.md", "scripts/run_cardio_broad_evidence.py"]:
            self.input(path)
        for name in ["complex_background", "complex_sources", "condition_evidence", "disease_scope_audit", "broad_evidence_cycle"]:
            self.input("src/cardio_mechanism_system/"+name+".py")
        for name in ["complex_background", "complex_sources", "condition_evidence", "disease_scope_audit"]:
            self.input("tests/cardio_system/test_"+name+".py")
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        for key in ["inputs", "outputs"]:
            verify_hashes(self.root, parent[key]); self.inputs.update(parent[key])
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, created_utc=datetime.now(timezone.utc).isoformat(),
            previous_outcomes_exposed=True, new_predictions_evaluated=False,
            default_changed=False, outcomes_used_for_source_selection=False))
        self.count("fixed_method_arms", 3, 3)
        self.complete("freeze", [path])

    def prepare(self) -> None:
        """Build background memberships from publication metadata, not outcomes."""
        if self.done("prepare"):
            return
        nodes, _, _ = self.graph()
        genes = set(nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str))
        registry = self.read(self.c["recovery"]+"/assay_registry.parquet")
        hgnc = pd.read_csv(self.input(self.c["hgnc"]), sep="\t", dtype=str)
        mapping, mapping_audit = hgnc_uniprot_map(hgnc, genes)
        if self.c.get("staged_source"):
            self.input(self.c["staged_source"]["path"])
            self.input(self.c["staged_source"]["headers"])
        path, acquisition = acquire_complexes(self.root, self.c)
        request = self.out/"complex_source_request.json"
        write_json(request, acquisition)
        paths = [request, self.save("mapping_audit", mapping_audit),
                 self.save("exact_UniProt_GeneID_mapping", pd.DataFrame(sorted(mapping.items()), columns=["uniprot_id", "gene_id"]))]
        if path is None:
            # No fallback data or apparent improvement is manufactured.
            tables = dict(memberships=pd.DataFrame(columns=["complex_id", "gene_id", "source_line", "reference_pmids"]),
                complex_decisions=pd.DataFrame(columns=["complex_id", "included", "reason", "mapped_gene_count"]),
                source_records=pd.DataFrame(columns=["source_line"]), participant_audit=pd.DataFrame(columns=["reason"]))
        else:
            self.input(path); self.input(Path(str(path)+".receipt.json"))
            tables = parse_complexes(path.read_text(encoding="utf-8-sig"), mapping,
                excluded_pmids=set(registry.pmid.dropna().astype(str)))
        for name, frame in tables.items():
            paths.append(self.save(name, frame, readable=name=="complex_decisions"))
        task = self.read(self.t["processed"]+"/task_evidence.parquet")
        selected, audit = select_task_complexes(tables["memberships"], set(task.loc[task.used, "gene_id"].astype(str)))
        if len(audit):
            audit["task_member_fraction"] = audit.task_member_genes/audit.mapped_member_genes
        paths += [self.save("task_memberships", selected), self.save("task_complex_selection", audit, readable=True)]
        self.count("complex_source_records", len(tables["source_records"]), int(tables["complex_decisions"].included.sum()))
        self.count("complex_participant_mapping", len(tables["participant_audit"]), len(tables["memberships"]),
            int(tables["participant_audit"].reason.str.startswith(("unmapped", "unresolved")).sum()))
        self.count("task_membership_selection", len(tables["memberships"]), len(selected))
        self.complete("prepare", paths, source_acquired=path is not None, functional_labels_in_graph=False)

    def predict(self) -> None:
        """Freeze full predictions before this run reads functional fact rows."""
        if self.done("predict"):
            return
        nodes, relations, settings = self.graph()
        base = JointOperator.from_relations(relations, settings["relation_budget"]).kernel
        gi = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        all_m = self.read(self.proc/"memberships.parquet")
        task_m = self.read(self.proc/"task_memberships.parquet")
        kernels: dict[str, tuple[Any, pd.DataFrame]] = {"C0":(base, nodes)}
        graph_checks, solver, reproduction, paths = [], [], [], []
        for method, members in [("C0_complex_all", all_m), ("C0_complex_task", task_m)]:
            k, extended, info = complex_kernel(base, nodes, members, fraction=self.c["complex_fraction"])
            graph_checks.append(dict(method=method, **info))
            kernels[method] = (k, extended)
            paths.append(self.save("nodes/"+method, extended))
        for query in self.c["queries"]:
            predictions = pd.DataFrame(dict(gene_id=nodes.iloc[gi].node_id.astype(str).to_numpy()))
            for method, (kernel, extended) in kernels.items():
                boundary = task_boundary(extended, query["hpo_ids"], query["weights"])
                result = typed_solve(kernel, boundary, np.zeros(len(extended)), **self.c["solver"])
                predictions[method] = result.scores[gi]
                solver.append(dict(query=query["name"], method=method, **result.diagnostics))
                if method=="C0":
                    old = self.read("data/processed/cardio_typed_graph/typed_graph_20261119_v1/potentials/"+query["name"]+"/C0.parquet")
                    exact = np.array_equal(result.scores, old.score.to_numpy(float))
                    reproduction.append(dict(query=query["name"], exact=exact, nodes=len(nodes)))
                    if not exact:
                        raise ValueError("Original C0 scores do not reproduce exactly")
                self.count(query["name"]+"_"+method+"_candidate_scores", len(gi), len(gi))
            paths.append(self.save("predictions/"+query["name"], predictions))
        paths += [self.save("graph_checks", pd.DataFrame(graph_checks), readable=True),
                  self.save("solver_diagnostics", pd.DataFrame(solver)),
                  self.save("baseline_reproduction", pd.DataFrame(reproduction), readable=True)]
        frozen = self.out/"predictions_frozen.json"
        write_json(frozen, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths),
            full_candidate_predictions=True, functional_labels_read_for_prediction=False))
        self.complete("predict", [*paths, frozen])

    def evaluate(self) -> None:
        if self.done("evaluate"):
            return
        frozen = json.loads(self.input(self.out/"predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, frozen["inputs"]); verify_hashes(self.root, frozen["outputs"])
        facts = self.read(self.c["recovery"]+"/repaired_facts.parquet")
        registry = self.read(self.c["recovery"]+"/assay_registry.parquet")
        metrics, continuous = [], []
        for query in self.c["queries"]:
            pred = self.read(self.proc/"predictions"/(query["name"]+".parquet")).set_index("gene_id")
            for assay in registry.itertuples(index=False):
                target = facts.loc[facts.assay_id.eq(assay.assay_id)].copy()
                values = pred.reindex(target.gene_id)
                if values.isna().any().any():
                    raise ValueError("Functional endpoint missing candidate predictions")
                for method in self.c["methods"]:
                    scores = values[method].to_numpy(float)
                    meta = dict(query=query["name"], assay=assay.assay_id, study_id=assay.study_id,
                                method=method, independent_validation=False, complete_measured_universe=True)
                    if assay.binary_kind=="none":
                        effect = target.effect.to_numpy(float)
                        continuous.append(dict(**meta, measured_genes=len(target),
                            signed_effect_spearman=rank_correlation(pd.Series(scores), pd.Series(effect)),
                            absolute_effect_spearman=rank_correlation(pd.Series(scores), pd.Series(np.abs(effect)))))
                        continue
                    for direction in ["any", "increase", "decrease"]:
                        y = target.detected_increase|target.detected_decrease if direction=="any" else target["detected_"+direction]
                        metrics.append(dict(**meta, direction=direction, **complete_metrics(
                            target.gene_id.to_numpy(str), y.to_numpy(bool), scores, top_k=self.c["evaluation"]["top_k"])))
        result = pd.DataFrame(metrics)
        focus = pd.concat([result.loc[result["query"].eq("lipid")&result.assay.eq(e["assay"])&result.direction.eq(e["direction"])]
                           for e in self.c["primary_endpoints"]], ignore_index=True)
        advanced = []
        available = {"C0_complex_all":len(self.read(self.proc/"memberships.parquet"))>0,
                     "C0_complex_task":len(self.read(self.proc/"task_memberships.parquet"))>0}
        for method in self.c["methods"][1:]:
            passing = True
            for endpoint in self.c["primary_endpoints"]:
                part = focus.loc[focus.assay.eq(endpoint["assay"])].set_index("method")
                passing = passing and bool(part.loc[method, "AP"]>part.loc["C0", "AP"]
                    and part.loc[method, "top500_hits"]>=part.loc["C0", "top500_hits"])
            if passing and available[method]:
                advanced.append(method)
        decision = self.out/"decision.json"
        write_json(decision, dict(default_changed=False, eligible_for_future_module_retest=advanced,
            channels_available=available, functional_validation_studies_added=0, parameter_search=False,
            source_layer_only=True, previous_endpoints_exposed=True, mechanism_validated=False))
        self.count("full_binary_evaluation", len(result), len(result))
        self.count("continuous_evaluation", len(continuous), len(continuous))
        self.complete("evaluate", [decision, self.save("functional_metrics", result, readable=True),
            self.save("primary_metrics", focus, readable=True), self.save("continuous_metrics", pd.DataFrame(continuous), readable=True)])

    def audit(self) -> None:
        """Deliver condition gaps and safe shared pretraining inputs, not a model."""
        if self.done("audit"):
            return
        registry = self.read(self.c["recovery"]+"/assay_registry.parquet")
        facts = self.read(self.c["recovery"]+"/repaired_facts.parquet")
        ledger = self.read(self.c["seed_processed"]+"/gene_evidence_ledger.parquet")
        qc = self.read(self.c["completion"]+"/goedeke_QC_field_availability.parquet")
        programs = self.read(self.c["completion"]+"/all_batch_program_responses.parquet")
        paths = []
        for name, table in build_condition_evidence_tables(registry, facts, ledger, qc,
                endpoints=self.c["primary_endpoints"], programs=programs).items():
            paths.append(self.save("condition/"+name, table, readable=name in {"primary_gap_queue", "source_pair_eligibility"}))
        scope = {k:self.read(v) for k,v in self.c["scope"].items()}
        tables = audit_disease_scope(scope["phenotypes"], scope["genes"], scope["allowed"], scope["embargo"], scope["lineage"],
            candidates=scope["candidates"], benchmark_diseases=scope["benchmark"])
        summary = tables["summary"].set_index("metric").value
        if summary["lineage_leak_rows"] or summary["lineage_invalid_rows"]:
            raise ValueError("Background disease isolation failed")
        for name, table in tables.items():
            paths.append(self.save("scope/"+name, table, readable=name=="summary"))
        allowed = [self.read(f"data/processed/background_scope/scope_20261022_final/fold_{i}/all_disease/allowed_diseases.parquet") for i in range(5)]
        blocked = [self.read(f"data/processed/background_expansion/fold_{i}/embargo.parquet") for i in range(5)]
        for name, table in build_shared_pretraining_tables(scope["phenotypes"], scope["genes"], allowed, blocked).items():
            paths.append(self.save("pretraining/"+name, table, readable=name in {"shared_counts"}))
        memberships = self.read(self.proc/"memberships.parquet")
        task = self.read(self.proc/"task_memberships.parquet")
        ledger["new_complex_memberships"] = ledger.gene_id.map(memberships.groupby("gene_id").complex_id.nunique()).fillna(0).astype(int)
        ledger["new_task_complex_memberships"] = ledger.gene_id.map(task.groupby("gene_id").complex_id.nunique()).fillna(0).astype(int)
        paths.append(self.save("gene_evidence_ledger", ledger))
        endpoint_coverage = []
        for endpoint in self.c["primary_endpoints"]:
            frame = facts.loc[facts.assay_id.eq(endpoint["assay"])]
            y = frame.detected_increase|frame.detected_decrease if endpoint["direction"]=="any" else frame["detected_"+endpoint["direction"]]
            part = ledger.set_index("gene_id").loc[frame.loc[y, "gene_id"]]
            endpoint_coverage.append(dict(assay=endpoint["assay"], direction=endpoint["direction"], author_hits=len(part),
                original_isolates=int(part.graph_isolated.sum()), new_complex_supported=int(part.new_complex_memberships.gt(0).sum()),
                task_complex_supported=int(part.new_task_complex_memberships.gt(0).sum()),
                original_isolates_with_new_complex=int((part.graph_isolated&part.new_complex_memberships.gt(0)).sum())))
        paths.append(self.save("endpoint_coverage", pd.DataFrame(endpoint_coverage), readable=True))
        self.count("condition_facts_preserved", len(facts), len(facts))
        self.count("candidate_ledger_preserved", len(ledger), len(ledger))
        self.complete("audit", paths, new_pretraining_model_trained=False, labels_rewritten=False)

    def report(self) -> None:
        if self.done("report"):
            return
        decision = json.loads(self.input(self.out/"decision.json").read_text(encoding="utf-8"))
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        source = json.loads(self.input(self.out/"complex_source_request.json").read_text(encoding="utf-8"))
        metrics = self.read(self.proc/"primary_metrics.parquet")
        decisions = self.read(self.proc/"complex_decisions.parquet")
        task = self.read(self.proc/"task_complex_selection.parquet")
        coverage = self.read(self.proc/"endpoint_coverage.parquet")
        scope = self.read(self.proc/"scope/summary.parquet")
        pretraining = self.read(self.proc/"pretraining/shared_counts.parquet")
        lines = ["# 条件证据与全疾病背景收束：实测结果", "", f"运行：`{self.c['run_id']}`。原C0默认保留。",
            "", "## 做了什么", "", "整理全部功能事实、条件/来源族、质控未知与命中缺口；重审已有全疾病范围；新增独立目录的Complex Portal背景试验；准备五折共同隔离的全疾病预训练输入（未训练模型）。",
            "", f"新增复合体原始文件取得={source['acquired']}，字节={source.get('bytes', 0)}。原始记录={len(decisions)}，合格复合体={int(decisions.included.sum())}，任务收束复合体={int(task.selected.sum()) if len(task) else 0}。",
            "", "主通道只接受人类物理实验证据、PMID引文、唯一HGNC映射；整个排除与功能论文引文重叠的复合体。原GO/BioGRID/GTEx外部资产未回流。复合体背景不等于直接LDL功能证据，原图数据库间来源重叠仍未知。",
            "", "## 主终点绝对结果", "", "脂质HPO输入，完整实测背景：Emmer19,353/75命中；Goedeke19,322/314降低命中。无功能种子，不与11月21日移除已输入种子的诊断AP比较。",
            "", "| 终点 | 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中 | 阳性排名中位数 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in metrics.itertuples(index=False):
            lines.append(f"| {r.assay}/{r.direction} | {r.method} | {r.AP:.8f} | {int(r.top10_hits)} | {int(r.top20_hits)} | {int(r.top100_hits)} | {int(r.top500_hits)} | {r.recall_at_500:.6f} | {r.first_hit_rank} | {r.positive_rank_median:.1f} |")
        lines += ["", "所有5研究、13条件、两个输入与各作者方向完整指标见functional_metrics.csv；连续终点见continuous_metrics.csv，不改造二元标签。没有根据最好研究调权重，没有新独立验证。",
            "", "## 复合体去留与覆盖", "", "| 原因 | 记录数 |", "| --- | ---: |"]
        if len(decisions):
            for reason, count in decisions.reason.value_counts().items():
                lines.append(f"| {reason} | {count} |")
        lines += ["", "| 终点 | 命中 | 原孤立 | 新复合体覆盖 | 收束后覆盖 | 原孤立获新连接 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in coverage.itertuples(index=False):
            lines.append(f"| {r.assay} | {r.author_hits} | {r.original_isolates} | {r.new_complex_supported} | {r.task_complex_supported} | {r.original_isolates_with_new_complex} |")
        lines += ["", "## 全疾病已有范围", "", "以下计数是已有来源重新审计，不算新增疾病。", "", "| 指标 | 数量 |", "| --- | ---: |"]
        for r in scope.itertuples(index=False):
            lines.append(f"| {r.metric} | {r.value} |")
        lines += ["", "## 可共享的全疾病预训练输入", "", "取五折允许疾病交集，并排除五折禁用集合并集，仅保留同时有HPO和DG的疾病。不能把每折训练集简单混合，否则留出疾病会从其他折进入模型。原始来源字段保留，无新模型、无深度学习或GPU。", "", "| 指标 | 数量 |", "| --- | ---: |"]
        for r in pretraining.itertuples(index=False):
            lines.append(f"| {r.metric} | {r.value} |")
        lines += [
            "", "这些数据以单基因病知识为主，不等于更多心血管功能实验。预训练适用于共享表型/基因表示，具体方案仍需来源/家族留出评价，再收束到心血管任务。",
            "", "## 决策与下一步", "", f"两个主终点AP均提升且Top500均不下降的复合体通道：{decision['eligible_for_future_module_retest']}。这只是未来重算模块的触发条件，不自动升级默认。",
            "条件缺口与功能命中队列是回顾审计，不得反馈成测试种子。严格匹配功能来源不足时保留未知；不会通过随意改标签获得提升。新增复合体通道若未通过就停止本轮加权支线，保留数据解释与覆盖产物。",
            "", "符合draft的持续表型边界已保留；本轮没有重验模块针对性、稳定性、贡献与路径，不能据排序变化宣称机制完成。",
            "", "## 验收与迁移", "", f"完整pytest：{tests['summary']}。C0两输入全节点精确复现，全部求解收敛；相对路径哈希封存后，重复入口只读核验。",
            "运行：python scripts/run_cardio_broad_evidence.py；核验：同命令加--stage verify。Python3.11/CPU，无新增安装；迁移时复制manifest登记相对路径并重建环境，不复制Windows虚拟环境。",
            "", "来源许可独立核验尚不完整，不将raw打包公开再分发；可交付代码、清洗规则、源URL与哈希。完整资源核对见docs/cardio_public_resource_review_20261124.md。", ""]
        path = self.out/"report_zh.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        self.count("reported_primary_arms", len(metrics), len(metrics))
        self.complete("report", [path])

    def seal(self) -> None:
        for stage in ["freeze", "prepare", "predict", "evaluate", "audit", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Incomplete broad evidence stage "+stage)
        paths = [p for folder in [self.proc, self.out] for p in folder.rglob("*")
                 if p.is_file() and p.name!="completion_manifest.json"]
        hashes = relative_hashes(self.root, paths)
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"],
            inputs={p:h for p,h in self.inputs.items() if p not in hashes}, outputs=hashes,
            runtime=runtime_versions(), default_changed=False, new_independent_validation=False,
            shared_pretraining_data_prepared=True, shared_pretraining_model_trained=False, relative_paths_only=True))
        self.verify()

    def run(self, stage: str = "all") -> None:
        if stage=="verify" or (self.out/"completion_manifest.json").exists():
            self.verify(); return
        actions = dict(freeze=self.freeze, prepare=self.prepare, predict=self.predict, evaluate=self.evaluate,
                       audit=self.audit, test=self.tests, report=self.report)
        if stage!="all" and stage not in actions:
            raise ValueError("Unknown broad evidence stage")
        for name, action in actions.items():
            action()
            if stage==name:
                return
        self.seal()
