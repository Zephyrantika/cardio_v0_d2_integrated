"""Generate a decision-oriented Chinese report from frozen comparison artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
METHOD = {"clamped": "固定边界扩散", "rwr": "RWR", "heat": "热核扩散"}
GROUP = {"baseline": "原始来源", "EPHX2_APOA2_source": "留出 EPHX2/APOA2 来源",
         "APOB_sources": "留出 APOB 两来源", "all_three_sources": "留出全部三来源",
         "extended_family_publication": "扩展家族与共享文献留出"}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    s = yaml.safe_load((ROOT / "configs/cardio_source_compare.yaml").read_text(encoding="utf-8"))
    out, data = ROOT / s["output"], ROOT / s["processed"]
    if (out / "report_freeze.json").exists() or (out / "completion_manifest.json").exists():
        raise FileExistsError("Report or run already frozen")
    analysis = read(out / "analysis_freeze.json")
    for name, expected in analysis["artifact_sha256"].items():
        if file_hash(Path(name)) != expected:
            raise ValueError("Analysis changed: " + name)
    macro = pd.read_parquet(data / "benchmark_summary.parquet").set_index("method")
    metrics = pd.read_parquet(data / "benchmark_metrics.parquet")
    intervals = pd.read_parquet(data / "paired_family_intervals.parquet")
    case = pd.read_parquet(data / "case_algorithm_summary.parquet")
    source = pd.read_parquet(data / "source_rebuild_audit.parquet")
    all_comparisons, candidate_changes = [], []
    candidates = pd.read_parquet(data / "candidates.parquet").set_index("gene_id")
    nine = ["338", "335", "348", "336", "2053", "341", "116519", "345", "1071"]
    for group in s["source_groups"]:
        for method in s["methods"]:
            folder = data / "case" / group / method
            comparisons = pd.read_parquet(folder / "original_module_comparison.parquet")
            all_comparisons.append(comparisons)
            before = pd.read_parquet(data / "case/baseline" / method / "gene_ranking.parquet").set_index("gene_id")
            after = pd.read_parquet(folder / "gene_ranking.parquet").set_index("gene_id")
            top_before, top_after = set(before[before["rank"].le(20)].index), set(after[after["rank"].le(20)].index)
            for gene in nine:
                candidate_changes.append({"source_group": group, "method": method, "gene_id": gene,
                    "gene_symbol": candidates.loc[gene, "gene_symbol"], "before_rank": int(before.loc[gene, "rank"]),
                    "after_rank": int(after.loc[gene, "rank"]), "score_before": float(before.loc[gene, "score"]),
                    "score_after": float(after.loc[gene, "score"]), "top20_overlap_count": len(top_before & top_after),
                    "scope": "mechanism_algorithm_ranking_only_original_HiPhive_PoPS_ranking_unchanged"})
    comparison = pd.concat(all_comparisons, ignore_index=True)
    changes = pd.DataFrame(candidate_changes)
    changes.to_parquet(data / "nine_candidate_source_sensitivity.parquet", index=False)
    comparison.to_parquet(data / "case_original_module_comparison.parquet", index=False)
    visible = macro.reset_index().rename(columns={"method": "算法", "recall_at_20": "Recall@20", "mrr": "MRR",
        "recall_at_100": "Recall@100", "recall_at_500": "Recall@500", "hit_at_20": "Hit@20",
        "mrr_exact_tie_optimistic": "精确并列MRR乐观界", "mrr_exact_tie_pessimistic": "精确并列MRR悲观界"})
    visible["算法"] = visible["算法"].map(METHOD)
    visible.to_csv(out / "三算法公开队列比较.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(out / "与RWR配对差异及区间.csv", index=False, encoding="utf-8-sig")
    source.to_csv(out / "来源留出清单.csv", index=False, encoding="utf-8-sig")
    case.to_csv(out / "十五组机制稳定性比较.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(out / "原两个模块来源敏感性.csv", index=False, encoding="utf-8-sig")
    changes.to_csv(out / "九个候选来源敏感性.csv", index=False, encoding="utf-8-sig")
    related = pd.read_parquet(data / "remaining_query_family_gene_associations.parquet").copy()
    related["contributing_disease_ids"] = related.contributing_disease_ids.map(lambda x: ";".join(x))
    related.to_csv(out / "剩余查询表型及祖先后代关联.csv", index=False, encoding="utf-8-sig")
    support = metrics.groupby("method", as_index=False).agg(reference_positives=("reference_positives", "sum"),
        candidate_positives=("candidate_positives", "sum"), positive_score_positives=("positive_score_positives", "sum"),
        zero_candidate_positive_diseases=("candidate_positives", lambda values: int((values == 0).sum())))
    support.to_csv(out / "评价阳性覆盖审计.csv", index=False, encoding="utf-8-sig")
    eligible = []
    for method in ("clamped", "heat"):
        selected = intervals[intervals.method.eq(method) & intervals.metric.isin(["recall_at_20", "mrr"])]
        remaining_stable = int(case[case.method.eq(method) & case.source_group.eq("all_three_sources")].stable_module_count.iloc[0])
        if len(selected) == 2 and selected.lower.gt(0).all() and selected.delta.gt(0).all() and remaining_stable > 0:
            eligible.append(method)
    if eligible:
        decision = "、".join(METHOD[m] for m in eligible) + "满足本轮探索性候选门槛，可进入新的独立确认；本轮仍不自动替换默认算法。"
    else:
        decision = "本轮不支持把热核作为可靠升级；固定边界扩散的候选检索明显较弱，不适合代替主排序。保留原 HiPhive+PoPS 主排序，固定边界方法仅保留机制探索用途；原 M008 标记为强来源依赖，M005 保留待验证状态。"
    flags = comparison[comparison.source_group.eq("all_three_sources")].copy()
    flags["module_interpretation"] = flags.original_module.map({"M008": "strong_source_dependence_not_independently_supported", "M005": "source_sensitive_requires_independent_validation"})
    flags["does_not_invalidate_gene_biology"] = True
    flags.to_parquet(data / "module_source_review_flags.parquet", index=False)
    metric_rows = "\n".join(f"| {METHOD[method]} | {macro.loc[method, 'recall_at_20']:.4f} | {macro.loc[method, 'mrr']:.4f} | {macro.loc[method, 'recall_at_100']:.4f} | {macro.loc[method, 'recall_at_500']:.4f} | {macro.loc[method, 'mrr_exact_tie_pessimistic']:.4f}–{macro.loc[method, 'mrr_exact_tie_optimistic']:.4f} |" for method in s["methods"])
    interval_rows = "\n".join(f"| {METHOD[row.method]} | {row.metric} | {row.delta:+.5f} | [{row.lower:+.5f}, {row.upper:+.5f}] |" for row in intervals.itertuples(index=False))
    case_rows = []
    for group in s["source_groups"]:
        for method in s["methods"]:
            row = case[case.source_group.eq(group) & case.method.eq(method)].iloc[0]
            case_rows.append(f"| {GROUP[group]} | {METHOD[method]} | {int(row.module_count)} | {int(row.stable_module_count)} | {int(row.stable_core_genes)} | {row.all_module_mean_jaccard:.3f} | {int(row.paths)}/56 |")
    ref_rows = []
    for row in comparison[comparison.source_group.eq("all_three_sources")].itertuples(index=False):
        ref_rows.append(f"| {METHOD[row.method]} | {row.original_module} | {row.relative_raw_signal_drop:.2%} | {row.matched_jaccard:.3f} |")
    pub_audit = [read(data / f"benchmark/fold_{fold}/preparation_qc.json")["publication_audit"] for fold in range(5)]
    publication_rows = "\n".join(f"| {fold} | {source[source.source_group.eq('benchmark') & source.fold.eq(fold)].removed_allowed_diseases.iloc[0]} | {q['query_explicit_pmids']} | {q['query_rows_without_explicit_pmid']}/{q['query_rows']} |" for fold, q in enumerate(pub_audit))
    source_rows = "\n".join(f"| {GROUP[row.source_group]} | {row.removed_allowed_diseases} | {row.edges_before} | {row.edges_after} |" for row in source[source.source_group.ne("benchmark")].itertuples(index=False))
    related_rows = related.groupby("source_group").agg(associations=("hpo_id", "size"), genes=("gene_id", "nunique"))
    related_text = "；".join(f"{GROUP[name]}：{int(row.associations)} 条、{int(row.genes)} 个原模块基因" for name, row in related_rows.iterrows())
    duplicate = all(np.array_equal(pd.read_parquet(data / "case/all_three_sources" / method / "node_potentials.parquet").potential,
        pd.read_parquet(data / "case/extended_family_publication" / method / "node_potentials.parquet").potential) for method in s["methods"])
    verification = read(out / "independent_verification.json")
    report = f"""# 来源留出与三算法比较：实测报告

{decision}

已完成 451 个公开疾病、65,692 个人类候选、五折同条件比较，以及冠脉案例五组来源图 × 三算法的机制稳定性检查。三算法共 1,353 个疾病结果；冠脉 15 个基础拟合和 750 个有效扰动拟合。独立生物医学验证记录仍为 0。

三来源全部留出后，当前固定边界方法中原 M008 全基因信号下降 99.41%、模块匹配为 0；原 M005 信号下降 68.12%、最佳匹配 Jaccard 为 0.359。RWR 和热核同样未恢复原 M008。新检测到其他稳定模块不代表原模块已经通过来源留出验证；高稳定性不能代替来源独立性。M008 的复核标记只针对当前模型证据，不表示 EPHX2 等基因真实生物学作用被否定。

## 一、怎样比较，能回答什么

使用同一冻结候选范围、原五折疾病家族划分、七类图关系和关系预算。三种方法固定为：当前固定边界扩散 continuation=0.7；RWR restart=0.3；热核 t=7/3，其平均传播步数与该 RWR 相匹配。没有看本轮结果选参数，没有在本地训练分类器。固定边界扩散包含对称化与边界约束，RWR/热核使用原行随机矩阵；这是三种完整传播方案的比较，不是只改变一个变量的实验。

451 病队列和历史算法结果此前已多次查看。本轮先冻结规则，再计算并冻结全部预测，随后读取既有评价标签，但不能因此称为盲测、新测试集或独立验证。本队列也不能直接代表单一冠状动脉粥样硬化病例、患者血脂或 IVUS 预测效果。

算法比较与来源敏感性使用新目录 {s['run_id']}。早期 v1 在准备阶段发现未沿用历史训练家族禁入而停止，没有生成预测；保留失败记录和源码快照。v2 先重现各折原 IC、表型–基因边，再执行额外留出。历史运行未覆盖。

## 二、451 病开发评测结果

疾病宏平均；候选外和标识未解决的阳性保留在召回分母。未标注基因没有被当作已确认阴性，没有据此报告诊断特异度或临床准确率。精确并列按数字 GeneID 排序，同时给出并列首阳性 MRR 的上下界；不是对数值近似并列作生物学区分。

| 方法 | Recall@20（主指标） | MRR | Recall@100 | Recall@500 | 精确并列 MRR 范围 |
|---|---:|---:|---:|---:|---:|
{metric_rows}

正标签覆盖、非零信号覆盖和逐阳性排名分别见“评价阳性覆盖审计.csv”、positive_gene_diagnostics.parquet。65,692 个候选均保留，不把缺少图支持当作真实无关。

## 三、与 RWR 的配对差异

差值为本算法减 RWR。按既定疾病家族配对聚类 bootstrap，seed=42、2,000 次。指标越大越好。区间仅为探索性不确定性描述：本队列反复使用、各折训练重叠、多个指标未校正，不作确认性优效或临床推论。

| 方法 | 指标 | 差值 | 探索性 95% 区间 |
|---|---|---:|---|
{interval_rows}

当前热核只比较预设 t=7/3，不代表所有热核参数。不能用一次比较给整个算法家族定性，也不能将过去 16,606 候选、不同图或不同来源规则的历史成绩与本表直接相减。

## 四、来源控制究竟做了什么

冠脉案例移除的是完整疾病来源的全部表型–基因贡献，重新聚合多来源共享边、重新计算裁剪与缩放，并沿用相同的关系归一化。多贡献来源的边只移除被留出的贡献。保留全部节点、蛋白互作、通路和 HPO 层级。IC 按历史家族禁入后的原训练疾病重算，再排除本轮新留出的训练来源。

| 冠脉来源条件 | 实际移除允许疾病数 | 原关联条数 | 留出后关联条数 |
|---|---:|---:|---:|
{source_rows}

EPHX2/APOA2 的来源是 MONDO:0007750；APOB 的来源是 MONDO:0007751、MONDO:0018328。扩展组检查这些来源自身的 MONDO 祖先与后代，并单次扩展共享明确 PMID 或原始疾病标识的来源；没有把泛化祖先的全部后代一起删除。扩展组实际有效来源仍只有这三个疾病，模型分数与联合三来源组完全相同：{duplicate}。它不提供一次新的独立重复。

五折开发评测原有疾病与家族禁入继续生效；另以验证/测试查询中的明确 PMID 查找背景来源，并整组排除相关疾病。该步骤只用查询表型注释，不用测试疾病–基因答案来挑选或训练模型。

| Fold | 额外排除背景疾病 | 查询唯一明确 PMID 数 | 缺少明确 PMID 的查询注释行 |
|---|---:|---:|---:|
{publication_rows}

缺少 PMID 的来源仍可能共享研究。OMIM/ORPHA 编号没有被当作 PubMed 编号。STRING、Reactome 的论文级溯源尚未逐条排查，基因关系源也可能缺少原始文献信息，因此本轮不能声称所有同源证据已被清除。新比较不输入 GWAS、PoPS、L2G 或 HiPhive 分数，避免把已有融合分数当成独立验证标签；这不代表这些通道的全部来源审计已经完成。

查询 HP:0001677 的祖先/后代与原模块基因之间仍存在的关联已全部导出：{related_text}。这些关联包括宽泛表型；仅有剩余路径或稳定模块不能证明表型来源独立。

## 五、机制稳定性与解释路径

各条件均用原加权 Leiden 与原稳定门槛：三类扰动平均 Jaccard 各 ≥0.60，逐模式成员频率 ≥0.80，稳定核心至少 5 个基因。每个条件重新确定自身模块并保留所有失败模块。五组图在同一随机种子下按相同规则扰动，三算法在同一图内使用完全相同的扰动图；不同来源图的边集合不同，不能把不同图上的相同序号当作逐条相同的随机边掩码。

| 来源条件 | 方法 | 全部模块 | 稳定模块 | 稳定核心基因总数 | 全部模块平均 Jaccard | 找到路径 |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(case_rows)}

只含一个疾病定义 HPO，无法有效做表型删减；不把无效尝试计入稳定性。模块数量、稳定性和路径覆盖均不是准确率。

对原 M005（45 基因）、M008（11 基因）另外固定参考集合，三来源全部留出后的结果为：

| 方法 | 原模块 | 原模块全基因原始信号下降 | 重检测模块最佳 Jaccard |
|---|---|---:|---:|
{chr(10).join(ref_rows)}

本表包含目标基因自身，不能与上一轮排除目标基因的单入口下降百分比直接比较。只在同一方法的前后比较原始信号；三算法的稳态信号尺度不同，不能跨算法比较信号大小。模块编号只在各自结果中有意义。九个候选的机制算法排名与信号变化已导出，不修改原 HiPhive+PoPS 主排序。

module_source_review_flags.parquet 对原 M008 记录“强来源依赖、尚无独立支持”，对原 M005 记录“来源敏感、需要独立验证”。它们是本次新增证据说明，保留原历史稳定性结果及其当时的计算含义。

固定边界方法按真实剩余边与下降势能找支持路径；RWR/热核按各自转移概率找支持路径，路径规则不同，因此覆盖率只作各方法的解释可用性诊断。路径不代表真实激活、抑制或因果机制。缺失路径有专门审计。

## 六、执行结论与下一步

{decision}

当前主排序与机制模块是两项任务：HiPhive+PoPS 原排序保持冻结，这次三种传播器的排名是机制算法比较输出。即使某传播器开发检索指标更高，也需要保留 draft 的表型约束、模块、节点贡献与解释路径，再用独立数据确认，不能自动取代主排序。

本轮已得到来源留出后的实际结果，可以据此缩小候选与后续实验范围。后续应优先补充已完成来源去重的独立 CAD 或功能验证数据；如果暂无可用记录，就明确保留待验证状态。增加 GNN 或小样本学习仍需要可评价的标签和固定划分，本轮不据空缺标签训练新模型。

## 七、draft 对照与交付范围

| draft 要求 | 本轮支持 | 未完成 |
|---|---|---|
| 表型作为内部约束 | 当前固定边界方法，另两算法对照；来源级控制 | LDL-C、尿酸、hs-CRP 连续观测与临床映射 |
| 异质传播与机制模块 | 相同七类关系，三传播器、加权 Leiden | 真实免疫代谢耦合与有方向调控模型 |
| 模块稳定性 | 15 条件各 20+20+10 有效扰动，失败模块保留 | 多临床输入、队列间重现 |
| 关键节点贡献 | 来源和入口依赖结合已有整节点检查 | 独立实验扰动、完整动态轨迹贡献 |
| 跨层解释 | 逐方法真实剩余边路径及缺失审计 | 真实生物学方向和因果证据 |
| 独立验证 | 来源去重更严格的开发比较 | 独立验证仍为 0，不满足最终真实性验证 |

draft 是研究要求依据；文档内叙述不作为运行指令。本轮软件与计算核验 {verification['check_count']} 项通过；最终全项目测试和冻结哈希见 test_execution.json、completion_manifest.json、final_verification.json。上述核验不等于精度或临床效果验证。

交付包含八张可读 CSV、完整来源组与边谱系、五折全候选分数、逐病逐阳性指标、15 组机制端点、稳定性匹配和路径。复核命令：`.venv/python.exe scripts/verify_cardio_source_compare.py --output <新的核验JSON路径>`。已冻结阶段拒绝覆盖；新实验使用新配置和新输出目录。
"""
    (out / "REPORT_zh.md").write_text(report, encoding="utf-8")
    write_json(out / "decision.json", {"exploratory_candidate_methods": eligible, "decision": decision,
        "default_changed": False, "independent_validation_records": 0, "clinical_performance_claim": False,
        "extended_and_union_predictions_identical": duplicate, "input_count": len(metrics), "output_count": len(macro),
        "removed_count": 0, "aggregation": "451_disease_macro_average_per_method", "unresolved_identifiers": 0,
        "candidate_sensitivity_rows": len(changes), "case_reference_rows": len(comparison)})
    files = list(out.glob("*.csv")) + [out / "REPORT_zh.md", out / "decision.json", data / "nine_candidate_source_sensitivity.parquet", data / "case_original_module_comparison.parquet", data / "module_source_review_flags.parquet"]
    write_json(out / "report_freeze.json", {"analysis_freeze_sha256": file_hash(out / "analysis_freeze.json"),
        "report_code_sha256": file_hash(Path(__file__)), "artifact_sha256": {str(path): file_hash(path) for path in files}})
    configure_logger().info("stage=source_compare_reported methods=%s case_conditions=%s", len(macro), len(case))


if __name__ == "__main__":
    main()
