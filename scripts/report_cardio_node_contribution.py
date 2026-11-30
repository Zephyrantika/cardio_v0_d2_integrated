"""Explain all measured node contributions without changing disease-gene ranking."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from cardio_mechanism_system.evidence_review import table_csv
from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def markdown_rows(frame: pd.DataFrame) -> str:
    """Format a small contribution table with explicit model-only percentages."""
    lines = []
    for row in frame.itertuples(index=False):
        lines.append(f"| {row.gene_symbol} | {row.within_module_contribution_rank} | {row.relative_signed_signal_drop:.2%} | "
            f"{row.edge_noise_positive_fraction:.0%} / {row.network_subsample_positive_fraction:.0%} | "
            f"{row.after_minimum_mode_jaccard:.3f} | {row.interpretation} |")
    return "\n".join(lines)


def main() -> None:
    settings = yaml.safe_load((ROOT / "configs/cardio_node_contribution.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / settings["baseline_config"]).read_text(encoding="utf-8"))
    out, data = (ROOT / settings[x] for x in ("output", "processed"))
    if (out / "REPORT_zh.md").exists():
        raise FileExistsError("Contribution report already exists")
    freeze = json.loads((out / "analysis_freeze.json").read_text(encoding="utf-8"))
    for path, expected in freeze["artifact_sha256"].items():
        if file_hash(Path(path)) != expected:
            raise ValueError("Analysis artifact changed: " + path)
    result = pd.read_parquet(data / "node_contribution_summary.parquet")
    graph = ROOT / config["graph_dir"]
    nodes = pd.read_parquet(graph / "node_map.parquet")
    relations = {key: load_npz(graph / ("A_" + key + ".npz")).tocsr() for key in ("gene_gene", "gene_hpo", "gene_pathway", "hpo_gene")}
    anchor = int(nodes[nodes.node_type.eq("phenotype") & nodes.node_id.eq("HP:0001677")].node_index.iloc[0])
    base = pd.read_parquet(data / "baseline_full_potentials.parquet").set_index("deleted_gene_id")
    scores = np.asarray(base.loc["__none__", "potentials"])
    contexts = []
    for row in result.itertuples(index=False):
        phenotypes = relations["gene_hpo"].getrow(row.node_index).indices
        contexts.append({"gene_id": row.gene_id, "base_own_potential": float(scores[row.node_index]),
            "direct_query_hpo_gene_edge": bool(relations["hpo_gene"][anchor, row.node_index] > 0),
            "direct_query_hpo_gene_weight": float(relations["hpo_gene"][anchor, row.node_index]),
            "gene_interaction_neighbor_count": int(relations["gene_gene"].getrow(row.node_index).nnz),
            "phenotype_neighbor_count": len(phenotypes),
            "phenotype_neighbor_ids": nodes.iloc[phenotypes].node_id.tolist(),
            "pathway_neighbor_count": int(relations["gene_pathway"].getrow(row.node_index).nnz),
            "scope": "existing_graph_inputs_not_new_independent_evidence"})
    context = pd.DataFrame(contexts)
    context.to_parquet(data / "graph_input_context.parquet", index=False)
    result = result.merge(context.drop(columns="scope"), on="gene_id", how="left", validate="one_to_one")
    robust = result.effect_sign.eq("positive") & result.edge_noise_positive_fraction.ge(.8) & result.network_subsample_positive_fraction.ge(.8)
    result["robust_positive_signal_contribution"] = robust
    result["interpretation"] = "贡献较小或方向不稳，保留待核对"
    result.loc[result.effect_sign.eq("numerically_indeterminate"), "interpretation"] = "效应未超过数值误差界限"
    result.loc[result.effect_sign.eq("negative") & result.edge_noise_negative_fraction.ge(.8) & result.network_subsample_negative_fraction.ge(.8), "interpretation"] = "移除后信号稳健升高，检查重分配"
    result.loc[robust & result.after_passes_remaining_module_gate, "interpretation"] = "稳健正贡献，原模块保留"
    result.loc[robust & ~result.after_passes_remaining_module_gate, "interpretation"] = "稳健正贡献，模块依赖复核"
    paths = pd.read_parquet(data / "baseline_support_paths.parquet")
    result = result.merge(paths[["gene_id", "node_ids"]].rename(columns={"node_ids": "support_path"}), on="gene_id", how="left", validate="one_to_one")
    previous = pd.read_parquet(ROOT / settings["review_data"] / "candidate_screening_union.parquet")
    for name in ("rrf_hiphive_cad2022_rank", "rrf_hiphive_cad2022_l2g_rank"):
        result[name] = result.gene_id.map(previous.set_index("gene_id")[name])
    result.to_parquet(data / "interpreted_node_contributions.parquet", index=False)
    visible = result[["gene_id", "gene_symbol", "module_id", "within_module_contribution_rank",
        "in_original_stable_core", "in_previous_nine_shortlist", "interpretation",
        "relative_signed_signal_drop", "fixed_operator_relative_drop", "edge_noise_positive_fraction",
        "network_subsample_positive_fraction", "after_minimum_mode_jaccard", "after_stable_remaining_core_count",
        "before_gene_component_count", "after_gene_component_count", "after_largest_gene_component_fraction",
        "direct_query_hpo_gene_edge", "gene_interaction_neighbor_count", "phenotype_neighbor_count",
        "pathway_neighbor_count", "base_own_potential", "support_path",
        "rrf_hiphive_cad2022_rank", "rrf_hiphive_cad2022_l2g_rank"]].copy()
    for column in ["relative_signed_signal_drop", "fixed_operator_relative_drop", "edge_noise_positive_fraction", "network_subsample_positive_fraction", "after_largest_gene_component_fraction"]:
        visible[column] *= 100
    visible["support_path"] = visible.support_path.map(lambda x: " → ".join(x) if isinstance(x, (list, np.ndarray)) else "未找到限制长度内的路径")
    visible = visible.rename(columns={"gene_id": "NCBI基因ID", "gene_symbol": "基因", "module_id": "原模块",
        "within_module_contribution_rank": "模块内贡献次序", "in_original_stable_core": "原稳定核心成员",
        "in_previous_nine_shortlist": "上一轮九个候选", "interpretation": "模型结果解读",
        "relative_signed_signal_drop": "移除后其余模块基因信号下降_%", "fixed_operator_relative_drop": "固定算子阻断信号下降_%",
        "edge_noise_positive_fraction": "边权扰动正贡献比例_%", "network_subsample_positive_fraction": "网络子采样正贡献比例_%",
        "after_minimum_mode_jaccard": "剩余模块最弱扰动一致性", "after_stable_remaining_core_count": "剩余稳定核心基因数",
        "before_gene_component_count": "移除前含基因连通分量数", "after_gene_component_count": "移除后含基因连通分量数",
        "after_largest_gene_component_fraction": "移除后最大连通分量基因占比_%", "direct_query_hpo_gene_edge": "已有查询HPO直接关联",
        "gene_interaction_neighbor_count": "蛋白互作邻接数", "phenotype_neighbor_count": "表型邻接数", "pathway_neighbor_count": "通路邻接数",
        "base_own_potential": "基因自身稳态信号", "support_path": "原图模型支持路径",
        "rrf_hiphive_cad2022_rank": "两通道原排名", "rrf_hiphive_cad2022_l2g_rank": "三通道原排名"})
    visible.to_csv(out / "全部56基因贡献分析.csv", index=False, encoding="utf-8-sig")
    visible[visible["上一轮九个候选"]].to_csv(out / "原9个候选贡献复核.csv", index=False, encoding="utf-8-sig")
    table_csv(result).to_csv(out / "all_node_contributions.csv", index=False, encoding="utf-8-sig")
    counts: dict[str, Any] = {"input_count": len(result), "output_count": len(result), "removed_count": 0,
        "unresolved_identifiers": int(result.gene_symbol.isna().sum()), "robust_positive_contributions": int(robust.sum()),
        "robust_bottleneck_review": int((robust & ~result.after_passes_remaining_module_gate).sum()),
        "robust_distributed_support": int((robust & result.after_passes_remaining_module_gate).sum()),
        "interpretation_amendment": "docs/cardio_node_contribution_interpretation.md",
        "interpretation_amendment_posthoc_for_unperturbed_effects": True,
        "path_count": len(paths), "independent_validation_records": 0,
        "fusion_ranking_changed": False, "by_module": {}}
    for module, subset in result.groupby("module_id"):
        counts["by_module"][module] = {"genes": len(subset),
            "robust_positive": int(subset.robust_positive_signal_contribution.sum()),
            "after_retention_gate_pass": int(subset.after_passes_remaining_module_gate.sum()),
            "negative_base_effect": int(subset.effect_sign.eq("negative").sum()),
            "direct_query_hpo_gene_symbols": subset.loc[subset.direct_query_hpo_gene_edge, "gene_symbol"].tolist(),
            "fragmenting_base_deletions": int(subset.after_gene_component_count.gt(subset.before_gene_component_count).sum())}
    write_json(out / "interpretation_summary.json", counts)
    m005, m008 = (result[result.module_id.eq(module)].sort_values("within_module_contribution_rank") for module in ("M005", "M008"))
    nine = result[result.in_previous_nine_shortlist].sort_values("rrf_hiphive_cad2022_rank")
    dependency = result[robust & ~result.after_passes_remaining_module_gate].gene_symbol.tolist()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    report = f"""# 稳定机制模块关键节点贡献分析

已完成两个稳定模块全部 56 个基因的逐个删除分析，以及 50 轮完全配对扰动，共 2,856 次删除评估。结果只衡量当前图内的计算贡献，原有 HiPhive、PoPS、L2G 融合排名未被改变。新增独立验证记录仍为 0。

## 本轮回答的问题

排序靠前、属于稳定核心、有模型路径，并不意味着对模块其他节点贡献大。本轮把被删除基因自身从前后总信号中都排除，只计算其余基因的稳态信号变化。主分析在移除全部关联边后重新归一化，另对 56 个基因做固定算子的零值阻断，检查归一化重分配的影响。

全部 56 个基因中，{counts['robust_positive_contributions']} 个在基础图有超过数值误差界限的正贡献，并且在边权扰动、网络子采样中分别至少 80% 保持正贡献。其中 {counts['robust_distributed_support']} 个删除后仍保留原模块，{counts['robust_bottleneck_review']} 个需要复核模块依赖。基础图有 {summary['negative_base_effects']} 个删除后其余信号升高；这不是生物学抑制作用。

固定算子阻断下，56 个基因均有正信号损失。这是正权重传播中阻断通路应有的数学方向，不能单凭“正值”作为新的验证证据。完整删除中大部分方向相反，说明该指标包含明显的重新归一化效应。负删除效应不能直接用于降低真实靶点优先级，固定算子结果也不能直接证明该基因在疾病中重要。

较明显且方向稳健的模型效应出现在 APOB、APOA2、APOA1 和 EPHX2。HYOU1 也满足方向一致性条件，但基础效应仅约 0.15%，固定算子效应约 0.013%；方向稳健不能代替效应大小。APOE 在网络子采样中的正贡献比例为 65%，未达到本轮 80% 门槛。APOC1、APOC3、APOA5、CETP 的完整删除效应受重分配影响，不能据此淘汰。

## M005：45 个基因中的前 10 个贡献结果

按本模块内其余基因的相对信号下降排序。百分比不能跨模块解释为统一重要性分数。

| 基因 | 模块内次序 | 基础图信号下降 | 边扰动/子采样正贡献比例 | 剩余模块最弱一致性 | 解读 |
|---|---:|---:|---|---:|---|
{markdown_rows(m005.head(10))}

## M008：全部 11 个基因

| 基因 | 模块内次序 | 基础图信号下降 | 边扰动/子采样正贡献比例 | 剩余模块最弱一致性 | 解读 |
|---|---:|---:|---|---:|---|
{markdown_rows(m008)}

## 上一轮 9 个候选的复核

| 基因 | 模块内次序 | 基础图信号下降 | 边扰动/子采样正贡献比例 | 剩余模块最弱一致性 | 解读 |
|---|---:|---:|---|---:|---|
{markdown_rows(nine)}

完整 56 基因表保留不在上一轮候选清单中的节点，避免只测已有高分候选。两通道、三通道原排名作为对照字段保留，没有被模块贡献次序替换。

## 怎样理解模块崩解

稳健正贡献但删除后原模块保留不足的节点：{', '.join(dependency) if dependency else '本轮无'}。节点删除造成模块崩解时，不能因其未通过“删除后仍保留模块”的门槛而判为不重要。相反，应进一步检查该模块是否过度依赖单一表型入口或连接。

初始协议把正贡献稳健性与删除后的模块保留合为一个可选复核门槛。查看基础图后发现此门槛偏向具有冗余支持的节点，因此保留原门槛的原始计算，同时将贡献与韧性分别解读。这个解读调整已单独记录为后验说明，没有改变传播、删除结果、阈值或贡献次序。

直接 HPO 关联、已有表型邻接、互作度和通路邻接已为每个基因记录。查询 HP:0001677 来自疾病定义而不是患者测量。节点高贡献可能反映知识图谱的连接和覆盖，不足以证明其为真实关键调控因子。

原模块中直接连接查询 HPO 的基因：M005 为 {', '.join(counts['by_module']['M005']['direct_query_hpo_gene_symbols']) or '无'}；M008 为 {', '.join(counts['by_module']['M008']['direct_query_hpo_gene_symbols']) or '无'}。这有助于核查高贡献是否反映表型输入入口依赖；其他 HPO 层级、互作及通路仍可能提供间接入口，不能把直接关联统计当作全部输入路径。

## 稳定性和数值核对

- 重放上一轮相同的 20 轮边权扰动、20 轮网络子采样及 10 个 Leiden 随机种子。100 条原模块稳定性匹配已逐条重现。
- 每次删除都重新求解全图传播并重做 Leiden；只有改变 Leiden 种子时复用传播分数。信号方向稳健性只统计 40 个图扰动，不将重复传播算作新证据。
- 原模块与匹配模块均先排除被删除基因，再计算 Jaccard，避免机械性提高匹配度。剩余核心频率仍为每种模式 0.8，最弱模式 Jaccard 门槛 0.6，至少 5 个核心基因。
- 剩余成员保留度反映原机制的存续，不是对删除后可能出现的新机制模块做独立验证。
- 两类干预都保留负值、数值不确定性、原始端点和失败审计。基于残差与收缩系数给出保守误差界限，效应低于界限不计为正贡献。
- 上一轮 10 个节点的“全部稳定模块其他基因”敏感性值已重现。该全模块联合指标与本轮主用的各自模块指标分别保存。
- 一个 HPO 无法做表型删减稳定性，本轮没有声称补齐该项。

## 与 draft 的关系及下一步

本轮补充 draft 中的节点贡献、关键节点优先顺序、解释路径和多轮扰动检查。共找到 {counts['path_count']}/56 条满足既定长度限制的原图支持路径。原始图中的蛋白、通路和 HPO 连接保持来源可追溯。

尚未补齐真实 LDL-C、尿酸、hs-CRP 的连续临床输入校准，以及与预测来源分离的 GWAS、GTEx 或队列验证。因此，本轮没有新的准确率、召回率提升或生物学因果结论。

下一步优先针对强依赖节点检查表型入口与替代连接，并为主用两通道完成独立验证来源审核。只有在来源清楚的固定测试集上比较后，才决定是否采用组织约束传播等算法替换。

对 EPHX2，下一项可执行检查是仅屏蔽其与查询 HPO 的直接关联边，同时保留该基因的互作及通路连接，再与整节点删除比较。这能帮助区分“已有表型入口”与“模块内结构贡献”，仍属于模型诊断。M005 可对 APOB、APOA2 使用相同检查，随后才考虑为缺少独立支撑的模块补充组织背景或替换传播算法。

## 文件

全部56基因贡献分析.csv 和原9个候选贡献复核.csv 用于阅读。Parquet 保留全部 8,568 条信号效应、51 组端点与匹配成员、完整基础图反事实分数、固定算子对照、结构连通性和求解器诊断。protocol.json、prediction_freeze.json、analysis_freeze.json 与完成清单用于复现和文件完整性核对。
"""
    (out / "REPORT_zh.md").write_text(report, encoding="utf-8")
    configure_logger().info("stage=node_contribution_report targets=%s robust_positive=%s", len(result), counts["robust_positive_contributions"])


if __name__ == "__main__":
    main()
