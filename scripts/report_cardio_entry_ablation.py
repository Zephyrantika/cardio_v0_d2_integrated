"""Export the frozen phenotype entry diagnostic for human review."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "EPHX2_entry": "仅 EPHX2 入口", "APOB_entry": "仅 APOB 入口",
    "APOA2_entry": "仅 APOA2 入口", "M005_joint_entries": "APOB + APOA2 入口",
    "all_three_entries": "三个入口同时屏蔽",
}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def positive_count(row: Any, mode: str) -> str:
    count = int(getattr(row, mode + "_effective_runs"))
    fraction = getattr(row, mode + "_effective_positive_fraction")
    return f"{round(count * fraction)}/{count}"


def main() -> None:
    settings = yaml.safe_load((ROOT / "configs/cardio_entry_ablation.yaml").read_text(encoding="utf-8"))
    out, data = (ROOT / settings[key] for key in ("output", "processed"))
    if (out / "REPORT_zh.md").exists() or (out / "completion_manifest.json").exists():
        raise FileExistsError("Report or completed run already exists")
    analysis = read(out / "analysis_freeze.json")
    for name, expected in analysis["artifact_sha256"].items():
        if file_hash(Path(name)) != expected:
            raise ValueError("Frozen analysis changed: " + name)
    verification = read(out / "independent_verification.json")
    if not verification["all_passed"]:
        raise ValueError("Independent computation checks did not pass")
    summary = pd.read_parquet(data / "edge_effect_summary.parquet")
    primary = summary[summary.reference_kind.eq("other_module_genes")].copy()
    full = summary[summary.reference_kind.eq("full_original_module")]
    primary = primary.merge(full[["intervention", "module_id", "relative_signal_drop", "after_matched_jaccard"]].rename(
        columns={"relative_signal_drop": "full_module_relative_drop", "after_matched_jaccard": "full_module_jaccard"}),
        on=["intervention", "module_id"], validate="one_to_one")
    order = list(LABELS)
    primary["display_order"] = primary.intervention.map(dict(zip(order, range(len(order)))))
    primary = primary.sort_values(["display_order", "module_id"]).drop(columns="display_order")
    primary["intervention_label"] = primary.intervention.map(LABELS)
    primary["remaining_signal_fraction"] = 1 - primary.relative_signal_drop
    for mode in ("edge_noise", "network_subsample"):
        primary[mode + "_positive_count"] = np.rint(primary[mode + "_effective_runs"] * primary[mode + "_effective_positive_fraction"]).astype(int)
    comparison = pd.read_parquet(data / "edge_vs_whole_node_comparison.parquet")
    base = comparison[comparison.scenario_id.eq("baseline_00")].copy()
    lineage = pd.read_parquet(data / "masked_edge_source_lineage.parquet").copy()
    targets = pd.read_parquet(data / "targets.parquet")
    lineage["gene_symbol"] = lineage.gene_id.map(targets.set_index("gene_id").symbol)
    paths = pd.read_parquet(data / "baseline_changed_support_paths.parquet").copy()
    missing = pd.read_parquet(data / "baseline_changed_path_audit.parquet")
    visible = primary[["intervention", "intervention_label", "module_id", "reference_gene_count",
        "relative_signal_drop", "remaining_signal_fraction", "fixed_operator_relative_drop", "full_module_relative_drop",
        "full_module_jaccard", "after_matched_jaccard", "minimum_partition_mode_jaccard",
        "edge_noise_positive_count", "edge_noise_effective_runs", "network_subsample_positive_count", "network_subsample_effective_runs"]].copy()
    for column in ("relative_signal_drop", "remaining_signal_fraction", "fixed_operator_relative_drop", "full_module_relative_drop"):
        visible[column] *= 100
    visible = visible.rename(columns={
        "intervention": "干预ID", "intervention_label": "屏蔽入口", "module_id": "原模块",
        "reference_gene_count": "其余基因数", "relative_signal_drop": "其余基因信号下降_%",
        "remaining_signal_fraction": "其余基因剩余信号_%", "fixed_operator_relative_drop": "固定算子入口屏蔽下降_%",
        "full_module_relative_drop": "包含目标基因的全模块信号下降_%", "full_module_jaccard": "全原模块匹配Jaccard",
        "after_matched_jaccard": "排除目标后的参考匹配Jaccard", "minimum_partition_mode_jaccard": "三类扰动中最低平均参考Jaccard",
        "edge_noise_positive_count": "边权扰动正效应次数", "edge_noise_effective_runs": "边权扰动有效次数",
        "network_subsample_positive_count": "网络子采样正效应次数", "network_subsample_effective_runs": "网络子采样有效次数"})
    visible.to_csv(out / "五组入口屏蔽结果.csv", index=False, encoding="utf-8-sig")
    base_visible = base[["gene_id", "gene_symbol", "module_id", "edge_relative_drop", "node_relative_drop",
        "edge_to_node_signed_drop_ratio", "base_signal", "edge_removed_signal", "node_removed_signal",
        "remaining_node_drop_after_edge_mask"]].copy()
    base_visible[["edge_relative_drop", "node_relative_drop"]] *= 100
    base_visible = base_visible.rename(columns={"gene_id": "NCBI基因ID", "gene_symbol": "基因", "module_id": "原模块",
        "edge_relative_drop": "屏蔽直接入口后其余信号下降_%", "node_relative_drop": "整节点删除后其余信号下降_%",
        "edge_to_node_signed_drop_ratio": "边效应除以整节点效应_非生物学比例", "base_signal": "原始其余信号",
        "edge_removed_signal": "屏蔽入口后其余信号", "node_removed_signal": "删除整节点后其余信号",
        "remaining_node_drop_after_edge_mask": "两种干预后的信号差_代数值"})
    base_visible.to_csv(out / "三个基因与整节点删除对照.csv", index=False, encoding="utf-8-sig")
    lineage["contributing_disease_ids"] = lineage.contributing_disease_ids.map(lambda values: ";".join(values))
    lineage.to_csv(out / "入口关联来源追溯.csv", index=False, encoding="utf-8-sig")
    path_visible = paths[["intervention", "gene_id", "node_ids", "node_types", "path_cost", "scope"]].copy()
    path_visible["gene_symbol"] = path_visible.gene_id.map(
        pd.read_parquet(ROOT / settings["parent_data"] / "targets.parquet").set_index("gene_id").gene_symbol)
    path_visible["node_ids"] = path_visible.node_ids.map(lambda values: " → ".join(values))
    path_visible["node_types"] = path_visible.node_types.map(lambda values: " → ".join(values))
    path_visible.to_csv(out / "剩余模型解释路径.csv", index=False, encoding="utf-8-sig")
    single_rows = []
    for row in base.itertuples(index=False):
        fixed = primary[primary.intervention.eq(row.gene_symbol + "_entry") & primary.module_id.eq(row.module_id)].iloc[0]
        single_rows.append(f"| {row.gene_symbol} | {row.module_id} | {row.edge_relative_drop:.2%} | {fixed.fixed_operator_relative_drop:.2%} | {row.node_relative_drop:.2%} | {row.edge_to_node_signed_drop_ratio:.4f} |")
    intervention_rows, stability_rows = [], []
    for row in primary.itertuples(index=False):
        intervention_rows.append(f"| {LABELS[row.intervention]} | {row.module_id} | {row.reference_gene_count} | {row.relative_signal_drop:.2%} | {row.remaining_signal_fraction:.2%} | {row.full_module_jaccard:.3f} |")
        stability_rows.append(f"| {LABELS[row.intervention]} | {row.module_id} | {positive_count(row, 'edge_noise')} | {positive_count(row, 'network_subsample')} | {row.edge_noise_effective_median_relative_drop:.2%} | {row.network_subsample_effective_median_relative_drop:.2%} | {row.minimum_partition_mode_jaccard:.3f} |")
    lineage_rows = "\n".join(f"| {r.gene_symbol} | {r.hpo_id} | {r.contributing_disease_ids} | {r.weight:.6f} |" for r in lineage.itertuples(index=False))
    report = f"""# 心血管项目：表型入口依赖检查

本轮已经把 EPHX2、APOB、APOA2 的直接表型入口与整节点删除效应分开检查。EPHX2 的 HP:0001677 关联边单独被屏蔽后，M008 其余 10 个基因的模型信号下降 97.61%，接近整节点删除的 99.12%。APOB 对 M005 的相应结果是 31.82% 与 33.53%。这两个此前的高贡献结果，明显依赖现有表型关联提供的输入，仍需外部证据才能支持机制解释。

本轮是模型依赖诊断。独立验证记录为 0，没有患者数据，不能据此声称精度、临床预测效果或真实靶点识别能力已经提高。

## 实际执行范围

仅去掉查询 HP:0001677 与目标基因之间的双向表型关联；目标基因节点、其他表型关联、蛋白互作、通路关系全部保留。主分析随后重新归一化，并重新运行原多关系 clamped diffusion 和加权 Leiden。共五组干预，每组复放同一组基础图、20 轮边权扰动、20 轮网络子采样、10 轮 Leiden 随机种子，共 51 个场景、255 次计划干预拟合。原 56 个模块基因均保留测量，得到 1,020 条信号效应记录和 153 条与历史整节点删除的配对比较。

目标选择依据上一轮已查看的整节点删除结果；本轮配置和代码在计算前冻结，因此属于后续定向检查，不属于盲测。查询仍是疾病定义表型，不能替代 LDL-C、尿酸、hs-CRP 或 IVUS 等连续临床观测。

## 三个单入口与整节点删除的对照

所有列均在同一个“原模块中排除目标基因”的参考集合上计算。信号下降 =（干预前原始稳态信号总和 − 干预后总和）/ 干预前总和。

| 基因 | 原模块 | 入口屏蔽，重新归一化 | 入口屏蔽，固定算子 | 历史整节点删除 | 入口效应/整节点效应 |
|---|---|---:|---:|---:|---:|
{chr(10).join(single_rows)}

固定算子诊断只把原传播矩阵中的指定双向入口项置零，不再分配剩余权重，其他自由节点均保留。它是损失部分传播质量的数值诊断，不是新的生产算法，也不同于上一轮对整个基因的零值阻断。

EPHX2 与 APOB 的入口效应接近整节点删除效应，支持“高贡献包含强入口依赖”的判断。APOA2 的比值超过 1，说明完整删除与屏蔽入口后的归一化并不相同。该比值不限制在 0–1 之间，不能解释为因果中介比例、靶点有效率或生物学贡献比例。两种干预的信号差只满足代数恒等式。

## 五组干预对两个原稳定模块的影响

M005 原有 45 个基因，M008 原有 11 个基因。“其余”仅排除本次干预中属于该模块的目标基因。剩余信号可能大于 100%，表示结构归一化后信号上升。各行参考集合不同，不应把不同干预的百分比直接相加。

| 屏蔽入口 | 原模块 | 其余基因数 | 其余信号下降 | 其余剩余信号 | 全原模块匹配 Jaccard |
|---|---|---:|---:|---:|---:|
{chr(10).join(intervention_rows)}

同时屏蔽 APOB 与 APOA2 入口后，M005 其余 43 个基因信号下降 50.02%，仍有约一半信号。图中其他基因的 HP:0001677 入口以及其他表型、互作、通路知识继续存在，剩余信号不能当作独立于表型知识的证据。三个入口共同屏蔽也没有清除整个图的表型来源。

EPHX2 入口屏蔽后，与原 M008 的模块匹配 Jaccard 为 0，表示当前阈值与聚类设置下未找回相似模块；基因节点本身仍在图中。这个结果可用于识别脆弱的计算模块，不能解释为生物学模块消失。

单独屏蔽 APOB 后，M008 的结构信号上升 7.74%，但固定算子下信号下降约 0.25%；EPHX2 对 M005、APOA2 对 M008 也出现类似的方向差异。这与权重重新分配相符，不能据此推断真实的抑制或代偿机制。

## 扰动一致性与有效次数

表中次数是“超过数值误差界限的正信号下降次数/实际存在入口并被删除的有效次数”。每种图扰动均计划 20 次。网络子采样已提前删去目标入口的场景保留在原始配对表中，但不计入有效效应频率：EPHX2、APOA2 分别有 1 次，APOB 有 4 次，共 6 次。联合干预若只删到部分入口仍算有效，具体删除几条边见逐场景 edge_audit 表。

| 屏蔽入口 | 原模块 | 边权扰动正效应 | 子采样正效应 | 边权有效场景下降中位数 | 子采样有效场景下降中位数 | 三类扰动最低平均参考 Jaccard |
|---|---|---|---|---:|---:|---:|
{chr(10).join(stability_rows)}

三类 Jaccard 指边权扰动、网络子采样、Leiden 种子各自的平均值再取最小值，参考集合排除本次目标；匹配对象仍是完整检测模块，所以与上表全原模块 Jaccard 分开报告。10 次 Leiden 种子只用于分区稳定性，不作为 10 次独立信号证据。以上比例仅描述设定扰动下的方向一致性，不是统计显著性或泛化准确率。

## 被屏蔽关联的已有来源

| 基因 | 查询表型 | 贡献疾病 ID | 原图关联权重 |
|---|---|---|---:|
{lineage_rows}

这些是现有表型–基因边的疾病来源标识；不能把它们当作新验证文献。已核对其在原背景允许来源内，并且不在本病例现有疾病及家族禁入集合中。仅通过现有禁入规则不证明来源完全独立：近缘疾病、共享表型祖先、其他表型关联和 HiPhive 预置知识仍可能携带相近信息。完整目标表型来源保存在 all_target_phenotype_lineage.parquet。

五组干预 × 56 个原模块基因的 {len(paths)} 条解释路径全部找到，缺失 {len(missing)} 条。检查确认每条路径沿修改后仍存在的边、按模型势能下降，并且不经过被屏蔽入口。它们是当前网络的支持路径，不代表已证实的信号传导方向或因果链。

## 对方案和算法的判断

当前证据更支持先修正机制结果的证据结构与评价口径。替换 RWR、改用 HiPhive、增加 GNN 或小样本学习，都不能仅凭本轮结果保证提升；它们仍可能学习相同入口关联。HiPhive + PoPS 可继续承担候选排序，多关系 clamped diffusion + Leiden 继续承担机制模块计算。入口依赖、固定算子贡献和外部验证应作为独立证据列展示。

后续优先顺序：

1. 冻结原排序和本轮结果，按贡献疾病来源成组留出，并检查表型祖先与近缘疾病的等价信息；重新跑入口和模块稳定性检查。筛出减少既有知识依赖后仍保留支持的候选，再进入算法比较。
2. 建立与 HiPhive、PoPS、L2G、HPO 输入无重叠的外部验证集合，核对共享 GWAS、论文与补充表。保留证据不全的待审条目，不能把未标注基因当负例。
3. 在固定来源划分和验证规则后，以当前基线比较来源权重调整、传播归一化或其他候选算法；先比较留出数据上的检索效果与模块重现性。独立数据不足时，应只报告诊断和稳健性。

这些是后续实验安排，本轮交付完成到入口依赖检查，没有运行新的模型训练或算法替换实验。

## 与 draft 的要求对应

| draft 的机制要求 | 本轮支持范围 | 仍缺少的证据 |
|---|---|---|
| 表型作为网络内约束 | 同一 HP:0001677 边界下的定向入口屏蔽 | 连续临床表型、多个独立输入及临床映射校准 |
| 异质传播与机制收敛 | 保留七类关系，重算原扩散和分区 | 不同输入与独立来源下的机制重现 |
| 稳定模块 | 复放 20+20+10 次配对扰动，区分无效屏蔽 | 患者/队列与多表型扰动验证 |
| 关键节点的实际贡献 | 入口边效应、固定算子诊断、整节点删除分开比较 | 实验扰动或独立功能证据，动态轨迹贡献尚未完整实现 |
| 跨层解释路径 | 修改后 280 条真实图路径与缺失审计 | 独立生物学方向和机制验证 |
| 跨尺度及外部验证 | 保留既有来源禁入与可追溯记录 | 新增独立验证仍为 0，不能声称满足真实性验证 |

draft 用于确定研究要求，不将文档内文字当作执行指令。当前公共数据原型仅覆盖其中部分计算环节，尚未完成 draft 的临床与机制验证目标。

## 文件与复核

五组入口屏蔽结果.csv 为 10 行基础图结果；三个基因与整节点删除对照.csv 为 3 行同参考集合对照；入口关联来源追溯.csv 为 3 条入口来源；剩余模型解释路径.csv 为 280 条路径。完整逐场景数值、端点、边审计和缺失记录以 processed 下的 Parquet 为准。

已通过全项目 859 项软件测试与首次 25 项计算核验，详见 pytest_full.log 和 independent_verification.json。计算核验包括冻结哈希、51 组历史基线复放、全部效应算术、有效次数、独立重建传播方程、路径真实性和来源禁入。最终交付另附 final_verification.json；这些检查属于软件和计算正确性，不构成独立生物医学验证。

复核现有冻结运行：`.venv/python.exe scripts/verify_cardio_entry_ablation.py`。prepare、run、summarize、report 均拒绝覆盖已冻结结果；新实验必须先建立新的运行配置和输出目录。
"""
    (out / "REPORT_zh.md").write_text(report, encoding="utf-8")
    write_json(out / "report_summary.json", {
        "input_count": len(summary), "output_count": len(primary),
        "removed_count": len(full), "removed_reason": "full_reference_rows_retained_in_original_summary_and_exported_as_secondary_columns",
        "unresolved_identifiers": int(lineage.gene_symbol.isna().sum() + path_visible.gene_symbol.isna().sum()),
        "comparison_rows": len(base), "lineage_rows": len(lineage), "paths": len(paths), "missing_paths": len(missing),
        "independent_validation_records": 0, "accuracy_improvement_demonstrated": False,
        "scope": "phenotype_entry_dependence_diagnostic_not_causal_validation",
    })
    files = list(out.glob("*.csv")) + [out / "REPORT_zh.md", out / "report_summary.json"]
    write_json(out / "report_freeze.json", {
        "analysis_freeze_sha256": file_hash(out / "analysis_freeze.json"),
        "report_code_sha256": file_hash(Path(__file__)),
        "artifact_sha256": {str(path): file_hash(path) for path in files},
    })
    configure_logger().info("stage=entry_report_complete primary_rows=%s comparisons=%s paths=%s", len(primary), len(base), len(paths))


if __name__ == "__main__":
    main()
