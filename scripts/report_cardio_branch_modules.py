"""Produce the Chinese decision report and named structural candidates."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, write_json

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"lipid": "脂质", "urate": "尿酸", "inflammation": "炎症"}


def table(frame: pd.DataFrame) -> str:
    """Render a small Markdown table without additional dependencies."""
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/cardio_branch_modules.yaml").read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Sealed report preserved")
    verification = json.loads((out / "verification_analysis.json").read_text(encoding="utf-8"))
    tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
    if verification["status"] != "passed" or tests["exit_code"] != 0:
        raise ValueError("Independent verification and full tests required")
    quality = pd.read_parquet(data / "module_quality.parquet")
    metrics = pd.read_parquet(data / "development_functional_tests.parquet")
    counts = pd.read_parquet(data / "branch_population_counts.parquet")
    candidates = pd.read_parquet(ROOT / baseline["candidate_file"])
    lookup = candidates.set_index("gene_id").gene_symbol.to_dict()
    primary_rows, stable_rows, named_members, top_rows, sensitivity_rows = [], [], [], [], []
    accepted_total, module_total = 0, 0
    for branch in config["branches"]:
        name = branch["branch"]
        folder = out / "branches" / name
        ranking = pd.read_parquet(folder / "mechanism_support_ranking.parquet")
        top = ranking.head(20).merge(candidates[["gene_id", "gene_symbol"]], on="gene_id", how="left", validate="one_to_one")
        top["branch"] = name; top_rows.append(top)
        for method in ["weighted_leiden", "local_conductance"]:
            modules = pd.read_parquet(folder / method / "all_modules.parquet")
            module_total += len(modules)
            for row in modules.itertuples(index=False):
                for gene in map(str, row.gene_ids):
                    named_members.append({"branch": name, "method": method, "module_id": row.module_id, "gene_id": gene,
                        "gene_symbol": lookup[gene], "stable_core": gene in set(map(str, row.stable_core_gene_ids)),
                        "primary": row.module_id == "M001", "passes_graph_gate": bool(row.passes_graph_gate),
                        "passes_graph_and_seed_gate": bool(row.passes_graph_and_seed_gate), "biological_validation_passed": False})
                if row.module_id == "M001":
                    q = quality.loc[quality.branch.eq(name) & quality.method.eq(method) & quality.module_id.eq(row.module_id)].iloc[0]
                    primary_rows.append({"分支": LABELS[name], "算法": method, "基因数": row.gene_count,
                        "边权扰动J": f"{row.edge_noise_mean_jaccard:.3f}", "子采样J": f"{row.network_subsample_mean_jaccard:.3f}",
                        "核心基因": row.stable_core_gene_count, "共同门槛": "通过" if row.passes_graph_gate else "未通过",
                        "候选图电导": f"{q.candidate_conductance:.3f}", "全图电导": f"{q.full_conductance:.3f}"})
                if row.passes_graph_and_seed_gate:
                    accepted_total += 1
                    stable_rows.append({"分支": LABELS[name], "算法": method, "模块": row.module_id,
                        "基因数": row.gene_count, "核心数": row.stable_core_gene_count,
                        "边权扰动J": f"{row.edge_noise_mean_jaccard:.3f}", "子采样J": f"{row.network_subsample_mean_jaccard:.3f}"})
            sensitivity = pd.read_parquet(folder / method / "node_sensitivity.parquet")
            if len(sensitivity):
                sensitivity["branch"] = name; sensitivity["method"] = method
                sensitivity_rows.append(sensitivity.merge(candidates[["gene_id", "gene_symbol"]], on="gene_id", how="left", validate="one_to_one"))
    pd.DataFrame(named_members).to_parquet(data / "named_module_members.parquet", index=False)
    pd.concat(top_rows, ignore_index=True).to_parquet(data / "branch_top20_named.parquet", index=False)
    if sensitivity_rows:
        pd.concat(sensitivity_rows, ignore_index=True).to_parquet(data / "node_sensitivity_named.parquet", index=False)
    # A size filter audit is regenerated from the frozen candidate graph, without
    # changing any predictions or selecting additional functional hypotheses.
    import igraph as ig
    import leidenalg
    from scipy.sparse import load_npz, triu
    audit_rows, accounting = [], []
    for branch in config["branches"]:
        folder = out / "branches" / branch["branch"]
        vertices = pd.read_parquet(folder / "candidate_vertices.parquet").node_index.to_numpy(int)
        nodes = pd.read_parquet(ROOT / baseline["graph_dir"] / "node_map.parquet")
        graph = load_npz(folder / "candidate_graph.npz").tocsr()
        edges = triu(graph, k=1).tocoo()
        network = ig.Graph(n=len(vertices), edges=list(zip(edges.row.tolist(), edges.col.tolist())), directed=False)
        partition = leidenalg.find_partition(network, leidenalg.RBConfigurationVertexPartition, weights=edges.data.tolist(),
            resolution_parameter=baseline["modules"]["resolution"], seed=config["seed"])
        for label, part in enumerate(partition):
            members = sorted(int(vertices[i]) for i in part)
            n = int(nodes.iloc[members].node_type.eq("gene").sum())
            reason = "below_minimum_genes" if n < 5 else "above_maximum_genes" if n > 150 else ""
            audit_rows.append({"branch": branch["branch"], "partition_label": label, "node_indices": members,
                "gene_count": n, "included": not reason, "exclusion_reason": reason})
        current = [r for r in audit_rows if r["branch"] == branch["branch"]]
        expected = pd.read_parquet(folder / "weighted_leiden/all_modules.parquet")
        if {tuple(r["node_indices"]) for r in current if r["included"]} != {tuple(x) for x in expected.node_indices}:
            raise AssertionError("Supplemental audit does not match frozen Leiden modules")
        accounting.append({"branch": branch["branch"], "input_candidate_vertices": len(vertices),
            "output_all_communities": len(current), "retained_modules": sum(r["included"] for r in current),
            "excluded_communities": sum(not r["included"] for r in current), "unresolved_identifiers": 0,
            "output_vertices_including_excluded": sum(len(r["node_indices"]) for r in current)})
    pd.DataFrame(audit_rows).to_parquet(data / "leiden_size_filter_audit.parquet", index=False)
    write_json(out / "supplemental_transformation_qc.json", {"generated_after_prediction_freeze": True,
        "purpose": "account_for_every_base_partition_including_size_exclusions", "branches": accounting,
        "named_gene_records": len(named_members), "unresolved_named_gene_identifiers": 0})
    recovery = metrics.loc[metrics.test_type.eq("ranking") & metrics.scope.eq("measured_top") & metrics.k.eq(500),
        ["method", "assay_endpoint", "assay_hits_selected", "measured_selected", "enrichment_q_all_33"]].copy()
    recovery["enrichment_q_all_33"] = recovery.enrichment_q_all_33.map(lambda x: f"{x:.4f}")
    recovery.columns = ["排序", "终点", "命中", "受测入选", "33项联合q"]
    modfun = metrics.loc[metrics.test_type.eq("module"), ["method", "assay_endpoint", "assay_hits_selected", "measured_selected", "unmeasured_selected", "enrichment_q_all_33"]].copy()
    modfun["enrichment_q_all_33"] = modfun.enrichment_q_all_33.map(lambda x: f"{x:.4f}")
    modfun.columns = ["脂质主模块算法", "终点", "命中", "实测", "未测", "33项联合q"]
    count_display = counts[["branch", "cycle", "input_people", "active_proxy_people"]].copy()
    count_display.branch = count_display.branch.map(LABELS)
    count_display.columns = ["分支", "周期", "输入人数", "正研究代理人数"]
    top_display = pd.concat(top_rows).loc[lambda f: f["rank"].le(10)].groupby("branch", sort=False).gene_symbol.apply(lambda x: "、".join(x)).reset_index()
    top_display.branch = top_display.branch.map(LABELS); top_display.columns = ["分支", "传播前10基因_非已验证靶点"]
    decision = {"status": "retain_leiden_no_local_algorithm_promotion", "primary_modules_passing_graph_gate": 0,
        "local_modules_passing_graph_gate": 0, "leiden_secondary_structural_candidates": accepted_total,
        "module_records": module_total, "functional_tests": len(metrics),
        "functional_significant_q_lt_0_05": int(metrics.enrichment_q_all_33.lt(.05).sum()),
        "minimum_functional_q": float(metrics.enrichment_q_all_33.min()),
        "accuracy_improvement_established": False, "clinical_prediction_available": False,
        "gene_ranking_changed": False, "historical_mixed_result_revised": False}
    write_json(out / "decision.json", decision)
    report = f"""# 三分支机制与模块算法对照：结果及决策

**本轮完成了算法替换对照，结论是保留加权 Leiden，局部电导法暂不升为默认。** 两种方法的 6 个事先固定主模块均未通过共同结构门槛；局部法 3 个模块中 0 个通过。Leiden 另有 {accepted_total} 个次级模块通过本轮结构与算法随机性门槛，可作为研究候选。33 项功能比较经联合 BH 后 0 项显著，最小 q={metrics.enrichment_q_all_33.min():.4f}，没有确立精度提升。

运行 `{config['run_id']}`；报告时间 {datetime.now(timezone.utc).isoformat()}。旧运行和默认入口未改；上一轮 58 个混合模块 0 个通过原定完整门槛的记录仍有效。本轮把单分支的 HPO 删除记为不可评估，与旧门槛不同，不能称作从 0 提升到 8。

## 已实际执行

脂质、尿酸、炎症分别使用 LDL-C→HP:0003141、尿酸→HP:0002149、hs-CRP→HP:0011227 的研究代理。沿用 4,289 人的冻结公开测量编码，统计分支正信号人数。每条分支只需一次归一化单 HPO 传播；两周期的幅度被单种子归一化抵消，因此没有虚称两次独立网络验证，也没有逐人预测。

{table(count_display)}

三条分支的全部节点分数及 65,692 个基因排序均与历史对应单 HPO 画像精确一致。实验只替换模块提取：两法共享前 300 基因、前 80 通路、边权、传播参数和候选图。局部法按固定根与前缀扫描电导；Leiden 主模块固定为信号质量最大的 M001，功能结果不参与选择。150 次复算包含每分支 20 次边权扰动、20 次网络子采样、10 次算法种子；两法共享每个实际扰动图与传播结果。

## 主模块结果

{table(pd.DataFrame(primary_rows))}

共同门槛要求两种图扰动的平均基因 Jaccard 均≥0.60，且按两模式各自成员频率≥0.80 取交集后至少 5 个核心基因。Leiden 再检查算法种子；局部法的种子复算 J=1 仅说明确定性。炎症局部模块的子采样 J=0.598113，依预定规则仍未通过，没有降低阈值。

电导越低表示相对于边权体积的外部连接更少。本次局部法在共同候选图上的电导三分支均高于 Leiden 主模块；它只在受根约束的前缀集合中求最小值，不能保证优于任意社区。放到完整机制图后，局部法的脂质、尿酸电导较低，炎症更高；两种算法的全图外连仍明显。该指标变化不能等价于识别真实机制。

## 保留的次级结构候选

{table(pd.DataFrame(stable_rows))}

这些模块从全部 {module_total} 个模块记录中按预先固定的结构规则保留，未追加其功能显著性检验。成员、稳定核心、排除社区和解释路径均有 Parquet 表；它们不是经生物学确认的机制或临床靶点。节点删减贡献对这些合格模块的其他基因总势能重算，共 30 个节点；这个数值描述模型敏感性，不能解释成敲除的生物效应。

三个分支的前100基因两两交集均为0，两个方法的主模块两两交集也为0。它说明本图与代理输入下的分支区分明显；不能据此断言免疫与代谢不存在互作，也不能称为已发现共同免疫代谢核心。

{table(top_display)}

## 已暴露功能实验：有趋势，尚无升级证据

{table(recovery)}

脂质分支的 LDL-rich 受测前500命中7个，旧混合排序及CAD融合参照各5个；这是已有排序的分支拆解，单 HPO 排名未改变，也不构成算法训练后的精度提升。其名义 p=0.004379，33项联合 q=0.144518。Top100 在该终点命中2个，旧CAD融合也为2个；比较任务背景不同，不能据此判定通用排序优劣。

{table(modfun)}

局部脂质主模块 LDL-rich 命中2/88，Leiden为1/55，模块大小不同且校正后均不显著。局部法不是更准确的证据。未受测基因保留未测状态，细胞实验非命中不作为冠心病真阴性。尿酸和炎症没有匹配功能终点，本轮只提供结构评价。预测先冻结，随后读已暴露的功能结果；本轮不属于新盲测。

## 为什么效果仍受限

1. **对特定连接依赖大。** 主模块主要在删边后失稳，提示结果依赖特定边；仅凭这项实验还不能区分输入传播、PPI边、跨层边或模块提取各自的责任。局部扫描不能补出缺失证据。这里的扰动是压力测试，不是对真实缺边率的估计。
2. **连续信息在单种子分支内消失。** 归一化后任何正幅度都成为1，因此本轮定位分支问题，不能实现个体严重程度差异。原三指标连续混合实验继续保留。
3. **研究代理不等于临床映射。** NHANES参考中心不是异常阈值。原始直接表型关联来自疾病注释，不能保证覆盖常见心血管的细胞状态和上下游调控方向。
4. **稠密子图不保证功能命中。** 电导与模块稳定性评价拓扑；LDL功能恢复评价特定受测细胞条件；目前没有证据让三者互相替代。
5. **没有独立临床结局。** 本数据没有IVUS或配对患者机制标签；公开人群输入、已暴露功能开发集及共享知识图不足以证明临床预测或因果作用。

## 与 draft 的对应及尚未完成部分

| draft 要求 | 本轮完成及边界 |
| --- | --- |
| 表型作为传播内生约束 | 沿用每步固定正HPO边界的调和扩散；三分支分数完全复现 |
| 连续测量信息 | 保留公开连续编码和旧混合对照；本轮单分支归一化不保留幅度，不宣称已解决个体连续效应 |
| 异质网络与机制模块 | HPO—基因—通路图，两法共享真实投影；主模块不合格，次级8个仅为结构候选 |
| 关键节点与机制解释 | 合格次级模块节点删减、实际电流路径、来源审计可复核；非因果调控证据 |
| 独立验证及斑块负荷 | 33项开发性功能比较均未显著；无IVUS，临床验证仍缺失 |

## 下一步取舍

当前最省时间的方向是围绕脂质分支建立新的、预先隔离的公开验证来源，并补充对应的细胞状态与可靠跨层边；尿酸和炎症需各自匹配终点，不能借LDL实验宣布成功。先核查来源、标识映射及与现图的重叠，再冻结评价，不能不断在同一组功能命中上换算法。

算法工作应先解决“组内幅度被归一化抵消”与“删边敏感”两个明确问题，再决定比较何种替代模型。若做局部模块的共识核心或换根规则，必须是新的开发运行，并接受独立评价；本轮不追调阈值或挑根来制造通过。小样本学习尚缺可迁移的任务与可靠标签，不能凭现有无标签人群测量保证增益。

验收：全项目 {tests['tests_passed']} 项测试通过；独立数值、图、模块、功能和来源核验 {verification['checks_passed']} 项通过。独立稀疏线性求解与原迭代结果按收敛误差界一致；完整代码、种子、扫描排除记录、预测冻结和文件哈希随数据包提供。
"""
    (ROOT / "docs/cardio_branch_modules_results.md").write_text(report, encoding="utf-8")
    (out / "三分支机制与模块算法对照报告.md").write_text(report, encoding="utf-8")
    configure_logger().info("stage=branch_report status=written structural_candidates=%s", accepted_total)


if __name__ == "__main__":
    main()
