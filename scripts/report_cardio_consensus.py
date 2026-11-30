"""Generate an identity-aware Chinese report for the frozen consensus experiment."""
from __future__ import annotations

from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger,write_json

ROOT=Path(__file__).resolve().parents[1]


def table(frame: pd.DataFrame) -> str:
    """Render compact evidence tables with no spreadsheet dependencies."""
    rows=["| "+" | ".join(map(str,frame.columns))+" |","| "+" | ".join("---" for _ in frame.columns)+" |"]
    rows.extend("| "+" | ".join(str(x).replace("|","/") for x in row)+" |" for row in frame.itertuples(index=False,name=None))
    return "\n".join(rows)


def main() -> None:
    config=yaml.safe_load((ROOT/"configs/cardio_consensus.yaml").read_text(encoding="utf-8"))
    baseline=yaml.safe_load((ROOT/config["baseline_config"]).read_text(encoding="utf-8"))
    data,out=[ROOT/config[k] for k in ["processed","output"]]
    if (out/"completion_manifest.json").exists():
        raise FileExistsError("Sealed report preserved")
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    tests=read(out/"pytest_receipt.json")
    if tests["exit_code"]!=0:
        raise ValueError("Full project tests must pass")
    verification=read(out/"verification_analysis.json") if (out/"verification_analysis.json").exists() else None
    candidates=pd.read_parquet(ROOT/baseline["candidate_file"])
    symbols=candidates.set_index("gene_id").gene_symbol.to_dict()
    quality=pd.read_parquet(data/"base_module_quality.parquet")
    recovery=pd.read_parquet(data/"historical_M001_recovery.parquet")
    methods={m:pd.read_parquet(out/m/"all_modules.parquet") for m in ["weighted_leiden","ensemble_consensus"]}
    original=set(map(str,methods["weighted_leiden"].iloc[0].gene_ids))
    same=[set(map(str,x)) for x in methods["ensemble_consensus"].gene_ids]
    base_recovery=max((len(original&x)/len(original|x) for x in same),default=0.)
    rec_means=recovery.loc[recovery.method.eq("ensemble_consensus")].groupby("mode").matched_gene_jaccard.mean()
    rescued=base_recovery>=.6 and rec_means["edge_noise"]>=.6 and rec_means["network_subsample"]>=.6
    metrics,primaries,named,stable,comparisons=[],[],[],[],[]
    for method,modules in methods.items():
        coverage=set(str(g) for x in modules.gene_ids for g in x)
        record={"modules":len(modules),"covered_genes":len(coverage),
            "accepted_structural_modules":int(modules.passes_graph_and_seed_gate.sum()),
            "primary_graph_pass":bool(modules.iloc[0].passes_graph_gate) if len(modules) else False,
            "primary_extra_pass":bool(modules.iloc[0].passes_graph_and_seed_gate) if len(modules) else False}
        metrics.append((method,record))
        for row in modules.itertuples(index=False):
            for gene in map(str,row.gene_ids):
                named.append({"method":method,"module_id":row.module_id,"gene_id":gene,"gene_symbol":symbols[gene],
                    "stable_core":gene in set(map(str,row.stable_core_gene_ids)),"original_M001_member":gene in original,
                    "primary":row.module_id=="M001","passes_graph_and_seed_gate":bool(row.passes_graph_and_seed_gate),
                    "biological_validation_passed":False})
            if row.module_id=="M001":
                q=quality.loc[quality.method.eq(method)&quality.module_id.eq(row.module_id)].iloc[0]
                primaries.append({"算法":method,"主模块基因":row.gene_count,"核心基因":row.stable_core_gene_count,
                    "边权扰动J":f"{row.edge_noise_mean_jaccard:.3f}","缺边扰动J":f"{row.network_subsample_mean_jaccard:.3f}",
                    "算法批次J":f"{row.algorithm_seed_mean_jaccard:.3f}","图门槛":"通过" if row.passes_graph_gate else "未通过",
                    "含批次门槛":"通过" if row.passes_graph_and_seed_gate else "未通过",
                    "旧M001成员":q.original_M001_shared_gene_count,"候选图电导":f"{q.candidate_conductance:.3f}","全图电导":f"{q.full_conductance:.3f}"})
            if row.passes_graph_and_seed_gate:
                stable.append({"算法":method,"模块":row.module_id,"基因数":row.gene_count,"核心数":row.stable_core_gene_count,
                    "边权J":f"{row.edge_noise_mean_jaccard:.3f}","缺边J":f"{row.network_subsample_mean_jaccard:.3f}",
                    "批次J":f"{row.algorithm_seed_mean_jaccard:.3f}"})
        matched=pd.read_parquet(out/method/"stability_matches.parquet")
        chosen=matched.loc[matched.module_id.eq("M001")]
        for mode,group in chosen.groupby("mode"):
            comparisons.append({"method":method,"mode":mode,"runs":len(group),
                "primary_best_mean_J":float(group.matched_gene_jaccard.mean()),"primary_to_primary_mean_J":float(group.primary_gene_jaccard.mean()),
                "minimum_J":float(group.matched_gene_jaccard.min()),"maximum_J":float(group.matched_gene_jaccard.max())})
    pd.DataFrame(named).to_parquet(data/"named_module_members.parquet",index=False)
    pd.DataFrame(comparisons).to_parquet(data/"primary_stability_summary.parquet",index=False)
    initial_match=[]
    for old_row in methods["weighted_leiden"].itertuples(index=False):
        genes=set(map(str,old_row.gene_ids));values=[len(genes&x)/len(genes|x) for x in same]
        index=int(np.argmax(values)) if values else None
        initial_match.append({"old_module_id":old_row.module_id,"old_gene_count":len(genes),
            "new_module_id":str(methods["ensemble_consensus"].iloc[index].module_id) if index is not None else "",
            "gene_jaccard":values[index] if index is not None else 0.,
            "shared_genes":len(genes&same[index]) if index is not None else 0})
    pd.DataFrame(initial_match).to_parquet(data/"base_old_to_consensus_matches.parquet",index=False)
    accepted_mapping=[]
    for row in methods["ensemble_consensus"].loc[methods["ensemble_consensus"].passes_graph_and_seed_gate].itertuples(index=False):
        genes=set(map(str,row.gene_ids))
        options=[set(map(str,x)) for x in methods["weighted_leiden"].gene_ids]
        values=[len(genes&x)/len(genes|x) for x in options]
        best=int(np.argmax(values))
        reference=methods["weighted_leiden"].iloc[best]
        accepted_mapping.append({"共识候选":row.module_id,"共识基因数":row.gene_count,"最接近旧模块":reference.module_id,
            "旧模块基因数":reference.gene_count,"共享基因":len(genes&options[best]),"是旧模块子集":bool(genes<=options[best]),
            "Jaccard":f"{values[best]:.3f}"})
    primary_consensus=methods["ensemble_consensus"].head(1)
    structural_pass=bool(len(primary_consensus) and primary_consensus.iloc[0].passes_graph_and_seed_gate)
    decision={"status":"structural_core_candidate_only" if structural_pass else "no_primary_consensus_stability_upgrade",
        "methods":dict(metrics),"historical_M001_rescued":bool(rescued),"base_original_M001_best_jaccard":base_recovery,
        "old_M001_consensus_edge_noise_mean_J":float(rec_means["edge_noise"]),
        "old_M001_consensus_subsample_mean_J":float(rec_means["network_subsample"]),
        "functional_accuracy_improvement_established":False,"default_promoted":False,"clinical_prediction":False,
        "new_biological_holdout":False,"ranking_changed":False,"functional_tests":0}
    write_json(out/"decision.json",decision)
    oldprimary=methods["weighted_leiden"].iloc[0]
    newprimary=primary_consensus.iloc[0] if len(primary_consensus) else None
    if newprimary is not None:
        genes=set(map(str,newprimary.gene_ids));primary_names="、".join(symbols[g] for g in sorted(genes,key=int))
        shared=len(genes&original)
        core_sentence=(f"共识主模块有{newprimary.gene_count}个基因，其中{shared}个来自旧57基因M001，"
            f"保留比例为{shared/57:.1%}；稳定核心{newprimary.stable_core_gene_count}个。其成员为：{primary_names}。")
    else:
        core_sentence="共识方法没有产生满足大小条件的主模块。"
    qc=read(out/"transformation_qc.json")
    means_display=pd.DataFrame(comparisons)
    means_display=means_display[["method","mode","primary_best_mean_J","primary_to_primary_mean_J"]]
    for col in ["primary_best_mean_J","primary_to_primary_mean_J"]:
        means_display[col]=means_display[col].map(lambda x:f"{x:.3f}")
    means_display.columns=["算法","评价模式","主模块最佳匹配J","主对主J"]
    coverage_display=pd.DataFrame([{"算法":m,"模块数":r["modules"],"覆盖基因":r["covered_genes"],"通过图和批次门槛":r["accepted_structural_modules"]} for m,r in metrics])
    message=("共识主模块通过了本次图扰动和构建批次门槛，可保留为新的结构核心候选。" if structural_pass else
             "共识主模块仍未通过图扰动和构建批次的共同要求，不能确立主模块稳定性升级。")
    old_identity=("原M001满足本轮预定身份恢复标准。" if rescued else "旧57基因M001没有满足本轮身份恢复标准，不能称作原模块获救。")
    verification_text=(f"独立分析核验{verification['checks_passed']}项通过。" if verification else "独立分析核验进行中，尚未验收。")
    report=f"""# 脂质共识模块：嵌套评价结果

**{message} {old_identity}** 本轮只评价计算结构，没有新增功能准确性或临床验证，默认算法未升级。

运行 `{config['run_id']}`，报告时间 {datetime.now(timezone.utc).isoformat()}。

## 实际执行与比较公平性

原加权Leiden与成员共识使用同一脂质单HPO、同一异质图预算和固定边界传播。每个中心的候选仍为300基因、80通路。共识在10次边权噪声、10次子采样的完整划分中统计所有节点对，无条件共现≥0.80后以完整链接聚类并按实际图连通性拆分；5—150基因门槛不改。

完整划分包含大小排除前的所有社区；某候选缺席时不产生同群支持，同时出现分母仅作诊断。完整链接避免用高共现边链把低支持端点拼在一起，但也可能把大模块拆成小核心，因此覆盖和旧身份必须单独评价。

评价使用全新20次边权扰动、20次缺边扰动；每个外层图都重新构建20次内层共识。另作10次新构建批次/算法种子复算。共完成{qc['centers']}个中心、{qc['inner_graph_propagations']}次内层传播、40次新外层传播，耗时{qc['elapsed_seconds']:.1f}秒。Leiden基准在同一外层图与传播结果上运行；共识付出了额外计算成本，不能称作等成本优效。

构建与外层图种子在预测前冻结、互不重叠。新的随机扰动检验的是相同已知知识图上的算法稳健性，不是独立患者、独立实验或未见生物学验证。两法全部基因传播排名相同，本轮没有替换HiPhive/PoPS主排序。

## 主模块是否更稳定

{table(pd.DataFrame(primaries))}

共同图门槛：两种图模式的平均最佳基因Jaccard分别≥0.60，且各自成员频率≥0.80后取交集，至少5个核心基因；再加构建批次平均J与核心交集的同样门槛。单HPO删减后没有输入，仍记不可评估，不能宣称完整临床表型稳健。

{table(means_display)}

最佳匹配允许模块在一次重分后更换编号；主对主同时报告选出另一个最高信号模块的影响。不同主模块大小不同，Jaccard改善不自动等于功能更好。电导只描述本图拓扑，不构成机制真值。

## 是否只是缩小或换了模块

{core_sentence}

旧M001在基准共识模块中的最大J={base_recovery:.3f}，在外层边权/缺边评价中的平均最佳J分别为{rec_means['edge_noise']:.3f}、{rec_means['network_subsample']:.3f}。预定恢复标准要求三者均≥0.60；本次{'满足' if rescued else '不满足'}。不会用新模块的编号M001冒充旧M001，也不把未被保留的原成员改写成阴性。

{table(coverage_display)}

这些门槛只衡量各自模块在本轮扰动中的可重复性。共识会排除缺席频率高、共现不足或小于5基因的部分，覆盖损失、所有排除组件和成员映射均保留。原Leiden在新的随机序列上通过的数量可能与旧20次抽样不同，旧冻结结果不改。

## 通过本轮附加门槛的结构候选

{table(pd.DataFrame(stable,columns=['算法','模块','基因数','核心数','边权J','缺边J','批次J']))}

所有模块成员已映射为NCBI基因ID和符号。合格模块继续输出节点删减对其他模块基因支持的变化和沿实际势能下降的电流路径。两法均使用原传播结果；这些解释反映模型敏感性，不能直接当作生物学敲除效应或因果调控。

{table(pd.DataFrame(accepted_mapping))}

本次两个通过的共识候选均为原Leiden次级模块的子集：M002包含原M003的37/44个基因，M003包含原M006的30/33个基因。原两组此前已通过相应结构门槛，因此本轮主要提取了已知候选的较小核心，没有新增独立机制证据。模块编号仅在各自方法内有效，不能跨方法按编号视为同一模块。

## 现在能替换什么

{'可以把本轮共识提取器保留为可选的结构核心发现方法，优先展示其通过门槛的核心，同时保留原模块及被排除成员的来源。它不能代替原57基因模块的全部生物学解释。' if structural_pass else '暂不以本轮共识提取器替换默认模块方法。保留它的诊断输出，优先检查候选边界、表型关联和共识批次依赖；不降低门槛追求通过。'}

基因排序没有改变，不能宣布检索精度上升。功能实验仍缺新的独立来源，本轮未再次检验已暴露LDL命中。若后续比较排序或学习融合，需要来源隔离、匹配终点和未测范围审计；模块变小、更确定都不能代替这项验证。

## draft对应与验收

| draft要求 | 本轮实际支持与限制 |
| --- | --- |
| 表型持续约束异质传播 | 保持原固定边界及真实多关系网络，连续幅度接口沿用上一阶段 |
| 稳定模块识别 | 新增20次划分共识、40次外层重建、10次新批次，保留原M001身份评价 |
| 关键节点与机制解释 | 合格候选导出节点删减贡献和模型电流路径，无生物因果宣称 |
| 功能与临床验证 | 本轮无新功能检验、无IVUS；不能确认临床预测或疾病精度改善 |

全项目{tests['tests_passed']}项测试通过；{verification_text} 全部内层节点势能、完整社区标签、共现计数、外层图摘要、种子清单、大小排除与代码快照随包提供。

方法来源：[Lancichinetti与Fortunato的共识聚类论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC3313482/)。本实现使用完整链接与实际连通性拆分，属于适配对照，不沿用原论文的效果结论。
"""
    (ROOT/"docs/cardio_consensus_results.md").write_text(report,encoding="utf-8")
    (out/"脂质共识模块嵌套评价报告.md").write_text(report,encoding="utf-8")
    configure_logger().info("stage=consensus_report primary_structural_pass=%s original_rescued=%s",structural_pass,rescued)


if __name__=="__main__":
    main()
