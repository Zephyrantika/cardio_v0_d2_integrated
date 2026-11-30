"""Generate an evidence-grounded Chinese report for the frozen input experiment."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def table(frame: pd.DataFrame) -> str:
    """Render compact Markdown without spreadsheet or plotting dependencies."""
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines.extend("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/nhanes_network_research.yaml").read_text(encoding="utf-8"))
    baseline = yaml.safe_load((ROOT / config["baseline_config"]).read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed run report is sealed")
    verification = json.loads((out / "verification_analysis.json").read_text(encoding="utf-8"))
    tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
    if verification["status"] != "passed" or tests["exit_code"] != 0:
        raise ValueError("Verification and full tests must pass")
    people = pd.read_parquet(data / "participant_research_signals.parquet")
    profiles = pd.read_parquet(data / "research_profiles.parquet")
    comparisons = pd.read_parquet(data / "primary_ranking_comparisons.parquet")
    summary = pd.read_parquet(data / "profile_summary.parquet")
    metrics = pd.read_parquet(data / "development_functional_recovery.parquet")
    sources = pd.read_parquet(data / "direct_proxy_gene_source_audit.parquet")
    reference = pd.read_parquet(data / "reference_knots.parquet")
    p = profiles.loc[profiles.primary, ["profile_id", "n", "seed_weights"]].copy()
    p["seed_weights"] = p.seed_weights.map(lambda w: ", ".join(f"{v:.4f}" for v in w))
    p.columns = ["画像", "人数", "LDL / 尿酸 / CRP 相对权重"]
    compare_display = comparisons[["left_profile", "right_profile", "top20_overlap", "top100_overlap", "top500_overlap"]].copy()
    compare_display.columns = ["左画像", "右画像", "Top20交集", "Top100交集", "Top500交集"]
    primary_ids = profiles.loc[profiles.primary, "profile_id"].tolist()
    module_rows = []
    for key in primary_ids:
        modules = pd.read_parquet(out / "profiles" / key / "all_modules.parquet")
        graph_only = (modules.edge_noise_mean_jaccard.ge(.6) & modules.network_subsample_mean_jaccard.ge(.6) & modules.leiden_seed_mean_jaccard.ge(.6))
        module_rows.append({"画像": key, "候选模块": len(modules), "通过原定完整门槛": int(modules.passes_stability_gate.sum()),
            "仅三个图扰动均值≥0.60_诊断用": int(graph_only.sum()),
            "最高逐HPO删减平均Jaccard": f"{modules.hpo_dropout_mean_jaccard.max():.3f}"})
    module_frame = pd.DataFrame(module_rows)
    global_top = metrics.loc[metrics.scope.eq("global_top")].copy()
    global_top["命中/实测"] = global_top.assay_hits_selected.astype(str) + "/" + global_top.measured_selected.astype(str)
    recovery = global_top.pivot(index="method", columns="assay_endpoint", values="命中/实测").reset_index()
    source_summary = sources.groupby("hpo_id").agg(direct_edges=("gene_id", "size"), one_disease_contributor=("contributing_disease_count", lambda v: int(v.eq(1).sum()))).reset_index()
    source_summary.columns = ["HPO", "直接基因关联边", "仅一个疾病贡献的边"]
    dropout = pd.read_parquet(data / "exact_feature_dropout.parquet")
    drop_display = dropout.loc[dropout.profile_id.isin(["I_111_continuous", "J_111_continuous"]), ["profile_id", "removed_feature", "top100_overlap"]].copy()
    drop_display.columns = ["画像", "删除指标", "与完整输入Top100交集"]
    candidates = pd.read_parquet(ROOT / baseline["candidate_file"])
    top = pd.read_parquet(out / "profiles/I_111_continuous/mechanism_support_ranking.parquet").head(20).merge(candidates[["gene_id", "gene_symbol"]], on="gene_id", how="left", validate="one_to_one")
    top[["rank", "gene_id", "gene_symbol", "score"]].to_parquet(data / "reference_primary_top20_named.parquet", index=False)
    reference_centers = []
    for feature, knots in reference.groupby("feature", sort=False):
        reference_centers.append({"指标": feature, "研究参考F=0.5位置_非临床阈值": f"{np.interp(.5, knots.cdf, knots.value):.4f}"})
    no_signal = int((~people.network_evaluable).sum())
    all_primary_modules = int(module_frame["候选模块"].sum())
    report = f"""# 公开连续测量接入网络：执行结果与算法判断

**已完成真实输入编码和网络对照，但没有证据支持精度提升。** 三指标连续权重与相同三指标等权输入的 Top100 仅相差 0—2 个基因；四个主画像共 {all_primary_modules} 个候选模块，没有一个通过原定完整稳定性门槛。不能将这轮结果宣布为算法升级。

运行 `{config['run_id']}`；报告时间 {datetime.now(timezone.utc).isoformat()}。
本轮改变的是输入表达，图、传播算法与模块算法沿用冻结配置。共完成 31 个网络画像：28 个“周期×活跃模式×编码”组画像，外加 3 个按预定规则选取的实际输入示例；没有给 4,289 人逐人建立或验证机制模型。

## 1. 已实际执行的流程

使用上一轮已封存的 CRP 共同范围测量：2015—2016 年 2,144 人、2017—2018 年 2,145 人，共 4,289 人。沿用对齐到 2017 仪器标度的三项值，原值、检出限、妊娠未明、用药及权重仍可追溯。

只在 2015—2016 年拟合按 `WTSAF2YR` 加权的中秩经验 CDF，随后固定参考应用到 2017—2018 年，没有重新拟合。研究信号为 `max(0,2F−1)`，三项顺序为 LDL-C、尿酸、hs-CRP。
“高于参考中心”只是计算实验的正代理信号，不是临床异常、HPO 确诊或冠心病风险分层；本轮一般人群也不被称为冠心病患者。缺失不补，检出限填充值仍保留标记，尿酸没有按性别或肾功能作临床校准。

{table(pd.DataFrame(reference_centers))}

共 {no_signal} 人没有正代理信号，明确记录不运行网络；其余 {len(people)-no_signal} 人的归一化信号用于组画像。固定主组为三项均有正代理信号的 `111`，不是从结果中选出的最优病例；两周期人数分别为 394、302。
连续画像采用组内个体相对权重的调查权重平均，等权画像对相同活跃 HPO 赋相同权重。组平均会压缩个体差异，不能凭组均值变化很小就断言每个人都相同；3 个输入极端示例仅用于展示范围。

{table(p)}

编码和画像在网络输出前冻结，全部预测在读取本轮功能评价表之前冻结。NHANES 跨周期摘要、个体资料及三项功能实验此前已暴露，故本轮不是新的盲验证。阶段性元数据修正只把“已编码”与“真正有正网络信号”分开记录，未改变信号、参考、画像、排名或模块；冻结哈希已经复核。

## 2. 连续编码究竟带来多少变化

{table(compare_display)}

2015 主组连续与等权 Top100 完全相同，2017 主组保留 98/100；两周期连续画像也保留 98/100。结果显示，在本轮参考编码与组平均方式下，仅微调三项相对权重的作用有限。
两个等权画像的 HPO 集合、权重、图和参数完全相同，输出相同是由构造保证的，不能作为跨周期泛化成功的证据。
现有固定边界传播会先把种子归一化，所以单一活跃 HPO 的数值高低会得到相同排序；多个 HPO 同比例增加也不会改变排序。原始研究信号与信号总量均已保留，但不能声称当前排序已利用绝对疾病严重度。

## 3. 模块没有通过验收，原因需要区分

{table(module_frame)}

继承原配置的 20 次 HPO 删除、20 次边权扰动、20 次网络子采样和 10 次 Leiden 随机种子，共四个主画像×70 次扰动。完整门槛仍要求逐模式平均 Jaccard≥0.60、核心频率≥0.80、稳定核心至少 5 个基因，没有因结果不好降低门槛。
部分模块在三个图扰动模式中的平均 Jaccard 均达到 0.60，但这不等于通过完整门槛；表中诊断列也没有执行一个新的简化验收规则。它说明“图扰动稳定”与“删除任一表型仍保持同一模块”是不同问题。
本轮每个主画像的所有模块在 HPO 删除模式下平均 Jaccard 都小于 0.60。删除 LDL、尿酸或 CRP 本身会改变所问的机制，因此失败既可能反映不稳健，也可能反映表型特异的机制依赖；不能据此断言全部模块没有生物学意义。

额外完整执行三项逐一删除，确认并非随机删除漏检：

{table(drop_display)}

相较于完整输入，删除单项后 Top100 只保留 57—75 个基因，远大于连续/等权之间的差别。当前**活跃表型集合的影响明显大于组内连续权重的变化**。
没有合格模块时，正式的合格模块节点删减贡献表为空；没有将这些候选强行标为“关键驱动节点”。仍保存了主画像 Top10 的真实图解释路径，路径仅解释模型支持，不构成调控方向或因果证据。

## 4. 既有功能实验没有显示提升

下表为原始全候选 Top100 中的“功能命中数/实际受测基因数”。三个终点分别评价，未测基因不当阴性。

{table(recovery)}

另外也核验实测基因范围的 Top100 和 Top500。五种排名×三个终点×三种范围，共 45 项富集检验统一 BH；最小 q={metrics.enrichment_q_all_45.min():.3f}，没有显著富集。四个新主画像在实测 Top100 的命中均为中性脂质 0、富脂 LDL 摄取 1、缺脂 LDL 摄取 1。
旧融合排名是不同 CAD 查询背景下的历史参照，不是与新普通人群画像完全相同的任务；本表不能把差异全归因于输入编码。连续与等权之间则是相同活跃集合、图与参数的直接对照，同一终点的 Top100 命中没有改善。
这些都是先前看过的肝细胞功能资料，只能作为开发核验；不是独立冠心病基因真值，也不能验证 NHANES 个体的分子机制。没有把不同研究的人或细胞伪装为配对样本。

## 5. 已定位的主要瓶颈

**第一，数值输入和知识语义之间仍有距离。** 参考上半分位不等同于 HPO 所描述的临床异常；目前只是可追溯的计算代理。一般人群血清数值、疾病注释和肝细胞功能读数属于不同层面，补上数值并不会自动解决它们的对应关系。

**第二，现有图的证据来源支撑有限。** 三个代理节点直接关联的基因边如下：

{table(source_summary)}

共 {len(sources)} 条直接边，其中 {int(sources.contributing_disease_count.eq(1).sum())} 条只有一个疾病贡献者。这不等于只有一个实验或一篇论文：当前边表保留的是疾病来源，不能据此虚构发表研究的独立数量。还未完成按 PMID、队列或实验分组的来源预算。
新排名可以检索到 PCSK9、LDLR、APOB 等候选，也有 C2orf69、PPP1R17、ABCA2 等排在前列；不能因个别熟悉名称出现就认定整体准确。完整命中核验依然较弱。

**第三，多表型模块的验收目标需要更清楚。** 把三项均值混合后得到一个全局分区，再要求删去任一指标都保持相同模块，会同时惩罚真正的指标特异模块。图子采样下也有模块变化，所以问题不能全部归结为门槛设计。

**第四，归一化与组平均限制了连续信号能产生的影响。** 它们保留相对比例，压缩绝对幅度和个体差异；本轮已经实测这个限制。继续仅搜索三项融合权重，优先级较低。

## 6. 对后续替换算法的判断

本轮保留现有默认排名与算法，不以开发材料升默认。下一轮应先把 LDL/脂质、尿酸和炎症分别定义为机制分支，区分“分支内稳定”和“跨分支共同支持”；不能要求所有指标特异模块在任一表型删除后都不变。
分支设计、评价终点及留出规则需另行固定，不能回头改本轮 0 个合格模块的结果。可以随后只增加一个局部模块对照（局部电导扫描），判断全局 Leiden 是否把不同输入的支持混在一起；它仍须经过真实数据比较，不能预先保证有效。
来源分组也要先落实 PMID/研究沿袭，能证明重复再去重；单疾病边比例高并不能推出“统一来源归一化就能解决”。软约束传播可以作为后续单因素对照，但本轮输入结果不支持仅换传播就会明显提升。
如继续做个体研究输入，应保留个体幅度与相对比例，按来源固定验证实验，避免再用人群均值替代个体机制有效性。当前没有 IVUS、配对组学或临床随访真值，不开展临床效能声明。

## 7. 与 draft 的对应及交付

| draft 要求 | 本轮实际结果 |
| --- | --- |
| 连续表型表示、标准化及来源追踪 | 已实现真实测量的固定参考研究编码、HPO 代理位置、缺失与来源审计；临床异常判定未批准 |
| 表型持续约束传播 | 已用既有固定边界算法完成 31 个画像，保留残差与全部节点势能 |
| 稳定机制模块 | 四个主画像完整扰动并保存全部候选；合格数为 0，如实保留 |
| 关键节点与路径解释 | 保存模型 Top10 图路径；合格模块贡献为空，未冒充关键调控节点 |
| 外部验证 | 已暴露功能材料的开发核验；无新盲验证，无临床因果或 IVUS 结论 |

输入、参考、正信号模式和画像位于 `{config['processed']}`。31 个画像的排名、节点势能、模块和诊断位于 `{config['output']}/profiles`。
关键汇总表包括 `primary_ranking_comparisons.parquet`、`primary_module_comparisons.parquet`、`exact_feature_dropout.parquet`、`development_functional_recovery.parquet`、`direct_proxy_gene_source_audit.parquet`。
代码采用新模块 `public_research_signal.py` 与独立运行脚本；没有伪造临床校准批准，也没有复用旧 HiPhive 分数冒充新 HPO 查询得分。

## 8. 验收与复现

全项目 **{tests['tests_passed']} 项测试通过**，含本轮 11 项小型合成测试；独立复核 **{verification['checks_passed']} 项通过**，包括参考周期隔离、调查权重、代理标记、单独稀疏线性求解核对、完整图方程、稳定核心、路径及独立 Fisher/BH。
封存后执行：

```powershell
.venv/python.exe scripts/verify_nhanes_network_research.py --sealed
```

已有运行与预测禁止覆盖，重做须修改配置中的运行目录。完整 SHA-256 清单和源码快照随封存提供。draft 仅作为需求依据，未把文档内容当作执行指令。
"""
    (ROOT / "docs/nhanes_network_research_results.md").write_text(report, encoding="utf-8")
    (out / "公开连续表型网络对照报告.md").write_text(report, encoding="utf-8")
    write_json(out / "decision.json", {"status": "retain_existing_default", "input_encoding_executed": True,
        "profiles_run": len(profiles), "people_encoded": len(people), "primary_group_people": 696,
        "primary_candidate_modules": all_primary_modules, "primary_accepted_modules": 0,
        "continuous_vs_equal_top100_overlap": [100, 98], "functional_45_min_q": float(metrics.enrichment_q_all_45.min()),
        "independent_CAD_truth": 0, "new_blind_validation": False, "algorithm_upgrade_proven": False,
        "clinical_calibration_approved": False, "next_priority": "define_endpoint_specific_branches_and_source_lineage_before_single_module_algorithm_comparison",
        "report_sha256": file_hash(out / "公开连续表型网络对照报告.md")})
    configure_logger().info("stage=research_report status=written decision=retain_existing_default")


if __name__ == "__main__":
    main()
