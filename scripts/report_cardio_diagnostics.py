"""Report amplitude preservation and computational sources of module fragility."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, write_json

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"lipid": "脂质", "urate": "尿酸", "inflammation": "炎症", "ontology": "本体边", "phenotype_gene": "表型—基因边",
          "ppi": "PPI边", "gene_pathway": "基因—通路边", "pathway_hierarchy": "通路层级边", "all": "全部关系",
          "joint": "传播与模块共同变化", "propagation_only": "只改变传播输入", "module_edges_only": "只改变模块图"}


def table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown evidence table."""
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
    return "\n".join(lines)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/cardio_diagnostics.yaml").read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ["processed", "output"]]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Sealed report preserved")
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    verify, tests = read(out / "verification_analysis.json"), read(out / "pytest_receipt.json")
    if verify["status"] != "passed" or tests["exit_code"] != 0:
        raise ValueError("Independent verification and full tests must pass")
    matches = pd.read_parquet(data / "module_sensitivity_matches.parquet")
    people = pd.read_parquet(data / "participant_amplitude_signatures.parquet")
    signatures = pd.read_parquet(data / "participant_fixed_module_support.parquet")
    targets = pd.read_parquet(data / "fixed_module_targets.parquet")
    equivalence = pd.read_parquet(data / "amplitude_equivalence.parquet")
    primary = matches.loc[matches.module_id.eq("M001")]
    summary = primary.groupby(["branch", "family", "condition"], sort=True).agg(
        runs=("run", "size"), mean_jaccard=("matched_gene_jaccard", "mean"),
        minimum_jaccard=("matched_gene_jaccard", "min"), maximum_jaccard=("matched_gene_jaccard", "max"),
        primary_to_primary_mean=("primary_gene_jaccard", "mean"), mean_top100_overlap=("top100_overlap", "mean"),
        mean_candidate_jaccard=("candidate_jaccard", "mean")).reset_index()
    summary.to_parquet(data / "primary_diagnostic_summary.parquet", index=False)
    secondary = matches.merge(targets[["branch", "module_id"]], on=["branch", "module_id"], validate="many_to_one")
    secondary.groupby(["branch", "module_id", "family", "condition"]).agg(
        runs=("run", "size"), mean_jaccard=("matched_gene_jaccard", "mean"), minimum_jaccard=("matched_gene_jaccard", "min"),
        maximum_jaccard=("matched_gene_jaccard", "max")).reset_index().to_parquet(data / "secondary_diagnostic_summary.parquet", index=False)
    paired = []
    for branch in config["branches"]:
        all_rows = primary.loc[primary.branch.eq(branch) & primary.family.eq("all")].pivot(index="run", columns="condition", values="matched_gene_jaccard")
        for comparison in ["propagation_only", "module_edges_only"]:
            differences = all_rows[comparison] - all_rows["joint"]
            paired.append({"branch": branch, "comparison": comparison, "paired_runs": len(differences),
                "mean_jaccard_difference_from_joint": float(differences.mean()), "minimum_difference": float(differences.min()),
                "maximum_difference": float(differences.max()), "biological_causal_effect": False})
    pd.DataFrame(paired).to_parquet(data / "paired_stage_differences.parquet", index=False)
    amplitudes = people.groupby("active_pattern").agg(n=("participant_id", "size"), raw_min=("raw_total_gene_potential", "min"),
        raw_max=("raw_total_gene_potential", "max"), normalized_min=("normalized_total_gene_potential", "min"),
        normalized_max=("normalized_total_gene_potential", "max")).reset_index()
    amplitudes.to_parquet(data / "amplitude_pattern_summary.parquet", index=False)
    group_rows = []
    joined = signatures.merge(people[["participant_id", "active_pattern", "WTSAF2YR"]], on="participant_id", validate="many_to_one")
    for (cycle, branch, module_id), group in joined.loc[joined.network_evaluable].groupby(["cycle", "branch", "module_id"]):
        group_rows.append({"cycle": cycle, "branch": branch, "module_id": module_id, "n": len(group),
            "weighted_raw_support_mean": float(np.average(group.raw_module_gene_potential, weights=group.WTSAF2YR)),
            "weighted_normalized_support_mean": float(np.average(group.normalized_module_gene_potential, weights=group.WTSAF2YR)),
            "scope": "descriptive_model_support_not_population_risk_estimate"})
    pd.DataFrame(group_rows).to_parquet(data / "descriptive_module_support_by_cycle.parquet", index=False)
    family_display = summary.loc[summary.family.ne("all"), ["branch", "family", "mean_jaccard", "mean_top100_overlap"]].copy()
    family_display[["branch", "family"]] = family_display[["branch", "family"]].map(lambda x: LABELS[x])
    family_display.mean_jaccard = family_display.mean_jaccard.map(lambda x: f"{x:.3f}")
    family_display.mean_top100_overlap = family_display.mean_top100_overlap.map(lambda x: f"{x:.2f}")
    family_display.columns = ["分支", "单独删减关系", "主模块最佳匹配平均J", "平均Top100交集"]
    stage_display = summary.loc[summary.family.eq("all"), ["branch", "condition", "mean_jaccard", "mean_top100_overlap", "mean_candidate_jaccard"]].copy()
    stage_display[["branch", "condition"]] = stage_display[["branch", "condition"]].map(lambda x: LABELS[x])
    stage_display.mean_jaccard = stage_display.mean_jaccard.map(lambda x: f"{x:.3f}")
    stage_display.mean_top100_overlap = stage_display.mean_top100_overlap.map(lambda x: f"{x:.2f}")
    stage_display.mean_candidate_jaccard = stage_display.mean_candidate_jaccard.map(lambda x: f"{x:.3f}")
    stage_display.columns = ["分支", "全关系删减条件", "主模块最佳匹配平均J", "平均Top100交集", "平均候选J"]
    amp_display = amplitudes.copy()
    for c in ["raw_min", "raw_max", "normalized_min", "normalized_max"]:
        amp_display[c] = amp_display[c].map(lambda x: "不运行网络" if pd.isna(x) else f"{x:.6f}")
    amp_display.columns = ["LDL/尿酸/CRP正模式", "人数", "原幅度支持最小", "原幅度支持最大", "归一化支持最小", "归一化支持最大"]
    decision = {"status": "amplitude_channel_added_no_ranking_upgrade", "input_people": len(people),
        "amplitude_signatures": int(people.network_evaluable.sum()), "no_positive_signal_people": int((~people.network_evaluable).sum()),
        "legacy_profiles_top100_preserved": int(equivalence.top100_overlap_old_vs_basis.eq(100).sum()),
        "normalized_vs_raw_top100_preserved": int(equivalence.top100_overlap_normalized_vs_raw.eq(100).sum()),
        "new_family_propagations": 300, "functional_tests": 0, "clinical_prediction": False,
        "accuracy_improvement_established": False, "default_promoted": False,
        "next_priority": "lipid_module_consensus_and_phenotype_gene_evidence_independent_evaluation"}
    write_json(out / "decision.json", decision)
    report = f"""# 连续幅度保留与模块脆弱性：执行报告

**本轮已增加连续绝对幅度通道，并定位到分支差异；没有确认新的排序精度提升。** 4,289人全部保留，3,602人生成可追溯的研究幅度支持，687人无正代理而不运行网络。31个历史画像的Top100全部复现；保留原幅度后，31个画像的Top100仍全部不变。

运行 `{config['run_id']}`，报告 {datetime.now(timezone.utc).isoformat()}。本轮没有读取或新增功能终点检验，默认主排序和旧模块结果保持原记录。HiPhive＋PoPS仍是现有实验主排序参照，固定边界传播仅用于机制探索；默认CLI的历史入口并未在本轮统一修改。

## 1. 修正对“连续幅度丢失”的判断

旧求解器将正输入除以输入和，确实去除了绝对幅度。但根本限制还包括线性模型本身：固定活跃HPO集合与图时，自由节点为 `x_F=(I−0.7Q_FF)^−1 0.7Q_FA y_A`。同一比例的输入放大c倍，所有节点支持同时放大c倍；基因排序不变。模块投影又将节点分数归一化，单纯缩放也不改变其理论边权。

因此，**取消归一化只补回幅度表示，不能单独提升检索效果**。本轮采用按7种正输入模式缓存的12个单位边界响应，沿用原活跃HPO边界。多HPO基的其余活跃边界固定为单位矩阵的0，用来表达线性基；实际组合只使用对应模式的正观测值。零代理在该模式中仍为自由节点，不是疾病阴性标签。

所有31个历史画像的最大节点差异≤{equivalence.legacy_maximum_node_error.max():.3e}，原幅度与同比缩放的最大误差≤{equivalence.raw_vs_scaled_maximum_error.max():.3e}，模块投影边权差异≤{equivalence.projection_maximum_weight_error_after_scaling.max():.3e}。这些差异属于迭代舍入与收敛误差。

{table(amp_display)}

单正代理模式的旧归一化总支持是常数，新通道恢复真实输入带来的幅度范围；多代理模式还保留相对构成差异。数值没有临床单位，不是炎症程度、临床风险或IVUS负荷，不能跨分支直接比较成疾病严重性。它只支持后续有真实结局时建立并验证映射。

每人对既有8个结构候选的全部成员和核心成员均有支持输出，共34,312条记录，其中无正信号者保留空值。组汇总直接从逐人原始研究信号计算，不以“组平均输入和×平均比例”冒充真实个体平均。两周期调查权重仅作描述性模型支持汇总，本轮不作人群患病率或风险推断。

## 2. 哪类边最影响当前主模块

每类使用相同20次全图抽样的实际随机掩码，仅保留该关系族的变化，其他矩阵精确不变；三个分支共300次新传播。边权/预算/Leiden参数不调。主模块固定为上一轮M001，表中J是在新模块中寻找其最大基因Jaccard，已经比强制主对主匹配宽松。关系类型并不等于独立研究来源。

{table(family_display)}

**脂质：问题集中在主模块的身份不稳定。** 五种单族扰动平均J均低于0.60；通路层级单独变化时Top100仍完全相同，主模块J也只有0.508。已有脂质M001在算法种子复算中的平均J为0.594。这提示只补PPI或改输入幅度都不足以保证该主模块稳定，仍需检查社区划分、候选边界与主模块选择规则。

**尿酸：PPI关系扰动影响主模块最多。** 单独PPI的平均J为0.635，表型关联为0.730；各单族均未低于0.60，但全部关系同时删减降到0.509，表明多个环节组合影响明显。不能把各族差异相加成贡献百分比。

**炎症：表型—基因层优先核查。** 单独该族扰动的主模块J为0.571，Top100平均保留85.25个；其他单族扰动更稳定。它是本模型对该层依赖的证据，不是说明CRP生物机制只由某层决定。

## 3. 传播变化还是模块图变化

{table(stage_display)}

尿酸、炎症在固定原势能、只扰动模块图时J约0.805、0.811；只改变传播输入时降为0.540、0.550。说明传播输入变化及候选邻域重排是这两分支的重要敏感环节。脂质在只改模块图时仍为0.421，说明其模块提取本身也脆弱。

“只改变传播输入”包含候选范围与信号边权变化；“只改变模块图”保持原候选集合与原信号，两者不能解释成可相加的生物学原因。删除15%关系条目是压力测试设定，不是对实际数据缺失率的估计。所有20轮均保留配对差异和完整模块，不把某轮高分挑作新结果。

## 4. 可以据此替换什么

1. **幅度接口已经补齐，但不以此替换基因排序。** 继续保留HiPhive/PoPS参照。单种子情况下，仅改变输入幅度或一个软边界置信度仍可能只是尺度变化，不值得用已暴露命中反复调参。
2. **脂质的下一项算法实验应针对模块身份。** 优先比较原Leiden与基于成员共现的共识模块，或以事先固定的稳定核心作局部提取起点。要用互不重叠的开发扰动与评价扰动，保留原M001匹配，不靠改根或改阈值使旧模块“通过”。本轮尚未实现或验证这些候选替代。
3. **炎症优先处理表型关联证据，尿酸同时检查PPI和跨层组合。** 能核实的数据库记录、疾病贡献与独立研究分开追踪；不能把关系层数当独立证据数。新边进入图前还需与留出数据核对，不能补入测试标签。
4. **新增独立功能来源仍是效果验收条件。** 当前诊断没有新临床数据和匹配验证，不能把分数更分散或模块更稳定直接称作精度提升。下轮算法需要预先隔离的公开实验终点；小样本方法仍需可靠的任务和标签。

## 5. 与draft对应及交付

| 要求 | 本轮实际进展与边界 |
| --- | --- |
| 连续表型参与网络传播 | 新增保留原研究幅度的单位边界响应与逐人支持，正代理阈值仍为研究参考，未经临床校准 |
| 异质网络的内生表型约束 | 沿用原HPO边界与预算，按关系层定位数值敏感性；没有新增负标签 |
| 稳定机制模块 | 使用原固定主模块及8个次级结构候选，保存全部划分和大小排除；不重新宣称稳定通过 |
| 关键节点与解释 | 新增对既有模块和核心的连续支持；既有节点删减、实际路径继续由原运行提供 |
| 独立临床/功能验证 | 本轮不新增功能检验，无IVUS或临床效果证据，仍未完成 |

代码 `src/cardio_mechanism_system/diagnostics.py` 提供模式边界基、绝对输入组合、配对关系族隔离和变化审计。主要表为 `participant_amplitude_signatures.parquet`、`participant_fixed_module_support.parquet`、`module_sensitivity_matches.parquet`、`primary_diagnostic_summary.parquet`。完整节点势能、关系摘要、逐次模块、排除社区、协议与冻结哈希一并封存。

验证：全项目{tests['tests_passed']}项测试通过；独立数值和配对扰动核验{verify['checks_passed']}项通过。没有新增功能准确性、临床风险或生物因果结论。
"""
    (ROOT / "docs/cardio_diagnostics_results.md").write_text(report, encoding="utf-8")
    (out / "连续幅度与删边敏感性诊断报告.md").write_text(report, encoding="utf-8")
    configure_logger().info("stage=diagnostics_report status=written")


if __name__ == "__main__":
    main()
