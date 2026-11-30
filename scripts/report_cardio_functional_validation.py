"""Write a Chinese assay evaluation report with explicit endpoint limitations."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"hiphive": "HiPhive", "pops_cad2022": "PoPS", "hiphive_pops": "HiPhive＋PoPS（当前主排名）",
    "hiphive_pops_l2g": "HiPhive＋PoPS＋L2G", "l2g_only": "L2G", "clamped_mechanism": "持续约束扩散", "rwr_mechanism": "RWR"}
ENDPOINTS = {"neutral_lipid_basal": "2026 中性脂质储存", "LDL_rich": "2021 LDL 摄取（富脂）",
             "LDL_depleted": "2021 LDL 摄取（缺脂）"}


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/cardio_functional_validation.yaml").read_text(encoding="utf-8"))
    data, out = ROOT / config["processed"], ROOT / config["output"]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed report is immutable")
    metrics = pd.read_parquet(data / "assay_recovery_metrics.parquet")
    modules = pd.read_parquet(data / "original_module_functional_summary.parquet")
    qc = json.loads((out / "transformation_qc.json").read_text(encoding="utf-8"))
    lines = ["# 心血管项目：公开功能实验核验与算法取舍", "",
        "本轮结论：已有部分 LDL 摄取功能支持，但尚未证明融合或替换算法能可靠提高效果。"
        "不升级主算法，不把此前 9 个候选或 M005/M008 模块作为已获功能验证的机制发现。", "",
        "已完成两篇公开研究的完整基因级初筛下载与核对，覆盖 3 个实验终点，"
        "对 7 种冻结排名计算 63 项预先规定的评价。没有把本轮结果回填训练图、调融合权重或重排候选。", "",
        "## 1. 本轮究竟检验什么", "",
        "检验冻结排名能否找回细胞 CRISPR 初筛中显著改变功能读数的基因。"
        "这里的命中率、召回率和富集倍数均针对实验终点，不能解释为冠心病诊断准确率、临床疗效或因果验证。"
        "未测到的基因不计作阴性；实测不显著也不代表与冠心病无关。", "",
        "| 实验终点 | 原始结果行 | 唯一映射并有有效读数的基因 | 这些基因中的显著功能命中 |", "|---|---:|---:|---:|"]
    for endpoint in ENDPOINTS:
        counts = qc[endpoint]
        lines.append(f"| {ENDPOINTS[endpoint]} | {counts['input_rows']:,} | {counts['output_measured_genes']:,} | {counts['output_assay_hits']} |")
    lines += ["", "2026 数据使用 Supplementary Table 1 的 `1) Huh7_Genomic_Basal` 全基因组初筛；"
        "对原表全部 20,491 个基因的 casTLE 原始 P 值统一做 BH 校正，q＜0.05。"
        "这是分析前固定的评价阈值，并非作者公布的命中名单；校正先于当前编号映射。"
        "原表 26 行显著，映射审计后可评价的显著基因为 21 个。", "",
        "2021 数据采用出版商 S1、S2 Table 的 MAGeCK 基因级结果，分别评价富脂、缺脂条件。"
        "任一方向的作者 FDR＜0.05 即记为该条件下功能命中；不能将其称为两方向合并后仍严格控制在 5% 的错误率。"
        "未采用按初筛结果挑选的定向复筛作为无偏全基因组背景。", "",
        "## 2. 前 100 名有多少实际支持", "",
        "下表使用原始全候选排名的前 100，再在各实验中核对。每格为“显著功能命中数／可核对的实测基因数”。"
        "未测或无法映射的条目不进入这个分母。", "",
        "| 冻结方法 | 中性脂质储存 | LDL 摄取（富脂） | LDL 摄取（缺脂） |",
        "|---|---:|---:|---:|"]
    for method in config["rankings"]:
        values = []
        for endpoint in ENDPOINTS:
            row = metrics.loc[metrics.method.eq(method) & metrics.assay_endpoint.eq(endpoint) & metrics.scope.eq("global_top")].iloc[0]
            values.append(f"{row.assay_hits_selected}/{row.measured_selected}")
        lines.append("| " + METHODS[method] + " | " + " | ".join(values) + " |")
    lines += ["", "当前主排名命中 LDLR（全候选第 2）及 SCARB1（第 15）：LDLR 在两个 LDL 摄取条件均显著，"
        "SCARB1 只在富脂初筛显著。两者原本已在前 100 中，本轮增加的是实验核对证据。"
        "它们不属于此前通过稳定性门槛的 M005/M008，不能据此宣称那两个模块得到功能支持。", "",
        "主排名在富脂条件的观察富集约 4.97 倍（2/98，对照实测背景为 71/17,284），"
        "但对应全部报告检验的 BH 校正 q≈0.267，证据不足。"
        "63 项富集检验经过统一校正后均未达到 q＜0.05。"
        "这些是各方法相对实测背景的检验，没有建立方法之间的优越性。", "",
        "## 3. 扩大到实测范围前 500，是否应换算法", "",
        "这里先移除实验未覆盖的基因，再按原冻结分数顺序取前 500；它不同于全候选前 500。", "",
        "| 冻结方法 | 中性脂质命中／500 | 富脂 LDL 命中／500 | 缺脂 LDL 命中／500 |", "|---|---:|---:|---:|"]
    for method in config["rankings"]:
        values = [str(metrics.loc[metrics.method.eq(method) & metrics.assay_endpoint.eq(endpoint) &
                                 metrics.scope.eq("measured_top") & metrics.k.eq(500), "assay_hits_selected"].iloc[0])
                  for endpoint in ENDPOINTS]
        lines.append("| " + METHODS[method] + " | " + " | ".join(values) + " |")
    lines += ["", "HiPhive 单独使用在 LDL 摄取的较长候选列表中命中更多；RWR 在中性脂质前 500 的命中更多。"
        "这些差异尚无充分统计支持，而且实验终点不同；没有一个方法在全部终点占优。"
        "当前数据也没有支持继续叠加 L2G 能稳定提高功能命中。"
        "原分数并列时保留冻结顺序，并额外记录跨边界并列组的平均预期命中；不能用 ID 打破并列带来的变化宣传提升。", "",
        "## 4. 九个候选和两个模块如何处理", "",
        "APOB、APOA1、APOE、APOA2、EPHX2、APOC1、APOA5、APOC3、CETP 均在三个实验终点中有可映射读数，"
        "但 27 个候选×终点组合均未达到本轮规定的显著阈值。"
        "例如 APOC3 在 2026 初筛的原始 P≈0.014，经全基因组 BH 校正后 q≈0.495，不能按未经校正的 P 值计作命中。", "",
        "这并不推翻这些基因在脂蛋白代谢或冠心病中的作用。"
        "细胞内脂质储存、外源 LDL 摄取、脂蛋白分泌与患者血脂是不同读数；HuH7 肿瘤来源细胞的阴性结果也有灵敏度和情境限制。", "",
        "| 原稳定模块 | 实验终点 | 可测成员／模块成员 | 显著成员 |", "|---|---|---:|---:|"]
    for row in modules.itertuples(index=False):
        lines.append(f"| {row.module_id} | {ENDPOINTS[row.assay_endpoint]} | {row.measured_members}/{row.module_gene_count} | {row.significant_member_count} |")
    lines += ["", "结合上一轮来源留出结果：M005 的模块信号对来源删除敏感，M008 强烈依赖少量来源。"
        "本轮未补上这两个模块的功能支持，因此继续保留为探索性结构；"
        "不能称作已独立验证的稳定生物学机制。未测成员的缺口单独保留。", "",
        "## 5. 已经执行的调整", "",
        "已增加可审计的功能证据层：每个前 100 并集候选逐实验记录“有显著功能读数／实测未显著／未测或编号未解”，"
        "连接原排名、解释路径及上一轮来源依赖标记。"
        "新增 `assay_supported_main_top100.parquet` 和《已有排名中的实验支持候选.csv》，目前包括 LDLR、SCARB1 的 3 条条件级支持。"
        "该层用于选择下一步实验或文献核查对象，不产生新的疾病因果标签。", "",
        "## 6. 下一步如何最快提高可用效果", "",
        "优先改善表型输入和证据适配：将 LDL 摄取、脂蛋白分泌、炎症等机制终点明确区分，"
        "建立带来源、方向、单位和缺失处理的连续表型输入；尚无患者数据时先做公开实验条件的技术验证。"
        "当前疾病案例主要使用单一疾病定义 HPO，无法替代 draft 要求的连续临床表型约束。", "",
        "算法层保留 HiPhive 和 HiPhive＋PoPS 的并行结果，保留 RWR 比较及持续约束传播的机制探索用途。"
        "本轮不宣布融合优越，不因单项命中更好就换成 RWR，也不增加新的深度模型。"
        "小样本学习需要与目标任务匹配且来源可分的标签；本轮细胞功能标签不能直接充当患者冠心病标签。", "",
        "最直接的后续实验方向是为 APO 家族补充脂蛋白分泌读数、为 EPHX2 补充相关代谢/炎症读数，"
        "并在新数据揭盲前固定算法、比较对象和阈值。本轮已使用的数据如用于开发，后续就不能再次充当未见测试集。", "",
        "## 7. 与 draft 的对应关系", "",
        "| draft 要求 | 本轮推进 | 尚未满足 |", "|---|---|---|",
        "| 连续表型作为内生约束 | 保持实验条件和功能读数的区别 | 无 LDL-C、尿酸、hs-CRP、IVUS 患者数据与获审映射 |",
        "| 异质网络传播与稳定模块 | 原模块逐终点核对；保留来源依赖标记 | M005/M008 尚无本轮功能支持 |",
        "| 关键节点贡献与解释路径 | 候选证据连接已有路径与来源审计 | 网络贡献不能证明生物学因果 |",
        "| 独立验证 | 新增完整初筛实测范围和冻结排名核验 | 预训练知识不重叠未完全证实；独立冠心病真值仍为 0 |", "",
        "## 8. 来源、映射和可复现性", "",
        "来源 1：[Mathiowetz et al., Nature, 2026](https://doi.org/10.1038/s41586-025-10064-4)，"
        "PMID 41741636；EuropePMC 全文与 Crossref DOI 核对；附件文件名直接从原始全文 XML 提取。", "",
        "来源 2：[Emmer et al., PLoS Genetics, 2021](https://doi.org/10.1371/journal.pgen.1009285)，"
        "PMID 33513160；出版商公开正文与 Supplementary S1、S2 Table。"
        "两种 LDL 条件来自同一论文、细胞系和筛选流程，不能当作两项独立研究。", "",
        "两篇论文均未命中现有 L2G 使用论文清单，但 HiPhive 预训练知识、STRING/通路等来源重叠未完全审核。"
        "2026 论文的发布时间也早于现有模型知识/本地快照，不能仅凭“新论文”就声称时间独立。"
        "2026 研究引用其团队既有筛选与协议，数据新颖性也没有按原始测序批次逐项证实。"
        "本轮采用“未回填本地预测的回顾性功能核验”表述，不标记为严格独立盲测。", "",
        "协议在读取新增基因结果表前冻结，但检索时已见标题、摘要、正文概述与方法，"
        "此前 CAD 和血管细胞结果也已暴露。这不是前瞻盲测。"
        "具体工作表名称、字段及保守编号冲突处理在查看表结构后实现，完整记录于代码与审计表。", "",
        "仅使用唯一当前 Ensembl 对应或唯一官方符号；不凭别名猜测。"
        "2026 原始 20,491 行保留全部来源字段：1,093 行编号未解或冲突，114 行因多个旧条目对应同一当前基因而全部排除。"
        "每个 LDL 条件 21,663 行中有 4,379 行无法唯一映射，全部列入审计。"
        "所有处理均有原始行、输出行、排除原因计数；未静默删除。", "",
        "下载时曾将辅助材料序号误当成表号，取得两个 TIFF 图文件并误记为 .xlsx；"
        "这些原始文件按项目规则保留，验签后明确排除，未读取为实验结果。"
        "随后按正文中可见的 S1/S2 Table 标签解析到正确附件，确认 ZIP/XLSX 格式并核对工作表说明。"
        "连接错误采用正常 OA 下载地址重试，未绕过登录或验证码。", "",
        "复现命令：", "", "```powershell",
        ".venv/python.exe scripts/fetch_cardio_functional_sources.py",
        ".venv/python.exe scripts/run_cardio_functional_validation.py",
        ".venv/python.exe scripts/verify_cardio_functional_validation.py",
        "```", "",
        "成功完成的当前运行已冻结；复现时应将配置复制到新 run_id 和新目录，并重新冻结协议。"
        "最终测试结果、验证计数与各文件 SHA256 见交付目录中的验证凭据与完成清单。", ""]
    (out / "REPORT_zh.md").write_text("\n".join(lines), encoding="utf-8")
    configure_logger().info("stage=functional_report status=written")


if __name__ == "__main__":
    main()
