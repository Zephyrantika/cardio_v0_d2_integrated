"""Build a Chinese evidence report and complete-cycle handoff from frozen tables."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def table(columns: list[str], rows: list[list]) -> str:
    """Render plain markdown without a new optional dependency."""
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"] +
        ["| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows])


def main() -> None:
    """Report endpoint-specific evidence, post hoc repairs, and unchanged decisions."""
    config = yaml.safe_load((ROOT / "configs/cardio_new_sources.yaml").read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed report preserved")
    read = lambda name: json.loads((out / name).read_text(encoding="utf-8"))
    tests, verification, qc = read("pytest_receipt.json"), read("verification_analysis.json"), read("transformation_qc.json")
    if tests["exit_code"] or verification["status"] != "passed":
        raise ValueError("Full tests and independent verification must pass")
    metrics = pd.read_parquet(data / "assay_recovery_metrics.parquet")
    sensitivity = pd.read_parquet(data / "identifier_sensitivity/assay_recovery_metrics.parquet")
    qcs = read("identifier_sensitivity_qc.json")
    aliases = {"hiphive": "HiPhive", "pops_cad2022": "PoPS", "hiphive_pops": "HiPhive＋PoPS",
               "lipid_mechanism": "脂质分支固定边界传播", "mixed_mechanism": "混合表型固定边界传播"}
    tables = []
    for endpoint in ["HepG2_lovastatin_GI", "HeLa_lovastatin_GI", "Huh7_Lpa_uptake"]:
        rows = []
        for method in config["rankings"]:
            g = metrics.loc[metrics.assay_endpoint.eq(endpoint) & metrics.method.eq(method)]
            a = g.loc[g.scope.eq("measured_top") & g.k.eq(100)].iloc[0]
            b = g.loc[g.scope.eq("measured_top") & g.k.eq(500)].iloc[0]
            c = g.loc[g.scope.eq("global_top")].iloc[0]
            rows.append([aliases[method], int(a.assay_hits_selected), int(b.assay_hits_selected),
                f"{int(c.assay_hits_selected)}/{int(c.measured_selected)}", f"{a.assay_recall:.4%}",
                f"{a.enrichment_q_all_reported_tests:.6f}"])
        tables.append("### " + endpoint + "\n\n" + table(
            ["方法", "实测前100命中", "实测前500命中", "全候选前100命中/已测", "实测前100召回率", "前100富集q（45项）"], rows))
    mapping_rows = [[e, c["input_rows"], c["output_measured_genes"], c["excluded_rows"], c["output_assay_hits"],
                     c["excluded_assay_hits"]] for e, c in qc.items()]
    sensitivity_rows = [[e, c["primary_measured_genes"], c["output_measured_genes"], c["newly_measured_genes"],
                        c["lost_due_to_new_duplicate_conflicts"], c["output_assay_hits"]] for e, c in qcs.items()]
    sensitivity_metrics = []
    for endpoint in config["sources"][0]["endpoints"] + ["Huh7_Lpa_uptake"]:
        for method in config["rankings"]:
            a = sensitivity.loc[sensitivity.assay_endpoint.eq(endpoint) & sensitivity.method.eq(method) &
                                sensitivity.scope.eq("measured_top") & sensitivity.k.eq(100)].iloc[0]
            sensitivity_metrics.append([endpoint, aliases[method], int(a.assay_hits_selected),
                int(a.assay_hits_in_universe), f"{a.enrichment_q_joint90_sensitivity:.6f}"])
    text = f"""# 公开数据完整执行周期报告（2026-10-27）

本轮已连续完成来源核查、预测/协议冻结、两研究三终点评价、标识修复敏感性分析、独立复核与全项目测试。现有证据不足以升级默认算法，也不能证明冠心病或患者临床精度提高。HiPhive 保留；实验主排名仍为 HiPhive＋PoPS 等权 RRF(k=60)。历史默认 CLI 尚未统一为该实验主排名，本轮没有改动其行为。

## 1. 执行方式与完成边界

完整路线见 docs/cardio_autonomous_execution_20261027.md。用户已授权持续推进，常规步骤无需逐次回复“继续”。scripts/run_cardio_public_cycle.py 可接续未完成阶段；已封存时只核验，不重写结果。该命令执行当前有界周期，不表示应用关闭后仍会自动运行，也不无限搜索和调参。

本轮不具备临床患者数据、IVUS 或新的同终点独立训练/留出研究，相关科学目标仍待补证。不能把当前工程周期完成写成 draft 全部科学目标完成。

## 2. 新来源和独立性

- [Genome Biology 2025](https://doi.org/10.1186/s13059-025-03531-8)：HepG2 与 HeLa 的洛伐他汀相关遗传相互作用筛查。全库各19063行；作者以差异β≤−0.2且处理β≤−0.3定义命中，复现368/359个命中并与作者命中表逐项一致。该阈值不是FDR。测量的是处理条件下的细胞存活，不能解释成直接LDL摄取，更不是冠心病真值。两个细胞条件属于同一研究。
- [Atherosclerosis 2025](https://doi.org/10.1016/j.atherosclerosis.2025.119174)：HuH7 Lp(a)摄取；正式版全文API返回500，PMC网页触发访问验证后停止该路线，出版社入口403。通过合法开放的[2024预印本](https://doi.org/10.1101/2024.05.11.593568)获得完整基因级补充表，明确按预印本版本评价，未证实与正式版逐字节一致。三次生物重复为作者汇总MAGeCK结果，采用任一方向FDR<0.05；两个方向的并集不具有整体5%错误率保证。与旧LDL研究同团队、同细胞系和同GeCKOv2库，不能宣称完全来源独立。
- 预印本与正式版按同一研究去重。两研究PMID及Lp(a)预印本PMID未出现在已审计L2G预测来源中，但HiPhive完整预训练来源未知；缺少相同PMID不等于知识或队列无重叠。
- 摘要、方法和部分正文基因示例在冻结前已暴露。本轮是冻结排名的回顾性功能核验，不是盲测或前瞻性预注册试验。新增功能表未进入图，五份排名的散列均未变化。

## 3. 冻结主评价

主终点为HepG2洛伐他汀相关细胞存活；其他两个为补充终点。主指标是完整已映射实测范围内的Recall@100，辅报实测前500及全候选前100。三终点×五方法×三范围共45项富集检验统一BH。富集检验比较随机等大小集合，不能直接证明两算法差异；研究数和终点不支持可靠的跨研究配对置信区间，因此方法差异只作描述。

严格当前官方符号映射的原始主评价：

{table(["终点", "原始行", "可评估实测基因", "排除行", "实测命中", "被排除的命中"], mapping_rows)}

重复、歧义、未解析标识均完整保留。未测与不显著基因不当冠心病阴性。分母仅限本轮映射成功的测量范围，因此旧符号损失可能影响代表性。

{chr(10).join(tables)}

Lp(a)实验仅有两个显著基因LDLR和MYLIP。脂质分支两者全候选排名为7与61；当前融合为2与2388；HiPhive为6与1104；混合表型机制为12与182。脂质分支前100富集q约0.000746，但只多恢复一个已知脂质调控基因，不足以证明普遍算法优势。主评价洛伐他汀终点无校正后显著富集，也没有总体提升证据。

当前融合原前100在HepG2得到LDLR、RAC1、HECTD1，在HeLa得到DNM2、MAT2A的实验读数；这是对既有候选的细胞功能支持，不是验证致病性或干预效果。

## 4. 数据修复的单独敏感性分析

查看主结果后发现冻结候选目录已保存NCBI gene_info的Synonyms。以官方符号优先、否则仅接受唯一NCBI别名映射进行修复，所有新出现的同一当前基因多行冲突全部排除。没有大小写猜测或从期望命中反推映射。由于修复发生在结果暴露后，以下属于事后数据处理敏感性，不能覆盖原主评价、改变默认模型或冒充新留出。

{table(["终点", "原实测", "修复后实测", "新增解析", "新冲突排除", "修复后命中"], sensitivity_rows)}

补充45项与原45项共90项联合BH，仅用于敏感性分析表述；原冻结45项q保留原义。

{table(["终点", "方法", "修复后实测前100命中", "修复后实测总命中", "敏感性联合90项q"], sensitivity_metrics)}

## 5. 架构取舍与draft要求

| 机制环节 | 当前方案与本轮取舍 | 证据边界 |
| --- | --- | --- |
| 表型与连续信号 | HPO＋NHANES研究尺度，保留原幅度 | 线性单分支幅度不会改变排序；未完成临床阈值校准 |
| 基因候选排序 | HiPhive＋PoPS等权RRF，HiPhive单独作对照 | 新终点不支持全面升级；HiPhive不直接接收连续权重 |
| 持续表型约束传播 | 固定边界调和扩散；脂质、尿酸、炎症分支保留 | 脂质对Lp(a)有有限支持；其他分支缺匹配外部实验 |
| 模块形成 | 加权Leiden保留；局部电导与共识对照已完成 | 既往共识未稳定修复主模块；结构稳定不等于功能验证 |
| 节点贡献与解释 | 既有节点贡献、支持路径、删源及边敏感性审计 | 网络预测不能解释为因果证明 |
| 外部验证 | 本轮新增细胞功能终点与标识审计 | 无患者或IVUS验证，无法声称临床风险预测有效 |

## 6. 为什么不立即换成小样本学习

当前主要瓶颈是任务/实验终点匹配、历史标识损失、来源独立性不足及模块对缺边敏感。Lp(a)只有两个阳性；洛伐他汀细胞存活与Lp(a)/LDL摄取不适合合并训练。同一研究的细胞条件或三次生物重复不构成研究层面的独立训练和留出。此时拟合逻辑回归、原型网络或MAML会产生很不稳定甚至偏高的验证结果。

后续有来源可分的同终点实验时，优先比较正则化逻辑回归融合（按研究留出）、固定RRF与HiPhive；观察非显著只代表实验检测未显著，不是疾病阴性。现阶段保留已有简单方案及脂质分支的有限积极结果，停止用本轮结果继续调权重。

## 7. 验收、复现和交付

全项目pytest：{tests['tests_passed']}项通过。独立分析核验：{verification['independent_checks']}项通过，包括原始字节/冻结排名散列、重新提取作者阈值、独立标识映射、Fisher与超几何等价复算、SciPy联合BH、标识修复的独立复算。原始文件下载回执、逐行排除表、全部命中排名、45项主评价和90项敏感性联合表均保留。

```powershell
cd D:/projects/phenotype-network-v0
.venv/python.exe scripts/run_cardio_public_cycle.py
```

已封存周期执行该命令将核验并返回交付位置。新研究或新预测必须使用新run目录和先于揭盲的协议；不能改写本轮。交付包仅包含本轮评价复现所需的冻结排名和候选/来源审计等前置文件，不重新打包全部历史图与原始项目。
"""
    report = out / "公开数据完整执行周期报告.md"
    report.write_text(text, encoding="utf-8")
    (ROOT / "docs/cardio_new_sources_results.md").write_text(text, encoding="utf-8")
    write_json(out / "report_input_hashes.json", {"inputs": {
        p.relative_to(ROOT).as_posix(): file_hash(p) for p in [
            data / "assay_recovery_metrics.parquet", data / "identifier_sensitivity/assay_recovery_metrics.parquet",
            out / "transformation_qc.json", out / "identifier_sensitivity_qc.json", out / "pytest_receipt.json",
            out / "verification_analysis.json"]}, "report_sha256": file_hash(report)})
    configure_logger().info("stage=new_sources_report status=written")


if __name__ == "__main__":
    main()
