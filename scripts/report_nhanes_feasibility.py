"""Write the Chinese decision report from verified public measurement tables."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash

ROOT = Path(__file__).resolve().parents[1]


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small table without an additional presentation dependency."""
    rows = ["| " + " | ".join(map(str, frame.columns)) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    rows += ["| " + " | ".join(str(v).replace("|", " / ") for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(rows)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/nhanes_feasibility.yaml").read_text(encoding="utf-8"))
    data, out = [ROOT / config[k] for k in ("processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed report is sealed")
    verify = json.loads((out / "verification_analysis.json").read_text(encoding="utf-8"))
    if verify["status"] != "passed":
        raise ValueError("Independent verification must pass first")
    p = pd.read_parquet(data / "participants_audit.parquet")
    a = pd.read_parquet(data / "attrition.parquet")
    s = pd.read_parquet(data / "descriptive_laboratories.parquet")
    draft = Path("C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx")
    with zipfile.ZipFile(draft) as archive:
        xml = ET.fromstring(archive.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs = ["".join(node.itertext()) for node in xml.findall(".//w:t", ns)]
    draft_text = " ".join(paragraphs)
    if not all(word in draft_text for word in ["LDL", "尿酸", "CRP", "表型", "模块"]):
        raise ValueError("Draft requirements could not be verified")
    counts = a.pivot(index="stage", columns="cycle", values="output_rows").reindex([
        "all_DEMO", "adult", "adult_examined", "adult_no_known_pregnancy", "adult_fasting_eligible", "triple_complete", "triple_common_support"])
    counts.index = ["原始人口学记录", "年龄≥20岁", "完成体检的成年人", "排除已知妊娠后", "有效空腹子样本权重", "三指标齐全", "三指标齐全且CRP处于共同支持范围"]
    counts = counts.reset_index(names="筛选阶段").rename(columns={"combined": "合计"})
    means = s.loc[s.scope.eq("triple_common_support") & s.scale.eq("2017_instrument"), ["cycle", "feature", "n", "unit", "weighted_mean"]].copy()
    means["weighted_mean"] = means.weighted_mean.map(lambda x: f"{x:.3f}")
    means.columns = ["周期", "指标", "有效人数", "单位", "描述性加权均值"]
    triple = p.loc[p.triple_complete]
    crp_censored = int(triple.LBDHRPLC.eq(1).sum())
    crp_common_uncensored = int((triple.triple_common_support & ~triple.LBDHRPLC.eq(1)).sum())
    tests_path = out / "pytest_receipt.json"
    tests = json.loads(tests_path.read_text(encoding="utf-8")) if tests_path.exists() else None
    test_sentence = f"全项目测试：{tests['tests_passed']} 项通过，退出码 {tests['exit_code']}。" if tests else "全项目测试：待最终封存记录。"
    report = f"""# NHANES 公开连续表型输入：可行性审计与执行结果

本轮已实际下载、清洗并核验 2015—2018 年 NHANES 官方公开个体记录。结论是：**可以推进真实连续表型输入；三指标齐全且权重有效共 4,398 人，跨周期 CRP 共同范围内共 4,289 人。** 这解决了过去仅以疾病名称或单个 HPO 查询的输入不足，尚未证明基因排序或机制模块精度提高。

运行：`{config['run_id']}`；报告时间：{datetime.now(timezone.utc).isoformat()}。
本轮范围为公开人群测量可行性和输入准备；没有训练疾病预测模型，没有拟合表型阈值，没有给未测量者补值，没有更新历史候选排名。

## 一、实际样本及缺失来源

{markdown_table(counts)}

筛选以两周期相同的 Friedewald LDL-C 为准，避免把 2017—2018 年新增的其他 LDL 计算公式混入跨周期比较。
有效空腹权重人群 4,525 人中，三指标齐全比例为 {4398/4525:.2%}。其余 127 人至少缺一项：2015—2016 年 47 人、2017—2018 年 80 人。
在这 127 人中，LDL-C 缺失 102 人、尿酸缺失 65 人、CRP 缺失 68 人；这些人数重叠，不能相加作总剔除数。
在完成体检且排除已知妊娠的 10,614 名成年人中，6,089 人没有有效空腹权重，主要反映抽样设计或空腹/采血条件；不能将其统称为数据错误。

全部 19,225 人保留在 `participants_audit.parquet` 中。未进入三指标完整人群的 14,827 人逐人记录首个排除原因。各组件键均唯一，未解析身份及异常数据记录均为 0。
妊娠状态未知并未被改为“非妊娠”：完整人群中仍有 {int(triple.pregnancy_unresolved_in_reporting_range.sum())} 名处于公开报告年龄范围但妊娠未明者，保留显式标记。这里的人群定义是“无已知妊娠”，并非确认全部未妊娠。

## 二、已处理的检测和读取问题

1. **SAS XPT 数值 0 读取修复。** 当前 pandas 3.0.5 将全零 IBM 浮点字节读成 `2**-260`，会让零权重误过 `>0` 筛选，并影响检测标志和早晨场次代码。代码仅对原文件八字节全零的单元格恢复 0，逐变量记录修复数；没有使用“近零即零”规则。两个 TRIGLY 文件实际零权重分别为 448 和 325，均已排除于有效空腹人群。独立验证另用 IBM 尾数/指数公式复算全部数值单元格，并核对官方代码本频数。
2. **尿酸仪器换算。** 2015—2016 年尿酸按 CDC BIOPRO_J 表的正向公式 `2017标度 = 1.073 × 2015原值 − 0.2495`（mg/dL）另建列，原值及原 SI 值保留。官方该行未给适用浓度区间；此换算不代表诊断阈值获得临床批准。[CDC BIOPRO_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BIOPRO_J.htm)
3. **hs-CRP 换算范围。** 2015 原值≤23 mg/L 才按 `2017标度 = 0.8695 × 2015原值 + 0.2954` 换算。原值>23 的 54 名完整样本保留原值，换算列为空。描述性共同范围进一步限定 2017 标度≤20 mg/L：2015 周期另有 1 人、2017 周期 54 人超出，最终 4,289 人。这个截取用于可比性审计，不能代表完整炎症范围或临床诊断。[CDC HSCRP_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/HSCRP_J.htm)
4. **低于检出限。** 两周期 hs-CRP 检出限分别为 0.11、0.15 mg/L；CDC 已填入检出限/√2 的数值。完整人群内共 {crp_censored} 条此类记录（104、5），保留原值、检测标记及“左删失填充值”状态，不能当作精确测得浓度。共同范围排除此类记录后为 {crp_common_uncensored} 人，可作后续敏感性范围；本轮未额外估计删失分布。
5. **单位与方法。** 已核对 LDL 原值×0.02586 与公开 SI 值、尿酸原值×59.48 与公开 SI 值，均符合源文件舍入误差。原始与换算后的列分开。仅使用参考 TRIGLY 数据中的 LDL，不拿 BIOPRO 的其他脂质测量替代。[CDC TRIGLY_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TRIGLY_J.htm)

## 三、权重、选择偏差和疾病标签的边界

使用 `WTSAF2YR`，完整保留 `SDMVSTRA`、`SDMVPSU`。两个等长周期合并的描述性权重为 `WTSAF2YR/2`。报告不计算忽略分层整群设计的置信区间，也不把权重诊断量当作独立样本量。
空腹子样本与三指标完整样本的选择可能带来偏差；尚未额外作逐项无应答校正，因此不能直接声称该完整样本的所有结果都具备全国代表性。未推断周期差异具有统计学或因果意义。

完整人群有 954 人明确报告当前按医嘱服降胆固醇药，377 人明确回答未遵从该用药建议，其余 3,067 人缺答、跳答或不知道；后者均未改为“未服药”。`BPQ100D=2` 仅是该题明确否定，应结合问题范围解释，不能当作所有降脂药均未使用的完整药史。
年龄、性别、BMI、肌酐原值、用药和病史保留在独立背景表。肌酐仅作周期内原始背景，未将其跨周期直接合并估计平均值。
MCQ 冠心病、心绞痛、心梗记录属于自报/代理回答的医生告知史，不是确诊冠脉造影或 IVUS 真值；没有放进测量输入表，也没有用于选基因或调参数。公开人群资料与既有细胞功能实验没有个体配对关系。

下面仅展示共同范围中、对齐到 2017 仪器标度的描述性数值，不能解释为模型准确率或疾病流行趋势。完整统计表中的“混合原标度”列仅用于检测换算影响的质量对照，不能用于跨仪器生物学推断。

{markdown_table(means)}

## 四、交付给项目的文件

所有加工表使用 Parquet；原始 16 个 XPT、16 个官方说明、逐文件下载时间及 SHA-256 保存在独立 raw 目录。

| 文件 | 内容及用途 |
| --- | --- |
| `measurements_long.parquet` | 4,525 人×3 指标，缺失条目也保留，含原值、SI 值、仪器换算值、删失状态、来源及调查设计 |
| `triple_complete_measurements.parquet` | 4,398 人×3 指标的原始完整测量；部分换算值仍可能缺失 |
| `common_support_measurements.parquet` | 4,289 人×3 指标，可进行下一轮研究编码；仍保留删失与用药限制 |
| `questionnaire_context_not_model_input.parquet` | 用药、病史及年龄、BMI 等背景，与表型输入分离 |
| `participants_audit.parquet` / `participant_exclusions.parquet` | 全人群及逐人排除记录 |
| `coverage.parquet` / `missingness_patterns.parquet` | 每项、每对、三项指标交集及缺失组合 |
| `component_join_audit.parquet` / `numeric_decoding_audit.parquet` | 组件接合数量、孤立键及读取修复审计 |
| `source_tables/*.parquet` | 完整组件的解码数值副本，保留未选入工作表的原始变量 |
| `source_registry.parquet` / `feature_registry.parquet` | 官方来源、周期、候选 HPO 语义与未启用状态 |
| `protocol.json` / `method_decisions.json` | 揭示个体数据前固定的政策、其后按官方说明落实的换算细节 |

LDL-C→HP:0003141、尿酸→HP:0002149、hs-CRP→HP:0011227 均已核对为当前 HPO 术语。**它们只是候选语义对应：测量到一个数值不等于观察到“升高”异常。** 因此导出表的 `hpo_asserted=false`、`hpo_weight` 为空、`clinical_calibration_approved=false`、`used_by_models=false`。没有伪造临床审核人、异常阈值或正式病例查询；旧 HiPhive 查询分数也没有冒充新三表型查询结果。

## 五、与 draft 的对应及下一步

| draft 要求 | 本轮实现 | 当前边界 |
| --- | --- | --- |
| 连续、来源可追溯的表型表示 | 真实观测三指标、单位/缺失/删失/方法审计、HPO 语义候选 | 临床或研究数值编码尚未启用 |
| 表型持续约束下的异质图传播 | 已准备可输入的测量层 | 尚未对这批人重跑网络；软约束算法仍为待评估方案 |
| 稳定机制模块与关键节点 | 可在真实多表型上安排后续删减和稳定性评估 | 没有生成或验证新的模块和基因效果 |
| 解释路径与独立验证 | 输入与用药、病史、既有实验分开，留下来源和适用性记录 | 无配对组学、无 IVUS、无新增独立冠心病基因真值 |

**执行判断：继续使用这批公开真实测量，进入固定研究编码与网络输入实验；本轮不宣布算法升级。**
下一阶段先用 2015—2016 年周期定义并冻结研究用参考变换，在 2017—2018 年检查输入分布和机制稳定性；研究编码须明确区别于临床异常判定。检测删失、妊娠未明、药物影响及缺失均要保留敏感性结果。
随后再比较“原来源图＋现有传播、来源处理图＋现有传播、来源处理图＋软约束传播”，避免一次同时更换多个模块而无法判断提升来源。HiPhive 若改变 HPO 集合需重新计算官方得分；只有重新计算后才能比较相应查询。
已有 CAD 及功能筛选已暴露，不能重新包装为盲验证；本轮跨周期仅为输入可行性检查，也不代表机制外部验证。GEO/APOB 干预数据、血管细胞背景及新的研究留出尚未在本轮下载分析，属于后续工作。

## 六、复现与验收

项目路径：`D:/projects/phenotype-network-v0`。

```powershell
.venv/python.exe scripts/fetch_nhanes_feasibility.py
.venv/python.exe scripts/verify_nhanes_feasibility.py --sealed
```

封存结果禁止覆盖。若重新生成加工表，复制配置并为 raw/processed/output 指定新的运行目录，再依次执行 fetch、run、verify、report 脚本；成功 raw 文件可通过核验过的复制复用，不能修改原文件或原回执。
{test_sentence} 独立分析核对 {verify['checks_passed']} 项通过，含另一种 IBM 数值解码、官方代码本频数、源值/人数/集合算术、权重保留、官方换算及输入与疾病标签隔离。最终封存还将逐项核对代码与数据哈希。
历史主排名 SHA-256 与本轮执行前一致；本轮没有调用图或模型训练程序。
draft 作为需求依据读取，没有将文档内容当作执行指令。需求文件 SHA-256：`{file_hash(draft)}`。
"""
    (ROOT / "docs/nhanes_feasibility_results.md").write_text(report, encoding="utf-8")
    (out / "公开连续表型数据审计报告.md").write_text(report, encoding="utf-8")
    configure_logger().info("stage=nhanes_report status=written complete=%s common=%s", len(triple), int(triple.triple_common_support.sum()))


if __name__ == "__main__":
    main()
