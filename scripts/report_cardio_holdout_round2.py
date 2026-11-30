"""Render the round-two decision from actual frozen-source statistics."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from cardio_mechanism_system.io import write_json
ROOT=Path(__file__).resolve().parents[1]


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_holdout_round2.json').read_text(encoding='utf-8'))
    out,data=[ROOT/c[k] for k in ['output','processed']]
    if (out/'completion_manifest.json').exists():raise ValueError('Completed run is immutable')
    evaluation=json.loads((out/'functional_evaluation.json').read_text(encoding='utf-8'))
    qc=json.loads((out/'assay_qc.json').read_text(encoding='utf-8'))
    verification=json.loads((out/'independent_verification.json').read_text(encoding='utf-8'))
    tests=json.loads((out/'pytest_receipt.json').read_text(encoding='utf-8'))
    training=json.loads((out/'linear_training_receipt.json').read_text(encoding='utf-8'))
    t=pd.read_parquet(data/'external_tests.parquet');weights=pd.read_parquet(data/'legacy_linear_fusion_coefficients.parquet')
    names={'hiphive':'HiPhive','hiphive_pops':'HiPhive+PoPS RRF','lipid_mechanism':'脂质机制传播','mixed_mechanism':'三表型机制传播',
        'pops_cad2022':'PoPS CAD','legacy_linear_fusion':'新增L2融合'}
    binary=t.loc[t.test_type.eq('ranking_binary')&t.direction.eq('KO_decreases_uptake')]
    continuous=t.loc[t.test_type.eq('ranking_continuous')&t.direction.eq('KO_decreases_uptake')]
    table=['| 排序 | Goedeke实测top100命中 | top500命中 | top500富集倍数 | Lucero top100名义p | Lucero top100本轮q |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in names:
        b=binary.loc[binary.method.eq(method)].set_index('k');s=continuous.loc[continuous.method.eq(method)&continuous.k.eq(100)].iloc[0]
        table.append(f'| {names[method]} | {int(b.loc[100,"assay_hits_selected"])} | {int(b.loc[500,"assay_hits_selected"])} | {b.loc[500,"enrichment"]:.2f} | {s.p_nominal:.4f} | {s.q_joint:.4f} |')
    modules=t.loc[t.test_type.str.startswith('module_')]
    module_table=['| 研究/检验 | 方向 | 名义p | 本轮q |','| --- | --- | ---: | ---: |']
    for r in modules.itertuples(index=False):
        module_table.append(f'| {r.endpoint}/{r.test_type} | {r.direction} | {r.p_nominal:.4f} | {r.q_joint:.4f} |')
    source_table=['| 新研究 | 原始行 | 可用唯一实测基因 | 审计排除行 | M006覆盖 |','| --- | ---: | ---: | ---: | ---: |']
    for q in qc:source_table.append(f'| {q["endpoint"]} | {q["input_rows"]:,} | {q["measured_rows"]:,} | {q["excluded_rows"]:,} | {q["measured_module_members"]}/33 |')
    decision={'status':'retain_default;linear_comparator_not_promoted','default_ranking':'official_HiPhive_PoPS_equal_RRF_k60',
        'mechanism':'clamped_harmonic_diffusion','modules':'weighted_Leiden_with_original_stability_gates',
        'reason':'no_joint_corrected_support_for_replacement;linear_primary_top100_no_improvement;top500_below_PoPS_and_lipid_mechanism',
        'linear_model_exists':True,'legacy_training_only':True,'new_outcomes_used_to_fit':False,'new_patient_query_use':False,
        'clinical_accuracy_established':False,'M006_status':'stable_network_hypothesis_not_functionally_replicated_as_whole_module',
        'no_more_search_on_this_cycle':True,'no_GNN_or_MAML_added':True}
    write_json(out/'algorithm_decision.json',decision)
    text=f'''# 第二轮公开数据与算法替换验证：已执行结果

运行：{c['run_id']}；2026-10-27。项目：D:/projects/phenotype-network-v0。仅使用公开数据与明确标记的合成接口记录；原draft未修改。

## 结论

本轮补齐两项全基因组功能研究，并真正训练、冻结和测试了一个轻量L2融合算法。来源覆盖和证据质量有进展；没有得到足以替换默认算法的提升证据。默认保留官方HiPhive+PoPS等权RRF(k=60)，机制主线仍为持续表型约束传播、稳定模块和贡献/路径解释。

{evaluation['performed_tests']}项新增检验经本轮联合BH后q<0.05为{evaluation['significant_joint']}项；最小q={t.q_joint.min():.4f}。精确分数并列的最差界限校正后同样为0项。与上一轮178项合计232项的上下文BH中，新增检验也无显著结果；该上下文只涵盖这两轮，不代表项目全部历史试验。

## 新增数据与质量控制

{chr(10).join(source_table)}

Goedeke2021：通过PubChem AID1671195完整SID清单分五页取回21,690条；HTTP单次请求的10,000上限已用分批POST解决。原始Active=1,504、Inactive=20,183、Probe=3。先移除Probe控制再按基因去重，避免把普通LDLR行误删。严格使用当前NCBI ID并排除符号冲突、歧义和全部重复；2,736行被审计排除，完整背景保留18,954基因。降低摄取方向作者命中308个，随机top100期望约1.625个，top500约8.125个。Inactive是该筛选未命中，不是疾病阴性。

数据库分类与复算“至少两次robust-z越过±2”有209行不同；论文1,491命中与当前数据库1,504条Active也不同。完整差异表已保存，主分析遵守提前固定的数据库分类，没有选择更好看的阈值。连续均值只用于分方向与连续模块评价，不能视为细胞原始图像QC的独立重现。

Lucero2022：从Crossref核验的正确PII解析开放附件，恢复423页PDF中的主表。前416页连续排名1–19,114全部重提取；后续挑选表不入背景。用作者汇总值的负号统一“敲除降低摄取”的方向，未制造二分类阈值。9行不足四条sgRNA、2行guide顺序异常，逐行标记；全部作者均值都能在0.0051舍入范围内与其可用前三列核对。独立引擎发现两个长基因名被默认裁剪，修正提取标志并重跑全表后，可用基因由初评18,950改为最终18,952；这是解析更正，未改模型或统计规则。

Smith2022：下载返回HTTP200，但297字节实际是“非开放附件”XML错误，不是ZIP。完整基因级结果缺失，且主端点LDLR丰度与摄取不同，排除主评价。有限搜索已结束。

## 算法替换实际试验

新模型是固定L2逻辑回归秩融合，使用HiPhive、PoPS CAD、脂质机制支持三项特征。相同分数采用平均并列秩，避免数字基因ID成为伪特征。训练只用旧Emmer实验{training['training_rows']:,}基因、{training['training_positive_genes']}个作者negative-FDR<0.05命中；C=1、类别平衡、随机种子42、无网格搜索。新两研究未进入训练图或拟合输入，预测在完整新结果评价前已冻结。

权重：{'; '.join(str(r.feature)+'='+format(r.coefficient,'.4f') for r in weights.itertuples(index=False))}，截距={training['intercept']:.4f}。PoPS负系数只是旧筛选条件下的条件权重，不代表其对CAD存在反向生物学作用。分数为旧细胞筛选的决策函数，不是患者风险概率。

{chr(10).join(table)}

主检验Goedeke降低摄取top100，新算法仍为2个命中，与默认融合相同；top500为12个，低于PoPS的14和脂质传播的13。Lucero连续top100名义p约0.018，但本轮q约{continuous.loc[continuous.method.eq('legacy_linear_fusion')&continuous.k.eq(100),'q_joint'].iloc[0]:.3f}，不能据此称成功。不同算法相对随机的富集检验不是算法之间优越性检验；本轮没有实施研究级配对优越性或临床准确率比较。

同一基因跨实验出现属于预期；这是跨实验迁移测试，不是未见基因泛化。只有一个旧实验用于训练，75阳性高度不平衡，不能等同已证明少样本学习有效。曾见部分新来源的前列基因和控制，研究不是预注册或完全盲验证。HiPhive预训练/共享知识的来源隔离仍未完全证明；无直接PMID重叠不代表独立。

## M006是否站得住

{chr(10).join(module_table)}

两项新研究均测到33/33成员，所以本轮不能再用“没有测到模块”解释未复现。Goedeke模块降低摄取命中1个，整体未显著；Lucero中模块中位数-0.44，对照约-0.91，未支持模块整体朝更强降低摄取方向富集。相反方向名义p也未通过联合校正。

旧三个开发命中VMA12/TMEM199、ATP6V1H、WDR7在Goedeke均为正向均值，在Lucero为负向读数，不能称跨实验方向一致。不同细胞、RNAi/CRISPR、培养条件和筛选读数可导致差异；这不自动证明这些基因无作用，也不支持把M006写成已确认因果机制。网络扰动稳定性、来源独立性、功能复现是三个不同要求。原MONDO:0014789来源删除后支持下降52.61%的问题仍保留。

## 对照draft后的当前架构

| draft章节 | 现有实现及本轮工作 | 仍需解决 |
| --- | --- | --- |
| 2.1.1 / 3.1.2 表型结构化 | LDL-C/尿酸/hsCRP，HPO映射，冻结NHANES连续研究编码；原4,289人回放证据保留 | 临床尺度校准、绝对幅度、非线性协同没有验证 |
| 2.1.2 / 3.1.3 持续约束与模块收敛 | clamped harmonic diffusion每次迭代维持边界；weighted Leiden及既有扰动验收 | 结构稳定不保证生物学正确，来源集中；脂质以外功能覆盖不足 |
| 2.1.3 关键节点和解释 | 官方HiPhive+PoPS研究排序、模块贡献和真实路径；新增单一线性候选实测比较 | 缺跨实验可靠收益，未证明“真正驱动”或有方向的因果链 |
| 3.1.4 公开外部验证 | 两项新增完整测量背景、研究分离训练/测试、top-k与模块检验 | 测量/映射选择偏倚、知识重叠、细胞到疾病的端点距离；无临床AUC |
| 后续队列/IVUS | 保留本地患者/访视入口、实验室审核、独立结局、患者/时间/中心划分 | 无私有数据；IVUS同次横断面需另立协议，未来结局登记也不代表已验证 |

因此此轮符合draft的“输入—持续约束—稳定模块—关键节点—外部验证”主线。公开细胞功能结果只检验其中一段，不能覆盖冠脉斑块、免疫代谢全部机制或临床获益。

## 为什么暂时效果有限，下一步改什么

1. **跨实验迁移弱于开发结果。** 新两项研究已完整覆盖模块，结果仍不稳定；当前问题已超出单纯“继续补更多行”。优先做固定来源删除/等权敏感性和贡献诊断，检验模块是表型机制还是主导疾病证据的投影。若重新改模块，明确进入新开发轮，不再把本轮作未见测试。
2. **任务端点不一致。** HiPhive的表型关联、PoPS的CAD遗传优先级、细胞LDL摄取和IVUS不是同一目标。先固定一个主端点，按细胞/扰动/培养条件分层；来源谱系不清的研究不称完全独立。
3. **少量阳性不足以保证替换成功。** 单一训练实验的正则化融合在新研究主指标没有提升，继续提高模型复杂度缺证据。保留该模型作为开发对照；新增独立同端点研究到位后才能重新训练/挑选并评测。
4. **三表型还缺广度和幅度验证。** 现有连续输入保留三者相对权重，但L1对单特征消除了幅度；公开功能验证偏脂质。先审计已有尿酸/炎症分支与完整端点可用性，再固定有限数据预算和幅度消融，不无边界找阳性研究。
5. **临床真值空缺。** 当前不能给出患者准确率或斑块预测。私有数据来后按现成契约本地预检、独立冻结结局与划分；公开筛选权重不直接用于临床概率。

详细持续路线、停止条件和复算命令见docs/cardio_holdout_round2_execution.md。本轮已经完整执行；没有留待用户逐条确认的普通阶段，也没有配置后台定时任务。

## 接口、测试和交付

本轮已重新执行scripts/run_cardio_cohort_gateway.py的模板与合成本地输入，实验室可比性默认门槛生效。患者数据没有上传，没有进入ZIP。使用说明在docs/cardio_cohort_gateway.md；新增线性候选不会套用到新患者查询，HiPhive需按真实HPO重新计算。

全项目pytest：**{tests['tests_passed']}项通过**。独立复核封存前**{verification['checks_passed']}项通过**，包括不同PDF引擎重提取、全部原始SID、映射、Fisher/显式U/BH/并列极值和旧训练模型重拟合。两类软件检查不是临床样本量或治疗效果。

本轮总入口：`.venv/python.exe scripts/run_cardio_holdout_round2.py`。独立只读检查：`.venv/python.exe scripts/verify_cardio_holdout_round2.py --read-only`。完成后重复总入口只校验封存，不重跑获取或改数据。公开增量包含新来源、逐行审计、全部结果、脚本、合成模板与清单；需要已有项目及冻结上轮输入，不能脱离历史图谱独立运行。

## 汇报用的一段话

“这一轮补齐两项全基因组公开功能数据，分别得到18,954和18,952个可用基因，两项都完整覆盖原33基因模块。我们用旧实验训练了一个固定正则化融合候选，并在新实验测试；部分连续读数有趋势，但54项检验联合校正后均未显著，主指标也没有改善，因此没有贸然替换默认算法。现在可以更清楚地区分网络稳定与功能复现，下一步针对来源集中、端点差异和三表型输入优化；私有临床数据入口已经保留并复查，当前仍不宣称临床精度提升。”

来源：[Goedeke2021](https://doi.org/10.1038/s41467-021-26787-7)、[PubChem AID1671195](https://pubchem.ncbi.nlm.nih.gov/bioassay/1671195)、[Lucero2022](https://doi.org/10.1016/j.jlr.2021.100160)、[Smith2022](https://doi.org/10.1126/scitransltranslmed.abj8670)。原始文件/获取回执、资格审计与冻结文件可逐项核对。临床draft的SHA256仍为81795a5a1f1941e14063abcd977b417af28ec30431f904446aa9a348c11f79e1。
'''.replace('scitransltranslmed','scitranslmed')
    (out/'完整结果与算法决策.md').write_text(text,encoding='utf-8')
    (ROOT/'docs/cardio_holdout_round2_results.md').write_text(text,encoding='utf-8')


if __name__=='__main__':main()
