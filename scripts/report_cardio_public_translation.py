"""Write a source-grounded Chinese project report and explicit algorithm decision."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from cardio_mechanism_system.io import write_json
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'));out,data=ROOT/c['output'],ROOT/c['processed']
    if (out/'completion_manifest.json').exists():raise ValueError('Completed report immutable')
    functional=json.loads((out/'functional_evaluation.json').read_text(encoding='utf-8'))
    public=json.loads((out/'public_gateway_validation.json').read_text(encoding='utf-8'))
    independent=json.loads((out/'independent_verification.json').read_text(encoding='utf-8'))
    tests=pd.read_parquet(data/'external_tests.parquet');best=tests.loc[tests.q_joint.notna()].sort_values('q_joint').iloc[0]
    pytest=json.loads((out/'pytest_receipt.json').read_text(encoding='utf-8'))
    algorithm={'default_replaced':False,'clinical_prediction_proven':False,'new_supervised_learner_fitted':False,
        'retained':['official_HiPhive','PoPS_equal_RRF_k60_research_ranking','clamped_harmonic_diffusion','weighted_Leiden_with_existing_stability_gates'],
        'reason':'new_external_cellular_checks_do_not_establish_ranking_or_M006_improvement',
        'replacement_gate':'separate_same_endpoint_training_selection_and_study_holdout_plus_structural_source_checks',
        'future_algorithm_order':['source_coverage_and_identifier_repair_before_new_model','if_study_isolated_training_exists_compare_regularized_linear_or_rank_fusion_before_GNN_MAML'],
        'new_defaults_from_current_test_outcomes':False}
    write_json(out/'algorithm_decision.json',algorithm)
    rows=[
        '# 公开数据验证、项目效果与私有数据入口：完整交付',
        '', '本轮运行：public_translation_20261027_v1；基于2026年10月27日本地公开数据和已冻结预测。原draft未修改，文档仅作研究需求。',
        '', '## 当前最重要的结论', '',
        '本轮完成两项新公开功能研究的获取/复核、全量公共输入复算、可运行私有数据入口、独立统计复核与封存。工程流程有实质进展；尚未证明候选排序精度或临床效果提升。不能把“测试通过”写成“模型准确率高”。',
        '', '旧开发结果中的脂质M006（33基因、26稳定核心，LDL-rich三个命中，联合98项q≈0.006914）仍是待验证假设。此次没有获得支持它的新增整体富集证据；也不能用覆盖不足或异细胞阴性结果推翻其在所有背景中的作用。',
        '', '## 项目架构与算法', '',
        '| 模块 | 当前算法/产物 | 此次变化 |', '| --- | --- | --- |',
        '| 数据和身份 | NCBI/HPO/MONDO/Reactome规范化、来源台账、排除审计 | 新增两研究逐行结果与源文件回执 |',
        '| 连续表型 | 冻结NHANES加权CDF研究编码，三个指标 | 新增公共/私有统一队列入口；复用已有多表型实验 |',
        '| 候选基因排序 | 官方HiPhive；PoPS；研究版本等权RRF(k=60) | 五种冻结排序接受新检查；未自动换默认 |',
        '| 持续约束传播 | clamped harmonic diffusion | 私有接口可调用实际图推断 |',
        '| 机制模块 | weighted Leiden及原稳定性门槛 | 新访视模块显式标记未做稳定性验收 |',
        '| 解释和评价 | 节点贡献、实际图路径、来源敏感性、功能验证 | 新接口输出真实路径；临床结局独立登记 |',
        '', '## 新公开验证实际做了什么', '',
        '1. Hamilton 2023（PMID37228746，Cell Genomics）：取得Table S2原始XLSX。纳入文库1（LDL-GWAS邻近基因）和文库3（转录因子）各SER/SS、两种FACS分箱，共八条件终点。它们属于同一研究，不能计成八个独立研究。文库2/4按既有筛选结果挑选，尤其文库4使用此前已暴露Huh7筛选基因，故排除主评价。',
        '2. Kraehling 2016（PMID27869117，Nature Communications）：取得Supplementary Data 1完整18,119行来源，映射/有效读数后17,720基因。使用三个robust-z均值作连续检验；正文和方法阈值方向矛盾，不自创二分类命中规则。这是内皮细胞摄取/转胞背景，不能替代肝细胞清除验证。',
        '3. Lucero 2022（PMID34902367，JLR）：方法可读取，完整原始基因结果表在有限公开获取中未成功取得；记录404、403与180秒传输超时，未拿前40基因或复筛名单冒充完整总体。已有两项可用研究，结束有限搜索。',
        '', '预测与模块成员先冻结；按方法冻结评价，再读取结果表。附件表头发现只提供min-FDR而非逐方向FDR，另留表头澄清，采用作者min-FDR<0.1并按LFC符号分层；两种分箱全部报告，不选择效果更好的分箱。阅读过摘要/主文和旧开发结果，本轮不是预注册或完全盲验证。',
        '', '## 得到什么结果', '',
        f'- 共{functional["endpoints"]}个条件/细胞终点，194条预设记录；其中{functional["performed_tests"]}项可检验，16条M006无测量覆盖不检验。可检验项一起BH校正，q<0.05为{functional["significant_tests_joint_q_lt_005"]}项。',
        f'- 新结果中最小联合q≈{best.q_joint:.4f}，不能据此宣称五种排序中有一种已经胜出；本轮也未进行研究级优越性检验。',
        '- M006在Hamilton文库1只测到4/33成员，文库3无成员；四个可测成员在各条件没有作者定义的显著命中。原来三个开发命中未在这些合格文库中得到直接同端点复验。不能把29个未测成员当阴性。',
        '- 内皮筛选覆盖M006全部33成员。模块朝敲低降低摄取方向：名义p≈0.4859、联合q≈0.7932，无整体富集；其他方向同样不显著。旧VMA12名称在这份表为TMEM199，按NCBI147007追踪，ATP6V1H为51606、WDR7为23335。',
        '- M006原证据对MONDO:0014789来源仍敏感；移除来源后支持下降52.61%这一历史诊断仍保留。来源集中不是自动判假，也不是因果验证。',
        '', '## 公共连续输入与私有接口完成情况', '',
        f'- 全部{public["public_participants"]:,}名NHANES参与者、{public["input_rows"]:,}行测量走统一入口；三个特征逐人最大误差均为0，{public["network_evaluable_episodes"]:,}人可生成研究信号，687人没有阳性参考偏离。未拟合新参考分布，未插补缺失。',
        '- 三个已冻结代表输入真正进入87,664节点图推断，全部65,692候选基因的排序和得分与先前输出一致；新增入口没有改变科学结果。',
        '- 实现脱敏患者/中心/访视键、明确单位、时区、索引时刻、采样时间、最近有效测量选择、并列重复拒绝、平台可比性审核、每行审计、缺失不补零。',
        '- 实现患者哈希划分、按时间留出（跨界同人排除）和指定中心留出；分组登记不等于已经训练或完成临床验证。结局表独立，严格未来结局登记；同次IVUS横断面关联需新协议。',
        '- 临床校准模板和新实验室可比性模板均默认禁用。实验室可比性通过后可产生研究输入，不等于临床HPO诊断或批准阈值。私有数据不上传、不进入公开压缩包。',
        '- 新HPO集需真实调用官方HiPhive，接口不会把旧查询分数复制给新患者。当前新入口运行机制分支，不输出融合临床疾病概率。',
        '', '## 目前主要问题', '',
        '1. 覆盖不足：直接HPO支持仍约7.85%的候选基因；新肝细胞合格筛选对M006的覆盖也低。复杂学习器不能补出未测基因的真值。',
        '2. 功能终点与目标疾病有距离：摄取、细胞适应性、Lpa、内皮转胞都不等同CAD或IVUS。不同细胞/终点不能合并成临床准确率。',
        '3. 来源独立性不完全：三个新论文PMID在当前表型参考台账中均无直接相同引用，但疾病-基因关系缺原研究元数据，HiPhive预训练也不透明，故不宣称已完全排除共享知识。',
        '4. 单指标幅度被归一化消除；现有连续输入主要改变三指标相对权重。不能称为已完成绝对严重度或非线性协同建模。',
        '5. 标识/测量可比性仍是实际瓶颈：公开Excel有数字化损坏的符号；只用可靠官方符号/唯一别名/明确Entrez字段，歧义、冲突和重复均审计排除。统计总体为可用且可映射实测基因，有选择偏倚。',
        '6. 无患者、IVUS或前瞻性临床结局，不能算临床AUC、诊断灵敏度、患者获益或因果机制。',
        '', '## 与draft的对应关系', '',
        '| draft要求 | 已完成支持 | 仍不能宣称 |', '| --- | --- | --- |',
        '| LDL-C/尿酸/hsCRP结构化、连续输入 | 既有公开多表型实验+新队列入口，量纲/缺失审计 | 临床阈值与绝对严重度校准完成 |',
        '| 表型持续约束异质传播 | 固定边界在每次迭代生效，实际推断复核 | 已解决所有表型-机制语义问题 |',
        '| 稳定模块及贡献/路径 | 历史模块、核心和节点贡献保留；新接口给实际路径 | 新访视模块已通过稳定性/生物学验证 |',
        '| 功能外部验证 | 新两研究、九条件终点、完整来源和实测总体 | 真正临床独立验证或排序提升 |',
        '| IVUS/风险 | 已实现独立结局表、时间/患者/中心契约 | 已有IVUS预测或临床有效性 |',
        '', '## 后续持续推进与算法替换的完整规则', '',
        '本轮从T0到T5一次交付，不再逐阶段索要“继续”。完成后相同总入口只读校验；中断则按阶段回执续跑。不存在自动后台定时训练，也不会反复对同批阴性结果调参。',
        '', '下一轮优先级：先取得完整同端点且研究来源可隔离的肝细胞LDL数据，或可靠来源级疾病-基因证据；固定新训练/选择/留出分工，再评价是否修复权重/换排序器。若形成足够同端点研究，先比较正则化线性融合或受约束秩融合，再考虑图学习；新模型必须在另一研究主指标改善且稳定性不降后才有升级依据。当前数据不支持直接上MAML/GNN并承诺提升。',
        '', '如获得私有数据，先按docs/cardio_cohort_gateway.md本地预检与实验室适用性审核，再登记索引时间、患者/中心划分和结局，最后在单独冻结协议下开展临床校准/IVUS验证。只需一次交付数据契约和本地路径，不需要重写整套机制系统。',
        '', '## 运行与验证', '',
        '总入口：`.venv/python.exe scripts/run_cardio_public_translation.py`；独立只读复核：`.venv/python.exe scripts/verify_cardio_public_translation.py --read-only`。',
        f'本轮全项目pytest：{pytest["tests_passed"]}项通过。独立复核在封存前完成{independent["checks_passed"]}项检查，重读两份原始XLSX，以Fisher、显式U统计量近似及SciPy BH复算，另核对公共信号、真实图排序和固定边界。软件检查数量不是生物学样本量。',
        '', '## 给老师的简短汇报口径', '',
        '“这一轮把项目从可运行的研究原型推进到可复算、可接入队列数据的完整流程。基于两项新增公开功能研究完成固定候选与五种排序复核，没有发现经多重校正的提升，因此保留算法、明确M006仍待验证。同时完成4,289人的输入复现和私有数据适配入口，后续有数据可直接进入独立临床研究。当前成果主要是流程与证据质量提升，尚不能宣称临床精度提高。”',
        '', '来源与证据：原始XLSX/方法XML及下载回执位于本轮data/raw；逐行映射、测量总体、全部统计和模块成员读数位于data/processed；final_source_audit.json记录访问失败及最终资格，source_lineage_audit.json记录来源局限。',
        '', '公开论文：[Hamilton 2023](https://doi.org/10.1016/j.xgen.2023.100304)、[Kraehling 2016](https://doi.org/10.1038/ncomms13516)、[Lucero 2022](https://doi.org/10.1016/j.jlr.2021.100160)。']
    text='\n'.join(rows)+'\n';(out/'完整方案与执行结果.md').write_text(text,encoding='utf-8')
    (ROOT/'docs/cardio_public_translation_results.md').write_text(text,encoding='utf-8')

if __name__=='__main__':main()
