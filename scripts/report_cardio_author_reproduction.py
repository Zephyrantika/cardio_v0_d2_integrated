"""Chinese delivery from actual author-reproduction receipts."""
from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_author_reproduction.json').read_text(encoding='utf8'))
    o,p=[ROOT/c[k] for k in ['output','processed']]
    a=json.loads((o/'scientific_audit.json').read_text(encoding='utf8'))
    n=json.loads((o/'named_projection_audit.json').read_text(encoding='utf8'))
    u=json.loads((o/'usage_alignment_audit.json').read_text(encoding='utf8'))
    pc=a['positive_control_MAP2K5_K60_15']
    def number(x):return '不可计算' if x is None else f'{x:.4f}'
    lines=['# 原论文方法重建：完整结果','',
      '本轮已完成有名计数重投影、真正R MAST批次调整、公开效应比较、奇偶lane及空比较，并接回已有模块。结果服务于机制候选的功能复核，不能表述为临床准确率。','',
      f'使用{n["source_cells"]:,}个真实核验细胞、{n["matched_spectrum_genes"]:,}个作者谱基因、60个作者程序。作者multiTarget展开后{n["expanded_analysis_rows"]:,}分析行，仍仅{n["unique_physical_cells"]:,}个物理细胞。合格{a["targets_attempted"]:,}个目标，主分析{a["primary_finite_rows"]:,}/{a["primary_rows"]:,}目标×程序拟合有限。','',
      '| 检查 | 本轮结果 | 含义 |','|---|---:|---|',
      f'| 对官方目标效应的Spearman中位数 | {number(a["published_target_median_spearman"])} | 已暴露的同研究复现 |',
      f'| 奇偶lane目标效应Spearman中位数 | {number(a["odd_even_target_median_spearman"])} | 同研究内部重复性 |',
      f'| 奇偶lane方向一致率中位数 | {number(a["odd_even_target_median_direction_agreement"])} | 单个小效应仍可能不稳定 |',
      f'| 全家族FDR<0.05目标×程序数 | {a["significant_target_program_pairs_experiment_FDR"]:,} | 跨全部主分析检验校正 |',
      f'| 存在显著程序响应的目标数 | {a["targets_with_experiment_FDR_support"]:,} | 包括非单基因目标，接回时另筛 |',
      f'| 非批次程序的显著目标×程序数 | {a["biological_target_program_pairs_FDR"]:,} | 作者表13标记的10个批次程序不作机制支持 |',
      f'| 对照空比较显著程序数 | {a["control_null_significant_programs_FDR"]}/60 | 仅一次固定hash拆分，不能全面校准假阳性 |','',
      f'已知阳性：MAP2K5→K60_15，官方效应{number(pc["author_log2FC"])}，本轮{number(pc["log2FC"])}，全家族FDR {number(pc["experiment_FDR"])}；方向复现：{pc["direction_reproduced"]}。这个例子来自已读论文，不是新发现。','',
      '## 方法与偏差','',
      '按作者CLI的Frobenius loss，以原始计数样本SD缩放、固定官方H，使用等价Gram/Cholesky降维后的SciPy NNLS求解，并逐块检查KKT；没有重新训练/旋转程序或新增正则。作者Python内部函数默认KL，但命令行默认Frobenius，workflow未显式覆盖，本轮依据调用链选择Frobenius。精确原始gene标签全部匹配。','',
      f'预定{u["sample_cells"]}个细胞的公开数字usage候选同位置cos中位数{number(u["median_cosine"])}、最小{number(u["minimum_cosine"])}、最大相对误差{number(u["maximum_relative_L2_error"])}；置换cos中位数{number(u["permuted_median_cosine"])}。预设样本对齐标准通过：{u["sample_numerical_support_for_row_order"]}。正式分析全部使用有名计数重建值；样本匹配不能证明全部公开行身份。','',
      '先每细胞usage和为1，再照源码逐程序跨展开行归一化为百万，log2(x+1)。以R MAST的zlm(~condition+lane)拟合，H为hurdle检验，logFC为效应，二者不混用。合并两类显式对照；总20细胞、3lane，保留所有合格目标细胞，避免每lane5门槛丢样本。作者正则展开逐行保留来源，任何目标内物理细胞不重复；不同展开目标间存在共享细胞，不能视为独立重复。','',
      '## 如何接回draft','',
      f'99个冻结候选模块中，{a["modules_with_measured_gene"]}个含本轮实测目标，{a["modules_with_functional_support"]}个含至少一个全家族FDR支持的单基因目标。已落到模块—NCBI基因—作者程序效应表，并连接节点卡和真实图路径；“作者K60程序”和“斑块K10程序”是不同体系，不按编号强行对应。','',
      '功能支持只说明在该内皮细胞模型中扰动目标改变了某个程序。先前8组HPO针对性q=.8、单HPO线性幅度抵消、缺少私有患者/IVUS及跨环境泛化问题仍在；通过完整机制验收仍为0。HiPhive和表型持续约束传播继续承担原来的候选与路径工作，功能结果不写入训练图，不自动替换默认算法。','',
      '作者表13的10个批次程序保留在60程序拟合与完整FDR家族中，但排除在生物机制支持之外。原作者展开重复记录16,535行已剔除（分母仍按作者完整展开）；具体数量和逐行来源见审计。完整性以实际回执为准。','',
      '下一步优先使用有稳定方向和实测支持的单基因候选，逐一检查其表型针对性与分子路径，缩小可实验验证的候选集。效应不稳定的目标标低可信，不能为了凑阳性继续换模型。公开数据的研究边界保留；私有数据接口仍在docs/cardio_cohort_gateway.md。','',
      f'[完整执行方案]({(ROOT/c["plan"]).as_posix()}) · [全部MAST结果]({(p/"MAST_all_results.parquet").as_posix()}) · [模块功能覆盖]({(p/"module_functional_coverage.parquet").as_posix()}) · [方法比较表]({(o/"method_comparison.csv").as_posix()})','',
      '来源：[原论文](https://www.nature.com/articles/s41586-024-07022-x)、[官方GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210681)、[作者代码](https://github.com/EngreitzLab/cNMF_pipeline)、[MAST](https://bioconductor.org/packages/release/bioc/html/MAST.html)。','']
    (o/'report_zh.md').write_text('\n'.join(lines),encoding='utf8')
    easy=['# 这轮做了什么，结果说明什么','',
      '这轮把之前偏粗的表达打分，换成原论文的60个细胞程序，并用原论文使用的MAST处理批次差异。细胞身份都来自真实计数和guide核对，使用已有公开数据。','',
      f'完成{a["targets_attempted"]:,}个扰动目标的分析；与论文结果的一致性中位数为{number(a["published_target_median_spearman"])}，拆成奇偶批次后的一致性中位数为{number(a["odd_even_target_median_spearman"])}。这些数衡量结果的一致程度，不是百分之多少诊断准确。','',
      f'已知例子MAP2K5的作用方向复现：{pc["direction_reproduced"]}。{a["modules_with_functional_support"]}个候选模块现在能查到至少一个有程序响应的实测基因；但全部机制门槛通过的模块还是0，主要因为前面的表型针对性还没有过关。','',
      '因此，本轮的价值是把“网络里看起来有关”接到“细胞中确实做过扰动”的证据上，并查清哪些结果能重复。不能据此说项目已经具备临床预测能力，也不能把单个基因的功能响应当成整个机制已被证实。','',
      f'[完整报告及比较表]({(o/"report_zh.md").as_posix()})','']
    (o/'summary_easy_zh.md').write_text('\n'.join(easy),encoding='utf8')

if __name__=='__main__':main()
