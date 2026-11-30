# 公开数据优化执行结果

运行：`data_opt_20261116_v1`。D0—D6数据准备与资格审核完成；本轮没有新排名实验，也没有更改默认模型。

## 实际新增与整理

- CCLE两细胞系映射覆盖：{'CCLE:HepG2': 18478, 'CCLE:HuH-7': 18478}。这表示表达参照可用，不表示功能阳性。
- 原代肝脏处理表达：20,007个原始基因行，4,693个肝细胞/巨噬细胞，24个样本—细胞亚型背景；保留5个患者样本标签。
- 样本元数据明确表达为scran归一化后的log2CPM；只汇总处理尺度均值和检出描述，没有生成伪原始计数。
- 保留全部35个肝细胞靶基因，22个可评价；5项研究、13条件、111,530条功能事实保持完整。
- 当前296个脂质模块基因：直接RNA靶基因覆盖仍为4，背景表达新增不增加直接干预数。

## 仍未解决的缺口

- LDLR区域实际完成878个常见非回文SNP的唯一坐标/等位基因匹配；其中878个通过独立GRCh38参考碱基核对。
- 共定位未计算：GTEx祖源与效应字段资格、单信号假设或相容LD/多信号输入尚不足。不能由变异重叠替代PP4。
- 复核3篇功能候选，没有新增合格的完整基因受测总体。HuH7 RNAi研究仍需取得全筛选补充资料；变异筛选和化合物筛选保留各自证据角色。
- 未取得可证明可靠增量且去重合格的人类互作子集；此次新增分子边为0，没有全库抓取。

## 组织复核与项目范围

- GSE100927：104个样本（按血管部位分开），固定模块资格与描述统计见Parquet；病例与供者对照混杂未解决，不报告临床准确率。
- 保留内皮、斑块、巨噬及平滑肌来源角色；尿酸和CRP完成性状分离，匹配分子/功能终点的缺口保留。
- 新增独立功能验证0，完整因果链0，新增同人三化验/RNA/IVUS队列0。

## 效果与验收

本轮验收的是数据可用性和语义，不将其冒充预测效果提升。历史C0在19,314个实测基因/75命中上的AP仍为0.01338477；Top10/20/100/500为2/2/3/9，Recall@500为0.1200。
全套测试：1316 passed, 1 warning in 88.71s (0:01:28)。流式读取阶段记录峰值RSS约306.9 MiB，此值不包含所有后续汇总/测试阶段。

下一项效果实验应单独冻结输入通道和适配方法，固定原算法、超参数和完整受测总体后逐通道比较；本轮表达表尚未接入传播。

## 复现与文件

```powershell
python scripts/run_cardio_data_optimization.py
python scripts/run_cardio_data_optimization.py --stage verify
```

同一命令支持中断恢复；封存后只读核验。服务器复制代码、配置和completion_manifest.json中全部相对路径输入/输出；不要只复制报告。
处理表位于`data/processed/cardio_data_optimization/data_opt_20261116_v1/`。重点查看`coverage_before_after.parquet`、`identifier_audit.parquet`、`program_function_links.parquet`、`variant_alignment_audit.parquet`及`quality_checks.parquet`。

跨平台HepG2秩一致性（描述性）：

 context_a      context_b  common_genes  spearman_r  same_platform  same_condition                                   inference
CCLE:HepG2 HepG2_CTRL:SER          7574    0.553711          False           False descriptive_cross_platform_rank_concordance
CCLE:HepG2  HepG2_CTRL:SS          7685    0.572578          False           False descriptive_cross_platform_rank_concordance
