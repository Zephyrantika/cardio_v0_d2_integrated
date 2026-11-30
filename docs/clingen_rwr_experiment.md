# ClinGen 固定 RWR 匹配对照

## 目的与范围

验证 `clingen_only_20261020_final` 审计通过的 ClinGen 增量能否改善排名，
不替换传播算法，不重新调参，不导入 GenCC、Orphadata 或 G2P。
本实验不改变默认图、默认系统来源或既有结果。

实验编号：`clingen_rwr_20261020`。绝对指标、逐折指标和配对区间见
`outputs/clingen_rwr/clingen_rwr_20261020/comparison.md`，结构化版本为同目录
`comparison.json`。结论汇总见 [实测结果](clingen_rwr_results.md)。

## 两个实验组

- `matched_control`：冻结全疾病扩充实验的允许疾病集合，重新应用与增强组
  **完全相同的正父断言门控**，去除缺失、负断言或冲突的表型证据。
- `plus_clingen`：在上述对照上加入经父审计允许、原背景不存在且具有同身份
  正 HPO 的 DG；只增加必要的新疾病范围。不重复计入已有 DG 的来源票数。

历史扩充 RWR 的正负冲突过滤不同，MRR `0.067728145` 只可作历史参考，
不是本轮直接因果对照。两组均沿用 V0 的频率×训练 IC、疾病内分母、
`log1p`、分位数截断与归一化；新增 DG 可改变既有边权，不能理解成只追加边。
不把上下位疾病当等价，不将子病种全部 HPO 复制给上位疾病的全部基因。

## 固定与隔离

固定原有 451 疾病、16,606 候选、五折、训练 IC、查询表型、关系预算、
HPO/PPI/Reactome 与历史验证 alpha：`0.2, 0.1, 0.1, 0.2, 0.1`。
RWR 容差 `1e-10`、最多 `500` 步，无测试成绩驱动的参数选择。

留出疾病、等价身份、家族/后代及祖先禁用规则复用已核验的父审计和 embargo。
保留原始源行、assertion keys、同源族、MOI、分类及其冻结上游文件指纹。
写出允许来源、范围排除、候选外基因及逐折输入/输出/删除计数。
所有实验组预测完成并通过校验后，才打开完整评估标签计算成绩；
外部验证集不读取、不参与图构建。

## 复现与断点

在仓库根目录使用 Python 3.11 和已有依赖环境：

```powershell
.\.venv\python.exe -B scripts/run_clingen_rwr_experiment.py --run-id NEW_RUN_ID --stage prepare
.\.venv\python.exe -B scripts/run_clingen_rwr_experiment.py --run-id NEW_RUN_ID --stage run
.\.venv\python.exe -B scripts/run_clingen_rwr_experiment.py --run-id NEW_RUN_ID --stage report
.\.venv\python.exe -B scripts/run_clingen_rwr_experiment.py --run-id NEW_RUN_ID --stage verify
```

`run --fold 2` 可单独执行一折；完整预测有校验后才跳过。
残缺图/预测目录拒绝覆盖，需要新 run ID；`prepare`、`report` 不覆盖。
代码、输入和科学设置在准备时冻结，改动后不能续算旧 run。
Linux 将解释器换为 `.venv/bin/python`；数据根目录通过既有
`PHENOTYPE_NETWORK_*_DIR` 环境变量重定位。指纹不依赖 Windows 绝对路径。
迁移时必须一并携带所需冻结 raw/interim/processed/folds 和实验 graph/output；
这些大文件默认被 Git 忽略，仅 clone 代码不能复现实测结果。

## 评价与边界

输出疾病宏平均 MRR、Hit@10/20、Recall@10/20/500、首个阳性基因排名中位数，
以及逐病、逐阳性关系和覆盖审计。Recall 分母包含候选外的全部参考阳性；
排名中位数只在有候选阳性的疾病中定义，并报告其数量。

配对不确定性采用固定 seed、2,000 次原始疾病家族 cluster bootstrap。
MONDO 多继承造成的生物学重叠未被这一聚类完全消除，区间仅作探索。
这些反复使用的开发折不是未触碰最终留出；新数据库也不自动等于独立证据。
不将疾病派生边称为直接实验表型–基因证据或因果验证。
