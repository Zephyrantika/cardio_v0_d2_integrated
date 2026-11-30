# 全疾病背景扩充实验

## 目的与范围

检验 V0 的 HPO–基因连接过少是否限制排序效果。保留 451 个心血管疾病作为评价查询，
不扩大候选基因集合，不引入深度学习、不改动 RWR 算法。扩充的是背景知识，不是患者样本。
原始 V0 与新版 Cardio Mechanism System 的候选集合不同，本实验不能混用两者的成绩。

## 数据处理

使用本地冻结的 `phenotype.hpoa`、`genes_to_disease.txt` 和 MONDO OBO：

1. 显式标识符、alternate ID 或 xref 唯一映射到 MONDO；ORPHA 统一为 ORPHANET。
   仅接受唯一有效终点的 MONDO 废弃词替换；多义或未映射记录不入图。
2. HPO ID 使用已有的废弃词替换表；基因保持 NCBI Gene ID。
3. 否定表型、零频率、非法频率、错误行和精确重复写入审计表。
   缺失频率沿用 V0 的 0.5 缺省值。
4. 保留来源行号、原始标识符、来源数据库、参考文献和关联来源。
5. 按每折允许的疾病集合聚合 HPO–基因边，使用原 V0 权重公式：
   `frequency × IC / (疾病的表型数 × 已知基因数)`，
   然后 `log1p`、99% 分位截断与归一化。不将未标注基因视为确认阴性。

没有读取 GWAS/GTEx/GO 等外部验证文件，也没有覆盖 `data/raw`。

## 泄漏控制与公平对照

MONDO 是多父节点本体。原 V0 为每种疾病只选择一个家族锚点，因此“锚点 ID 不相同”
不能保证疾病在其他祖先分支中没有重叠。本实验同时生成三个结果：

| 组别 | 图中疾病来源 | 用途 |
|---|---|---|
| historical_v0 | 历史原图与历史排名 | 描述性参考 |
| strict_control | 排除多重家族重叠后的心血管训练疾病 | 主要未扩充对照 |
| expanded | 相同严格训练疾病 + 允许的其他疾病 | 检验扩充贡献 |

排除验证/测试疾病、它们的全部已记录家族锚点候选、这些锚点和疾病的后代，
以及留出疾病的祖先。同一 MONDO 的不同来源 ID 因此也被一并排除。
部分原训练疾病会被保守规则排除，具体 ID 记录于每折 QC。
规则不能识别本体尚未登记的所有生物学等价关系，这是剩余限制。

两组新实验共用严格心血管训练集计算的 IC、查询种子、候选集合、
STRING/Reactome、关系预算、收敛阈值与最大 500 次迭代。
每折 alpha 冻结为历史验证集所选值，不根据本次测试结果选参数。
这衡量固定传播设置下的数据扩充贡献，不保证是任一组的最优调参成绩。
不会移除其他允许疾病中恰好与测试疾病共享的基因，否则将改变为新基因冷启动任务。

## 运行

从仓库根目录使用项目的 Python 3.11 环境：

```powershell
$env:PYTHONPATH = "src"
.\.venv\python.exe scripts/expand_disease_background.py --stage all
.\.venv\python.exe -m pytest -q
```

可分别执行 `--stage prepare`、`--stage run`、`--stage report`；
`run --fold 0` 可只运行一折。完整比较报告要求五折都完成。
已有完整排名且配置指纹一致时 `run` 会跳过；配置不一致时拒绝复用。
若中途只留下图而未生成排名，检查后用 `--stage run --fold N --overwrite` 重跑该折。
`--overwrite` 只用于独立扩充目录，不用于原始 V0 数据。

Linux/服务器用 `python` 替换环境解释器路径并设置 `PYTHONPATH=src`。
配置继承原目录环境变量，支持 `PHENOTYPE_NETWORK_PROCESSED_DIR`、
`PHENOTYPE_NETWORK_GRAPHS_DIR` 和 `PHENOTYPE_NETWORK_OUTPUTS_DIR`。

## 输出

- `data/processed/background_expansion/`：来源注释、映射、审计、原始文件 SHA256；
  各折包含 embargo、每个来源疾病的取舍、允许的疾病、IC 与两组边。
- `data/graphs/background_expansion/`：两组各五折 SciPy 稀疏图及归一化 QC。
- `outputs/background_expansion/`：全候选排名、收敛信息、逐病/逐折指标、
  覆盖率、`comparison.json` 和 `comparison.md`。

比较脚本检查候选全集与排名完整性、两组图的节点一致性、非 HPO–基因关系哈希、
共同 alpha、IC 指纹和所有边的疾病来源。
MRR/Hit/Recall 按疾病宏平均，Recall 分母包含候选集合外的已知阳性。
没有候选阳性的疾病也保留为 MRR=0；排名中位数仅在存在可排名阳性的疾病中计算。

主要推断使用 expanded 对 strict_control 的配对差值，
以原 MONDO 锚点家族做固定 seed 的 2,000 次 bootstrap。
原锚点仍可能生物学重叠、各折训练集也重叠，因此区间仅作探索性不确定性分析，
不是独立重复实验的显著性证明。

扩充有效也不等于临床验证、严格未见基因发现或因果机制已经证实。
本次实测结果见 `docs/background_expansion_results.md`。
