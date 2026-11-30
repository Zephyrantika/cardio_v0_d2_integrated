# 热核扩散对照实验

本轮只替换传播公式，不改变数据、五折划分、候选全集、IC、关系预算、
PPI 或 Reactome。保留所有旧算法与结果，不自动选择新默认方法。
原因是排序诊断发现纯语义法召回不足，而扩充 RWR 仍有大量前排排序失败。

## 公式与边界

沿用原来的行随机转移矩阵 P、频率×训练 IC 种子列向量 S：

```text
Heat(t) = exp(t × (P.T − I)) × S
        = exp(−t) × Σ[k≥0] t^k/k! × (P.T)^k × S
```

这是连续时间随机游走热核：用 Poisson 长度权重代替 RWR 的几何长度权重。
异质预算导致 P 一般不对称，因此不是偷偷换成对称归一化 Laplacian。
SciPy `expm_multiply` 仅计算稀疏矩阵指数对种子的作用，不生成稠密全图指数；
每批最多 16 查询，并用 `ceil(t)` 个等长、时长不超过 1 的半群步
计算同一个指数，避免本机大块范数估计触发的 BLAS DLL 异常；
不是改换传播公式或依赖安装。保存质量误差、最小值和浮点负值裁剪数，
不通过重新归一化掩盖失败，也不把指数计算称为 RWR 迭代收敛。

## 预先固定的评价

- 扩充实验相同的 451 疾病、16,606 候选和疾病 embargo。
- 每折只在验证集搜索 `t ∈ {1,2,4,8,16}`，按疾病宏平均 MRR 选择；
  精确并列取较小参数。选定后才生成该折测试预测。
- 同时新增 `validation_rwr`：同图验证集搜索
  `alpha ∈ {0.1,0.2,0.3,0.5,0.7}`，相同选择准则。
  另保留历史验证 alpha 冻结的 `expanded_rwr`，避免混淆重新调参收益。
- 参数选择按 Parquet disease filter 只读取当前验证标签；
  全部测试预测完成后才读取完整参考标签进行报告。
- 输出 MRR、Hit/Recall@10/20/100/500/1000、首阳性排名中位数和逐阳性排名。
  候选外阳性保留在 Recall 分母，无候选阳性疾病记零。
- 家族聚类配对 bootstrap：seed=42，2,000 次，同时比较冻结及重选参 RWR。
  原家族存在生物学重叠，队列多次被观察，区间只能用于探索性描述。
  不根据本轮测试成绩重设网格或宣布默认替换；确认仍需新冻结留出集。

查询重复 HPO 取最大频率，每条被移除的原始行进入审计表。
保留零频率及原 RWR 的全零权重均匀回退，以确保种子语义一致；
非法频率/未知 HPO 直接停止，不静默删除。
注释贡献疾病必须属于允许背景且不在验证、测试或 embargo 内。

## 运行与迁移

无需新增安装、下载或 GPU。使用现有 Python 3.11 环境：

```powershell
$env:PYTHONPATH = "src"
.\.venv\python.exe scripts/run_heat_kernel_experiment.py --run-id heat_001
.\.venv\python.exe scripts/verify_heat_kernel_experiment.py --run-id heat_001
.\.venv\python.exe -m pytest -q
```

Linux 使用 `PYTHONPATH=src python scripts/run_heat_kernel_experiment.py --run-id heat_001`。
配置为 `configs/heat_kernel_experiment.yaml`，支持现有数据/输出路径环境变量。
迁移代码与冻结扩充数据、图和对照排名；不要复制 Windows 虚拟环境。

输出在 `outputs/heat_kernel_experiment/<run-id>/`，含每折 `selection.json`、
验证逐病指标、查询审计、完整测试排名、QC、绝对比较与配对区间。
`manifest.json` 保存输入/代码/配置/依赖/产物哈希和 Git 状态。
中断后仅在合同完全相同时加 `--resume`；未写完验证选择或排名 QC 的
半成品不能复用，应换 run-id。不要并发运行同一 run-id。

本轮不训练重排序器、不将未标注基因当负例、不引入患者数据，
也不改已有机制报告的传播器。结果是疾病级标签恢复，不是临床或因果验证。

正式五折结果及下一步决策见 [实测报告](heat_kernel_experiment_results.md)。
