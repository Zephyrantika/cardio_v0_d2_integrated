# QDGP-HPO 量子游走对照实验

本轮检验 QDGP 是否能改善当前表型查询的疾病基因排序。
仅新增独立实验，不替换默认 RWR、不覆盖旧结果，不需要 GPU 或新增依赖。
“量子游走”指在普通 CPU 上求解其数学演化，不需要量子计算机，也不是深度学习训练。

## 方法与原论文的区别

参考 Goldsmith 等的 *Disease gene prioritization with quantum walks*，
Bioinformatics (2024)，DOI：`10.1093/bioinformatics/btae513`。
已核对作者 MIT 许可代码，commit：
`5566e17d40a2e7dd76020391bb325464f6cb5bc7`。
本项目没有复制作者完整软件包或改变仓库许可证。

原方法以已知疾病基因为种子，在对称 PPI 上运行连续时间量子游走。
当前测试疾病的已知基因属于保密标签，不能用作种子。因此实现明确命名为
**QDGP-HPO 适配版，而非原论文复现**：

```text
HPO 查询（频率 × 训练 IC）
→ 严格训练背景的直接 HPO–gene 证据
→ Top-20 代理基因（等权、按 NCBI Gene ID 处理并列）
→ STRING PPI 量子游走
```

令 A 为加权对称 PPI，S 为代理基因集合，β 为种子对角项：

```text
H = A + β diag(1_S)
score(g, t) = Σ[s ∈ S] |[exp(−itH)](g, s)|²
```

保留代理基因本身参与排序，不把代理种子当作已知阳性或从评价中排除。
各基态独立演化后汇总概率，不是先把所有种子的振幅相加。
总概率质量应为种子数，而非 1；QC 显式检查误差。
对称 Hamiltonian 不能直接换成一般不对称的异质转移矩阵。
本轮仅在 PPI 上传播，不添加通路或本体量子节点。

使用 SciPy 稀疏 `expm_multiply`，不生成全图稠密矩阵指数。
本机宽复数矩阵调用曾引发底层 DLL 异常，故正式实现一次只演化一个基态；
公式不变，不修改数值库或安装环境。

## 冻结的比较协议

固定 451 个疾病、16,606 个候选和扩充实验五折，比较：

| 方法 | 输入与传播 |
|---|---|
| `expanded_rwr` | 冻结的扩充异质图 RWR |
| `direct_hpo_gene` | 完整直接 HPO–gene 分数，不传播 |
| `ppi_rwr` | 与 QDGP 相同的 Top-20 等权代理种子、相同 PPI |
| `qdgp_hpo` | Top-20 代理种子的量子游走 |

`ppi_rwr` 才是种子和图均匹配的传播器对照；相对 `expanded_rwr`
的差异同时包含种子映射、证据截断和图结构变化，不能全归因于量子传播。

每折只以验证集疾病宏平均 MRR 选参，精确并列取较小参数元组：

- QDGP：`t={0.01,0.02,0.03,0.04,0.05}`，`β={0,5,10}`。
- PPI-RWR：`alpha={0.1,0.3,0.5,0.7}`。
- 代理基因数固定为 20，不根据当前测试结果追加搜索。

这不是作者所有网络、时间或超参数的穷举。时间值依赖邻接矩阵权重尺度，
不能与其他网络直接比较。零直接证据的查询保留为全零分数，
按固定基因 ID 产生完整排名，并记录审计，不能静默删除。

留出疾病及已登记相关家族执行相同 embargo；HPO–gene 贡献疾病逐一检查。
全部测试预测完成并冻结后，才读取完整参考标签报告。
Recall 分母保留候选外阳性，无可排名阳性疾病的恢复指标记零。
输出 MRR、Hit/Recall@10/20/100/500/1000 和首阳性排名中位数；
中位数仅计算可排名疾病。配对家族 bootstrap 为 2,000 次、seed=42。
队列已经多次观察、家族并非完全生物学独立，区间仅用于探索性描述。

## 运行、恢复与迁移

现有 Python 3.11 环境：

```powershell
$env:PYTHONPATH = "src"
.\.venv\python.exe scripts/run_qdgp_experiment.py --run-id qdgp_001
.\.venv\python.exe scripts/verify_qdgp_experiment.py --run-id qdgp_001
.\.venv\python.exe -m pytest -q
```

Linux 使用 `PYTHONPATH=src python scripts/run_qdgp_experiment.py --run-id qdgp_001`。
配置为 `configs/qdgp_experiment.yaml`，沿用数据/图/输出目录环境变量。
迁移代码及冻结扩充数据、图、候选、标签、历史对照排名；不复制 Windows 虚拟环境。
精确恢复还校验 Python、依赖版本与路径配置；迁移后应使用新 run-id。

输出：`outputs/qdgp_experiment/<run-id>/`，含验证曲线、选参、查询/代理种子
审计、完整排名、QC、逐病/逐折指标、比较表及代码/输入/产物 SHA256。
合同完全不变时可加 `--resume`；未完成的验证选择不能复用，应换 run-id。
恢复会重复计算已完成折的测试分数，但已校验的排名不会被覆盖。
不要并发运行相同 run-id。

独立复核重算全部恢复指标、选参、数据隔离与代理种子审计，
并用不调用矩阵指数的分步 Taylor 级数抽查每折一个真实测试查询及
一个验证查询的全部量子参数。还以显式抽取家族成员疾病的实现重算配对区间，
并补充同种子同网络的 `QDGP-HPO − PPI-RWR` 区间；不更改任何预测或选参。
验证记录写在运行目录外。

结果见 [五折实测报告](qdgp_experiment_results.md)。
本轮不训练重排序器、不引入患者数据、不把未标注基因当作确认负例；
结果不是独立临床验证或因果机制证明。
