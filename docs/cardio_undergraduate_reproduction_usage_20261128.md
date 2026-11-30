# 本科生方向二：完整模块主线复现与迁移

## 范围

来源：<https://github.com/Zephyrantika/cvd_v1_d2>，固定提交
`09af266f927b748693584fbfba461d7e4f66538b`；原运行包来自 v1.0。
作者原数据为452疾病、16,992候选基因，五折划分。独立目录执行，不替换本项目
HiPhive主排序或C0机制模块默认配置。

重算原排序与Top-200 Leiden基线，并执行100次共识扰动、23个唯一精修配置、
Pareto选点、三种模块各100次随机表型评级、独立种子999的20次扰动、
表型分半交叉拟合、另外100次分区和30次核心Jaccard分半。
作者发布包各折候选目录不一致，本轮统一完整网格；不是对历史目录状态的逐字节回放。
原始数据库下载清洗和全部旁支实验不在本轮范围内。

## 入口

使用Python3.11、CPU与本项目已有环境；本轮未安装依赖。
Windows下现有Conda式虚拟环境的SciPy需要其动态库目录：

```powershell
$env:PATH = "$PWD\.venv\Library\bin;" + $env:PATH
.venv/python.exe scripts/run_cardio_undergraduate_reproduction.py --stage run
.venv/python.exe scripts/verify_cardio_undergraduate_reproduction_inputs.py
.venv/python.exe scripts/verify_cardio_undergraduate_reproduction_inputs.py --baseline-only
.venv/python.exe scripts/report_cardio_undergraduate_reproduction.py
.venv/python.exe -m pytest -q
```

Linux使用同等Python环境执行上述脚本，省略Windows的PATH设置。
所有科学路径按仓库根目录解析；两个工作进程，无GPU要求。结果缓存最多8GiB/进程，
建议32GiB内存；更低内存应新建运行配置、降低缓存与并发后重新冻结输入。
修改已封存运行的参数会触发哈希核验失败。

初次准备公开资产时，先将来源仓库对应提交放入配置的`source_root`，并保留v1.0标签，
再执行`fetch_undergraduate_reproduction_assets.py`的`runtime`、`foundation`阶段。
下载器通过curl按ZIP条目读取v1.0归档，逐项检查CRC、字节数与SHA256；
不能将它描述为整个1.25GB归档的SHA256已核验。v2.11发布包位置在JSON配置中指定。

## 文件与断点

- 配置：`configs/cardio_undergraduate_reproduction.json`。
- 原始资产：`data/raw/cardio_undergraduate_reproduction/author_full_20261128_v1/`，不可修改。
- 独立作者环境：`.external_sources/cvd_d2_reproduction_20261128_v1/`。
- 逐病评价表：`data/processed/cardio_undergraduate_reproduction/author_full_20261128_v1/`。
- 汇总：`outputs/cardio_undergraduate_reproduction/author_full_20261128_v1/report_zh.md`。
- `stages/`保存逐折断点；重跑入口验证冻结输入并跳过成功阶段。
- `completion_manifest.json`封存输入和输出；完成后重跑报告脚本进行哈希核验。

不要修改`data/raw`、已完成阶段或原作者副本来追求与报告数字一致。
如需修订方法，建立新运行ID；本轮运行器必要改动记录在`runner_amendment.json`，
所有旧版本已留在`provenance/`。

## 解释结果

作者A级是p≤0.01、扰动复现率≥0.7、hub≤0.5、GO FDR≤0.05；
它不是选择校正后的显著性，也不是机制因果证据。
其随机表型零模型固定模块，没有重跑模块搜索；核心Jaccard评价核心子集，
独立扰动复现率评价60%成员覆盖，两者定义不同。

排序配置使用500次迭代，原模块脚本调用的默认上限却是200且不检查收敛。
原排序按其配置重算核对；模块复现保留作者200次返回值并逐调用审计未收敛情况，
不把它们当成已收敛。若要统一求解精度，应单开修订实验。

模块全部冻结后再读取疾病–基因评价标签。已知基因召回、结构密度、稳定性和
作者评级分别报告；模块召回不能直接解释为主排序MRR/Hit提升。
上轮451疾病、16,606候选基因的本地接入试验与本轮数据口径不同，应分表查看。
