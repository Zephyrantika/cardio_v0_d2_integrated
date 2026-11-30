# HiPhive 来源消融与评估边界

## 固定实验

使用官方 Exomiser 15.1.0、2512 phenotype 数据、同一批 451 个疾病、
相同正权重 HPO 集合和 16,992 个候选基因。四个来源配置为：

| 名称 | 官方 `prioritiserParams` | 计算方式 |
|---|---|---|
| all | 空字符串（默认全部） | 复用已冻结的正权重 HPO 库 |
| human_only | `human` | 对全部查询独立调用官方服务 |
| no_human | `mouse,fish,ppi` | 对全部查询独立调用官方服务 |
| no_ppi | `human,mouse,fish` | 对全部查询独立调用官方服务 |

不是从 all 分数拆分、近似或复制。来源变化时，即使 HPO 完全相同也必须
重新计算；只允许同来源、同 HPO、同候选顺序复用。PPI 调用仍传入完整
候选集合，不能先按已知标签筛候选。全部来源冻结后才读取本地评估标签，
不按测试表现挑选来源或修改清洗阈值。

## 复现

使用已安装环境和已有官方资源；本命令不安装、下载或启动服务。
先单独运行官方 REST 服务，且与配置中的 endpoint、资源目录一致。
Windows Java 必要时用
`-Djdk.net.unixdomain.tmpdir=D:/__codex_unix_socket_unavailable__`
启用 TCP 回退。路径仅为本机示例，迁移时换为服务器路径。

```powershell
.\.venv\python.exe scripts/run_hiphive_source_ablation.py `
  --data-root D:/projects/CardioMechanism_Model-main-fixed `
  --all-store outputs/cardio_system/cardio_system_v0_2_positive_hpo/hiphive_store `
  --benchmark-dir outputs/cardio_system/cardio_system_v0_2_full/benchmark `
  --resource-root D:/projects/CardioMechanism_Model-main-fixed/.cache/comparators `
  --run-id cardio_hiphive_sources_v1
```

可用 `--stage freeze --sources human_only` 分来源计算；其余来源使用同一
run ID 并加 `--resume`。全部完成后执行 `--stage evaluate --resume`。
该选项只恢复分数准备，不覆盖已存在的 `source_ablation/` 评估结果；
重复评估需要新运行目录。Linux 使用对应 Python 3.11 环境，不复制
Windows `.venv`。相对 `--all-store`、`--benchmark-dir` 按调用目录解析。
若三组冻结进程已在运行，可以启动一次
`--stage evaluate --resume --wait-frozen --verify`；
每次最多等待 15 秒后检查状态，默认总超时 3 小时，来源报错立即退出，
全部 manifest 和分数就绪后才评估并独立验收，不以部分查询凑结果。

脚本验证 JAR、知识库 ZIP 的 SHA256，及每个解压资源的长度与 ZIP CRC32；
CRC 用于解压完整性检查，身份依据为 ZIP 的 SHA256。保存
`asset_verification.json` 和各来源服务声明。不能据此远程证明 endpoint
确实使用这些资源；本机服务须由操作者按指定目录启动。

## 产物与检查

新分数位于 `outputs/cardio_system/cardio_hiphive_sources_v1_{source}/`。
每个查询有检查点、排名及异常 ID 审计；清洗/配置/代码合同变化时拒绝续跑。
汇总后产生 `scores.parquet`、manifest 和输入/输出/剔除/未解决计数。

汇总比较位于 `cardio_hiphive_sources_v1/source_ablation/`：
逐疾病指标、绝对结果、相对 RWR 与 all 的配对家族 Bootstrap 区间。
包括 MRR、Hit@1/10/20、Recall@20/500、首阳性排名中位数；
零候选覆盖疾病计零恢复，中位数排除无可用排名并单列数量。
all 与 RWR 须逐疾病复现已完成参考 benchmark，容差为 `1e-12`。

评估结束后，可再独立复算：

```powershell
.\.venv\python.exe scripts/verify_hiphive_source_ablation.py `
  --ablation-dir outputs/cardio_system/cardio_hiphive_sources_v1/source_ablation `
  --benchmark-dir outputs/cardio_system/cardio_system_v0_2_full/benchmark
```

该检查不调用生产指标函数，逐查询核对 18 个计数/指标、全部分数、
候选顺序、HPO、数值 ID 同分排序及汇总绝对结果/配对差值。
另存逐疾病 `score_diagnostics.parquet` 和 `independent_verification.json`。
同分和满分反映评分规则，不是校准后的正确概率；Bootstrap 区间不是概率校准。

## 两种任务不能混称

- **知识辅助检索**：以上全部结果。评分时未读取本地标签，不意味着官方
  知识库没有相同疾病的已知模型。适合评价已知知识辅助下的排序能力。
- **严格未知关系发现**：本次没有执行。必须另立可验证协议，屏蔽官方库、
  本地图和动物/PPI 间接等价证据，或采用有知识时间戳的时间外验证。
  单独去掉 human 仍不满足这一条件。准备好协议与资源屏蔽能力前，
  `strict_discovery_allowed` 保持 false。

当前疾病已被反复分析，区间仅反映探索性队列抽样不确定性，不是独立临床、
因果或新基因发现证据。16,606 候选的本地小鼠实验不能与本组直接计算增益。
来源之间可能有交互，删除来源后的指标差不能直接换算成生物学
“贡献百分比”；不同分支也不保证分数尺度相同。
