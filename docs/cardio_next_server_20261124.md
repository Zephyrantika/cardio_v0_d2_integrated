# 下一轮版本：运行、迁移与数据范围

## 两类交付包

- `dist/cardio_next_inference_20261124_v1.zip`：最小C0推理资产、源码、固定参数、输入示例、合成测试和CPU依赖版本。无需旧研究输出、随机池、功能标签或Java服务。
- `dist/cardio_next_research_20261124_v1.zip`：另含本轮正式实验及其清单登记的可随包迁移依赖。原始数据库及含原文镜像的两张遗传来源处理表不混入包中；缺少的文件及预期SHA256在`bundle_manifest.json`的`external_required_files`中列出。补齐全部这些资料前不能宣称完整研究重放。

两个包均无Windows虚拟环境、私有临床资料和GPU依赖。包文件是否已生成、文件数和哈希以同目录`.receipt.json`为准。原始资源的公开可下载性不等于统一再分发授权；这些包用于当前研究环境迁移，不代替上游数据许可。

## Python 3.11 / Linux运行

在解压目录新建环境，使用CPU版本依赖。下列是部署命令，不表示本机已执行安装或已经在Linux实测。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/cardio_next_cpu_20261124.txt
python scripts/verify_cardio_next_package.py
python -m pytest -q tests/cardio_system/test_inference_assets.py tests/cardio_system/test_next_delivery.py
python scripts/query_cardio_next.py --input examples/cardio_integrated_query.json --output outputs/query_001
```

如需检查研究包的全部外部依赖均齐备（包括raw和被排除的原文镜像表）：

```bash
python scripts/verify_cardio_next_package.py --require-full-replay
```

基础推理默认持续HPO边界扩散＋Leiden，完整保留65,692个候选基因。不会启动HiPhive、下载数据库或自动读取历史功能终点。

## Windows运行与仓库外目录

```powershell
& 'D:/projects/phenotype-network-v0/.venv/python.exe' -X utf8 `
  'D:/projects/phenotype-network-v0/scripts/query_cardio_next.py' `
  --input 'D:/projects/phenotype-network-v0/examples/cardio_integrated_query.json' `
  --output 'D:/projects/phenotype-network-v0/outputs/my_new_query'
```

输出路径必须新建或为空，禁止写入`data/raw`。脚本默认按自身所在项目定位资产；不依赖终端当前目录。迁移后不保留示例中的Windows盘符，使用解压目录中的相对路径即可。

## 输入及输出

JSON顶层为记录列表：

```json
[
  {"hpo_id": "HP:0003141", "weight": 0.5, "source": "public_research_scenario_LDL_C"},
  {"hpo_id": "HP:0011227", "weight": 0.5, "source": "public_research_scenario_CRP"}
]
```

HPO必须在冻结本体中，权重为有限正数，来源不可缺失。可选脱敏临床字段保留在输入审计；仅填写化验数值不会自动转换为HPO，也不参与模型临床标定。

输出包括`gene_rankings.parquet`、`modules.parquet`、输入/选择/分区审计、前10基因真实边路径、`report_zh.md`和`query_manifest.json`。后者登记每个资产和输出哈希，明确本次是否完成显著性、删点、独立或临床验证。模块候选不自动具有上述验证资格。

## 结果核验与版本控制

研究原始目录完整时，可执行`python scripts/run_cardio_next_cycle.py --stage verify`。只读核验不覆盖已完成结果；已有原始输入缺失时应按清单取得，不能用较新快照冒充同一封存版本。

### 从零重放研究

研究包包含已封存结果，默认`--stage all`遇到完成清单只核验，不会覆盖或重新训练。需要独立重算时，先补齐`external_required_files`并通过`--require-full-replay`，然后复制总配置及三个子配置，为本次重放指定新的`run_id`、`output`和`processed`目录。同步修改总配置中每个子项的`config`和`manifest`路径，保留其余种子、参数、原始输入与历史父清单不变。

```bash
python scripts/run_cardio_next_cycle.py --config configs/my_replay_cycle.json --stage all
```

总入口对共享监督自动区分全新训练、已锁定模型续跑和封存核验；单独的`run_cardio_shared_supervision_transfer.py`仅用于已有锁定模型的兼容回顾。独立重放的结果应与本轮封存结果逐表比较；新增运行不自动变成新的独立验证，也不替换已有报告或默认参数。R4访问在线API时返回内容可能变化，原始来源资格结果以随包清单登记的快照为准。

`git_source_inventory.parquet`列出当前源码的跟踪状态和哈希。打包不会执行`git add`、commit或push，也不会覆盖用户已有改动。只有源码和获取清单进Git不足以重建当前图，最小推理包或对应资产也需要单独转移。

本机通过的迁移验收与Linux实测是两个状态，最终receipt会分别记录。没有Linux运行记录时应写“待服务器实测”。
