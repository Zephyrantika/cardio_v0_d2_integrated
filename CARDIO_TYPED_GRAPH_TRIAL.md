# 异质图构建对照入口

本轮固定比较两套已封存知识背景和两种传播算子；不训练新模型，不改变默认 C0+Leiden。

- 方案：[冻结协议](docs/cardio_typed_graph_trial_protocol_20261125.md)
- 配置：`configs/cardio_typed_graph_trial.json`
- 结果：`outputs/cardio_typed_graph_trial/typed_graph_trial_20261125_v1/`
- 完整指标与分层：`data/processed/cardio_typed_graph_trial/typed_graph_trial_20261125_v1/`
- 新投影图：`data/graphs/cardio_typed_graph_trial/typed_graph_trial_20261125_v1/`

## 运行

使用项目现有 Python 3.11 环境，不需 GPU 或新安装。仓库根目录运行：

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.\.venv\python.exe -X utf8 scripts/run_cardio_typed_graph_trial.py --stage all
.\.venv\python.exe -X utf8 scripts/run_cardio_typed_graph_trial.py --stage verify
.\.venv\python.exe -X utf8 -m pytest -q
```

所有路径相对仓库根目录解析；从其他目录调用时使用入口脚本的绝对路径。服务器上重新创建 Python 3.11 环境并依据项目依赖重建，不复制 Windows `.venv`。本次是否完成 Linux 实跑以结果记录为准。

## 阅读顺序

先看四组完整绝对结果，再看同背景算子差异、同算子数据差异和分层。451 疾病是已暴露回顾资料；bootstrap 区间为描述性区间。D0A 复用封存连续分数并逐疾病复核；其他三组重新计算。原始数据和历史结果保持只读。

本轮借鉴显式图类型和来源契约，复用现有有向钳制算子，不是官方 BioCypher、Hetionet 或 MultiXrank 的完整复现。排名提升不能自动证明机制模块或临床有效性。
