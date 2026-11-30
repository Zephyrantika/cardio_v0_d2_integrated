# GitHub交付与服务器迁移

## 交付内容

仓库保存本项目完整源代码、配置、自动化测试、依赖清单、实施方案、使用文档和结果快照。
当前默认系统仍为官方HiPhive主排序与独立C0机制分析：先读
[主入口](../CARDIO_PRIMARY_ENTRY.md)及[各模块汇总](项目各模块算法数据与结果汇总_20261126.md)。
最新独立实验是[本科生方向二完整五折复现](cardio_undergraduate_full_reproduction_results_20261128.md)。

本地`data/`约32.1 GiB、`outputs/`约12.0 GiB，另有机器相关环境和第三方副本。
这些文件按原仓库规则独立保存，不放入Git历史；GitHub中的结果快照不等于完整原始数据备份。
`data/raw`内容保持不变。请通过公开来源下载脚本恢复数据，或在获准使用的服务器之间单独复制数据目录。

## 获取代码与基础环境

```bash
git clone https://github.com/ChenMj-work/phenotype-network-v0.git
cd phenotype-network-v0
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e .
pytest -q
```

Windows使用`py -3.11 -m venv .venv`和`.venv\Scripts\Activate.ps1`。
基础运行需要Python3.11；默认算法不要求GPU。第三方模型试验的额外依赖见`requirements/`
及对应实验文档；不要复制Windows虚拟环境到Linux。

## 恢复数据与运行

- 当前系统总览与查询：先读[README](../README.md)，按配置恢复C0图资产与官方HiPhive资源。
- V0原始数据与Milestone0–13：按[历史README](../README_HISTORY.md)的来源、数据准备和执行步骤。
- HiPhive主流程：按`CARDIO_PRIMARY_ENTRY.md`准备官方资源目录并显式传入查询参数。
- 本科生完整复现：按[专用说明](cardio_undergraduate_reproduction_usage_20261128.md)恢复作者资产，
  再运行`run_cardio_undergraduate_reproduction.py`及两个核验入口。
- 其余历史实验：使用对应`configs/`配置、`scripts/run_*.py`入口和`docs/`协议；
  不同实验的数据、候选全集、折划分不能混算。

第三方代码由相应下载/准备脚本获取。引用和许可遵循原来源；不将下载的整个第三方仓库、
Python/R环境或官方HiPhive数据库重新打进本项目源代码仓库。

## 结果与核验

[`docs/results/`](results/README.md)提供最新两个模块试验的汇总、逐病评价表、审计与验收快照，
以及历史实验的轻量报告和汇总表。通过`python scripts/prepare_github_delivery.py`生成，
`snapshot_manifest.json`记录每个快照的原路径、字节数与SHA256。

快照供查看结果。要执行历史`completion_manifest.json`的全目录校验，必须恢复完整运行目录；
仅克隆源码和结果快照不足以重建全部历史大文件。
完整复现后的本地结果仍以`outputs/`和`data/processed/`的封存清单为准。

本次上传前全量测试必须通过；最新完整复现的1,716项测试及数值审计记录位于结果快照中。
