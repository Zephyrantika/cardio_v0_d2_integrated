# 本科生方向二接入试验

完整结论见 [本地接入结果](docs/cardio_undergraduate_integration_results_20261128.md)。
冻结方案见 [试验协议](docs/cardio_undergraduate_integration_protocol_20261128.md)。

本轮完成外部模块注册与原 V0 五折上的固定参数核心精修移植。
同为 25 基因时，已知基因对命中 39 → 47，宏 Recall 7.5462% → 9.4737%；
PPI 密度与连通性没有同步改善，默认 HiPhive/C0 流程未改变。
完整作者 Pareto/评级流程及当前四个 C0 表型查询的迁移尚未完成。

```powershell
python scripts/run_cardio_undergraduate_integration.py --stage run
python scripts/run_cardio_undergraduate_integration.py --stage verify
pytest -q
```

Python 3.11、CPU。无需新安装依赖。配置与产物采用相对仓库路径。
已完成的运行只做哈希复核，不覆盖封存结果。新实验请使用新配置及新运行目录。
外部模块的作者等级只作来源元数据，不作为本系统的显著性结论，不得反馈到训练图。
