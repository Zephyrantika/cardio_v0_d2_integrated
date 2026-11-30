# 有效种子恢复诊断入口

方案：`docs/cardio_seed_recovery_protocol_20261121.md`。

```powershell
.\.venv\python.exe -X utf8 scripts/run_cardio_seed_recovery.py
.\.venv\python.exe -X utf8 scripts/run_cardio_seed_recovery.py --stage verify
```

流程：freeze → ledger → trials → summarize → test → report → seal。
配置：`configs/cardio_seed_recovery.json`；默认输出：`outputs/cardio_seed_recovery/seed_recovery_20261121_v1/report_zh.md`。
完整分数、种子、匹配和全候选证据台账位于对应`data/processed/cardio_seed_recovery/`。
部分已知功能标签用于诊断种子；这些不是正式表型模型成绩。原图、默认算法及历史结果保留。
服务器使用Python3.11及已有CPU依赖；按completion_manifest的相对路径复制文件，重建环境，不复制Windows虚拟环境。
