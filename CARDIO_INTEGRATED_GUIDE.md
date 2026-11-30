# 心血管整合版使用与交接

## 模型与运行

默认核心为原 `C0_clamped_Leiden`：持续HPO边界扩散＋Leiden；完整基因分数不做硬稀疏截断。
可选 `I1_module_feedback` 使用原有模块内边增强规则，固定强度0.5、最多3次更新。它是实验组件，是否收敛与获益看真实报告。
输入审计、固定20步贡献、删点、真实路径、功能及队列评价来自新版公共接口。

```powershell
.venv/python.exe scripts/run_cardio_integrated.py
.venv/python.exe scripts/run_cardio_integrated.py --stage verify
.venv/python.exe scripts/run_cardio_integrated.py --stage verify --package
```

首命令顺序完成预定阶段，回执支持续跑，已封存后仅核验。结果在 `outputs/cardio_integrated/integrated_20261114_v1/`，
处理表在 `data/processed/cardio_integrated/integrated_20261114_v1/`。最终状态以completion_manifest.json为准。
优先读report_zh.md、report.html、scientific_summary.json、baseline_checks.parquet及module_registry.parquet。
旧三类算法及历史入口保留，原数据和历史封存只读。不要手工改封存参数后续跑同一run_id。

## 自己输入表型

输入为JSON列表，记录含 `hpo_id`、正数 `weight` 和 `source`；可以带脱敏subject_id、数值、单位、参考区间及时间。
接口保留原记录，审计重复和层级冗余。没有经审定的临床阈值映射时，不自动把化验变成HPO或训练权重。
示例为公开研究情景，不是患者：

```powershell
.venv/python.exe scripts/query_cardio_integrated.py --input examples/cardio_integrated_query.json --output outputs/cardio_integrated_query/example
```

另加 `--feedback` 才启用实验反馈。输出目录须为空或不存在，拒绝覆盖；失败输入也保存审计。
新查询输出完整65,692基因排名、模块、分区排除/Top-k审计、反馈状态及前10基因真实路径。
它是推断接口，不自动给新查询生成显著性、删点实验或临床验证结论；预设四情景的完整删点见研究周期。

## HiPhive与验证

HiPhive保持旧系统知识辅助入口，本轮机制核不依赖Java服务。四情景未重算官方HiPhive时明确标记，
不将旧查询缓存标成新输入结果，不把知识检索成绩当严格留出推断成绩。
CRP升高不覆盖全部炎症；LDL-C升高、细胞LDL摄取和临床斑块是不同终点。
已有功能/队列资料继续是开发复核，新增独立验证0、临床验证0。
软件通过、模块稳定、表型针对性及生物证据分别阅读；没有同人IVUS时不能报告IVUS预测。

## 服务器迁移

包为 `dist/cardio_integrated_server_20261114.zip`，含代码、小合成夹具、实际读取的图/功能/队列数据和三个封存周期，
逐文件清单为bundle_manifest.json。不含虚拟环境、完整原始数据库镜像或私有患者资料。
Linux用Python3.11，CPU即可，在解压目录执行：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements/cardio_joint_cpu_20261114.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python scripts/run_cardio_integrated.py --stage verify
.venv/bin/python -m pytest -q
```

以上是服务器说明，本轮不运行安装。核验检查相对路径及哈希；平台变化不保证重算位级一致。
交给AI工具时先读AGENTS.md、本说明及docs/cardio_integrated_plan_20261114.md，并以实际报告为准。
