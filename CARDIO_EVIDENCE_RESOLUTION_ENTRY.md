# 证据缺口、排序保护与机制资格：执行入口

本轮为2026-11-24新增的有限研究周期，沿用Python3.11和CPU稀疏计算。方案为`docs/cardio_evidence_resolution_plan_20261124.md`，冻结执行规则为`docs/cardio_evidence_resolution_protocol_20261124.md`。绝对结果及停止决定见`docs/cardio_evidence_resolution_results_20261124.md`。

数据修复的简明对比见`docs/cardio_evidence_resolution_data_findings_20261124.md`。来源重新资格属于单独实验背景，不自动进入默认推理；来源等级、开发标签和家族隔离保持。原始关系净增量与资格恢复分开报告，不能只用覆盖增加判断排序成功。

## 范围

- `audit`：全开发阳性的供体链、移除原因、语义支持和分子可达性。
- `ranking`：供体×IC四组反事实、候选互补性、两种有限排序规则和内层选择后回顾。
- `qualification`：公开来源真实增量、任务端点、匹配随机池及统计能力门槛。只有资格通过才追加新来源评价或机制研究，停止也是可审计结果。
- `supplements`：独立代码审查发现的来源资格漏项单独对照，区分“原始表存在”和“已是合格背景”。使用新子协议、新运行及同一固定语义方法，不修改三条原分支的封存文件。

默认推理仍为`CARDIO_NEXT_ENTRY.md`与`scripts/query_cardio_next.py`。本轮不覆盖历史运行，不把疾病排序、细胞功能及机制发现混成同一种指标。

## 执行与核验

```powershell
.\.venv\python.exe -X utf8 scripts/run_cardio_evidence_resolution.py --stage all
.\.venv\python.exe -X utf8 scripts/run_cardio_evidence_resolution.py --stage verify
```

根配置为`configs/cardio_evidence_resolution.json`。最多两个子进程，每进程BLAS一线程；各子入口支持`--root`、`--config`、`--stage all/verify`。阶段可续跑，完成清单存在后只核验，完成与否以清单为准，不以目录存在为准。

排序入口使用`run_cardio_evidence_resolution_compatible_v2.py`。它保留原冻结代码，仅对“候选内阳性为0且全部命中指标为0”的首阳缺失排名统一None/NaN语义；数值仍须精确一致。补充规则与绑定记录见`docs/cardio_evidence_resolution_transfer_compatibility_v2_20261124.md`及排序目录的execution compatibility收据，不改变候选外分母或已锁定方法。v1执行失败记录保留，v2补齐真实表格行兼容。从空目录请使用总入口`--stage ranking`或`--stage all`：它会先由原脚本建立内层方法锁，登记历史兼容合同，再调用v2完成回顾；直接兼容入口只用于这些前置记录已存在的接续运行。

根交付目录为`outputs/cardio_evidence_resolution/evidence_resolution_20261124_v1/`。`stage_decisions.json`逐项记录P0–P5完成或停止原因，`pytest_receipt.json`绑定最终代码/配置/fixture集合，`completion_manifest.json`登记子运行、结果及逐文件哈希。

## 迁移

依赖沿用`requirements/cardio_next_cpu_20261124.txt`；服务器新建Python3.11环境，不复制Windows虚拟环境。相对路径清单和哈希必须保留；Linux执行以实际服务器验收记录为准。

总清单完成后生成研究交付包：

```powershell
.\.venv\python.exe -X utf8 scripts/package_cardio_next.py --scope research --output dist/cardio_evidence_resolution_research_20261124_v1.zip --manifest outputs/cardio_evidence_resolution/evidence_resolution_20261124_v1/completion_manifest.json
```

研究包内文件核验及默认查询：

```bash
python scripts/verify_cardio_next_package.py
python scripts/query_cardio_next.py --input examples/cardio_integrated_query.json --output outputs/my_query
```

raw及指定来源镜像登记在`bundle_manifest.json`的`external_required_files`中。完整研究重放前先补齐同版本、同哈希文件，再运行`--require-full-replay`。推理可运行不等于全部研究输入随包齐备。

需要独立重算时复制总配置、三个子配置、controls配置和source补充配置，使用新run_id与新processed/output。同步更新总配置的children、controls、supplements、additional_manifests及结果表/审阅路径；诊断也使用新目录。保留原来源、折、候选、种子及禁用合同，不删旧清单来覆盖历史。当前已经暴露的数据只作回顾开发，公开队列不拼成虚构的同人临床链。
