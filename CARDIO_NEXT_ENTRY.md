# 当前版本入口：2026-11-24下一轮

本入口统一当前C0推理与新一轮实验，保留所有历史入口和封存字节。

## 直接使用

```powershell
.\.venv\python.exe -X utf8 scripts/query_cardio_next.py --input examples/cardio_integrated_query.json --output outputs/my_new_query
```

默认是持续HPO边界扩散＋Leiden。新入口不依赖Java、功能标签、四画像null池或旧研究输出。HiPhive保留在历史可选组件中，没有在这里自动调用；旧`cardio-system`命令仍属于旧流程。

```mermaid
flowchart LR
    H[有来源的HPO和权重] --> C[默认C0持续边界扩散]
    C --> G[完整基因排名]
    C --> M[Leiden候选模块与真实边路径]
    H --> S[独立实验：全疾病轻量排序]
    H --> N[独立实验：逐节点背景抑制成模]
    E[外部遗传与功能证据] --> V[资格审查和独立评价]
    G --> V
    M --> V
```

输出完整65,692基因排名、候选模块、输入审计和真实边路径。新查询的显著性、删点贡献和临床验证不会由历史场景继承。

## 本轮工程与研究

- 实施方案：`docs/cardio_next_cycle_plan_20261124.md`。
- 汇总输出：`outputs/cardio_next/next_cycle_20261124_v1/`。
- 工程复现：四画像87,664节点分数、固定步数轨迹和模块逐项与封存C0相同；默认算法保持。
- 训练/机制/公开证据的真实结论及状态，以`docs/cardio_next_results_20261124.md`和各子运行完成清单为准。
- 迁移与数据范围：`docs/cardio_next_server_20261124.md`。

本次全疾病学习只将符合标签资格及家族隔离规则的开发子集用于训练，不能把7,119份共享输入直接称为已全部预训练。疾病排序、细胞功能和机制模块分开验收。

## 只读核验

全部阶段封存后：

```powershell
.\.venv\python.exe -X utf8 scripts/run_cardio_next_cycle.py --stage verify
```

原`CARDIO_PROJECT_STATE.json`为10月27日历史状态，不作为本轮最新研究结论。新版源码跟踪状态见汇总目录中的`git_source_inventory.parquet`；本轮不自动创建Git提交或上传。
