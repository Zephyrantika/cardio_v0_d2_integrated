# 背景供体与模块边权一致性实验

本轮为2026-11-24独立新增的两项对照。默认查询仍使用`CARDIO_NEXT_ENTRY.md`与`scripts/query_cardio_next.py`；不覆盖上一轮正式结果。

## 两项研究与边界

- 扩大合格背景供体：原2,333疾病开发及模型不变，检查更多允许的疾病供体能否补充可用证据并改善排序。
- 统一模块边权：原C0分数不变，检查模块使用实际传播对称权重W是否优于原始关系A相加。

详细冻结方案：`docs/cardio_graph_alignment_plan_20261124.md`。绝对数值与结论：`docs/cardio_graph_alignment_results_20261124.md`。是否完成以总输出目录的`completion_manifest.json`为准，不以目录存在为准。

## 执行和核验

```powershell
.\.venv\python.exe -X utf8 scripts/run_cardio_graph_alignment.py --stage all
.\.venv\python.exe -X utf8 scripts/run_cardio_graph_alignment.py --stage verify
```

两个子实验各单BLAS线程、CPU并行执行；完成后只读核验。已封存运行不覆盖；独立重放须复制总/子配置并指定新run_id、processed与output，保持原输入、种子及禁用协议。

Python3.11和依赖沿用`requirements/cardio_next_cpu_20261124.txt`。服务器保持完成清单登记的相对路径，重建Linux环境；不复制Windows虚拟环境。raw与受限来源按上游规则另取，缺输入或哈希不同会报错。Linux执行另行验收。

总实验封存后可用现有打包器交付这一轮研究；推理算法与资产不变，上一轮最小C0包仍可使用。

```powershell
.\.venv\python.exe -X utf8 scripts/package_cardio_next.py --scope research --output dist/cardio_graph_alignment_research_20261124_v1.zip --manifest outputs/cardio_graph_alignment/graph_alignment_20261124_v1/completion_manifest.json
```

研究包逐文件校验；原始资源与不允许再分发的镜像不混入包，完整重放须先补齐包清单的外部输入。包是否生成与哈希以相邻`.receipt.json`为准。

## 服务器使用与独立重放

将新研究包解压到服务器项目目录，按`docs/cardio_next_server_20261124.md`重建Python3.11的CPU环境。随后可检查包内文件并执行默认查询：

```bash
python scripts/verify_cardio_next_package.py
python scripts/query_cardio_next.py --input examples/cardio_integrated_query.json --output outputs/my_query
```

默认查询不需要缺省排除的原始来源。要核验全部研究输入，先按`bundle_manifest.json`的`external_required_files`补齐原路径和原SHA256，再运行：

```bash
python scripts/verify_cardio_next_package.py --require-full-replay
python scripts/run_cardio_graph_alignment.py --stage verify
```

研究包含已封存结果，`--stage all`遇到完成清单只核验。需要从零重算时，复制总配置及两个子配置，分别设置新的`run_id`、`output`和`processed`，同步修改总配置的子项`config`与`manifest`。保留原参考输入、家族划分、比较基因和种子；不要删除旧清单来复用旧目录。

```bash
python scripts/run_cardio_graph_alignment.py --config configs/my_graph_alignment_replay.json --stage all
```

Windows新目录实际查询验收和Linux运行是两项状态；后者仍以服务器真实receipt为准。本轮不执行服务器依赖安装。

本轮旧疾病与功能终点已暴露，只作回顾开发检查；不自动宣称新独立功能、临床或因果验证。模块边权对照本身不改变基因AP，也不等同传播内机制学习。
