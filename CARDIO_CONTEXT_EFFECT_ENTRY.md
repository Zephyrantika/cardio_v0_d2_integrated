# 新增细胞背景的固定效果验证

入口用于检验已准备的CCLE和原代肝表达参照是否改善现行C0功能排序。它不替换默认算法，不追加训练标签，也不启动超参数搜索。

## 运行

在Python 3.11项目环境执行：

```powershell
python scripts/run_cardio_context_effect.py
python scripts/run_cardio_context_effect.py --stage verify
```

入口按脚本位置定位仓库，可从任意工作目录运行；已完成阶段校验哈希后恢复，封存后只读核验。无需GPU或新下载。全部步骤限定为冻结、预测、完整功能评价、预设决策、公开资料内容审核、全套测试、报告和封存。

## 范围和结果

- 协议：`docs/cardio_context_effect_protocol_20261116.md`。
- 配置：`configs/cardio_context_effect.json`。
- 报告：`outputs/cardio_context_effect/context_effect_20261116_v1/report_zh.md`。
- 全指标：同目录`functional_metrics.csv`、`study_summary.csv`、`paired_bootstrap.csv`、`continuous_metrics.csv`。
- 决策：同目录`decision.json`；六项条件全部通过才允许开展新模块重验。
- 全基因分数及映射审计：`data/processed/cardio_context_effect/context_effect_20261116_v1/`。

8组方法固定比较2个查询、5项研究、13条件；所有实测基因均保留。未知表达保持中性，不是阴性。主方案固定倍率权重0.2，另做500次成对基因bootstrap和199次连接度/类型分层置换。历史终点已暴露，属于回顾性开发诊断；不宣称独立临床验证。

HuH7论文补充资料的HTTP成功不代表取得有效数据；`supplement_qualification.json`检查内容，将仓储验证HTML与CSV明确区分。不会绕过人机验证或自动重试。

## 服务器迁移

保留`completion_manifest.json`列出的全部相对路径输入、源码和输出，复制项目环境依赖文件；在服务器重建Python 3.11环境后先执行`--stage verify`。不要仅复制报告，也不要修改既有版本封存的源码、原始数据或结果。
