# 心血管后续方案与源标签问题定位

完整路线：`docs/cardio_data_resolution_plan_20261117.md`，按D0原始复核、D1兼容性、D2角色版本、D3定点补缺、D4输入适配、D5机制验收推进。

本周期实施D0—D2，只使用现有本地公开资料。原始文件、原作者分类、历史图和默认C0保持封存。没有新排序、改阈值或重新调参。

## 运行与核验

```powershell
python scripts/run_cardio_label_resolution.py
python scripts/run_cardio_label_resolution.py --stage verify
```

Python3.11、现有CPU环境即可，无新下载或GPU。入口按仓库位置解析路径，可从任意工作目录运行，支持按哈希恢复阶段，封存后只读核验。

## 查看结果

- 报告：`outputs/cardio_label_resolution/label_resolution_20261117_v1/report_zh.md`。
- 原始计数及复现：同目录`source_row_accounting.csv`、`reproduction_checks.csv`、`source_integrity.json`。
- 作者分类与文字规则差异：`classification_disagreements.csv`、`replicate_correlations.csv`。
- 全条件及整论文比较：`all_condition_effect_pairs.csv`、`all_condition_hit_pairs.csv`、`study_hit_pairs.csv`。
- 后续使用资格：`source_use_contract.csv`、`quality_status.csv`。
- 完整记录与角色版本：`data/processed/cardio_label_resolution/label_resolution_20261117_v1/`。

核对分类口径差异不等于证明作者标签错误。缺失细胞计数不能自行重建毒性过滤。全部原始记录均有审计，非命中不视作普遍阴性；无作者二元规则的连续终点保持连续评价。

后续只在合法完整资料到位后重新审核资格。不能靠自动重试验证页或阈值搜索制造数据增量。服务器迁移需复制completion_manifest.json列出的全部相对路径输入/输出、代码及环境依赖，先执行只读核验。
