# 条件证据与全疾病背景收束入口

固定方案：`docs/cardio_broad_evidence_protocol_20261124.md`。
资源核对：`docs/cardio_public_resource_review_20261124.md`。

```powershell
.\.venv\python.exe -X utf8 scripts/run_cardio_broad_evidence.py
.\.venv\python.exe -X utf8 scripts/run_cardio_broad_evidence.py --stage verify
```

依次完成freeze、prepare、predict、evaluate、audit、test、report并封存；中断可续跑，完成后只读核验。

原始下载、清洗数据与结果分别位于`data/raw/cardio_broad_evidence/`、`data/processed/cardio_broad_evidence/`、`outputs/cardio_broad_evidence/`下的`broad_evidence_20261124_v1`。

本轮交付条件/来源族台账、回顾缺口队列、已有全疾病范围审计、共同隔离的全疾病预训练输入和新增复合体三组对照。不训练预训练模型，不改变C0默认或声称新增独立功能验证。

CPU/Python3.11；以相对路径manifest迁移、重建虚拟环境。原GO/BioGRID/GTEx外部资料角色保留。新复合体raw的许可尚未完整核验，不将其直接打包公开再分发。
