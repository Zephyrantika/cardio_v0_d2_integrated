# 当前数据链补充入口

运行版本：`data_chain_20261114_v2`。本轮连接已有证据、补充公开遗传数据，并用固定C0算法检查新增数据是否改善功能排序。

## 先读结果

- [中文结果报告](outputs/cardio_data_chain/data_chain_20261114_v2/report_zh.md)
- [逐基因证据卡](outputs/cardio_data_chain/data_chain_20261114_v2/current_chain_cards.csv)与[逐连接缺口](outputs/cardio_data_chain/data_chain_20261114_v2/current_chain_gaps.csv)
- [完整绝对指标](outputs/cardio_data_chain/data_chain_20261114_v2/functional_metrics.csv)：包含不同查询、条件、方向和评价范围，比较时必须使用同一口径。
- [执行协议](docs/cardio_data_chain_execution_20261114.md)与[先前审计](docs/cardio_data_chain_audit_20261114.md)

## 本轮结论

当前脂质模块296个基因中，255个连接到肝脏QTL测试，25个达到该数据内基因层面FDR门槛；4个连接到匹配的肝细胞主程序及同研究平行功能实验。35个肝细胞靶基因全部保留，不能把同篇平行实验当独立研究或同样本中介链。

取得GLGC LDL的416个位点、5,368条可信集合记录；GTEx肝脏208样本的20,540条基因测试及67,571条可信集合记录。通过索引获取LDLR区域10,250条GWAS、121,995条分子QTL记录。两者分别使用GRCh37/GRCh38；坐标链下载失败，有具体回执，尚未完成变异对齐或共定位。

新增63对脂质HPO—基因关系后，在相同19,314个实测基因、75个LDL-rich命中的背景下，AP从0.01338477降到0.00634951，Top500命中从9降到6。原默认保留，新图仅供诊断。human-only HiPhive是冻结知识对照，不是独立验证。

## 运行与服务器迁移

使用项目原有Python 3.11环境：

```powershell
.\.venv\python.exe scripts/run_cardio_data_chain.py
.\.venv\python.exe scripts/run_cardio_data_chain.py --stage verify
```

Linux服务器使用已配置项目依赖的`python`执行相同脚本。配置位于`configs/cardio_data_chain.json`，所有资产路径相对仓库根目录；无需GPU或新增模型依赖。

迁移须包含配置、源码、执行协议、审计/父版本输入、相关`data/`和`outputs/`，只克隆代码不足以核验。准确依赖清单及哈希见[完成清单](outputs/cardio_data_chain/data_chain_20261114_v2/completion_manifest.json)。完成后的默认运行只核验，不重新下载或改写结果。新实验应使用新运行ID及独立目录。

## 验收与剩余工作

[全量测试回执](outputs/cardio_data_chain/data_chain_20261114_v2/pytest_receipt.json)和[完整日志](outputs/cardio_data_chain/data_chain_20261114_v2/pytest_full.log)随交付保存。封存清单同时保护输入、实现和输出。

下一步遗传分析需取得可靠坐标链，核实祖源、效应尺度和多信号分析输入；肝脏eGene不能替代LDL共定位。尿酸/CRP仍缺相应功能链，当前无同人三化验＋RNA＋IVUS资料。所有已查看功能结果属于开发复核，不宣称新的盲测、临床或因果结论。
