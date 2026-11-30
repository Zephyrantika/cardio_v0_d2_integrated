# HiPhive主排序与C0机制分析

2026-11-25起，系统推荐入口改为官方HiPhive完整模式主排序，加独立C0持续表型约束传播和Leiden模块分析。此改动按用户指定的系统分工实施，没有融合分数、训练新权重或用已查看的测试集选择human-only模式。历史C0入口和封存结果保留。

## 直接查询

输入仍为JSON列表，每行含`hpo_id`、正数`weight`和`source`。两引擎使用同一套有效、去重及去冗余祖先HPO；HiPhive使用HPO集合，连续权重只进入C0。

PowerShell示例，资源目录按实际机器设置：

```powershell
$env:CARDIO_EXOMISER_HOME = 'D:/projects/CardioMechanism_Model-main-fixed/.cache/comparators'
.venv/python.exe -X utf8 scripts/query_cardio_primary.py --input examples/cardio_integrated_query.json --output outputs/my_primary_query
```

也可传`--resource-root`替代环境变量，`--java`指定Java 21可执行文件，`--port`指定未占用端口。默认仅监听127.0.0.1:18085；入口校验本地JAR、数据库和HPO哈希，自动启动自己拥有的服务并在完成或失败后关闭。已有未知服务不接管。缺资源或官方评分失败明确退出，不回退为C0主排序。输出目录必须新建或为空，禁止写入data/raw。

## 读哪些输出

| 文件 | 含义 |
| --- | --- |
| gene_rankings.parquet | 官方HiPhive完整模式主排名，全部65,692候选 |
| top100_genes.csv | 方便查看的前100名 |
| ranking_audit.parquet | 未映射、异常或重复官方结果审计 |
| official_request.json和official_response.json | 本次实际请求及官方响应，不复用其他查询缓存 |
| accepted_phenotypes.parquet和input_audit.parquet | 两引擎实际使用的HPO集合及清洗记录 |
| ranking_concordance.parquet | 同一基因的HiPhive分数/排名与C0分数/排名 |
| mechanism/ | 未改变的C0排名、候选模块、数值轨迹支持及真实网络路径 |
| query_manifest.json | 输入、资源、图资产、输出哈希与验证范围 |

官方已评分基因优先，再按原分数降序、数值NCBI Gene ID处理同分；未映射基因保留尾部。分数不是概率。mechanism中的路径解释本地网络支持，不能当作HiPhive内部决策解释。新查询不自动继承旧模块的显著性、稳定性、删点或临床验证。

## 验收和效果

```powershell
.venv/python.exe -X utf8 scripts/run_cardio_primary_acceptance.py --resource-root $env:CARDIO_EXOMISER_HOME
.venv/python.exe -X utf8 scripts/run_cardio_primary_acceptance.py --verify
.venv/python.exe -m pytest -q
```

真实结果在`outputs/cardio_primary/primary_20261125_v1/acceptance/`。四个当前画像重新调用官方完整模式；全部C0连续分数与模块另行精确核对。功能筛选在预测冻结之后评价，保留13条件和失败结果。451疾病是已有知识恢复结果的独立全量重放，不称新增盲测或本轮重新调用451次服务。

[实际效果完整说明](docs/cardio_primary_ranking_results_20261125.md)：疾病知识恢复MRR为0.756742；当前脂质画像的Emmer/Goedeke功能Top500命中为5/75、8/314，低于C0的9/75、13/314，不能概括为所有任务都提升。

## 服务器迁移

代码使用Python 3.11、CPU；官方组件另需Java 21和Exomiser 15.1.0、2512 phenotype数据库。将资源放在服务器任意目录，通过环境变量或参数传入；配置里不写本机绝对路径，不复制Windows虚拟环境。数据库有较大磁盘需求，见原来源文件与哈希；本次没有重新下载或复制13GB压缩包。

```bash
export CARDIO_EXOMISER_HOME=/srv/biomed/exomiser
python scripts/query_cardio_primary.py --input examples/cardio_integrated_query.json --output outputs/my_primary_query --java /usr/bin/java
```

未执行Linux实跑。仅需不带Java的C0网络研究时，仍可显式使用`scripts/query_cardio_next.py`，它保持原算法和输出合同；不把它误认成新主排序入口。
