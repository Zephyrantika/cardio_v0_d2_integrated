# 当前数据如何连接

本轮正式入口：[公开主队列调整与验证报告](D:/projects/phenotype-network-v0/outputs/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1/公开主队列调整与验证报告.md)。

主配置：[cardio_mechanism_cohorts.yaml](D:/projects/phenotype-network-v0/configs/cardio_mechanism_cohorts.yaml)。

## 各份数据负责什么

| 数据 | 正式角色 | 实际可以连接的内容 |
| --- | --- | --- |
| PESA | 机制研究主队列 | 同人血液表达、年龄、性别、病变范围分级；另登记同人甲基化样本编号 |
| MESA | 跨队列复核 | 同人单核细胞表达、plaque/CAC及已公开协变量；测量时间仍需核实 |
| NHANES | 三项指标与结局 | 同人 LDL-C、尿酸、hs-CRP、协变量和公开死亡随访 |
| GSE43292 | 配对血管组织支持 | 同一人的斑块表达与邻近早期病变组织表达 |
| 既有功能筛选 | 各自终点的功能参照 | 基因干预与 LDL 摄取等相应实验读数 |
| METSIM / SAMARA | 补充资料 | 继续保留，退出机制主队列候选的优先位置 |

PESA并没有取代NHANES的三项化验。PESA和MESA之间共享基因、模块定义，人员编号只在所属队列中连接。基因相同不代表受试者相同。

## 新目录

数据版本：`D:/projects/phenotype-network-v0/data/processed/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1`。

| 目录 | 内容 |
| --- | --- |
| catalog | 数据资源路径、哈希、队列角色和draft需求对应 |
| cohort | 样本与人员、组学对应表、基因表达、协变量、单独保存的病变标签 |
| analysis | 原有模块成员、覆盖审计、模块分数、全部关联结果与跨队列比较 |
| benchmark | 人员层面的角色分组；同人样本不能跨组 |
| audit | 作者过滤、基因映射、原始字段、未解析记录和配对核对 |

MESA大矩阵与NHANES已整理数据通过 `catalog/resource_catalog.parquet` 引用，物理文件无需复制。旧知识库、网络传播和功能实验继续保存在原版本，作为本轮冻结输入和功能参照。

## 如何使用

```powershell
Set-Location D:/projects/phenotype-network-v0
.venv/python.exe scripts/run_cardio_mechanism_cohorts.py
```

首次运行完成固定协议、下载、处理、比较、全测试和封存；成功封存后再运行只读核验。

```python
from pathlib import Path
from cardio_mechanism_system.mechanism_cohorts import load_cohort_task

store = Path('D:/projects/phenotype-network-v0/data/processed/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1')
task = load_cohort_task(store, 'PESA')
features = task.features
covariates = task.covariates
outcomes = task.outcomes
```

特征读取器拒绝将病变标签混入模块分数表。当前分数在整个队列内部标准化，用于观察性关联；今后若建立预测器，必须另设按人员分组的训练/验证协议，并只在训练集拟合标准化参数。

## 接入私有数据

沿用[私有数据入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)，保持人员、访视、测量时间、单位及实验室尺度检查；IVUS、随访结局和其他评价标签另表提供。

本轮没有同人三项化验、组学及IVUS的完整闭环。PESA的分级是病变分布范围，GSE43292取自颈动脉，两者不能替代冠脉IVUS负荷的验证。
