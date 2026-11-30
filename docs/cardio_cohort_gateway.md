# 公共研究输入与私有数据入口

项目根目录为 `D:/projects/phenotype-network-v0`。当前临床数据为空，下面接口已实现并用公共数据复核。

## 数据格式

使用 UTF-8 CSV 或 Parquet 长表，一行一个测量：

| 字段 | 含义/要求 |
| --- | --- |
| subject_id | 全局脱敏患者编号，字符串；同人不同访视保持一致 |
| site_id / visit_id | 中心、访视编号，字符串 |
| index_time | 本次预测/研究索引时间，ISO8601，含 Z 或 +08:00 时区 |
| measurement_time | 采样时间，同样显式时区；不得晚于索引时间 |
| feature | ldl_c、uric_acid、hs_crp |
| value | 有限、非负数；缺失保留为空 |
| unit | LDL：mg/dL 或 mmol/L；尿酸：mg/dL 或 umol/L；hsCRP：mg/L 或 mg/dL |
| assay_scale | 实际实验室/检测平台标识，需与审核后的兼容配置一致 |

subject_id 不应包含姓名、身份证或联系方式。CSV 按字符串读取主键以保留前导零。

## 可执行命令

在项目根目录使用 PowerShell：

```powershell
.venv/python.exe scripts/run_cardio_cohort_gateway.py --template --output D:/cardio_private/templates
.venv/python.exe scripts/run_cardio_cohort_gateway.py --input D:/cardio_private/measurements.csv --output D:/cardio_private/run_001
```

第二条命令可在未审核兼容性时运行：会产生完整审计，阻止生成不适用的信号。不会自动填阈值、把缺失当正常或输出疾病概率。

实验室兼容配置填写 reviewer、reference_id、population 和各特征的 slope/intercept/支持区间。兼容性指测量能否换算为 NHANES 2017 参考尺度；单位转换与平台差异是两个问题。没有证据不能简单把 slope=1、intercept=0 设为已审核。已知私有平台与参考量纲可比后可运行：

```powershell
.venv/python.exe scripts/run_cardio_cohort_gateway.py --input D:/cardio_private/measurements.parquet --compatibility D:/cardio_private/laboratory_compatibility.json --output D:/cardio_private/run_002 --infer --maximum-episodes 100
```

默认推断上限为 10 个可评价访视；超过上限会报错，不会悄悄只跑前十个。模板和审核采用本地文件；程序不向外部服务传送患者数据。

## 时间、缺失与重复

默认 lookback_days=365 是软件研究窗口，非临床标准，可用 `--lookback-days` 事先固定。只在窗口内选择每特征最近的有效测量；最近时刻并列多条均拒绝，要求上游明确裁定。晚于索引时间、错误单位、无效数值、平台不兼容都写入逐行审计。使用同一访视的索引时间，避免看到未来测量。

研究入口保守要求三个特征完整、可比后才推断；缺一个不会用零替代。三者均没有参考分布上偏离时登记为无阳性研究信号，不强行启动网络。hsCRP 超过旧公共实验 20 mg/L 共同支持范围时拒绝此次参考编码，不能外推冒充临床结论。

## 参考编码与实际算法

参考分布为已冻结 NHANES 2015–2016 加权分布，原始检验值已转换至 2017 尺度。用固定 CDF 得到 `max(0,2*CDF-1)`，再按个体归一化进入持续表型约束的 clamped harmonic diffusion；绝对幅度和总和另存。单表型下归一化会消除幅度；此接口没有宣称改善严重度预测。生成全候选机制支持排序、未验证模块和真实图路径。新模块没有经过扰动验收，显式标为 stability_evaluated=false。

新输入的 HiPhive 必须以真实 HPO 集另行调用官方引擎。此入口不会复用另一个查询的 HiPhive 分数，也不会未经验证自动混合成疾病概率。旧官方 HiPhive、PoPS 融合与现有临床校准入口 `scripts/run_clinical_signal.py` 均保留。

## 分组与结局隔离

默认 subject_hash 固定 60/20/20 患者划分登记，同人所有访视同组。它不会训练模型，也不代表做完时间或跨中心验证。

```powershell
.venv/python.exe scripts/run_cardio_cohort_gateway.py --input D:/cardio_private/measurements.csv --output D:/cardio_private/temporal_001 --split-mode temporal --cutoff 2025-01-01T00:00:00+08:00
.venv/python.exe scripts/run_cardio_cohort_gateway.py --input D:/cardio_private/measurements.csv --output D:/cardio_private/site_001 --split-mode site_holdout --holdout-site hospital_B
```

时间划分中，同人访视跨过时间界限会登记 excluded_spans_temporal_boundary，避免同人同时进入训练和测试。中心划分中，指定中心全部留出；跨中心重复患者需要先统一身份。

IVUS/斑块/事件结局单独保存，字段为 subject_id/site_id/visit_id/outcome_time/endpoint/value/unit。可用 `--outcomes` 注册，结局不会传入编码器。当前要求结局严格晚于索引时间，仅支持未来结局登记；同次 IVUS 的横断面关联需另开研究协议，不能绕过这个时间约束。临床分析开始前还需冻结终点、缺失/用药处理、患者划分、基线模型、判别与校准评价。

## 产物与适用边界

输出包括 episodes.parquet、measurement_audit.parquet、subject_partitions.parquet、validation_receipt.json；指定结局时另有独立结局台账；指定推断时有 mechanism_inference 目录。私有输出建议放在项目外的专用本地目录。公开交付打包使用固定白名单，不包含任意用户传入目录。

当前交付已验证全部 4,289 人/12,867 行公共编码，3,602 人有阳性研究信号，三个实际图推断与既有例子排序一致。这证明接口复用正确，不证明临床准确率。公共数据没有具体采样日期，回放使用周期末行政锚点，不能宣称做了前瞻性时间验证。
