# 2026-10-26 公开数据里程碑

本轮响应“先执行公开数据方案”，新增独立入口，不改动历史算法、数据或默认排序器。

## 实施范围

配置：`configs/public_data_milestone.yaml`。

五个固定方法在同一 65,692 人类 GeneID 范围内比较：

| 方法 | 定义 |
|---|---|
| human_rwr | 经历史合同校验的人类完整 Reactome RWR |
| human_mouse_fusion | 已冻结的 IMPC+MGI 等权融合 |
| direct_hpo | 同一 HPO 查询种子，通过行归一化 HPO→gene 关系一步投影 |
| direct_rwr_mix | direct_hpo 与 human_rwr 的活动通道 L1 归一化等权平均 |
| direct_dual_mix | direct_hpo 与 human_mouse_fusion 的活动通道 L1 归一化等权平均 |

所有权重在本轮计分前固定。未标注基因不作为确认阴性；保留零分、数字 GeneID 并列排序及 MRR 并列区间。标签仅在预测落盘后读取。既有疾病已被反复用于开发，结果仅用于开发判断。

冠脉案例额外检查疾病家族与允许来源、IC 训练疾病无交集，重新运行 RWR，并针对完整 IMPC+MGI 的 MP 端点重算 UPHENO 匹配。不能把旧 IMPC 匹配表直接覆盖新 MP 端点。待审表型不自动启用；公开疾病查询不代表患者观测。

## 执行与复现

在项目目录用 Python 3.11 环境运行：

```powershell
& '.venv/python.exe' -X utf8 -B scripts/run_public_data_milestone.py --run-id public_data_20261026_reproduction
& '.venv/python.exe' -X utf8 -B scripts/run_public_data_milestone.py --stage verify --run-id public_data_20261026_reproduction
```

同名运行拒绝覆盖。预测写入 `data/processed/public_data_milestone/<run-id>/`，合同、对照、补数 CSV 写入 `outputs/public_data_milestone/<run-id>/`。历史原始数据均只读。准备阶段不读取患者、GWAS 或参考阳性表；预测后才读取报告用途的这些公开证据。

首轮准备时发现两个历史合同使用不同 fingerprint 格式，新入口兼容两者但仍严格核对已记录 bytes 与 SHA256。原始表中的多来源重复 HPO 按历史 seed builder 的 max frequency 规则聚合，原始重复行全部另存审计。两者均为兼容处理，不更改旧实验定义。

## 产物与边界

产物包括完整排序、逐病指标、参考阳性诊断、小样本数量清单、冠脉来源边、13 项待审表型、GWAS 研究待审队列、精确性状未映射队列和临床空模板。

`--stage verify` 校验冻结输入、代码、产物哈希和完整预测数量。新投影/融合通过合成测试；历史对照指标必须逐病逐项精确复现。发布包另含独立预测复算记录与全量测试日志。

上述产物不增加已批准的独立验证证据，不构造患者数据，也不证明机制因果关系。学习式替代模型和小样本适配进入后续阶段，须按执行方案固定训练和验证协议。

## 本次正式结果

正式运行 `public_data_20261026_v2`：451 个疾病、216 个家族、每病 65,692 候选，保存 29,627,092 行新预测。

MRR：human_rwr 0.065602；human_mouse_fusion 0.070701；direct_hpo 0.059583；direct_rwr_mix 0.061857；direct_dual_mix 0.061419。直接等权混合没有改善结果，保留已有比较基线。568 条范围内参考关系中，259 条无直接查询支持；207 条直接证据 Top-500 关系中，15 条经过 RWR 掉出 Top-500。结果仅用于开发，未作为独立验证。

冠脉查询直接支持 29 基因、RWR 有分 16,564 基因；完整联合小鼠匹配从原 109 条扩为 2,124 条，支持 5,960 基因。没有可计算准确率的独立答案。

全量测试 752 passed in 52.67s。输出 13 项表型、19 项 GWAS 研究和 87 条精确性状未映射记录的待审队列。数量上可做 1-shot 的疾病 38 个、5-shot 的 6 个，独立性仍待审定。

交付说明、计划、独立复算记录和可查看 CSV 位于本次聊天的 `outputs/公开数据执行_20261026/`；原项目内完整结果保存在正式运行目录。
