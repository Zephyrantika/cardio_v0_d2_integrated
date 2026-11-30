# 方向二（v1d2）完整整合说明

2026-11-30。此前仓库里只有 `undergraduate_integration.py` 的核心邻居交换移植，缺完整的 26 候选选点、100 次扰动共识与 A/B/C 分级。本次把方向二的完整冻结包并入仓库，并提供桥接层与命令行入口。

## 一、目录结构

```
v0_Direcion2Version/
├── v1d2_full/                    方向二完整冻结包（105 MB）
│   ├── src/phenotype_modules_v0/ 库代码（34 个文件）
│   ├── code/                     61 个脚本（65–121 号）
│   ├── outputs/                  运行输入与结果
│   │   ├── scores/               五折分数矩阵（44.6 MB）
│   │   ├── partitions/           100 次扰动划分
│   │   ├── modules_doc/          基线模块
│   │   ├── lam_refine/           26 组候选精修结果
│   │   ├── consensus/            共识输入
│   │   ├── pareto_r1/            最终选点模块
│   │   ├── refined_grading/      五折分级结果
│   │   └── pareto/               同口径基线
│   ├── data/chain/               整合后的 10 张表
│   ├── v0_lite/                  上游最小数据（图、转移矩阵、GO、折划分）
│   ├── tables/                   模块总表与结果表
│   └── docs/                     方法、复现审计、接口规范
├── src/cardio_mechanism_system/v1d2_full.py   桥接层
└── scripts/run_v1d2_full.py                   命令行入口
```

`v1d2_full/` 是自包含的：不需要外部上游项目，`--v0-root` 指向其中的 `v0_lite/` 即可。

## 二、四个入口

| 命令 | 作用 | 输出 |
|---|---|---|
| `--stage table` | 导出模块总表（452 行） | `outputs/v1d2_module_table.csv` |
| `--stage grade --disease MONDO:xxxx --fold N` | 查某个疾病已冻结的分级结果 | 标准输出 JSON |
| `--stage reproduce --fold N --draws 100 --runs 20` | 重跑单折（选点 + 分级） | `v1d2_full/outputs/refined_grading/fold_N_v1d2_full/` |
| `--stage five-fold --draws 100 --runs 20` | 五折依次重跑并汇总 | `v1d2_full/outputs/v1d2_five_fold.json` |

示例：

```powershell
$env:PYTHONPATH = "src"
python scripts/run_v1d2_full.py --stage table
python scripts/run_v1d2_full.py --stage grade --disease MONDO:0007269 --fold 0
python scripts/run_v1d2_full.py --stage reproduce --fold 0 --draws 100 --runs 20
```

注意：`--draws` 决定 p 值地板。10 次抽样地板是 0.0909，A 级必然为 0；要复现 72.5%（fold 0）必须用 100 次，单折约 20–40 分钟。

## 三、与旧移植的关系

`src/cardio_mechanism_system/undergraduate_integration.py` 的 `refine_module` 保留不动，仍是“只做邻居交换”的局部实现，可继续用于小规模对照。

要完整流程（选点、共识、分级、A/B/C）时改用本说明的命令行入口。两者不冲突：前者是算法片段，后者是完整流水线。

## 四、冻结结果

`v1d2_full/tables/module_table.csv`：452 行，A 226 / B 93 / C 133。

五折对照（基线 vs 选点）：21.9%（99/452）对 50.0%（226/452），增 140 减 13，McNemar p=4.6×10⁻²⁸。逐折见 `v1d2_full/docs/FIVE_FOLD_SUMMARY.md` 第十二节，复现过程见 `REPRO_AUDIT.md`。

## 五、边界

可靠性分数只对进入候选集的基因有意义，已知基因的传播分位中位为 0.94（前 6%），top-200 只覆盖约三成，因此本方向不改善召回。

A 级阈值（p≤0.01、复现率≥0.7）按 STRING 700 的分布定。换网络（例如 STRING 900）后绝对水平会大幅下降，需按新数据重新校准阈值后再比较。

GWAS 类证据要在度数匹配口径下解释；跨网络只能做社区富集，不能比成员重合。


## 六、轻量验证（不重跑模型）

新增两个阶段，用来快速确认整合完整且方法优于基线。

**完整性清点**

```powershell
python scripts/run_v1d2_full.py --stage verify
```

逐项检查 14 个必需文件（包入口、73/85/91 号脚本、分数矩阵、扰动划分、基线模块、候选精修、最终选点、两条分级结果、数据链、上游图、模块总表），并统计规模。实测：全部存在，105.5 MB，脚本 61 个、包内 py 17 个、文档 14 份、结果表 6 张。

**冻结结果对照**

```powershell
python scripts/run_v1d2_full.py --stage compare            # 五折合并
python scripts/run_v1d2_full.py --stage compare --fold 0   # 单折
```

从随包发布的逐疾病分级表重算基线与方法在 A 级、z 中位、p≤0.01 比例、复现率≥0.7 比例、hub 中位上的差异。实测五折：基线 99/452 = 21.9%，方法 226/452 = 50.0%，差 28.1 个百分点；逐折比值 1.57、2.79、2.97、4.50、1.79。

这一阶段只读冻结结果，秒级完成；要验证代码能否重算，用 `--stage reproduce --fold 0 --draws 100`（约 20–40 分钟）。
