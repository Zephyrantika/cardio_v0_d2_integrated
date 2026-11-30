# 公开数据优化执行入口

运行版本：`data_opt_20261116_v1`。方案见[完整数据优化方案](docs/cardio_data_optimization_complete_plan_20261116.md)。

执行或中断续跑：

```powershell
python scripts/run_cardio_data_optimization.py
```

完成后同命令只读核验，也可显式执行：

```powershell
python scripts/run_cardio_data_optimization.py --stage verify
```

实际完成状态以[封存清单](outputs/cardio_data_optimization/data_opt_20261116_v1/completion_manifest.json)为准；结果见[执行报告](outputs/cardio_data_optimization/data_opt_20261116_v1/report_zh.md)、[各分支资格与缺口](outputs/cardio_data_optimization/data_opt_20261116_v1/readiness.json)。

本轮完成公开细胞背景、原代肝脏背景、程序—功能匹配、遗传区域资格和固定组织复核的数据准备。原代肝脏表达是处理后的log2CPM；CCLE为RMA，不能混作原始计数或直接比较阈值。外部验证整项研究及其对照均与模型输入隔离；已暴露资料保留回顾性质。

本轮不训练新模型，不将表达表直接乘入传播，不宣称排名改善。共定位只有资格足够才能计算；缺少匹配实验不生成机制真值。新的完整效果比较需单独冻结适配方法与输入通道。

服务器使用Python 3.11和仓库相同依赖，复制封存清单中全部相对路径输入/输出，保持目录结构。无GPU要求；不依赖本机用户目录或绝对盘符。历史原始文件、算法与封存结果保持只读。
