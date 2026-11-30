# 冻结排序实验：执行兼容补充 V2

保留 V1 补充的四个文件及 execution_compatibility_freeze.json 原哈希。V1 首次续跑在父指标为 pandas.Series 时停止，尚未接受任何不一致结果：Series 直接迭代得到值，缺失排名审计误将数值当字段名调用 startswith。此为映射接口错误。

V2 独立继承原冻结排序类，在精确指标比较前仅增加 expected=dict(expected)，使父 Series 使用字段名迭代。原双缺失排名、候选阳性为0、阳性全部在候选外、所有效果指标为0的检查与全部非缺失字段精确相等要求不变。评分、候选、内层选择、最终规则锁、旧分批缓存均不变。

新 execution_compatibility_freeze_v2.json 在续跑前绑定 V2 代码/入口/测试/本说明，以及 V1 代码/入口/测试/说明和冻结证据、原科学冻结、三外折九内折完成回执和预451最终锁。首次新目录执行须先运行原 run_cardio_evidence_resolution_ranking.py --stage ranking，再运行 run_cardio_evidence_resolution_compatible_v2.py --stage all。已完成目录仅验证哈希。

测试包含真实 pd.Series 的双方缺失合法、非缺失合法、数值变化拒绝、单方缺失拒绝、候选内阳性冲突拒绝，以及完整小型合成流程。V2 不放宽浮点容差、不重选规则，所有结果仍属回顾开发。

