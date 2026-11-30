# 全疾病轻量监督：真实执行结果

运行：`shared_supervision_20261124_v2`。

状态：`stopped_no_safe_family_development_split`；模型已训练：False；默认C0未改变。

共享来源疾病7119；有合格MENDELIAN正例疾病6035；
可开发疾病6009，未纳入26；
合格唯一DG对6456。不把共享来源总数说成实际训练样本数。

## 分组和隔离

家族规则：topmost_ancestor_with_shared_descendant_count_limit；
最大组比例0.611749；开发资格：False。

UNKNOWN和POLYGENIC源断言没有自动进入主监督；未知基因仅作采样排序参照，不称确认阴性。
每个开发/交叉拟合背景重新计算IC和HPO—基因投影，当前查询及禁用家族不贡献特征。
DG缺论文PMID/日期，不声称已建立时间或论文级独立。

没有形成满足门槛的安全开发分割，因此按停止规则不拟合模型。
不通过随机拆分断言或切开多重归属组件制造训练/验证独立。
