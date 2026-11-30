# 仓库首页更新与清理记录

日期：2026-11-28。

## 文档整理

- README 改为当前 Cardio Mechanism System 总览，明确 HiPhive 主排序与独立 C0 的分工。
- 分别列出疾病知识恢复、LDL 功能筛选和最新五折模块精修结果。
- 原首页完整内容移至根目录 `README_HISTORY.md`，保留原相对链接与历史运行步骤。
- 更新交付说明的历史入口，核对新首页本地链接及查询命令参数。

## 已完成清理

- 删除根目录临时文件 `_draft_extract.txt`、`_draft_range.txt`、`_read_draft.py`、`_read_range.py`。
- 移除 `.codex_tmp/v0_ppt/node_modules` 和 `inspect_tmp/node_modules` 两处目录链接。
  链接指向的外部 Codex 依赖目录仍存在。

## 保留内容与未完成项

原始数据、处理后数据、图、封存结果、官方 HiPhive 知识库、研究环境和迁移包继续保留。
历史配置、代码与文档仍有复现用途。

批量删除临时目录的命令被自动审批拦截，仅返回 `blocked by policy`。
因此 `.codex_tmp/` 仍有 6,563 个实际文件，共 144,839,871 字节（约 138.13 MiB）；
`inspect_tmp/` 空目录也保留。本次未将这部分计为已释放空间。

最新五折完整复现的封存输入、输出哈希核验通过。
全量 `pytest -q`：1,716 passed（189.76秒），一个既有 pytest 缓存写权限警告。
