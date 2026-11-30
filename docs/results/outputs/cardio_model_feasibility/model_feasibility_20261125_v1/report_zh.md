# 功能基因与机制模块：实际输入核查结果

2026-11-25。执行了资源获取、资格核对和现有参照完整性复核。新方法尚未生成可评价排名，不能报告功能指标提升或下降。

## 分支决定

- pinnacle：stopped_input_gate；official_article_inventory; precomputed_numeric_embeddings; exact_HuH7_context; NCBI_gene_mapping_and_coverage; resource_license。
- carnival：input_prepared_official_execution_stopped；official_CARNIVAL_R_package_not_installed_in_existing_isolated_runtime; no_official_supported_CPLEX_CBC_or_Gurobi_executable_available; qualified_directed_signed_PKN_not_acquired。

具体网络响应、环境检查、表达对比/留出输入以各分支summary与Parquet审计为准；输入准备不等于官方模型运行。

## 当前已核验的旧参照

以下是上一轮封存结果，非本轮新增模型成绩。

| study_id | method | measured_genes | assay_hits | AP | top100_hits | top500_hits | recall_at_500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Emmer2021 | HiPhive_all_primary | 19353 | 75 | 0.00981089913137 | 2 | 5 | 0.0666666666666666 |
| Emmer2021 | C0_mechanism_reference | 19353 | 75 | 0.0133781229586629 | 3 | 9 | 0.12 |
| Goedeke2021 | HiPhive_all_primary | 19322 | 314 | 0.0172939324682484 | 2 | 8 | 0.0254777070063694 |
| Goedeke2021 | C0_mechanism_reference | 19322 | 314 | 0.0192829191521653 | 2 | 13 | 0.0414012738853503 |

## 本轮能得出的结论

完整事实保留111,976条、13条件、5研究；目录65,692基因。未因资源未覆盖而删评价分母。
本轮新增排名0、新训练模型0、新独立验证机制0。PINNACLE资源不可用不能解释为其算法无效；CARNIVAL准备的活动输入也不能解释为机制已验证。
HiPhive主入口和C0图均经SHA256核验，未替换默认。旧功能材料已暴露，保持开发角色。

## 下一步触发条件

PINNACLE：取得作者真实冻结向量、标识表、细胞标签及许可后再登记适用细胞和无训练对照。
CARNIVAL：官方R包/兼容求解器、可靠有向正负PKN齐备后才运行有限校准；独立验证还需要未用于求解的合格响应。
暂不训练Speos或小排序器。新模块不自动满足持续HPO约束、表型特异性、模块稳定性与节点贡献要求。
