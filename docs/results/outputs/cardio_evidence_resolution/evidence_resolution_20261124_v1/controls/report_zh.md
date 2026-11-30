# 固定拓扑统计能力检查

使用实际C0稀疏传播、Leiden完整重选和选择后最大统计。三个固定case为植入局部信号、公共枢纽、超大公共模块；199次有放回Monte Carlo抽样不冒充199个独立生物profile。

```csv
case,nodes,genes,observed_modules,observed_maximum,p_value,planted_core_jaccard,null_draws,unique_null_profiles,null_sampling,repeated_draws_not_independent_biological_profiles,gene_prediction_symmetry_error,oversized_rejections,converged,boundary_error,maximum_residual,passed,synthetic_only,biological_validation
planted_local_signal,96,32,2,1.317274258755045,0.005,1.0,199,59,independent_with_replacement_from_63_fixed_HPO_profiles,True,0.5381852168753559,0,True,0.0,6.19232781370882e-11,True,True,False
shared_hub,96,32,1,0.07490769811759519,0.565,0.1875,199,59,independent_with_replacement_from_63_fixed_HPO_profiles,True,5.551115123125783e-17,0,True,0.0,5.763187496676814e-11,True,True,False
oversized_common_module,224,160,0,0.0,1.0,0.0,199,59,independent_with_replacement_from_63_fixed_HPO_profiles,True,2.949029909160572e-17,1,True,0.0,5.307682418576043e-11,True,True,False
```

仅验证这一组合流程在受控合成图中的行为，不证明真实画像可交换或具有生物机制，也不替代真实匹配池资格。
