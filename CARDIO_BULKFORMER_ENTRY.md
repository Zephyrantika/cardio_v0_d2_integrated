# BulkFormer恢复与新增实验入口

本轮：`bulkformer_recovery_20261031_v1`。项目位于`D:/projects/phenotype-network-v0`。

魔戒启动后，本地HTTP/SOCKS混合代理`127.0.0.1:17890`可以访问作者Google Drive。官方权重和五个配套资源全部下载成功，大小和SHA256均匹配作者发布清单。原来的连接超时问题已解决。

CPU已经对一个真实PESA样本完成推断：19,973个词表基因中测到19,479个，覆盖率97.53%，输出768维有限数值特征。该检查证明模型可以运行；精度是否提高须看下面的完整队列对照。

- [完整实验报告](outputs/cardio_modular/bulkformer_recovery_20261031_v1/report_zh.md)
- [下载及逐文件校验状态](outputs/cardio_modular/bulkformer_recovery_20261031_v1/acquisition_status.json)
- [单样本真实推断](outputs/cardio_modular/bulkformer_recovery_20261031_v1/smoke_result.json)
- [全队列提取状态](outputs/cardio_modular/bulkformer_recovery_20261031_v1/extraction_status.json)
- [实际结果和完成状态](outputs/cardio_modular/bulkformer_recovery_20261031_v1/summary.json)
- [比较前固定的协议](outputs/cardio_modular/bulkformer_recovery_20261031_v1/protocol.json)

## 资源位置

完整模型目录：`data/raw/cardio_modular/bulkformer_recovery_20261031_v1/bulkformer_bundle`。

`model.pt`为406,165,934字节；其他五个文件为`model_config.json`、`gene_vocab.csv`、`edge_index.pt`、`edge_weight.pt`和`manifest.json`。不能用旧版本词表或图文件混配。

作者来源：[模型下载说明](https://github.com/KangBoming/bulkformer-latest/blob/main/model/README.md)、[官方下载文件夹](https://drive.google.com/drive/folders/1AfekiOBNs6GzPBbA9BDlpuoolZIWbGQ2)。

## 一次运行

```powershell
Set-Location D:/projects/phenotype-network-v0
$env:PATH = 'D:/projects/phenotype-network-v0/.venv/Library/bin;D:/projects/phenotype-network-v0/.venv/Scripts;D:/projects/phenotype-network-v0/.venv;' + $env:PATH
& .external_envs/cardio_modular/Scripts/python.exe -X utf8 scripts/acquire_cardio_bulkformer_bundle.py --proxy http://127.0.0.1:17890
& .external_envs/cardio_modular/Scripts/python.exe -X utf8 scripts/run_cardio_bulkformer_recovery.py
```

全部文件已下载后不依赖网络推断。首条命令复用并校验已有文件，不重复下载；整轮封存后两条命令均只读核验。中断后的样本特征可以按同一协议续算。结果表含上一轮14组对照及本轮4组新增组合，完整768维表示不直接传入最多支持500特征的TabPFN-v2。

本轮保留现有持续表型约束与模块算法。BulkFormer提供表达特征；预测结果不能替代draft要求的稳定机制、关键节点和外部机制支持。旧报告中的“下载失败”保留为当时记录，本轮报告反映恢复后的状态。
