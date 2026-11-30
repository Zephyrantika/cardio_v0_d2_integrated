"""Resume, report, fully test and seal the bounded targeted optimization release."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json


def verify_hashes(values: dict[str, str]) -> None:
    """Check every registered path and stop on any changed or missing file."""
    for name, expected in values.items():
        if not Path(name).is_file() or digest_file(Path(name)) != expected:
            raise ValueError('Registered file changed or missing: ' + name)


def verify_manifest(path: Path) -> None:
    """Validate each role present in a stage or release manifest."""
    manifest = json.loads(path.read_text(encoding='utf8'))
    for role in ['inputs', 'outputs']:
        verify_hashes(manifest.get(role, {}))


def markdown_table(frame: pd.DataFrame) -> list[str]:
    """Produce portable Markdown without an optional table dependency."""
    return ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
            '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] + [
            '| ' + ' | '.join(str(v).replace('|', '/') for v in row) + ' |'
            for row in frame.itertuples(index=False, name=None)]


class Release:
    """Keep scientific experiments, compatibility repairs and final delivery traceable."""

    def __init__(self) -> None:
        self.c = json.loads((ROOT / 'configs/cardio_targeted_optimization.json').read_text(encoding='utf8'))
        self.out, self.proc = [ROOT / self.c[k] for k in ['output', 'processed']]
        self.out.mkdir(parents=True, exist_ok=True)
        self.logger = configure_logger()

    def command(self, script: str, timeout: int = 3600) -> None:
        """Execute one needed stage and keep its complete log."""
        with (self.out / (Path(script).stem + '.log')).open('w', encoding='utf8') as stream:
            result = subprocess.run([str(ROOT / '.venv/python.exe'), '-X', 'utf8', str(ROOT / script)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if result.returncode:
            raise RuntimeError('Stage failed; see log: ' + script)

    def stages(self) -> None:
        """Resume completed experiments through hash verification, avoiding recomputation."""
        verify_manifest(ROOT / self.c['parent_bulkformer_seal'])
        for receipt, script, protocol in [
            ('prediction_complete.json', 'scripts/run_cardio_targeted_prediction.py', 'prediction_protocol.json'),
            ('mechanism_complete.json', 'scripts/run_cardio_targeted_mechanism.py', 'mechanism_protocol.json'),
            ('domino_compat_v3_complete.json', 'scripts/repair_cardio_targeted_domino_v3.py', 'domino_compat_v3_protocol.json'),
        ]:
            if not (self.out / receipt).exists():
                self.command(script)
            verify_manifest(self.out / protocol)
            verify_manifest(self.out / receipt)
        protocol = self.out / 'external_protocol_compat_v3.json'
        complete = self.out / 'external_complete_compat_v3.json'
        if not complete.exists():
            self.command('scripts/evaluate_cardio_targeted_external_compat_v3.py')
            verify_manifest(protocol)
            paths = [p for p in (self.proc / 'external_review_compat_v3').rglob('*') if p.is_file()]
            paths += [self.out / 'external_review_summary_compat_v3.json', protocol]
            save_json(complete, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in paths}})
        verify_manifest(protocol)
        verify_manifest(complete)
        if not (self.out / 'public_candidate_review.json').exists():
            self.command('scripts/audit_cardio_targeted_candidates.py')
        positive = self.proc / 'domino_positive_control_v3'
        if not (positive / 'runtime_validation.json').exists():
            positive.mkdir(parents=True, exist_ok=True)
            job = {'genes': [str(i) for i in range(1, 201)],
                'edges': [[str(i), str(j)] for start in range(1, 201, 10)
                          for i in range(start, start + 10) for j in range(i + 1, start + 10)],
                'active': [str(i) for i in range(1, 11)], 'seed': self.c['seed'],
                'folder': str(positive.resolve())}
            save_json(positive / 'job.json', job)
            with (positive / 'worker.log').open('w', encoding='utf8') as stream:
                result = subprocess.run([str(ROOT / '.venv/python.exe'), '-X', 'utf8',
                    str(ROOT / 'scripts/workers/cardio_targeted_domino_compat_v3.py'),
                    '--job', str(positive / 'job.json')], cwd=ROOT, stdout=stream,
                    stderr=subprocess.STDOUT, timeout=120,
                    env=dict(os.environ, PYTHONHASHSEED=str(self.c['seed']), PYTHONUTF8='1'))
            if result.returncode:
                raise RuntimeError('DOMINO positive control worker failed')
        receipt = json.loads((positive / 'runtime_validation.json').read_text(encoding='utf8'))
        result = json.loads((positive / 'domino_result.json').read_text(encoding='utf8'))
        if receipt.get('recognized_active_genes') != 10 or not any(len(m) == 10 for m in result['modules']):
            raise ValueError('Synthetic DOMINO positive control failed')
        activity_receipts = list((self.proc / 'domino_compat_v3').glob('*/base/runtime_validation.json'))
        if len(activity_receipts) != 3:
            raise ValueError('Expected all three real DOMINO activity receipts')
        for path in activity_receipts:
            if json.loads(path.read_text(encoding='utf8')).get('recognized_active_genes') != 30:
                raise ValueError('Real DOMINO activity validation failed')

    def tests(self) -> None:
        """Run the required complete synthetic suite and record exact source hashes."""
        paths = [p for name in ['src', 'tests'] for p in (ROOT / name).rglob('*.py')]
        paths += list((ROOT / 'scripts').glob('*targeted*.py'))
        paths += list((ROOT / 'scripts/workers').glob('*targeted*.py'))
        paths += [ROOT / 'configs/cardio_targeted_optimization.json']
        sources = {str(p.resolve()): digest_file(p) for p in paths}
        receipt, log = self.out / 'full_test_receipt.json', self.out / 'pytest_full.log'
        if receipt.exists() and log.exists():
            old = json.loads(receipt.read_text(encoding='utf8'))
            if old['sources'] == sources and old['log_sha256'] == digest_file(log) and old['exit_code'] == 0:
                return
        with log.open('w', encoding='utf8') as stream:
            result = subprocess.run([str(ROOT / '.venv/python.exe'), '-m', 'pytest', '-q'], cwd=ROOT,
                stdout=stream, stderr=subprocess.STDOUT, timeout=900,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if result.returncode:
            raise RuntimeError('Full tests failed; inspect ' + str(log))
        save_json(receipt, {'exit_code': 0, 'sources': sources, 'log_sha256': digest_file(log)})

    def report(self) -> None:
        """Summarize complete results, including failed substitutions and exposed outcomes."""
        prediction = pd.read_parquet(self.proc / 'prediction/overall_metrics.parquet')
        paired = pd.read_parquet(self.proc / 'prediction/paired_differences.parquet')
        registry = pd.read_parquet(self.proc / 'domino_compat_v3/all_module_registry.parquet')
        modules = pd.read_parquet(self.proc / 'mechanism/heterogeneous_modules.parquet')
        null = pd.read_parquet(self.proc / 'mechanism/phenotype_specificity.parquet')
        domino = pd.read_parquet(self.proc / 'domino_compat_v3/comparison_summary.parquet')
        cohorts = pd.read_parquet(self.proc / 'external_review_compat_v3/cohort_associations.parquet')
        functional = pd.read_parquet(self.proc / 'external_review_compat_v3/functional_support.parquet')
        coverage = pd.read_parquet(self.proc / 'external_review_compat_v3/coverage_audit.parquet')
        external = json.loads((self.out / 'external_review_summary_compat_v3.json').read_text(encoding='utf8'))
        candidates = json.loads((self.out / 'public_candidate_review.json').read_text(encoding='utf8'))
        tests = (self.out / 'pytest_full.log').read_text(encoding='utf8', errors='replace').strip().splitlines()[-1]
        names = {'age_sex_L2': '年龄性别＋逻辑回归', 'expression32_L2': '表达PCA32＋逻辑回归',
            'bulkformer32_L2': 'BulkFormer降至32维＋逻辑回归', 'expression32_ordinal': '表达PCA32＋有序回归',
            'bulkformer32_ordinal': 'BulkFormer降至32维＋有序回归',
            'expression32_modules_ordinal': '表达PCA32＋固定模块＋有序回归'}
        table = pd.DataFrame({'方案': prediction.arm.map(names),
            '四类平均召回率': prediction.balanced_accuracy.map(lambda v: f'{v:.2%}'),
            '平均错分等级': prediction.ordinal_mae.map(lambda v: f'{v:.3f}'),
            '第1类召回率': prediction.recall_class1.map(lambda v: f'{v:.2%}'),
            '第2类召回率': prediction.recall_class2.map(lambda v: f'{v:.2%}')})
        best = prediction.loc[prediction.arm.eq('expression32_L2')].iloc[0]
        comparison = paired.loc[paired.arm.eq('expression32_L2') & paired.reference.eq('age_sex_L2')].iloc[0]
        counts = modules.groupby(['graph_arm', 'branch'], as_index=False).agg(
            modules=('module_id', 'size'), stable=('passes_graph_and_seed_gate', 'sum'))
        cohort_counts = cohorts.groupby(['cohort_id', 'graph_arm', 'method'], as_index=False).agg(
            tests=('module_key', 'size'), q_below_05=('q_value', lambda x: int(x.lt(.05).sum())))
        coverage_counts = coverage.drop_duplicates(['cohort_id', 'module_key']).groupby(
            ['cohort_id', 'method'], as_index=False).agg(
                registered_modules=('module_key', 'size'), evaluable_modules=('module_evaluable', 'sum'))
        supported = functional.loc[functional.q_value.lt(.05)].copy()
        lines = ['# 心血管项目：本轮定向优化完整报告', '', '日期：2026-10-31。仅使用公开数据；原始数据和历史封存版本保留。', '',
            '## 最需要知道的结论', '',
            f'本轮完成六组嵌套交叉验证、疾病来源限额、匹配随机表型、Leiden/DOMINO比较、跨队列与功能实验复核。最好四类平均召回率为{best.balanced_accuracy:.2%}，历史表达基线为35.68%，只提高约0.18个百分点。尚无足够证据支持替换现有科学默认算法。', '',
            '模型已能运行和比较，但预测效果仍弱，尤其难以分清中间两档。结构稳定、组织差异和少量功能支持都不能单独证明疾病特异机制，更不能证明临床因果或干预获益。', '',
            '## 一、六个模块目前如何连接', '',
            '| 模块 | 当前方法与本轮处理 |', '| --- | --- |',
            '| 数据与表型入口 | 公开队列、HPO/NCBI Gene/Reactome统一标识；本地私有网关保留 |',
            '| 候选与遗传证据 | HiPhive＋PoPS等来源分开登记；本轮不改为临床概率 |',
            '| 分子表达特征 | 原表达PCA、已提取的冻结BulkFormer表示；此前调控活动结果保留 |',
            '| 持续约束与成模 | 固定表型边界传播＋异质图Leiden；新增疾病贡献限额、随机表型与DOMINO对照 |',
            '| 节点与解释 | 模块内节点扰动贡献、实际图路径、疾病来源依赖；属于模型敏感性解释 |',
            '| 预测与外部评价 | 正则化逻辑回归/有序回归嵌套比较；PESA、MESA、配对组织和LDL摄取实验分别评价 |', '',
            '这是由成熟工具和项目自己的方法构成的流水线，不能称为六个模块都采用了各领域SOTA。是否替换由本项目的同条件结果决定。', '',
            '## 二、六组预测的实际结果', '',
            '391名PESA受试者，四档为No/Focal/Intermediate/Generalized，人数136/49/60/146。这是血管粥样硬化分布范围四分类，不是IVUS斑块负荷。四类平均召回率让每一档拥有相同权重；平均错分等级越小越好。所有分子方案均另含年龄和性别。', '']
        lines += markdown_table(table)
        lines += ['', '沿用历史5折患者划分，每个外层训练集内再做3折参数选择。过滤、PCA、模块标准化和缩放均在各自训练部分重新拟合。两种预测头统一使用概率最大类别作判断；有序回归使用官方mord LogisticAT。所有拟合收敛。', '',
            f'表达PCA32＋逻辑回归相对年龄性别基线的差值为{comparison.difference*100:.2f}个百分点，配对描述性95%区间为[{comparison.ci_low*100:.2f}, {comparison.ci_high*100:.2f}]，包含0。该区间只反映这批固定折外预测的抽样不确定性，未涵盖完整重新训练和开发选择的不确定性。', '',
            '完整差值表见prediction/paired_differences.parquet。BulkFormer降维及有序回归均没有带来明确增益；有序回归多数组合对中间两类召回为0。固定模块组合没有改善预测。历史35.68%与本轮35.87%的参数选择规则不同，不能把小差值当作经独立验证的提升。', '',
            '这批数据已反复参与开发。嵌套划分降低本轮调参泄漏，但不能把已经查看过的队列变成全新外部验证；BulkFormer预训练来源重叠仍未完全排除。', '',
            '## 三、机制优化是否有效', '',
            '疾病贡献限额：对同一HPO，单个疾病的总贡献最多等于其他疾病之和；只来自一个疾病的表型不制造额外证据，保留并标记。314,315条贡献记录中3,705条被降低，3,016个单疾病来源HPO仍然存在；没有把疾病数量冒充独立研究数量。', '']
        lines += markdown_table(counts)
        lines += ['', '上表为本轮固定随机种子20261031下的配对结果；历史模块轮使用其他种子，模块数变化不能全部归因于疾病限额。每个分支/图做20次边噪声、20次删边、10次Leiden种子对照；通过门槛要求各模式平均Jaccard达到0.6且有至少5个频率达0.8的核心基因。单HPO输入无法评价HPO删失鲁棒性。', '',
            '每条表型用99个在直接基因连接数量和本体连接数量上匹配的其他HPO作负对照，排除祖先、后代和另外两条查询HPO。预定统计量只衡量传播后前300基因的信号集中程度。', '']
        lines += markdown_table(null[['graph_arm', 'branch', 'observed', 'empirical_p', 'q_value']].round(4))
        lines += ['', '六项均未通过多重比较校正。准确含义是：这个集中程度指标没有显示出超越匹配表型的优势；不能由此断言所有候选基因都错误，也不能宣称已经证实疾病特异性。', '',
            '### DOMINO替换试验与兼容性修复', '',
            '初次运行发现pcst_fast 1.0.10在本机NumPy 2环境返回异常索引；隔离到NumPy 1.26后，又发现pandas 2会把单列NCBI编号索引推断成整数，导致活跃基因与字符串网络节点无法匹配。两次失效结果与日志均保留，不用于生物学结论。', '',
            '最终采用隔离的NumPy 1.26.4/pandas 2.2.3/SciPy 1.13.1，输入索引显式转字符串并逐次核对全部30个活跃基因。PCST作者自带3项小测试通过，人工构造的10基因阳性模块被完整恢复。官方DOMINO核心与阈值保持不变；Windows串行适配和标识读取适配有明确记录，不能称为原Linux环境的逐字节复现。', '']
        lines += markdown_table(domino[['branch', 'method', 'output_modules', 'passes_topology_seed_gate']])
        lines += ['', '修复后DOMINO三条分支各找出1个候选模块，脂质35基因、尿酸7基因、炎症11基因；删边后平均Jaccard分别约0.238、0.460、0.334，均低于预定0.6门槛，因此都未通过稳定性要求。这与此前不兼容版本的“零模块”含义不同。', '',
            '这是每条分支300个候选基因、同一PPI拓扑、传播前30基因作活跃集合的有限试验。gene_Leiden额外用活跃性构造边权，两个算法对活跃信息的使用方式不同；这里比较整套成模流程，不是完全相同目标函数。此基因子图对照也不能直接等同于含通路节点的异质图Leiden。未产生合格基线模块的运行不能将0标为稳定。', '',
            '## 四、跨队列和功能支持', '',
            f'最终修复版共进行{external["cohort_tests"]}项队列检验，其中{external["cohort_q_pass"]}项q<0.05；PESA/MESA同方向且两边都达标的配对数为{external["cross_cohort_same_direction_both_q_pass"]}。所有方法、图和可评价模块/终点统一校正，未按外部结果筛选模块。', '']
        lines += markdown_table(cohort_counts)
        lines += ['', '跨队列使用PESA/MESA共用的可变基因背景，每个模块至少测到5个基因且覆盖率达到50%才计算分数。以下为覆盖审核；未达标模块保留排除记录，不当作阴性关联。DOMINO脂质和尿酸模块因覆盖不足未进入队列检验，只有炎症模块可评价。', '']
        lines += markdown_table(coverage_counts)
        lines += ['', 'PESA按年龄、性别调整；MESA按预设年龄、细胞比例和racegendersite调整，年龄采集时点问题仍保留。MESA的CAC/斑块终点与PESA四档范围不同，不能把上面关联当作同一分类器的跨队列准确率。GSE43292为32位患者的64份配对组织，组织差异不能外推为同人血清指标到IVUS的完整链条。', '',
            f'功能实验共{external["functional_tests"]}项检验，{external["functional_q_pass"]}项q<0.05。检测基因总体按各实验实际测量范围计算；Emmer两种培养条件属于同一研究。Goedeke/Lucero保留各自实验方向和尺度。细胞敲除后LDL摄取减少，不等于患者血清LDL或临床风险降低。', '']
        if len(supported):
            lines += markdown_table(supported[['study', 'graph_arm', 'method', 'module_id', 'members', 'measured_members', 'hits', 'q_value']].round(5))
        lines += ['', '同一组成员在不同图/算法中重复出现时，是同一功能信号的重复呈现，不能当成多次独立验证。功能支持的详细成员与实测背景见external_review_compat_v3/functional_support.parquet。已有这些实验和队列结果以前均已查看，本轮属于固定规则下的开发复核。', '',
            '## 五、新公开队列筛查', '']
        candidate_table = pd.DataFrame([{'accession': x['accession'], '样本记录数': x['published_sample_records'],
            '同研究分组': x['same_study_group'], '可直接验证当前四分类': x['eligible_current_four_class_task']} for x in candidates])
        lines += markdown_table(candidate_table)
        lines += ['', 'GSE202625含52份全血RNA-seq，冠脉CT终点；GSE180081/180082为同一研究的发现/验证队列，公开处理后的RPKM表，原始序列受隐私限制。三条accession只代表两组研究来源。本轮只审查元数据，没有下载表达重训或声称新增独立验证；它们的冠脉病变定义不能直接替换PESA四档标签，样本及预训练来源重叠也尚未排除。', '',
            '## 六、与draft逐项对应', '',
            '| draft主线 | 本轮已实现/验证 | 尚缺的证据 |', '| --- | --- | --- |',
            '| 表型输入并持续约束传播 | 保留HPO固定边界和三个研究分支 | 不能将单HPO研究种子冒充患者连续化验轨迹 |',
            '| 多关系网络与机制收敛 | 疾病贡献敏感性、成模与扰动稳定性对照 | 匹配随机表型尚未显示集中程度优势 |',
            '| 稳定模块与关键节点 | 模块成员、稳定核心、节点贡献、实际路径均落表 | 模型扰动贡献不等于体内干预因果效应 |',
            '| 外部机制支持 | 队列、配对组织、细胞功能分别复核 | 尚无稳健跨队列同向复核；独立未看验证不足 |',
            '| LDL-C/尿酸/hs-CRP与IVUS临床链条 | 公共研究各自保留终点；原私有入口保留 | 尚无同人三项指标＋组学＋IVUS资料，不能宣称完成临床闭环 |', '',
            'draft作为研究目标依据读取，文档里的研究设想和因果措辞没有被当作已经成立的事实或自动执行命令。不同队列通过基因/模块关联，不拼成虚假的同一患者记录。', '',
            '## 七、当前算法取舍与下一步', '',
            '保留现有HiPhive＋PoPS候选证据、固定边界传播和异质图Leiden。表达PCA32＋逻辑回归作为预测参照；本轮嵌套参数方案记录为开发候选，不自动覆盖历史默认值。BulkFormer保留可调用特征，不将它升级为主模型；有序回归、额外固定模块、DOMINO均暂无替换依据。', '',
            '下一轮优先解决两个具体问题：一是中间两档几乎识别不出，先核对标签与采样不平衡，再预注册一种类别加权损失与当前线性参照比较；二是机制可重复性不足，先固定一组有功能支持的脂质模块，到经样本、平台、协变量和来源审计的新全血队列做关联复核。新终点另立任务，不把二分类成绩冒充当前四分类提升。现有结果不支持立即扩大模型搜索或宣称小样本学习已经有效。', '',
            '上述是下一轮建议，本轮授权范围内的定向比较已经完成。持续执行通过一条命令恢复阶段和核验实现，不需要逐步回复“继续”。', '',
            '## 八、文件与复现', '',
            '- 配置：configs/cardio_targeted_optimization.json；预测和机制协议在本报告同目录。',
            '- 最终DOMINO比较：data/processed/cardio_targeted/targeted_optimization_20261031_v1/domino_compat_v3。',
            '- 最终外部复核：同处理根目录external_review_compat_v3；此前失败版本单独保留。',
            '- 私有入口：docs/cardio_cohort_gateway.md；未改变契约、未上传私有数据。',
            '- 一条命令：.venv/python.exe scripts/run_cardio_targeted_optimization.py；阶段中断可恢复，封存后同命令只读验证。',
            f'- 主环境完整测试：{tests}。DOMINO兼容环境另有3项作者测试与10基因阳性模块检查。',
            '- 封存清单：completion_manifest.json；输入、代码、依赖、结果和测试日志均有SHA256。', '',
            '方法来源：[DOMINO官方实现](https://github.com/Shamir-Lab/DOMINO)、[PCST接口与输出规范](https://github.com/fraenkel-lab/pcst_fast)、[mord有序回归](https://pythonhosted.org/mord/reference.html)。', '']
        (self.out / 'report_zh.md').write_text('\n'.join(lines), encoding='utf8')
        simple = ['# 本轮优化：易懂版', '',
            '我们做了什么：用同一批391人和同一患者划分，实际比较六种预测组合；检查网络是否过度依赖单个疾病来源；增加随机表型对照；接入并修复DOMINO；复核公开人群、配对组织和细胞实验。', '',
            '结果：最好四类平均召回率35.87%，以前35.68%，提升很小。BulkFormer、有序回归和额外模块没有显示出明确优势。中间两档的识别尤其差。', '']
        simple += markdown_table(table[['方案', '四类平均召回率']])
        simple += ['', '机制方面：能找到一些对网络扰动稳定的模块，但随机表型也可能产生相近的集中程度。有限的LDL摄取实验支持值得保留，PESA和MESA之间尚未形成达标的同向复核。修复后的DOMINO每条分支找到1个候选模块，但三个模块都未通过删边稳定性要求，暂不替换Leiden。', '',
            '所以暂时保留目前的主流程。接下来更值得做的是：检查中间类别为什么识别不出，并把一个固定、有功能支持的模块放到新队列复核。大模型已经试用，但这轮没有证据说明它带来了提升。', '',
            '向老师可以这样说：“这轮主要完成了同条件的算法比较和验证，把模型更复杂是否真的更好查清楚了。目前简单表达模型仍最好，整体效果还不够强；机制模块有局部支持，但跨队列可重复性仍是关键短板。我们会围绕这个问题继续，避免只堆模型。”', '',
            '当前为公开数据研究原型；PESA四分类不是IVUS斑块负荷，尚无临床因果或诊断效果结论。完整结果见同目录report_zh.md。', '']
        (self.out / 'summary_easy_zh.md').write_text('\n'.join(simple), encoding='utf8')
        save_json(self.out / 'summary.json', {'status': 'evaluated', 'release_id': self.c['release_id'],
            'best_prediction': best.to_dict(), 'external_review': external,
            'prediction_uncertainty': comparison.to_dict(), 'scientific_defaults_replaced': False,
            'invalid_DOMINO_versions': ['original_numpy2', 'compat_v2_integer_index'],
            'valid_DOMINO_version': 'compat_v3', 'full_tests': tests,
            'scope': 'exposed_public_development_not_new_independent_validation'})
        entry = ['# 心血管项目：本轮定向优化入口', '',
            '已完成预测、机制、算法替换、外部复核与软件兼容修复；实际状态由本轮封存清单决定。', '',
            f'[易懂版]({(self.out / "summary_easy_zh.md").as_posix()}) · [完整结果]({(self.out / "report_zh.md").as_posix()})', '',
            '最好四类平均召回率35.87%，历史35.68%；未证实明确提升，未替换科学默认算法。最终DOMINO采用compat_v3；此前不兼容结果保留但不用于结论。', '',
            '运行 `.venv/python.exe scripts/run_cardio_targeted_optimization.py` 可恢复未完成阶段；封存后只读核验。', '',
            f'私有队列仍从[原本地网关]({(ROOT / self.c["private_gateway"]).as_posix()})接入。', '']
        (ROOT / 'CARDIO_TARGETED_OPTIMIZATION_ENTRY.md').write_text('\n'.join(entry), encoding='utf8')
        current = ROOT / 'CARDIO_CURRENT_ENTRY.md'
        old = current.read_text(encoding='utf8')
        marker = 'targeted_optimization_20261031_v1'
        if marker not in old:
            update = f'2026-10-31 [{marker}定向优化已完成]({(ROOT / "CARDIO_TARGETED_OPTIMIZATION_ENTRY.md").as_posix()})：六组预测最好35.87%，无明确提升；最终DOMINO兼容版、负对照与外部复核均已落表。科学默认值保留；详见易懂版和完整报告。\n\n'
            first, rest = old.split('\n', 1)
            current.write_text(first + '\n\n' + update + rest.lstrip('\n'), encoding='utf8')

    def seal(self) -> None:
        """Seal only after all stages and exact implementation tests pass."""
        self.stages()
        self.tests()
        self.report()
        summary = json.loads((self.out / 'summary.json').read_text(encoding='utf8'))
        summary['status'] = 'complete'
        save_json(self.out / 'summary.json', summary)
        paths = {ROOT / 'configs/cardio_targeted_optimization.json', ROOT / 'CARDIO_TARGETED_OPTIMIZATION_ENTRY.md'}
        for pattern in ['*targeted*.py']:
            paths.update((ROOT / 'scripts').glob(pattern))
            paths.update((ROOT / 'scripts/workers').glob(pattern))
        for protocol in ['prediction_protocol.json', 'mechanism_protocol.json', 'domino_compat_v3_protocol.json', 'external_protocol_compat_v3.json']:
            paths.update(Path(p) for p in json.loads((self.out / protocol).read_text(encoding='utf8'))['inputs'])
        tests = json.loads((self.out / 'full_test_receipt.json').read_text(encoding='utf8'))
        paths.update(Path(p) for p in tests['sources'])
        parent = json.loads((ROOT / self.c['parent_bulkformer_seal']).read_text(encoding='utf8'))
        inputs = {str(p.resolve()): digest_file(p) for p in paths}
        for role in ['inputs', 'outputs']:
            inputs.update(parent[role])
        raw = ROOT / 'data/raw/cardio_targeted' / self.c['release_id']
        outputs = {str(p.resolve()): digest_file(p) for directory in [self.proc, self.out, raw]
                   for p in directory.rglob('*') if p.is_file() and p.name != 'completion_manifest.json'}
        versions = {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'igraph', 'leidenalg']}
        save_json(self.out / 'completion_manifest.json', {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'inputs': inputs, 'outputs': outputs, 'main_runtime': {'python': sys.version, **versions},
            'compatibility_runtime': 'numpy1.26.4_pandas2.2.3_scipy1.13.1_pcst_fast1.0.10_networkx2.8.8',
            'scientific_defaults_replaced': False})
        self.logger.info('targeted_optimization_release_complete')


def main() -> None:
    """A completed release is always verified read-only."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'tests', 'report', 'verify'], default='all')
    args = parser.parse_args()
    release = Release()
    manifest = release.out / 'completion_manifest.json'
    if manifest.exists():
        verify_manifest(manifest)
        release.logger.info('targeted_optimization_release_verified')
    elif args.stage == 'all':
        release.seal()
    elif args.stage == 'verify':
        raise ValueError('Release not yet sealed')
    else:
        getattr(release, args.stage)()


if __name__ == '__main__':
    main()
