"""Resume, audit, report, test and seal the bounded focused improvement release."""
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
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json, prediction_metrics


SCRIPTS = ['acquire_cardio_focused_public.py', 'prepare_cardio_focused_public.py',
           'run_cardio_focused_prediction.py', 'run_cardio_expression_context.py',
           'evaluate_cardio_focused_modules.py', 'run_cardio_focused_improvement.py']
PROTOCOLS = ['prediction_protocol.json', 'mechanism_protocol.json',
             'new_cohort_preprocessing_protocol.json', 'external_protocol.json']
NAMES = {'age_sex_L2': '年龄性别参照', 'age_sex_balanced': '年龄性别＋类别加权',
         'expression32_L2': '原表达PCA32＋L2', 'pca32_balanced': '表达PCA32＋类别加权',
         'genes500_elasticnet': '500基因＋Elastic Net',
         'genes500_elasticnet_balanced': '500基因＋Elastic Net＋类别加权'}


def verify_hashes(values: dict[str, str]) -> None:
    """Reject any missing or modified registered file."""
    for name, sha in values.items():
        path = Path(name)
        if not path.is_file() or digest_file(path) != sha:
            raise ValueError('Registered file missing or changed: ' + name)


def verify_manifest(path: Path) -> None:
    """Validate the input and output roles of one frozen manifest."""
    value = json.loads(path.read_text(encoding='utf8'))
    for role in ['inputs', 'outputs']:
        verify_hashes(value.get(role, {}))


def table(frame: pd.DataFrame) -> list[str]:
    """Render a small portable Markdown table."""
    return ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
            '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] + [
            '| ' + ' | '.join(str(x).replace('|', '/') for x in row) + ' |'
            for row in frame.itertuples(index=False, name=None)]


class Release:
    """Complete the authorized experiments without changing historical releases."""

    def __init__(self) -> None:
        self.config = ROOT / 'configs/cardio_focused_improvement.json'
        self.c = json.loads(self.config.read_text(encoding='utf8'))
        self.out, self.proc, self.raw = [ROOT / self.c[k] for k in ['output', 'processed', 'raw']]
        self.out.mkdir(parents=True, exist_ok=True)
        self.logger = configure_logger()

    def command(self, script: str) -> None:
        """Execute one missing stage and keep its log."""
        with (self.out / (Path(script).stem + '.log')).open('w', encoding='utf8') as stream:
            result = subprocess.run([str(ROOT / '.venv/python.exe'), '-X', 'utf8',
                str(ROOT / 'scripts' / script)], cwd=ROOT, stdout=stream,
                stderr=subprocess.STDOUT, timeout=7200,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if result.returncode:
            raise RuntimeError('Stage failed; inspect log for ' + script)

    def stages(self) -> None:
        """Reuse completed stages only after verifying their frozen dependencies."""
        verify_manifest(ROOT / self.c['parent_seal'])
        for receipt, script, protocol in [
            ('prediction_complete.json', 'run_cardio_focused_prediction.py', 'prediction_protocol.json'),
            ('mechanism_complete.json', 'run_cardio_expression_context.py', 'mechanism_protocol.json'),
        ]:
            if not (self.out / receipt).exists():
                self.command(script)
            verify_manifest(self.out / protocol)
            verify_manifest(self.out / receipt)
        acquisition = self.out / 'new_cohort_acquisition_complete.json'
        if not acquisition.exists():
            self.command('acquire_cardio_focused_public.py')
        acquired = json.loads(acquisition.read_text(encoding='utf8'))
        if acquired.get('status') != 'complete' or len(acquired['receipts']) != 2:
            raise ValueError('Incomplete raw public acquisition')
        for receipt in acquired['receipts']:
            target = self.raw / receipt['url'].rsplit('/', 1)[-1]
            verify_hashes({str(target): receipt['sha256']})
            local = json.loads(Path(str(target) + '.receipt.json').read_text(encoding='utf8'))
            if local != receipt or not local['TLS_verification']:
                raise ValueError('Raw acquisition receipt differs')
        for receipt, script, protocol in [
            ('new_cohort_preprocessing_complete.json', 'prepare_cardio_focused_public.py', 'new_cohort_preprocessing_protocol.json'),
            ('external_complete.json', 'evaluate_cardio_focused_modules.py', 'external_protocol.json'),
        ]:
            if not (self.out / receipt).exists():
                self.command(script)
            verify_manifest(self.out / protocol)
            verify_manifest(self.out / receipt)

    def audit(self) -> None:
        """Check actual result alignment, counts, isolation and evidence duplication."""
        metrics = pd.read_parquet(self.proc / 'prediction/overall_metrics.parquet')
        oof = pd.read_parquet(self.proc / 'prediction/oof_predictions.parquet')
        folds = pd.read_parquet(ROOT / self.c['pilot'] / 'folds.parquet')
        if len(metrics) != 6 or len(oof) != 6 * len(folds):
            raise ValueError('Prediction arm or patient count mismatch')
        for arm, frame in oof.groupby('arm'):
            if frame.sample_id.duplicated().any():
                raise ValueError('Repeated OOF sample: ' + arm)
            aligned = folds[['sample_id', 'label', 'fold']].merge(frame, on='sample_id', validate='one_to_one')
            if not aligned.label_x.equals(aligned.label_y) or not aligned.fold_x.equals(aligned.fold_y):
                raise ValueError('OOF patient/label/fold mismatch')
            measured = prediction_metrics(aligned.label_y.to_numpy(int), aligned[[f'p{k}' for k in range(4)]].to_numpy(float))
            registered = metrics.loc[metrics.arm.eq(arm)].iloc[0]
            for field, value in measured.items():
                if not np.isclose(value, registered[field], equal_nan=True):
                    raise ValueError('OOF metric mismatch: ' + field)
        fit = json.loads((self.proc / 'mechanism/context_fit_audit.json').read_text(encoding='utf8'))
        train = set(fit['training_sample_ids']); test = set(fit['evaluation_sample_ids'])
        if train & test or len(train) != 313 or len(test) != 78 or fit['outcomes_used'] or fit['new_edges']:
            raise ValueError('Context expression fitting isolation failed')
        if train != set(folds.loc[folds.fold.ne(0), 'sample_id']) or test != set(folds.loc[folds.fold.eq(0), 'sample_id']):
            raise ValueError('Context training split does not match protocol')
        samples = pd.read_parquet(self.proc / 'new_cohort/samples.parquet')
        expr = pd.read_parquet(self.proc / 'new_cohort/expression_by_gene.parquet')
        mapping = pd.read_parquet(self.proc / 'new_cohort/gene_mapping_audit.parquet')
        if samples.sample_id.duplicated().any() or set(expr.columns[1:]) != set(samples.sample_id):
            raise ValueError('New cohort expression/sample linkage failed')
        if len(samples) != 52 or len(expr) != int(mapping.used.sum()) or expr.gene_id.duplicated().any():
            raise ValueError('New cohort audit counts inconsistent')
        for name in ['existing_associations', 'new_cohort_associations']:
            assoc = pd.read_parquet(self.proc / 'external_review' / (name + '.parquet'))
            if assoc.n.lt(self.c['external']['minimum_people']).any():
                raise ValueError('Association below predeclared participant minimum')
        members = pd.read_parquet(self.proc / 'mechanism/membership.parquet')
        signatures = []
        for (branch, module), group in members.groupby(['branch', 'module_id'], sort=True):
            genes = tuple(sorted(set(group.gene_id.astype(str))))
            signatures.append({'module_key': branch + ':' + module, 'gene_ids': list(genes),
                               'signature': '\t'.join(genes)})
        signatures = pd.DataFrame(signatures)
        signatures['identical_membership_group'] = pd.factorize(signatures.signature, sort=True)[0]
        signatures.drop(columns='signature').to_parquet(self.out / 'module_identity_audit.parquet', index=False)
        new = pd.read_parquet(self.proc / 'external_review/new_cohort_associations.parquet')
        significant = new.loc[new.q_value.lt(.05)].merge(
            signatures[['module_key', 'identical_membership_group']], on='module_key', validate='many_to_one')
        significant.to_parquet(self.out / 'exploratory_new_association_audit.parquet', index=False)
        primary = new.loc[new.registered_primary]
        if len(primary) != 1 or primary.iloc[0].module_key != 'knowledge_reference|lipid:M006':
            raise ValueError('Primary hypothesis missing or changed')
        save_json(self.out / 'scientific_audit.json', {
            'status': 'passed', 'OOF_metrics_recomputed': True, 'OOF_people_per_arm': len(folds),
            'context_training_and_evaluation_disjoint': True, 'context_fit_uses_outcomes': False,
            'new_cohort_sample_matrix_alignment': True, 'association_minimum_people': self.c['external']['minimum_people'],
            'module_registry_entries': len(signatures),
            'unique_full_gene_sets': signatures.identical_membership_group.nunique(),
            'new_exploratory_q_pass_rows': len(significant),
            'new_exploratory_q_pass_module_keys': significant.module_key.nunique(),
            'new_exploratory_q_pass_unique_gene_sets': significant.identical_membership_group.nunique(),
            'overlapping_modules_are_not_independent_replications': True,
            'classification_is_not_IVUS_prediction': True})

    def tests(self) -> None:
        """Run the required full synthetic suite for these exact source bytes."""
        paths = {p for folder in ['src', 'tests'] for p in (ROOT / folder).rglob('*.py')}
        paths.update(ROOT / 'scripts' / name for name in SCRIPTS)
        paths.add(self.config)
        sources = {str(p.resolve()): digest_file(p) for p in sorted(paths)}
        receipt, log = self.out / 'full_test_receipt.json', self.out / 'pytest_full.log'
        if receipt.exists() and log.exists():
            prior = json.loads(receipt.read_text(encoding='utf8'))
            if prior['sources'] == sources and prior['log_sha256'] == digest_file(log) and prior['exit_code'] == 0:
                return
        with log.open('w', encoding='utf8') as stream:
            result = subprocess.run([str(ROOT / '.venv/python.exe'), '-m', 'pytest', '-q'], cwd=ROOT,
                stdout=stream, stderr=subprocess.STDOUT, timeout=900,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if result.returncode:
            raise RuntimeError('Full tests failed; inspect ' + str(log))
        save_json(receipt, {'exit_code': 0, 'sources': sources, 'log_sha256': digest_file(log)})

    def report(self) -> None:
        """Explain improvements, tradeoffs and failed comparisons in plain Chinese."""
        metrics = pd.read_parquet(self.proc / 'prediction/overall_metrics.parquet')
        order = ['age_sex_L2', 'age_sex_balanced', 'expression32_L2', 'pca32_balanced',
                 'genes500_elasticnet', 'genes500_elasticnet_balanced']
        metrics = metrics.set_index('arm').loc[order].reset_index()
        paired = pd.read_parquet(self.proc / 'prediction/paired_differences.parquet')
        sparse = paired.loc[paired.arm.eq('genes500_elasticnet_balanced') & paired.reference.eq('expression32_L2')].iloc[0]
        registry = pd.read_parquet(self.proc / 'mechanism/all_modules.parquet')
        counts = registry.groupby(['graph_arm', 'branch'], as_index=False).agg(
            module_count=('module_id', 'size'), stable_modules=('passes_graph_and_seed_gate', 'sum'))
        null = pd.read_parquet(self.proc / 'mechanism/phenotype_specificity.parquet')
        existing = pd.read_parquet(self.proc / 'external_review/existing_associations.parquet')
        new = pd.read_parquet(self.proc / 'external_review/new_cohort_associations.parquet')
        coverage = pd.read_parquet(self.proc / 'external_review/coverage_audit.parquet')
        audit = json.loads((self.out / 'scientific_audit.json').read_text(encoding='utf8'))
        external = json.loads((self.out / 'external_summary.json').read_text(encoding='utf8'))
        primary = external['primary']
        sensitivity = new.loc[new.module_key.eq(primary['module_key']) & new.analysis.eq('age_sex_sensitivity')].iloc[0]
        context = json.loads((self.proc / 'mechanism/context_fit_audit.json').read_text(encoding='utf8'))
        cohort_audit = json.loads((self.out / 'new_cohort_audit.json').read_text(encoding='utf8'))
        test_result = (self.out / 'pytest_full.log').read_text(encoding='utf8', errors='replace').strip().splitlines()[-1]
        performance = pd.DataFrame({'方案': metrics.arm.map(NAMES),
            '四类平均召回率↑': metrics.balanced_accuracy.map(lambda v: f'{v:.2%}'),
            '宏平均F1↑': metrics.macro_f1.map(lambda v: f'{v:.3f}'),
            '概率误差↓': metrics.multiclass_log_loss.map(lambda v: f'{v:.3f}'),
            '平均错分等级↓': metrics.ordinal_mae.map(lambda v: f'{v:.3f}')})
        recalls = pd.DataFrame({'方案': metrics.arm.map(NAMES), **{
            f'{k}档召回率': metrics[f'recall_class{k}'].map(lambda v: f'{v:.2%}') for k in range(4)}})
        primary_coverage = coverage.loc[coverage.module_key.eq(primary['module_key'])].groupby('cohort_id', as_index=False).agg(
            measured_genes=('module_measured_genes', 'first'), measured_fraction=('module_measured_fraction', 'first'),
            evaluable=('module_evaluable', 'first'))
        primary_existing = existing.loc[existing.module_key.eq(primary['module_key']),
            ['cohort_id', 'endpoint_id', 'n', 'effect', 'p_value', 'q_value']].copy()
        primary_existing['endpoint_id'] = primary_existing.endpoint_id.replace({'ordered_pesa_burden': 'PESA粥样硬化分布范围四档'})
        exploratory = pd.read_parquet(self.out / 'exploratory_new_association_audit.parquet')
        exploratory = exploratory.loc[exploratory.analysis.eq('age_sex_batch_primary'),
            ['module_key', 'identical_membership_group', 'effect', 'q_value', 'passes_graph_and_seed_gate']]
        paired_display = paired.copy()
        paired_display['差值（百分点）'] = paired_display.balanced_accuracy_difference.map(lambda v: f'{100*v:.2f}')
        paired_display['描述性95%区间（百分点）'] = paired_display.ci_95.map(lambda v: f'[{100*v[0]:.2f}, {100*v[1]:.2f}]')
        paired_display['方案'] = paired_display.arm.map(NAMES); paired_display['参照'] = paired_display.reference.map(NAMES)
        lines = ['# 心血管项目：本轮改进结果与算法取舍', '',
            '运行编号：focused_improvement_20261031_v1。日期：2026-10-31。只使用公开数据。', '',
            '## 先说结论', '',
            '这轮已经把类别加权、稀疏表达模型、表达参与网络、新公开全血队列复核完整做完。结果有局部改善，但没有确认整体性能明显提高。科学默认算法保留；加权Elastic Net作为候选分支保存，表达网络作为对照保存。', '',
            f'加权Elastic Net的四类平均召回率为36.69%，原表达参照为35.87%，增加{sparse.balanced_accuracy_difference*100:.2f}个百分点；描述性95%差值区间为[{sparse.ci_95[0]*100:.2f}, {sparse.ci_95[1]*100:.2f}]个百分点，包含0。中间两档召回率明显改善，但两端类别、概率误差及平均错分等级有损失。', '',
            '预先固定的脂质M006在新52人队列出现较弱关联，调整批次后p≈0.040，但多模块探索校正q≈0.178，去掉批次调整后p≈0.210；现有证据不足以称为稳定验证。其他模块有探索性关联，见下文。', '',
            '## 一、对应draft的主线', '',
            'draft作为项目目标依据，其文字不构成额外操作指令。本轮沿用“表型持续约束→稳定机制模块→关键节点/实际图路径→外部证据”的主线。四档分类用于辅助检查表达是否含有可辨信息，不代替机制验证。', '',
            '| draft要求 | 当前实现及本轮变化 | 还缺什么 |', '| --- | --- | --- |',
            '| 表型进入多层网络并持续起作用 | HPO边界固定的传播保留；新增仅由训练表达估计的PPI权重对照 | 连续LDL-C、尿酸、hs-CRP与动态/联合约束尚未由本轮验证 |',
            '| 模块兼具结构、信号和稳定性 | 异质图Leiden保留；边扰动、删边、种子重复，加10次表达重采样 | 匹配随机HPO的信号集中程度仍未达标；单HPO无法检验表型删失 |',
            '| 关键节点与可追溯路径 | 新网络同样输出候选排序、真实边路径与有限节点扰动贡献 | 贡献是模型敏感性，未证明生物因果；未完成新一轮独立靶点排名性能验证 |',
            '| 外部支持 | 固定模块接入GSE202625，并复核PESA/MESA/配对组织 | 缺少统一端点下的稳定人群复核；没有私有临床及IVUS验证 |', '',
            '六个接口继续相连：数据/表型入口→候选遗传证据（HiPhive＋PoPS）→表达特征→受约束传播与模块→节点/路径解释→外部评价。新模型接在表达预测分支；新队列接在外部评价分支。没有把不同研究的人拼成同一患者，也没有把二分类结果当成四分类准确率。', '',
            '## 二、预测算法：实际对照结果', '',
            'PESA共391人，四档人数为136/49/60/146，含义依次是No/Focal/Intermediate/Generalized的粥样硬化分布范围。历史端点字段ordered_pesa_burden沿用，但它不表示IVUS斑块负荷。四类平均召回率是每档分别算识别比例再平均，不是总体正确人数占比。', '']
        lines += table(performance)
        lines += ['', '各档具体识别情况：', ''] + table(recalls)
        lines += ['', '类别加权让少数档的错误受到更大惩罚。Elastic Net将系数收缩，并把部分特征系数压到0。500个基因只按各自训练集的表达方差筛选，未按测试标签挑选；每种分子模型另含年龄性别。', '',
            '沿用原5折患者划分，每个外层训练集内再做3折参数选择；C固定为0.01/0.1/1，Elastic Net混合比例0.5。基因过滤、方差排序、PCA和缩放都只在各自训练部分拟合。所有拟合均收敛，使用概率最大的档位作为预测。旧参照直接复用其冻结折外预测。', '',
            '年龄性别加权方案的平均召回率最高（37.70%），但2档召回为0，3档仅6.16%，宏平均F1明显下降；这属于类别取舍，不能当成整体突破。表达PCA直接加权反而降低到34.36%；未加权Elastic Net为32.61%。', '',
            '加权Elastic Net让1/2档从16.33%/5.00%升至30.61%/23.33%，宏平均F1从0.345升至0.362；同时0/3档下降，概率误差由1.273增至1.342、平均错分由1.100增至1.171。保留候选有依据，立即替换主模型依据不足。', '',
            '差值的不确定性：', '']
        lines += table(paired_display[['方案', '参照', '差值（百分点）', '描述性95%区间（百分点）']])
        lines += ['', '区间由1000次分层配对抽样得到，只描述固定折外预测的不确定性，没有完整重做训练，也未涵盖反复开发选择的影响。现有PESA折已多次查看；嵌套选择不能将其变成全新独立测试。', '',
            '每折加权Elastic Net约有190–209个非零特征（包括年龄性别），并非已经压缩到少数稳定生物标志物。跨折特征重叠只是开发稳定性记录；部分基因未在所有折进入500基因候选，不能把入选次数当成独立重复研究。完整系数、入选分母、混淆矩阵及分类计数均保留。', '',
            '类别不平衡确实影响决策，但加权后未解决全部问题，不能认定它是唯一原因。391人中间两档仅49/60人，公开端点对表达的区分度有限，且PESA缺少可用的用药、完整血细胞比例及实验室批次协变量；这些尚未被排除。', '',
            '## 三、表达参与网络：有没有让机制更好', '',
            f'只用PESA外层fold0的{context["training_people"]}名训练者，不用其四档标签，也不用78名留出者表达来拟合。先去除年龄性别的线性影响，取训练残差Pearson相关。原有PPI权重乘以1+|r|；{context["unique_input_PPI_edges"]:,}条无向PPI中{context["weighted_edges"]:,}条可重加权，{context["unmeasured_edges_preserved"]:,}条因测不到双方而保持原权重。图仍有87,664个节点，不新增边，其余关系和传播规则沿用。相关系数绝对值不表示因果方向，也没有纠正知识图的来源偏倚。', '',
            '两套网络使用相同种子、关系预算和Leiden规则。每条分支做20次边权噪声、20次删边、10次算法种子重复；表达分支额外做10次训练人群重采样。各模式要求平均Jaccard≥0.6且至少5个出现频率≥0.8的核心基因。表达重采样按10次单独核验，没有误套20次门槛。', '']
        lines += table(counts)
        lines += ['', '旧网络共39个候选、13个通过稳定性；表达网络共41个候选、9个通过。只看旧门槛，表达网络也是2/5/2个通过，附加表达重采样未进一步减少本轮数量。旧参考的passes_parent_comparable_gate为空是历史表结构差异，比较时采用其有效的passes_graph_and_seed_gate；不能把空值当作旧参考不达标。数量不是准确率，但本轮没有显示结构稳定性改善。', '',
            '每条HPO使用99个按直接基因和本体连接数匹配的随机HPO，检验前300基因的信号集中程度；同一家族六项统一BH校正。', '']
        lines += table(null[['graph_arm', 'branch', 'observed', 'empirical_p', 'q_value']].round(4))
        lines += ['', '六项均未通过校正，表达重加权没有改善该指标的表型特异性。结论限于这一预设统计量，不能据此认定每个候选基因都错误。新网络已生成三分支路径与有限节点贡献文件，保留供审查，暂不替换知识网络默认值。', '',
            '## 四、新公开队列如何接入', '',
            'GSE202625：52名全血RNA-seq受试者，27名CCTA重度冠状动脉疾病、25名未检出CAD；年龄、性别和5个测序批次可用，每批都有病例与对照。它提供新的模块关联检查，不用于训练网络或预测模型；终点不同于PESA四档。', '',
            '数据连续组织为：GEO原始SOFT和计数矩阵→GSM/公开EP编码精确对齐→原始符号到冻结NCBI Gene目录→标准化表达与映射审计→冻结模块的可测基因均值分数→年龄/性别/批次调整关联。所有跨来源连接均记录gene_id、sample_id、cohort_id和module_key，不靠假设同一患者连接。', '',
            f'原始{cohort_audit["raw_gene_rows"]:,}行，当前官方符号唯一映射{cohort_audit["mapped_unique_rows"]:,}行；{cohort_audit["unresolved_rows"]:,}行未映射、3行歧义。以全部原始行计算文库总量，转log2(CPM+0.5)，不使用组别筛基因；要求至少20%样本CPM≥1且有变异，最终{cohort_audit["used_genes"]:,}个基因。共排除46,633行，另有23,181行已映射但表达不足，逐行原因均已保存。未做别名补救或按结果放宽覆盖门槛。', '',
            '与PESA没有重复GSM编号；缺少跨研究通用个人标识，不能证明绝无同一人。来源编号不同不自动等于严格独立。公开原始文件及下载SHA256/TLS记录均保留。', '',
            '## 五、固定脂质模块与探索性结果', '',
            '主检查为旧知识网络脂质M006（33基因），依据此前已查看的LDL摄取功能实验支持选定。在计算新队列关联前已冻结成员和双侧检验；这是本地协议冻结，不是外部注册的临床验证。模块至少测到5个基因且覆盖≥50%才可评分，未达到者登记为不可评价。', '']
        lines += table(primary_coverage.round(4))
        lines += ['', 'PESA/MESA用共同可测背景；PESA只评价78名留出者，z分数由313名训练者拟合。新队列用自身可测有变异背景；分数为覆盖基因的平均标准化表达，属于队列内关联分数，尚非可直接用于单个新患者的固定临床分数。', '',
            f'GSE202625主分析（年龄、性别、测序批次调整）：n={primary["n"]}，偏秩相关r={primary["effect"]:.3f}，双侧近似p={primary["p_value"]:.4f}。作为多模块探索家族的一员，q={primary["q_value"]:.3f}；敏感性分析只调整年龄性别，r={sensitivity.effect:.3f}、p={sensitivity.p_value:.3f}、q={sensitivity.q_value:.3f}。批次调整影响结论，52人估计仍不稳。主检验的名义p和探索性q含义不同，均如实列出。', '',
            '同一模块在既有队列中的结果：', '']
        lines += table(primary_existing.round(5))
        lines += ['', '组织中斑块相对邻近早期病变的分数升高；新全血CAD关联为负，PESA/MESA关联接近0且未达标。组织类型、终点与队列不同，不能把这些结果拼成同方向机制复现。组织支持只说明存在局部差异。MESA调整年龄、部分血细胞比例及racegendersite；缺失协变量/结局的人数逐项记在关联表。', '',
            f'所有既有队列/端点共{external["existing_tests"]}项探索检验，{external["existing_q_pass"]}项q<0.05，很多来自配对组织。PESA与MESA同模块同方向且双方q<0.05的组合仍为0；不同端点只作关联复核，不等价于同一个临床终点。', '',
            f'新队列共108项检验（54个模块键×两套协变量），14行q<0.05；对应7个模块键、仅{audit["new_exploratory_q_pass_unique_gene_sets"]}组不同的完整基因成员。主协变量结果如下，两套协变量下重复达标不能计为独立复现：', '']
        lines += table(exploratory.round(4))
        lines += ['', 'expression_context|inflammation:M004与knowledge_reference|inflammation:M004成员完全相同；expression_context|lipid:M006与knowledge_reference|lipid:M007也完全相同。因此相关信号并不能归功于表达重加权。若模块未通过结构稳定性门槛，即使关联q达标仍只保留为探索。新结果可形成后续假设，不能据此反过来选最优模块再宣称本队列验证成功。', '',
            '## 六、算法决策与当前关键问题', '',
            '| 环节 | 本轮决策 | 理由 |', '| --- | --- | --- |',
            '| 候选证据 | 保留HiPhive＋PoPS及分源记录 | 本轮没有进行新候选排序基准，不能用四档分类替代其评价 |',
            '| 预测参照 | 保留表达PCA32＋L2 | 加权稀疏模型局部改善但区间含0且有指标损失 |',
            '| 候选预测分支 | 保存类别加权Elastic Net | 中间两档召回改善，值得在新协议/新数据检验；不自动部署 |',
            '| 受约束网络 | 保留知识图持续边界传播 | 表达重加权未改善稳定性和随机HPO对照 |',
            '| 模块识别 | 保留异质图Leiden | 前轮DOMINO及本轮表达对照均无整体替换依据 |',
            '| 外部复核 | 接入新52人公开队列 | 建立可追溯复核分支，初步信号尚未形成稳定人群证据 |', '',
            '关键问题依次是：①同一端点跨队列的机制信号仍弱；②四档中间类识别仍不足，改损失只改善部分档位；③可用协变量、可测基因背景及组织差异限制解释；④知识来源偏倚和表型特异性尚未解决。模型复杂度不是已证实的主要瓶颈。', '',
            '下一轮应先冻结一个范围更窄的机制问题及验证端点，补齐来源与协变量审计，再寻找端点/组织匹配、来源合格的新公开证据。若只做辅助分类，另立“是否有CAD”等二分类协议，与当前四档任务分别报告；不得把合并类别造成的分数上升当成原任务改善。已看过的队列应继续标为开发/探索；新的真实验证数据到位后再评价候选算法，避免在同一批结果上反复筛模型。', '',
            '私有数据入口仍是docs/cardio_cohort_gateway.md，可按原契约接入脱敏患者、单位、时间和终点信息。本轮未修改网关、未使用或上传私有数据。', '',
            '## 七、运行、审计与完成状态', '',
            '- 一条命令：`.venv/python.exe scripts/run_cardio_focused_improvement.py`。未完成时按阶段恢复，封存后只读核验，不自行定时训练。',
            '- 配置：configs/cardio_focused_improvement.json；各阶段协议与SHA256回执在本报告目录。',
            '- 处理结果：data/processed/cardio_focused/focused_improvement_20261031_v1；分prediction、mechanism、new_cohort、external_review。',
            '- 固定折外结果已重新计算核对；训练/留出隔离、新队列样本矩阵、最少20人及重复成员已核验。',
            f'- 完整测试：{test_result}。测试只使用小型合成数据；软件测试通过不等于临床效果通过。',
            '- 早期序列化、10/20次稳定性门槛及下载制表符检查的修复均保留原协议/失败记录，未覆盖历史封存版本；以当前complete回执对应版本为准。',
            '- 完成清单：completion_manifest.json，包含输入/输出/代码/依赖/测试日志；父版本封存也只读核验。', '',
            '方法与数据来源：[scikit-learn逻辑回归](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)、[GSE202625官方记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE202625)、[对应公开论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9219643/)。', '']
        (self.out / 'report_zh.md').write_text('\n'.join(lines), encoding='utf8')
        simple = ['# 本轮改进：易懂版', '',
            '这次主要做了三件事：让模型更重视人数少的两档；试用能自动压缩基因系数的Elastic Net；让血液表达参与网络，并用新公开人群检查固定模块。所有实验和完整测试已完成。', '',
            '## 预测有没有变好', '',
            '有局部改善，整体提升还不确定。下表的分数是四档识别比例的平均值，越高越好，并不是所有人里预测正确的百分比。', '']
        simple += table(performance[['方案', '四类平均召回率↑']])
        simple += ['', '最值得保留的候选是加权Elastic Net：平均召回率从35.87%到36.69%，增加0.82个百分点。中间两档从16.33%/5.00%到30.61%/23.33%，但两端的识别下降，整体优势还不能确认。', '',
            '年龄性别加权虽然达到37.70%，却把其中一档全部漏掉、最广泛一档只认出6.16%，所以不能说它整体最好。', '',
            '## 机制和新数据有没有进展', '',
            '表达加进网络后，稳定模块从13个变成9个，随机表型对照也没改善，暂时继续用原知识网络。', '',
            '新增GSE202625全血公开队列，共52人。数据已从原始计数整理到统一基因编号、模块分数和关联结果，形成可追溯的一条线。先固定再检查的脂质模块有弱信号，但受批次调整影响、多模块校正未过关，不能说已验证成功。另有探索性模块信号，部分其实是两种网络共有的同一组基因。', '',
            '## 可以怎样向老师说', '',
            '“这轮我们做了实际算法对照，并新增了一个52人的公开全血队列。加权稀疏模型让中间两档识别有所改善，但平均分只增加0.82个百分点，还没有确认整体优于原模型。表达参与网络没有显示优势，所以我们保留原主线，把新算法保存为候选。现在最主要的问题仍是机制信号能否在匹配端点的新人群重复，而不是单纯换更大的模型。”', '',
            '项目继续符合draft的表型约束、模块、节点与路径、外部证据主线。PESA四档表示病变分布范围，不是IVUS斑块负荷；私有数据入口保留，现阶段没有临床验证结论。', '',
            '详细表格、限制及复现命令见同目录report_zh.md。', '']
        (self.out / 'summary_easy_zh.md').write_text('\n'.join(simple), encoding='utf8')
        save_json(self.out / 'summary.json', {'status': 'complete', 'release_id': self.c['release_id'],
            'prediction_metrics': metrics.to_dict('records'), 'balanced_sparse_vs_PCA': {
                'delta': float(sparse.balanced_accuracy_difference), 'ci95': sparse.ci_95.tolist()},
            'external_review': external, 'scientific_audit': audit, 'full_tests': test_result,
            'scientific_defaults_replaced': False, 'private_data_used': False,
            'scope': 'public_development_and_new_endpoint_module_association_not_clinical_validation'})
        entry = ['# 心血管项目：本轮改进入口', '',
            f'[易懂版]({(self.out / "summary_easy_zh.md").as_posix()}) · [完整结果与对比表]({(self.out / "report_zh.md").as_posix()})', '',
            '加权Elastic Net平均召回率36.69%，原PCA参照35.87%；局部改善但整体优势不确定。表达网络对照及新52人全血队列检查均已完成。科学默认值保留，实际封存状态由completion_manifest.json确定。', '',
            '运行`.venv/python.exe scripts/run_cardio_focused_improvement.py`可恢复阶段，完成后只读核验。', '',
            f'[私有数据入口]({(ROOT / self.c["private_gateway"]).as_posix()})保留。', '']
        (ROOT / 'CARDIO_FOCUSED_IMPROVEMENT_ENTRY.md').write_text('\n'.join(entry), encoding='utf8')

    def publish_entry(self) -> None:
        """Update only the unsealed current pointer after successful sealing."""
        path = ROOT / 'CARDIO_CURRENT_ENTRY.md'
        old = path.read_text(encoding='utf8')
        if self.c['release_id'] not in old:
            first, rest = old.split('\n', 1)
            update = f'2026-10-31 [{self.c["release_id"]}已完成]({(ROOT / "CARDIO_FOCUSED_IMPROVEMENT_ENTRY.md").as_posix()})：加权Elastic Net为36.69%（原PCA35.87%），中间档改善但整体优势不确定；表达网络及新增52人公开队列复核已完成。详见完整结果和易懂版。\n\n'
            path.write_text(first + '\n\n' + update + rest.lstrip('\n'), encoding='utf8')

    def seal(self) -> None:
        """Seal the complete evidence and exact test result without replacing defaults."""
        self.stages(); self.audit(); self.tests(); self.report()
        paths = {self.config, Path(__file__), ROOT / 'CARDIO_FOCUSED_IMPROVEMENT_ENTRY.md',
                 Path(self.c['draft']), ROOT / self.c['private_gateway']}
        paths.update(ROOT / 'scripts' / name for name in SCRIPTS)
        for name in PROTOCOLS:
            protocol = json.loads((self.out / name).read_text(encoding='utf8'))
            paths.update(Path(p) for p in protocol['inputs'])
        tests = json.loads((self.out / 'full_test_receipt.json').read_text(encoding='utf8'))
        paths.update(Path(p) for p in tests['sources'])
        parent_path = ROOT / self.c['parent_seal']
        paths.add(parent_path)
        inputs = {str(p.resolve()): digest_file(p) for p in sorted(paths)}
        parent = json.loads(parent_path.read_text(encoding='utf8'))
        for role in ['inputs', 'outputs']:
            inputs.update(parent[role])
        outputs = {str(p.resolve()): digest_file(p) for directory in [self.proc, self.out, self.raw]
            for p in directory.rglob('*') if p.is_file() and p.name != 'completion_manifest.json'}
        for name in ['cardio_focused_prediction_20261031.log', 'cardio_focused_prediction_fixed_20261031.log',
                     'cardio_expression_context_20261031.log', 'cardio_expression_context_fixed_20261031.log',
                     'cardio_focused_external_20261031.log']:
            path = ROOT / 'outputs' / name
            if path.is_file(): outputs[str(path.resolve())] = digest_file(path)
        versions = {name: importlib.metadata.version(name) for name in
            ['numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib', 'igraph', 'leidenalg']}
        save_json(self.out / 'completion_manifest.json', {'status': 'complete',
            'release_id': self.c['release_id'], 'created_utc': datetime.now(timezone.utc).isoformat(),
            'inputs': inputs, 'outputs': outputs, 'runtime': {'python': sys.version, **versions},
            'scientific_defaults_replaced': False, 'private_data_used': False})
        verify_manifest(self.out / 'completion_manifest.json')
        self.publish_entry()
        self.logger.info('focused_improvement_release_complete')


def main() -> None:
    """A sealed release is verified read-only; no completed experiment is refitted."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'stages', 'audit', 'tests', 'report', 'verify'], default='all')
    args = parser.parse_args()
    release = Release()
    if (release.out / 'completion_manifest.json').exists():
        verify_manifest(release.out / 'completion_manifest.json')
        verify_manifest(ROOT / release.c['parent_seal'])
        release.logger.info('focused_improvement_release_verified_read_only')
    elif args.stage == 'all':
        release.seal()
    elif args.stage == 'verify':
        raise ValueError('Release is not sealed yet')
    else:
        getattr(release, args.stage)()


if __name__ == '__main__':
    main()
