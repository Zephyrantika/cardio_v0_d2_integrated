"""Complete the frozen BulkFormer add-on without changing the previous release."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
# Initialize the CUDA wheel's DLL search path before NumPy/SciPy load their
# Windows OpenMP libraries from the shared base environment.
import torch
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.mechanism_cohorts import align_pesa_expression
from cardio_mechanism_system.modular_pilot import (
    align_feature_table, digest_file, paired_bootstrap_difference, prediction_metrics, save_json,
)


class Recovery:
    """Treat weight recovery, extraction and comparison as one auditable new run."""

    def __init__(self) -> None:
        self.logger = configure_logger()
        self.config = ROOT / 'configs/cardio_bulkformer_recovery.json'
        self.c = json.loads(self.config.read_text(encoding='utf-8'))
        self.out, self.proc = ROOT / self.c['output'], ROOT / self.c['processed']
        self.parent = ROOT / self.c['parent_processed']
        self.out.mkdir(parents=True, exist_ok=True)
        self.proc.mkdir(parents=True, exist_ok=True)
        parent_path = ROOT / self.c['parent_output'] / 'completion_manifest.json'
        self.parent_manifest = json.loads(parent_path.read_text(encoding='utf-8'))
        self.verify_manifest(self.parent_manifest)
        self.input_paths = {self.config, parent_path, ROOT / self.c['official_manifest'], ROOT / self.c['raw_counts'],
                            ROOT / self.c['private_gateway']}
        self.input_paths.update((ROOT / self.c['source'] / 'utils/latest').glob('*.py'))
        self.input_paths.update(path for path in (ROOT / self.c['bundle']).glob('*') if path.is_file())
        self.input_paths.update(path for path in (ROOT / self.c['cohort_processed'] / 'cohort').glob('pesa*.parquet'))
        self.inputs = {str(p.resolve()): digest_file(p) for p in self.input_paths}
        protocol_path = self.out / 'protocol.json'
        if protocol_path.exists():
            old = json.loads(protocol_path.read_text(encoding='utf-8'))
            if old['inputs'] != self.inputs:
                raise ValueError('A registered extraction/evaluation input changed')
        else:
            save_json(protocol_path, {'created_utc': datetime.now(timezone.utc).isoformat(), 'config': self.c,
                'inputs': self.inputs, 'evaluations_started': False,
                'known_previous_results': 'parent_14_arms_already_exposed;this_is_development_comparison',
                'comparison': 'reuse_exact_parent_person_folds_age_sex_and_fixed_module_arrays',
                'pretraining_overlap': 'not_resolved_not_independent_external_validation',
                'labels_used_in_encoder': False})

    @staticmethod
    def verify_manifest(manifest: dict) -> None:
        """Check an existing release before reusing its samples and predictions."""
        for role in ['inputs', 'outputs']:
            for name, expected in manifest[role].items():
                if digest_file(Path(name)) != expected:
                    raise ValueError('Historical sealed asset changed: ' + name)

    def extract(self) -> None:
        """Use full measured coding input, author normalization and frozen weights."""
        final = self.proc / 'bulkformer_features.parquet'
        if final.exists():
            return
        import torch
        torch.set_num_threads(4)
        torch.manual_seed(self.c['seed'])
        sys.path.insert(0, str(ROOT / self.c['source']))
        from utils.latest import load_latest_model, normalize_data, main_gene_selection, extract_feature
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model, vocab, manifest = load_latest_model(ROOT / self.c['bundle'], device=device)
        samples = pd.read_parquet(ROOT / self.c['cohort_processed'] / 'cohort/pesa_samples.parquet')
        links = pd.read_parquet(ROOT / self.c['cohort_processed'] / 'cohort/pesa_modality_links.parquet')
        raw = pd.read_csv(ROOT / self.c['raw_counts'], sep='\t', dtype={'ens_gene': str, 'ext_gene': str})
        counts = align_pesa_expression(raw, links).set_index('ens_gene').drop(columns='ext_gene').T
        counts = counts.loc[samples.sample_id.tolist()]
        normalized = normalize_data(counts, vocab)
        selected, missing, metadata = main_gene_selection(normalized, vocab.canonical_ensg.tolist())
        values = selected.to_numpy(dtype=np.float32)
        coverage = (values != -10).mean(axis=1)
        audit = pd.DataFrame({'sample_id': selected.index, 'observed_genes': (values != -10).sum(axis=1),
            'missing_genes': (values == -10).sum(axis=1), 'measured_zeros': (values == 0).sum(axis=1),
            'coverage': coverage, 'eligible': coverage >= self.c['minimum_coverage']})
        audit.to_parquet(self.proc / 'sample_gene_coverage.parquet', index=False)
        geneaudit = vocab.copy()
        geneaudit['measured_in_PESA_raw_counts'] = geneaudit.canonical_ensg.isin(counts.columns)
        geneaudit['missing_encoded_minus10'] = geneaudit.canonical_ensg.isin(missing)
        geneaudit.to_parquet(self.proc / 'gene_vocabulary_coverage.parquet', index=False)
        if not audit.eligible.all():
            raise ValueError('Prespecified coverage failed; never silently drop a person')
        chunks = self.proc / 'sample_embeddings'
        chunks.mkdir(exist_ok=True)
        timings, features = [], []
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for i, sample in enumerate(selected.index):
            path = chunks / (str(sample) + '.npz')
            if path.exists():
                with np.load(path, allow_pickle=False) as cached:
                    if str(cached['sample_id']) != sample or str(cached['input_sha256']) != digest_file(self.out / 'protocol.json'):
                        raise ValueError('Cached sample identity or registered input changed')
                    embedding, seconds = cached['embedding'], float(cached['seconds'])
            else:
                sample_started = time.monotonic()
                embedding = extract_feature(model, values[i:i+1], batch_size=1, amp_dtype=self.c['precision'])[0]
                seconds = time.monotonic()-sample_started
                if embedding.shape != (768,) or not np.isfinite(embedding).all():
                    raise ValueError('Invalid frozen sample embedding')
                np.savez_compressed(path, sample_id=sample, input_sha256=digest_file(self.out / 'protocol.json'),
                                    embedding=embedding, seconds=seconds)
            features.append(embedding)
            timings.append({'sample_id': sample, 'seconds': seconds, 'device': device})
            if (i+1) % 20 == 0 or i == 0 or i == len(selected)-1:
                self.logger.info(json.dumps({'event': 'extracted', 'completed': i+1, 'total': len(selected),
                                             'elapsed_seconds': time.monotonic()-started, 'device': device}))
        frame = pd.DataFrame(np.stack(features), columns=[f'BF{i:03}' for i in range(768)])
        frame.insert(0, 'sample_id', selected.index)
        frame.to_parquet(final, index=False)
        pd.DataFrame(timings).to_parquet(self.proc / 'extraction_times.parquet', index=False)
        save_json(self.out / 'extraction_status.json', {'status': 'complete', 'samples': len(frame), 'dimensions': 768,
            'device': device, 'torch': torch.__version__, 'precision': self.c['precision'],
            'checkpoint_id': manifest.get('checkpoint_id'), 'minimum_coverage': float(coverage.min()),
            'peak_allocated_GPU_MiB': torch.cuda.max_memory_allocated()/2**20 if device == 'cuda' else None,
            'seconds_this_invocation': time.monotonic()-started, 'encoder_frozen': True,
            'endpoint_labels_used_in_extraction': False})

    def evaluate(self) -> None:
        """Reuse the exact previous folds and fixed model settings, without search."""
        final = self.proc / 'new_oof_predictions.parquet'
        if final.exists():
            return
        folds = pd.read_parquet(self.parent / 'folds.parquet')
        emb = align_feature_table(pd.read_parquet(self.proc / 'bulkformer_features.parquet'), folds.sample_id.tolist())
        values, y = emb.drop(columns='sample_id').to_numpy(float), folds.label.to_numpy(int)
        settings = json.loads((ROOT / self.c['parent_output'] / 'protocol.json').read_text(encoding='utf-8'))['config']
        rows, metrics = [], []
        for fold in sorted(folds.fold.unique()):
            train, test = np.flatnonzero(folds.fold.ne(fold)), np.flatnonzero(folds.fold.eq(fold))
            for features, parent_arm in [('bulkformer', 'age_sex'), ('bulkformer_plus_modules', 'frozen_modules')]:
                with np.load(self.parent / 'fold_arrays' / f'{parent_arm}_fold{fold}.npz', allow_pickle=False) as previous:
                    if not np.array_equal(previous['test_index'], test) or not np.array_equal(previous['y_train'], y[train]):
                        raise ValueError('Original registered participant folds changed')
                    xtr = np.column_stack([previous['train'], values[train]])
                    xte = np.column_stack([previous['test'], values[test]])
                scale = StandardScaler().fit(xtr)
                xtr, xte = scale.transform(xtr), scale.transform(xte)
                for head in self.c['heads']:
                    start = time.monotonic()
                    if head == 'L2_logistic_C1':
                        model = LogisticRegression(C=settings['linear_C'], max_iter=2000, random_state=self.c['seed'])
                    else:
                        model = HistGradientBoostingClassifier(**settings['hist_gradient_boosting'], random_state=self.c['seed'])
                    model.fit(xtr, y[train])
                    if not np.array_equal(model.classes_, np.arange(4)):
                        raise ValueError('Output probability class order invalid')
                    prob = model.predict_proba(xte)
                    metrics.append({'features': features, 'head': head, 'fold': int(fold), 'n_features': xtr.shape[1],
                                    'seconds': time.monotonic()-start, **prediction_metrics(y[test], prob)})
                    for j, ix in enumerate(test):
                        rows.append({'sample_id': str(folds.sample_id.iloc[ix]), 'label': int(y[ix]), 'fold': int(fold),
                            'features': features, 'head': head, **{f'p{k}': float(prob[j,k]) for k in range(4)}})
                    self.logger.info(json.dumps({'event': 'evaluated', 'features': features, 'head': head,
                                                 'fold': int(fold), 'balanced_accuracy': metrics[-1]['balanced_accuracy']}))
        pd.DataFrame(rows).to_parquet(final, index=False)
        pd.DataFrame(metrics).to_parquet(self.proc / 'new_fold_metrics.parquet', index=False)

    def report(self) -> None:
        """Keep previous scores intact and compare paired new and old predictions."""
        folds = pd.read_parquet(self.parent / 'folds.parquet')
        predictions = pd.concat([pd.read_parquet(self.parent / 'evaluation/oof_predictions.parquet'),
            pd.read_parquet(self.parent / 'evaluation/tabpfn_oof_predictions.parquet'),
            pd.read_parquet(self.proc / 'new_oof_predictions.parquet')], ignore_index=True)
        tables, arrays, differences = [], {}, []
        for (feature, head), group in predictions.groupby(['features', 'head'], sort=True):
            aligned = align_feature_table(group, folds.sample_id.tolist())
            probability = aligned[['p0','p1','p2','p3']].to_numpy(float)
            arrays[(feature, head)] = probability
            tables.append({'features': feature, 'head': head, 'n': len(aligned),
                           **prediction_metrics(folds.label.to_numpy(), probability)})
        for features in self.c['feature_sets']:
            for head in self.c['heads']:
                for reference in ['age_sex', 'expression_pca32']:
                    diff = paired_bootstrap_difference(folds.label.to_numpy(), arrays[(features, head)], arrays[(reference, head)], seed=self.c['seed'])
                    differences.append({'features': features, 'head': head, 'reference_features': reference,
                        'difference': diff['balanced_accuracy_difference'], 'ci_low': diff['ci_95'][0],
                        'ci_high': diff['ci_95'][1], 'scope': diff['scope']})
        table = pd.DataFrame(tables)
        table.to_parquet(self.proc / 'all_18_arm_metrics.parquet', index=False)
        pd.DataFrame(differences).to_parquet(self.proc / 'paired_differences.parquet', index=False)
        display = table[['features','head','balanced_accuracy','macro_f1','multiclass_log_loss','ordinal_mae']]
        extraction = json.loads((self.out / 'extraction_status.json').read_text(encoding='utf-8'))
        new = table[table.features.isin(self.c['feature_sets'])]
        summary = {'status': 'evaluated_pending_full_tests', 'release_id': self.c['release_id'], 'extraction': extraction,
            'new_arms': new.to_dict('records'), 'default_replaced': False, 'private_data_uploaded': False,
            'scope': self.c['scope'], 'previous_sealed_release_unchanged': True}
        save_json(self.out / 'summary.json', summary)
        lines = ['# BulkFormer下载恢复与真实对照结果', '',
            '魔戒启动后，通过本地代理127.0.0.1:17890成功连接官方Google Drive；六个配套文件的大小和SHA256均与作者清单一致。',
            '下载失败得到解决，不能据此推断预测精度提升。', '',
            f'已使用冻结模型为PESA的{extraction["samples"]}人生成768维表达特征。词表最低覆盖率{100*extraction["minimum_coverage"]:.2f}%；真实零表达与缺测分开编码。',
            '输入使用原始完整RSEM计数和官方ln(TPM+1)处理。编码器不读取结局标签；预测器沿用原来的5折、年龄性别、固定模块及超参数，没有搜索参数。', '',
            '## 完整比较', '', display.to_markdown(index=False, floatfmt='.4f'), '',
            '四类平均召回率balanced accuracy越高越好；log loss和ordinal MAE越低越好。分子组均含年龄、性别。', '',
            '## 与同一预测器、同一批人的配对差值', '',
            pd.DataFrame(differences).drop(columns='scope').to_markdown(index=False, floatfmt='.4f'), '',
            '95%区间仅描述已接触开发数据上的不确定性，未包含最佳组合选择偏差，不能视为独立外部优越性检验。',
            '本轮不自动修改科学默认值。TabPFN-v2完整768维组合超过其500特征上限，未强行绕过；未做见分数后的特征筛选。', '',
            '## 与draft的关系', '',
            'BulkFormer承担“从表达提取特征”，现有持续表型约束传播、稳定模块、关键节点和解释路径仍承担机制主线。',
            '分类分数不等于因果机制证据，也不能代替三项化验与IVUS的临床闭环；预训练来源重叠未解决，因此本轮只作开发比较。', '',
            '## 复算', '',
            '启动魔戒后运行 `.external_envs/cardio_modular/Scripts/python.exe scripts/acquire_cardio_bulkformer_bundle.py` 下载/校验。',
            '运行 `.external_envs/cardio_modular/Scripts/python.exe scripts/run_cardio_bulkformer_recovery.py` 完成提取和比较；封存后只读核验。',
            '上一轮modular_pilot_20261031_v1原始报告保留当时状态；新结论在本轮报告中记录。', '',
            '来源：[作者下载说明](https://github.com/KangBoming/bulkformer-latest/blob/main/model/README.md)。', '']
        (self.out / 'report_zh.md').write_text('\n'.join(lines), encoding='utf-8')

    def tests(self) -> None:
        """Run the full suite once for the current exact implementation."""
        sources = [p for directory in ['src','tests'] for p in (ROOT/directory).rglob('*.py')]
        sources += [Path(__file__), ROOT/'scripts/acquire_cardio_bulkformer_bundle.py', self.config]
        fingerprint = {str(p.resolve()): digest_file(p) for p in sources}
        log, receipt_path = self.out/'pytest_full.log', self.out/'full_test_receipt.json'
        if receipt_path.exists() and log.is_file():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            if receipt['sources'] == fingerprint and receipt['log_sha256'] == digest_file(log) and receipt['exit_code'] == 0:
                return
        env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run([str(ROOT / '.venv/python.exe'), '-m','pytest','-q'], cwd=ROOT,
                                    env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
        if result.returncode:
            raise RuntimeError('Main environment full tests failed')
        save_json(receipt_path, {'exit_code':0,'sources':fingerprint,'log_sha256':digest_file(log)})

    def seal(self) -> None:
        """Require the full suite and seal the new result without repeating a valid gate."""
        self.tests()
        log = self.out/'pytest_full.log'
        summary = json.loads((self.out / 'summary.json').read_text(encoding='utf-8'))
        summary['status'] = 'complete'
        summary['full_tests'] = log.read_text(encoding='utf-8', errors='replace').strip().splitlines()[-1]
        save_json(self.out / 'summary.json', summary)
        self.input_paths.update([Path(__file__), ROOT / 'scripts/acquire_cardio_bulkformer_bundle.py',
                                 ROOT / 'CARDIO_BULKFORMER_ENTRY.md'])
        inputs = {str(p.resolve()): digest_file(p) for p in self.input_paths}
        inputs.update({name: expected for role in ['inputs','outputs'] for name, expected in self.parent_manifest[role].items()})
        outputs = {str(p.resolve()): digest_file(p) for directory in [self.proc,self.out] for p in directory.rglob('*')
                   if p.is_file() and p.name != 'completion_manifest.json'}
        save_json(self.out / 'completion_manifest.json', {'status':'complete','inputs':inputs,'outputs':outputs})


def main() -> None:
    """Run all stages without further routine confirmations."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['extract','evaluate','report','tests','seal','all'], default='all')
    args = parser.parse_args()
    recovery = Recovery()
    complete = recovery.out / 'completion_manifest.json'
    if complete.exists():
        recovery.verify_manifest(json.loads(complete.read_text(encoding='utf-8')))
        recovery.logger.info('BulkFormer recovery release verified')
        return
    with threadpool_limits(limits=4):
        if args.stage == 'all':
            recovery.extract()
            recovery.evaluate()
            recovery.report()
            recovery.seal()
        else:
            getattr(recovery,args.stage)()


if __name__ == '__main__':
    main()
