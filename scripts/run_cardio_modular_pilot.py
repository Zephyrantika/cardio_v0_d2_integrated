"""Execute a bounded, resumable modular-model development experiment locally."""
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

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.mechanism_cohorts import align_pesa_expression, map_ensembl_genes
from cardio_mechanism_system.modular_pilot import (
    align_feature_table, digest_file, log_cpm_from_counts, make_group_folds,
    module_features_train_only, paired_bootstrap_difference, prediction_metrics,
    save_json, score_regulatory_ulm, training_expression_mask,
)


class Pilot:
    """A new release whose historical inputs and private gateway remain frozen."""

    def __init__(self) -> None:
        self.logger = configure_logger()
        self.c = json.loads((ROOT / 'configs/cardio_modular_pilot.json').read_text(encoding='utf-8'))
        self.out, self.proc, self.raw = [ROOT / self.c[k] for k in ['output', 'processed', 'raw']]
        self.parent = ROOT / self.c['parent_cohort']
        self.out.mkdir(parents=True, exist_ok=True)
        self.proc.mkdir(parents=True, exist_ok=True)
        self.inputs: set[Path] = set()
        self.protocol = json.loads((self.out / 'protocol.json').read_text(encoding='utf-8'))
        for name, expected in self.protocol['inputs'].items():
            path = ROOT / name
            if digest_file(path) != expected:
                raise ValueError('Protocol input changed: ' + name)
            self.inputs.add(path)
        inherited = json.loads((ROOT / self.c['parent_cohort_manifest']).read_text(encoding='utf-8'))
        for role in ['inputs', 'outputs']:
            for name, expected in inherited[role].items():
                path = ROOT / name
                checksum = expected['sha256'] if isinstance(expected, dict) else expected
                if digest_file(path) != checksum:
                    raise ValueError('Inherited sealed asset changed: ' + name)

    def read(self, path: Path) -> pd.DataFrame:
        """Track every processed-table input."""
        self.inputs.add(path)
        return pd.read_parquet(path)

    def save(self, name: str, frame: pd.DataFrame) -> None:
        """Save a new-release table."""
        path = self.proc / (name + '.parquet')
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    def prepare(self) -> None:
        """Normalize raw counts per person, retaining all identifier exclusions."""
        if (self.proc / 'pesa_log_cpm.parquet').exists():
            return
        samples = self.read(self.parent / 'cohort/pesa_samples.parquet')
        links = self.read(self.parent / 'cohort/pesa_modality_links.parquet')
        candidates = self.read(ROOT / self.c['candidate_catalog'])
        path = ROOT / 'data/raw/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1/GSE221615_rsemCounts.tsv.gz'
        self.inputs.add(path)
        raw = pd.read_csv(path, sep='\t', dtype={'ens_gene': str, 'ext_gene': str})
        aligned = align_pesa_expression(raw, links)
        mapping = map_ensembl_genes(aligned[['ens_gene', 'ext_gene']], candidates)
        expr, audit = log_cpm_from_counts(aligned, mapping, samples.sample_id.tolist())
        expr.index.name = 'sample_id'
        self.save('audit/pesa_full_count_gene_mapping', mapping)
        self.save('audit/pesa_full_count_normalization', audit)
        self.save('pesa_log_cpm', expr.reset_index())
        outcomes = align_feature_table(self.read(self.parent / 'cohort/pesa_outcomes.parquet'), samples.sample_id.tolist())
        folds = make_group_folds(samples.sample_id.tolist(), samples.subject_id.tolist(), outcomes.value.to_numpy(int),
                                 folds=self.c['folds'], seed=self.c['seed'])
        self.save('folds', folds)
        atlas_path = self.raw / 'cvd_atlas_dataset_metadata.txt'
        if atlas_path.exists():
            self.inputs.add(atlas_path)
            atlas = pd.read_csv(atlas_path, sep='\t', encoding='gb18030')
            atlas['source_row'] = np.arange(1, len(atlas) + 1)
            atlas['accession_duplicate'] = atlas.Dataset.duplicated(keep=False)
            atlas['atherosclerosis_relevant'] = atlas.Disease.str.contains('atherosclero|coronary artery', case=False, na=False)
            atlas['use_role'] = 'study_index_not_new_participants_not_expression_matrix'
            atlas['same_patient_link_claimed'] = False
            self.save('catalog/cvd_atlas_studies', atlas)
        self.logger.info(json.dumps({'event': 'prepared', 'samples': len(expr), 'genes': len(expr.columns)}))

    def resources(self) -> None:
        """Use isolated third-party packages; worker writes explicit readiness status."""
        worker = ROOT / 'scripts/workers/cardio_modular_resources.py'
        self.inputs.add(worker)
        ext = ROOT / '.external_envs/cardio_modular/Scripts/python.exe'
        log = self.out / 'resources_worker.log'
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run([str(ext), '-X', 'utf8', str(worker)], cwd=ROOT,
                                    stdout=stream, stderr=subprocess.STDOUT, timeout=300)
        if result.returncode:
            raise RuntimeError('Resource worker failed; see ' + str(log))

    def evaluate(self) -> None:
        """Compare identical grouped folds; no labels are used in feature construction."""
        if (self.out / 'evaluation_complete.json').exists():
            return
        folds = self.read(self.proc / 'folds.parquet')
        samples = folds.sample_id.tolist()
        expr = align_feature_table(self.read(self.proc / 'pesa_log_cpm.parquet'), samples).set_index('sample_id')
        cov = align_feature_table(self.read(self.parent / 'cohort/pesa_covariates.parquet'), samples)
        if not cov.sex.isin(['Male', 'Female']).all():
            raise ValueError('Unknown sex encoding')
        age_sex = np.column_stack([cov.age.to_numpy(float), cov.sex.eq('Male').astype(float)])
        membership = self.read(self.parent / 'analysis/frozen_module_membership.parquet')
        membership = membership.loc[membership.passes_graph_and_seed_gate].copy()
        membership['module_key'] = membership.branch + ':' + membership.module_id
        networks = {}
        for path in sorted((self.proc / 'networks').glob('*_mapped.parquet')):
            networks[path.stem.removesuffix('_mapped')] = self.read(path)
        y = folds.label.to_numpy(int)
        records, predictions, coverage, gene_filter = [], [], [], []
        state_path = self.out / 'completed_folds.json'
        completed = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else []
        if completed:
            records = self.read(self.proc / 'evaluation/fold_metrics.parquet').to_dict('records')
            predictions = self.read(self.proc / 'evaluation/oof_predictions.parquet').to_dict('records')
            coverage = [self.read(self.proc / 'audit/fold_module_coverage.parquet')]
            gene_filter = [self.read(self.proc / 'audit/fold_gene_filter.parquet')]
        for fold in sorted(folds.fold.unique()):
            if int(fold) in completed:
                continue
            train, test = np.flatnonzero(folds.fold.ne(fold)), np.flatnonzero(folds.fold.eq(fold))
            mask = training_expression_mask(expr, train)
            filtered = expr.loc[:, mask]
            gene_filter.append(pd.DataFrame({'fold': int(fold), 'gene_id': expr.columns,
                                            'passes_training_only_filter': mask}))
            pca = PCA(n_components=32, svd_solver='randomized', random_state=self.c['seed'])
            # Centering and PCA both fit on the training participants only.
            pcs_train = pca.fit_transform(filtered.to_numpy()[train])
            pcs_test = pca.transform(filtered.to_numpy()[test])
            mtrain, mtest, module_names, maudit = module_features_train_only(filtered, membership, train, test)
            maudit['fold'] = fold
            coverage.append(maudit)
            arms = {'age_sex': (age_sex[train], age_sex[test]),
                    'expression_pca32': (np.column_stack([age_sex[train], pcs_train]), np.column_stack([age_sex[test], pcs_test])),
                    'frozen_modules': (np.column_stack([age_sex[train], mtrain]), np.column_stack([age_sex[test], mtest])),
                    'expression_pca32_plus_modules': (np.column_stack([age_sex[train], pcs_train, mtrain]),
                                                       np.column_stack([age_sex[test], pcs_test, mtest]))}
            if networks:
                centered = expr - expr.iloc[train].mean(axis=0)
                parts = []
                for name, net in networks.items():
                    scores, audit = score_regulatory_ulm(centered, net)
                    scores.columns = name + ':' + scores.columns
                    if scores.shape[1]:
                        parts.append(scores)
                if parts:
                    activities = pd.concat(parts, axis=1).to_numpy()
                    arms['regulatory_activities'] = (np.column_stack([age_sex[train], activities[train]]),
                                                     np.column_stack([age_sex[test], activities[test]]))
            for name in ['bulkformer']:
                path = self.proc / (name + '_features.parquet')
                if path.exists():
                    emb = align_feature_table(self.read(path), samples).drop(columns='sample_id').to_numpy(float)
                    arms[name] = (np.column_stack([age_sex[train], emb[train]]), np.column_stack([age_sex[test], emb[test]]))
                    arms['bulkformer_plus_modules'] = (np.column_stack([age_sex[train], emb[train], mtrain]),
                                                          np.column_stack([age_sex[test], emb[test], mtest]))
            for name, (xtr, xte) in arms.items():
                scale = StandardScaler().fit(xtr)
                xtr, xte = scale.transform(xtr), scale.transform(xte)
                # Persist fold arrays for the isolated optional foundation-model head.
                cache = self.proc / 'fold_arrays'
                cache.mkdir(exist_ok=True)
                np.savez_compressed(cache / f'{name}_fold{fold}.npz', train=xtr, test=xte, y_train=y[train], test_index=test)
                for head in ['L2_logistic_C1', 'HistGradientBoosting_fixed']:
                    started = time.monotonic()
                    if head == 'L2_logistic_C1':
                        model = LogisticRegression(C=self.c['linear_C'], max_iter=2000, random_state=self.c['seed'])
                    else:
                        model = HistGradientBoostingClassifier(**self.c['hist_gradient_boosting'], random_state=self.c['seed'])
                    model.fit(xtr, y[train])
                    if not np.array_equal(model.classes_, np.arange(4)):
                        raise ValueError('Training fold lacks an endpoint category')
                    prob = model.predict_proba(xte)
                    records.append({'fold': int(fold), 'features': name, 'head': head, 'n_train': len(train),
                        'n_test': len(test), 'n_features': xtr.shape[1], 'seconds': time.monotonic()-started,
                        **prediction_metrics(y[test], prob)})
                    for i, ix in enumerate(test):
                        predictions.append({'sample_id': samples[ix], 'label': int(y[ix]), 'fold': int(fold),
                            'features': name, 'head': head, **{f'p{j}': float(prob[i, j]) for j in range(4)}})
                    self.logger.info(json.dumps({'event': 'evaluated', 'fold': int(fold), 'features': name,
                                                 'head': head, 'balanced_accuracy': records[-1]['balanced_accuracy']}))
            self.save('evaluation/fold_metrics', pd.DataFrame(records))
            self.save('evaluation/oof_predictions', pd.DataFrame(predictions))
            self.save('audit/fold_module_coverage', pd.concat(coverage, ignore_index=True))
            self.save('audit/fold_gene_filter', pd.concat(gene_filter, ignore_index=True))
            completed.append(int(fold))
            save_json(state_path, completed)
        self.save('audit/fold_module_coverage', pd.concat(coverage, ignore_index=True))
        self.save('audit/fold_gene_filter', pd.concat(gene_filter, ignore_index=True))
        save_json(self.out / 'evaluation_complete.json', {'status': 'complete_development_OOF', 'folds': self.c['folds']})

    def summarize(self) -> None:
        """Connect resource results by canonical genes and publish every comparison."""
        pred = self.read(self.proc / 'evaluation/oof_predictions.parquet')
        optional = self.proc / 'evaluation/tabpfn_oof_predictions.parquet'
        if optional.exists():
            pred = pd.concat([pred, self.read(optional)], ignore_index=True)
        folds = self.read(self.proc / 'folds.parquet')
        samples = folds.sample_id.tolist()
        scores, pairs, probs = [], [], {}
        for (features, head), group in pred.groupby(['features', 'head'], sort=True):
            aligned = align_feature_table(group, samples)
            p = aligned[['p0', 'p1', 'p2', 'p3']].to_numpy(float)
            probs[(features, head)] = p
            scores.append({'features': features, 'head': head, 'n': len(group),
                           'scope': self.c['evaluation_scope'], **prediction_metrics(folds.label.to_numpy(), p)})
        table = pd.DataFrame(scores)
        base = probs[('age_sex', 'L2_logistic_C1')]
        for (features, head), p in probs.items():
            result = paired_bootstrap_difference(folds.label.to_numpy(), p, base, seed=self.c['seed'])
            pairs.append({'features': features, 'head': head, 'reference': 'age_sex:L2_logistic_C1',
                          'difference': result['balanced_accuracy_difference'], 'ci_low': result['ci_95'][0],
                          'ci_high': result['ci_95'][1], 'scope': result['scope']})
        self.save('evaluation/overall_metrics', table)
        self.save('evaluation/paired_differences', pd.DataFrame(pairs))
        matched = []
        def compare(first: tuple[str, str], second: tuple[str, str], purpose: str) -> None:
            if first not in probs or second not in probs:
                return
            diff = paired_bootstrap_difference(folds.label.to_numpy(), probs[first], probs[second], seed=self.c['seed'])
            matched.append({'candidate_features': first[0], 'candidate_head': first[1],
                'reference_features': second[0], 'reference_head': second[1], 'purpose': purpose,
                'difference': diff['balanced_accuracy_difference'], 'ci_low': diff['ci_95'][0], 'ci_high': diff['ci_95'][1],
                'scope': diff['scope']})
        for features in table.features.unique():
            compare((features, 'TabPFN_v2_official'), (features, 'L2_logistic_C1'), 'head_replacement_same_representation')
            compare((features, 'HistGradientBoosting_fixed'), (features, 'L2_logistic_C1'), 'head_replacement_same_representation')
        for head in table['head'].unique():
            for features in ['expression_pca32', 'frozen_modules', 'regulatory_activities']:
                compare((features, head), ('age_sex', head), 'added_molecular_representation_same_head')
            compare(('expression_pca32_plus_modules', head), ('expression_pca32', head), 'added_fixed_modules_same_head')
        self.save('evaluation/matched_component_differences', pd.DataFrame(matched))
        membership = self.read(self.parent / 'analysis/frozen_module_membership.parquet').copy()
        membership['module_key'] = membership.branch + ':' + membership.module_id
        evidence_root = ROOT / 'data/processed/cardio_fusion/fusion_20261027_v1'
        l2g = self.read(evidence_root / 'l2g_gene_evidence.parquet')
        pops = self.read(evidence_root / 'pops_evidence.parquet')
        links = membership.merge(l2g.rename(columns={'evidence_score': 'l2g_score'}), on='gene_id', how='left', validate='many_to_one')
        links = links.merge(pops[['gene_id', 'evidence_score']].rename(columns={'evidence_score': 'published_pops_score'}),
                            on='gene_id', how='left', validate='many_to_one')
        links['evidence_role'] = 'candidate_support_not_independent_validation_not_causal_probability'
        self.save('integration/module_gene_genetic_evidence', links)
        line_root = ROOT / 'data/processed/cardio_data_line/data_line_20261030_v1'
        phenotype_bridge = self.read(line_root / 'phenotype_semantic_bridge.parquet')
        hpo_edges = self.read(line_root / 'direct_hpo_gene_edges.parquet')
        phenotype_gene = phenotype_bridge[['feature', 'branch', 'hpo_id', 'bridge_status']].merge(
            hpo_edges, on='hpo_id', how='left', validate='one_to_many')
        phenotype_modules = phenotype_gene.merge(membership[['branch', 'module_key', 'gene_id']],
            on=['branch', 'gene_id'], how='left', validate='many_to_many')
        phenotype_modules['link_scope'] = 'direct_HPO_gene_and_frozen_branch_module;missing_membership_retained'
        self.save('integration/phenotype_gene_module_links', phenotype_modules)
        paths = self.read(line_root / 'historical_explanation_paths.parquet')
        self.save('integration/module_explanation_path_links', membership.merge(paths, on=['branch', 'gene_id'],
                   how='inner', validate='many_to_many'))
        net_links = []
        for path in sorted((self.proc / 'networks').glob('*_mapped.parquet')):
            net = self.read(path).rename(columns={'target': 'gene_id', 'source': 'regulator_or_pathway'})
            linked = membership.merge(net, on='gene_id', how='inner')
            linked['resource'] = path.stem.removesuffix('_mapped')
            linked['link_role'] = 'shared_gene_membership_not_proof_of_regulation_in_patient'
            net_links.append(linked)
        if net_links:
            self.save('integration/module_regulatory_target_links', pd.concat(net_links, ignore_index=True))
        folds_coverage = self.read(self.proc / 'audit/fold_module_coverage.parquet')
        self.save('integration/module_feature_availability', folds_coverage)
        self.save('integration/component_registry', pd.DataFrame([
            {'module': '1_input', 'algorithm': 'HPO/public_private_gateway', 'status': 'existing_preserved', 'join_key': 'HPO/MONDO/cohort/sample'},
            {'module': '2_genetic', 'algorithm': 'HiPhive+PoPS;L2G_auxiliary', 'status': 'existing_reused', 'join_key': 'NCBI_Gene_ID'},
            {'module': '3_expression', 'algorithm': 'decoupler_ULM;BulkFormer_optional', 'status': 'see_resource_status', 'join_key': 'NCBI_Gene_ID/sample_id'},
            {'module': '4_mechanism', 'algorithm': 'harmonic_clamp+weighted_Leiden', 'status': 'frozen_baseline', 'join_key': 'branch/module_key/gene_id'},
            {'module': '5_explanation', 'algorithm': 'actual_graph_paths+node_contribution', 'status': 'existing_reused', 'join_key': 'gene_id/module_key'},
            {'module': '6_evaluation', 'algorithm': 'L2_logistic;HistGradientBoosting;TabPFN_optional', 'status': 'actual_same_fold_development_evaluation', 'join_key': 'sample_id/subject_id/fold'}]))
        asset_rows = []
        for receipt_path in sorted(self.raw.rglob('*.receipt.json')):
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            asset = receipt_path.with_name(receipt_path.name.removesuffix('.receipt.json'))
            if not asset.is_file() or digest_file(asset) != receipt['sha256']:
                raise ValueError('Published raw asset receipt mismatch: ' + str(asset))
            asset_rows.append({'asset': str(asset.relative_to(ROOT)), 'bytes': asset.stat().st_size,
                'sha256': receipt['sha256'], 'source_url': receipt['url'], 'status': 'available_verified',
                'source_role': 'author_resource_or_model_not_automatically_independent_patient_validation'})
        self.save('catalog/acquired_assets', pd.DataFrame(asset_rows))
        resources = json.loads((self.out / 'resource_status.json').read_text(encoding='utf-8'))
        resources['TabPFN'] = json.loads((self.out / 'tabpfn_status.json').read_text(encoding='utf-8'))
        activity_summary_path = self.out / 'activity_summary.json'
        if activity_summary_path.exists():
            resources['cross_cohort_activity_analysis'] = json.loads(activity_summary_path.read_text(encoding='utf-8'))
        best = table.sort_values('balanced_accuracy', ascending=False).iloc[0]
        summary = {'status': 'built_pending_full_tests', 'release_id': self.c['release_id'], 'samples': len(folds),
            'classes': folds.label.value_counts().sort_index().to_dict(), 'evaluated_arms': len(table),
            'best_development_arm': {'features': best.features, 'head': best['head'], 'balanced_accuracy': float(best.balanced_accuracy)},
            'baseline_balanced_accuracy': float(table.loc[table.features.eq('age_sex') & table['head'].eq('L2_logistic_C1'), 'balanced_accuracy'].iloc[0]),
            'scientific_default_replaced': False, 'resources': resources,
            'private_gateway_unchanged': digest_file(ROOT / self.c['private_gateway']) == self.protocol['inputs'][self.c['private_gateway']]}
        save_json(self.out / 'summary.json', summary)
        display = table[['features', 'head', 'balanced_accuracy', 'macro_f1', 'multiclass_log_loss', 'ordinal_mae']].sort_values(['features', 'head'])
        lines = ['# 模块组合原型：实际运行结果', '', '本轮用于公开数据开发比较。所有队列已被研究过，因此不是未接触过的最终外部测试。', '',
            f'PESA共{len(folds)}人，四类斑块负担；按人分为5折，所有算法使用相同划分。分子特征组均包含年龄、性别。',
            '原始RSEM完整文库按样本转为log2(CPM+0.5)；低表达过滤、PCA、基因中心化和标准化均只用各折训练部分。', '',
            '## 同划分的真实比较', '', display.to_markdown(index=False, floatfmt='.4f'), '',
            'balanced accuracy为四类召回率平均值，越高越好；四类均匀随机参考为0.25。log loss和ordinal MAE越低越好。',
            '上述数字是斑块负担分类结果，不能称为机制发现准确率、IVUS预测精度或临床疗效。', '',
            '## 分清表示和预测器各自的收益', '',
            pd.DataFrame(matched).drop(columns='scope').to_markdown(index=False, floatfmt='.4f'), '',
            '差值为前者减后者；95%区间来自同人配对、按类别分层的OOF重采样，仅用于开发结果的不确定性描述。',
            '它没有计入选择最佳组合的乐观偏差，不能替代新的独立队列验证。', '',
            '## 数据如何连接', '',
            '公开队列→样本/受试者→完整表达→NCBI基因→固定机制模块/调控靶基因→年龄性别加分子特征→同折预测评价。',
            'L2G和PoPS通过同一NCBI基因表连接到模块；研究与位点谱系仍在原始已封存来源中。',
            '不同队列通过基因、通路、模块联系，不能拼成同一个人的多组学病例。新表均在本轮processed/integration目录。', '',
            '## 成熟组件的实际状态', '', json.dumps(resources, ensure_ascii=False, indent=2), '',
            '无法下载的模型不生成随机权重结果、不填补性能数值。现有科学默认值保持由原有证据决定。', '',
            '## 与draft的对应与未完成科学问题', '',
            'HiPhive/三分支HPO承担表型表达；固定边界传播维持约束；weighted Leiden及既有扰动结果提供候选模块；',
            '节点贡献和实际图路径提供解释。本轮加入表达状态与预计算遗传证据的连接及预测评价。',
            '分子特征能预测斑块负担，也不能单独证明模块由传播动力学自然产生、表型约束不可替代或模块具有因果意义。',
            'PESA缺少完整的LDL-C、尿酸、hs-CRP同人组合，公开研究仍无法验证draft的全部临床闭环。',
            '原模块跨人群证据弱的问题仍须如实保留；不能用分类得分替代外部机制复核。', '',
            '## 使用与后续', '',
            '运行 `.venv/python.exe scripts/run_cardio_modular_pilot.py`；已完成后只读核验封存清单。',
            '未下载资源的官方URL、失败原因和模型配套清单已保存。补齐资源须另开release，先冻结再比较；本次结果不被静默覆盖。',
            '首版按资源可用性将原作者BulkFormer任务复现暂缓，先在已有PESA完成可运行比较。DOMINO仍为下一阶段成模对照候选，本轮没有运行或替换。',
            '先以本表判断哪条表示值得继续，再在新研究冻结验证；不在这391人上反复调参当作独立提升。',
            '私有数据仍通过docs/cardio_cohort_gateway.md进入，未上传外部服务。', '']
        lines += ['## 原始资源入口', '',
            '- [CollecTRI作者数据与校验码](https://zenodo.org/records/8192729)',
            '- [PROGENy作者模型](https://github.com/saezlab/progeny)',
            '- [decoupler官方分析教程](https://decoupler.scverse.org/en/latest/notebooks/bulk/rna.html)',
            '- [TabPFN官方软件与版本](https://github.com/PriorLabs/TabPFN)',
            '- [BulkFormer完整配套清单](https://github.com/KangBoming/bulkformer-latest)',
            '- [CVD Atlas官方数据](https://ngdc.cncb.ac.cn/cvd/download)', '']
        (self.out / 'report_zh.md').write_text('\n'.join(lines), encoding='utf-8')
        self.logger.info(json.dumps({'event': 'summarized', 'arms': len(table), 'best': summary['best_development_arm']}))

    def optional_head(self) -> None:
        """Try a locally verified official checkpoint only; never trigger browser auth."""
        worker = ROOT / 'scripts/workers/cardio_modular_tabpfn.py'
        self.inputs.add(worker)
        ext = ROOT / '.external_envs/cardio_modular/Scripts/python.exe'
        with (self.out / 'tabpfn_worker.log').open('w', encoding='utf-8') as stream:
            result = subprocess.run([str(ext), '-X', 'utf8', str(worker)], cwd=ROOT, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=600)
        if result.returncode:
            raise RuntimeError('TabPFN worker failed; see log')

    def finalize(self) -> None:
        """Run the mandatory complete suite and seal a reviewable new release."""
        log_path, receipt_path = self.out / 'pytest_full.log', self.out / 'full_test_receipt.json'
        scientific_sources = {str(path.relative_to(ROOT)): digest_file(path) for directory in ['src', 'tests']
                              for path in (ROOT / directory).rglob('*.py')}
        reusable = False
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            reusable = (receipt['exit_code'] == 0 and receipt['scientific_sources'] == scientific_sources
                        and log_path.is_file() and receipt['log_sha256'] == digest_file(log_path))
        if not reusable:
            env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
            with log_path.open('w', encoding='utf-8') as stream:
                result = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT, timeout=600)
            if result.returncode:
                raise RuntimeError('Full tests did not pass; see pytest_full.log')
            save_json(receipt_path, {'exit_code': 0, 'command': 'python -m pytest -q',
                'log_sha256': digest_file(log_path), 'scientific_sources': scientific_sources})
        summary = json.loads((self.out / 'summary.json').read_text(encoding='utf-8'))
        summary['status'] = 'complete'
        summary['full_tests'] = log_path.read_text(encoding='utf-8', errors='replace').strip().splitlines()[-1]
        save_json(self.out / 'summary.json', summary)
        sources = [ROOT / 'configs/cardio_modular_pilot.json', ROOT / 'src/cardio_mechanism_system/modular_pilot.py', Path(__file__),
                   ROOT / 'scripts/workers/cardio_modular_resources.py', ROOT / 'scripts/workers/cardio_modular_tabpfn.py',
                   ROOT / 'scripts/evaluate_cardio_modular_activities.py', ROOT / 'scripts/acquire_cardio_modular.py',
                   ROOT / 'scripts/acquire_cardio_tabpfn_native.py', ROOT / 'tests/cardio_system/test_modular_pilot.py',
                   ROOT / 'docs/cardio_modular_model_blueprint_20261031.md', ROOT / 'CARDIO_MODULAR_MODEL_ENTRY.md']
        # Include all inherited sealed inputs, so read-only verification protects earlier work.
        parent = json.loads((ROOT / self.c['parent_cohort_manifest']).read_text(encoding='utf-8'))
        inherited = [ROOT / key for role in ['inputs', 'outputs'] for key in parent[role]]
        raw_inputs = [p for p in self.raw.rglob('*') if p.is_file() and not p.name.endswith('.partial')]
        sources.append(ROOT / 'data/processed/cardio_public_cohorts/cohort_review_20261030_v1/mesa_expression_by_gene.parquet')
        inputs = {str(p.resolve()): digest_file(p) for p in set(list(self.inputs) + sources + inherited + raw_inputs) if p.is_file()}
        outputs = {str(p.resolve()): digest_file(p) for directory in [self.proc, self.out] for p in directory.rglob('*')
                   if p.is_file() and p.name != 'completion_manifest.json'}
        save_json(self.out / 'completion_manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'inputs': inputs, 'outputs': outputs, 'status': 'complete'})

    def verify(self) -> None:
        """Verify all sealed assets without rerunning optional experiments."""
        sealed = json.loads((self.out / 'completion_manifest.json').read_text(encoding='utf-8'))
        for role in ['inputs', 'outputs']:
            for name, expected in sealed[role].items():
                if digest_file(Path(name)) != expected:
                    raise ValueError('Sealed asset changed: ' + name)
        self.logger.info(json.dumps({'event': 'verified', 'inputs': len(sealed['inputs']), 'outputs': len(sealed['outputs'])}))


def main() -> None:
    """Run once through all ordinary stages, or resume the requested stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'resources', 'evaluate', 'summarize', 'finalize', 'all'], default='all')
    args = parser.parse_args()
    pilot = Pilot()
    with threadpool_limits(limits=4):
        if (pilot.out / 'completion_manifest.json').exists():
            pilot.verify()
            return
        if args.stage == 'all':
            pilot.prepare()
            pilot.resources()
            pilot.evaluate()
            pilot.optional_head()
            with (pilot.out / 'activity_worker.log').open('w', encoding='utf-8') as stream:
                result = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'scripts/evaluate_cardio_modular_activities.py')],
                                        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
            if result.returncode:
                raise RuntimeError('Activity evaluation failed; see activity_worker.log')
            pilot.summarize()
            pilot.finalize()
        else:
            getattr(pilot, args.stage)()


if __name__ == '__main__':
    main()
