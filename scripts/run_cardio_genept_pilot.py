"""Execute one fixed, public-data GenePT comparison; completed runs verify only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cardio_mechanism_system.functional_transfer import continuous_rank_tests, tie_sensitivity
from cardio_mechanism_system.functional_validation import benjamini_hochberg, normalize_ranking
from cardio_mechanism_system.genept_pilot import load_numeric_embeddings, map_embeddings, fit_fixed_genept_models
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.translation_validation import ranking_tests

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    'hiphive': 'HiPhive', 'pops_cad2022': 'PoPS', 'hiphive_pops': 'HiPhive+PoPS',
    'lipid_mechanism': '脂质机制排序', 'mixed_mechanism': '混合机制排序',
    'legacy_linear': '原三秩分类器', 'ranks_same_coverage': '三秩重新训练（相同覆盖）',
    'genept_only': 'GenePT特征', 'ranks_plus_genept': '三秩+GenePT特征',
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def entries(paths: list[Path]) -> list[dict[str, Any]]:
    return [{'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size,
             'sha256': file_hash(p)} for p in sorted(set(paths)) if p.is_file()]


def verify(items: list[dict[str, Any]]) -> None:
    for item in items:
        if file_hash(ROOT/item['path']) != item['sha256']:
            raise ValueError('Frozen input or output changed: '+item['path'])


def restrict(ranking: pd.DataFrame, genes: set[str]) -> pd.DataFrame:
    """Retain score order and ties while reducing the comparison universe."""
    ranked = normalize_ranking(ranking)
    ranked = ranked.loc[ranked.gene_id.isin(genes)].copy().reset_index(drop=True)
    if set(ranked.gene_id) != genes:
        raise ValueError('Comparator does not cover the fixed common universe')
    ranked['rank'] = np.arange(1, len(ranked)+1)
    return normalize_ranking(ranked)


def evaluate(assays: dict[str, pd.DataFrame], rankings: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = ranking_tests(assays['goedeke2021'], rankings, 'goedeke2021')
    continuous, correlations = continuous_rank_tests(assays['lucero2022'], rankings, 'lucero2022')
    tests = tie_sensitivity(pd.DataFrame(rows+continuous), assays, rankings)
    ap_rows = []
    for direction in ['KO_decreases_uptake', 'KO_increases_uptake']:
        for name, ranked in rankings.items():
            d = ranked.merge(assays['goedeke2021'][['gene_id', 'author_hit', 'effect']], on='gene_id', validate='one_to_one')
            y = d.author_hit.astype(bool) & (d.effect.lt(0) if direction == 'KO_decreases_uptake' else d.effect.gt(0))
            ap_rows.append({'method': name, 'direction': direction, 'measured_universe': len(d),
                            'assay_hits': int(y.sum()), 'average_precision': float(average_precision_score(y, d.score)),
                            'disease_accuracy': False})
    return tests, correlations, pd.DataFrame(ap_rows)


def make_report(out: Path, qc: dict[str, Any], training: dict[str, Any], coverage: pd.DataFrame,
                comparison: pd.DataFrame, api: dict[str, Any]) -> None:
    lines = ['# 大模型特征接入：实际试跑结果', '',
             '本轮把GenePT作者公开的预训练基因向量接入项目，训练固定的小型逻辑回归，检验能否改善候选基因排序。', '',
             '## 做了什么', '',
             '- 基因说明由作者预训练模型转换为数值特征；本项目学习这些特征与公开LDL摄取实验结果之间的关系。',
             '- 固定比较原排序、GenePT特征、原排序特征与GenePT结合；没有按评价成绩挑参数。',
             '- 训练只用原Emmer实验；再回顾检查Goedeke、Lucero两项已分析过的实验。', '',
             f"公开向量有{qc['input_rows']:,}条，唯一映射到本项目{qc['covered_candidates']:,}/{qc['candidate_genes']:,}个候选基因。原始维数{qc['dimensions']}，训练时降至32维。",
             f"实际训练{training['covered_training_genes']:,}个实测基因，其中降低摄取命中{training['training_positives']}个；无可用向量排除{training['excluded_training_genes']}个（其中命中{training['uncovered_training_positives']}个）。", '',
             '## 同样基因范围内的比较', '',
             'Top100表示先按模型排序，取该实验实测基因的前100名，统计其中有多少为作者认定的降低LDL摄取命中。它不是患者诊断准确率。', '',
             '| 方法 | Goedeke前100命中 | 前500命中 | Lucero前100中位效应 |',
             '|---|---:|---:|---:|']
    for row in comparison.to_dict('records'):
        lines.append(f"| {LABELS[row['method']]} | {row['goedeke_top100_hits']} | {row['goedeke_top500_hits']} | {row['lucero_top100_median_effect']:.4f} |")
    lines += ['', 'Lucero的负值表示敲除该基因后摄取降低；中位数接近0，说明前列候选的整体变化仍弱。两个实验的数值不能相互比较。', '']
    if qc.get('canonical_precedence'):
        lines += ['初次映射试验因重复别名规则过严，只保留7个训练阳性，未进行性能评价。当前第二版优先使用唯一官方符号，按标识符权威性修正覆盖；没有按功能结果挑选向量。原始试验及修正规则均有单独记录。', '']
    indexed = comparison.set_index('method')
    before, after = indexed.loc['ranks_same_coverage'], indexed.loc['ranks_plus_genept']
    delta = int(after.goedeke_top100_hits-before.goedeke_top100_hits)
    secondary = int(after.goedeke_top500_hits-before.goedeke_top500_hits)
    verdict = ('增加' if delta > 0 else '减少' if delta < 0 else '没有增加')
    lines += ['## 这次说明什么', '',
              f'相对于相同覆盖重新训练的三秩模型，加入GenePT后，主指标前100命中{verdict}'+(f'{abs(delta)}个。' if delta else '。')+
              f'前500命中变化为{secondary:+d}个。这是一次固定方案的观察结果，尚不能认定统计上的模型优势。',
              '暂不据此更换项目默认算法。下一步应先对未参与本轮设计的新来源固定评价，重点看提升能否重复，而不是继续围绕这两项实验调参。', '',
              '## API是否能直接用', '',
              f"本地配置的API服务实际试调状态：{api.get('status', '未记录')}；HTTP状态：{api.get('http_status', '无')}。本次成绩来自作者公开向量，不依赖该API，也没有把API成功与算法有效混为一谈。", '',
              '## 与draft的对应和限制', '',
              '- 本轮增强“候选基因排序”的节点特征。draft要求的表型持续约束、模块迭代与机制路径仍由原主线承担；文本相似性不添加为生物互作。',
              '- 两项评价实验以前已查看；基因说明和预训练语料也可能含有这些实验及已知CAD信息。本轮是知识辅助回顾试跑，不能称为新的独立验证。',
              '- 训练与评价包含相同基因，属于跨实验读数比较；没有证明能发现此前未知基因。实验未检出不等于疾病阴性。',
              '- GenePT偏向已有文字知识丰富的基因；无向量基因直接报告缺失，不能把覆盖后的成绩当全候选范围成绩。',
              '- 没有临床患者数据，不能报告临床诊断准确率、患者风险校准或因果机制。私有数据入口沿用现有cohort gateway。', '',
              '本轮拟合基于当前公开案例的固定排序特征，尚未验证对新患者查询的通用性。', '',
              '## 覆盖与原始结果', '', '| 数据 | 实测基因 | 有向量 | 未覆盖 | 降低摄取命中覆盖/总数 |', '|---|---:|---:|---:|---:|']
    for row in coverage.to_dict('records'):
        positives = '无二分类阈值' if row['positive_total'] < 0 else f"{row['positive_covered']}/{row['positive_total']}"
        lines.append(f"| {row['dataset']} | {row['total']} | {row['covered']} | {row['uncovered']} | {positives} |")
    lines += ['', '结果文件：comparison.csv、evaluation_common.parquet（双方向、并列上下界、联合BH校正）、average_precision_common.csv、coverage.csv、top_candidates.csv。',
              'evaluation_full_baselines.parquet保留原完整背景基线；不能与覆盖子集的结果直接比较。', '',
              '## 复核入口', '',
              '在项目根目录运行：`.venv/python.exe -B scripts/run_cardio_genept_pilot.py --verify-only`。',
              '首次复算入口：`.venv/python.exe -B scripts/run_cardio_genept_pilot.py`；自动获取固定公开特征。已有封存结果只校验，不重写。',
              '算法参数、输入校验、训练排除、预测冻结与运行环境均有记录。来源为[GenePT作者代码](https://github.com/yiqunchen/GenePT)及[Zenodo公开特征](https://zenodo.org/records/10833191)。', '']
    (out/'试跑结果_易懂版.md').write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--config', default='configs/cardio_genept_pilot_v2.json')
    args = parser.parse_args()
    logger = configure_logger()
    c = json.loads((ROOT/args.config).read_text(encoding='utf-8'))
    out, raw, processed = [ROOT/c[k] for k in ['output', 'raw', 'processed']]
    protocol = json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    verify(protocol['inputs'])
    manifest = out/'completion_manifest.json'
    if manifest.exists():
        verify(json.loads(manifest.read_text(encoding='utf-8'))['files'])
        logger.info('stage=genept status=complete_read_only_verified')
        return
    if args.verify_only:
        raise ValueError('Run is not yet sealed')
    processed.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-B', str(ROOT/'scripts/probe_cardio_genept_api.py')], cwd=ROOT, check=True)
    api_source = ROOT/c.get('api_smoke_receipt', c['output']+'/api_smoke_receipt.json')
    if api_source != out/'api_smoke_receipt.json' and not (out/'api_smoke_receipt.json').exists():
        write_json(out/'api_smoke_receipt.json', json.loads(api_source.read_text(encoding='utf-8')))
    source = raw/c['embedding_source']['chosen_member_basename']
    if not source.exists() or not (raw/'NCBI_summary_of_genes.json').exists():
        subprocess.run([sys.executable, '-B', str(ROOT/'scripts/fetch_cardio_genept_members.py')], cwd=ROOT, check=True)
    receipt = json.loads((raw/(source.name+'.receipt.json')).read_text(encoding='utf-8'))
    if receipt['sha256'] != file_hash(source) or not receipt['crc_verified']:
        raise ValueError('Public vectors do not match verified acquisition')
    static = [Path(__file__).resolve(), ROOT/'src/cardio_mechanism_system/genept_pilot.py',
              ROOT/'scripts/fetch_cardio_genept_members.py', ROOT/'scripts/probe_cardio_genept_api.py',
              ROOT/'tests/cardio_system/test_genept_pilot.py',
              *[ROOT/('src/cardio_mechanism_system/'+n+'.py') for n in
                ['functional_transfer', 'functional_validation', 'translation_validation', 'ranking', 'io']]]
    implementation = out/'implementation_freeze.json'
    if implementation.exists():
        verify(json.loads(implementation.read_text(encoding='utf-8'))['files'])
    else:
        write_json(implementation, {'utc': now(), 'files': entries(static), 'before_pilot_training': True})
    logger.info('stage=genept action=load_public_vectors')
    candidates = pd.read_parquet(ROOT/c['candidates'])
    with source.open('rb') as stream:
        vectors = load_numeric_embeddings(stream)
    mapping, matrix, qc = map_embeddings(vectors, candidates, canonical_precedence=c.get('canonical_precedence', False))
    del vectors
    genes = qc.pop('gene_order')
    covered = set(genes)
    mapping.to_parquet(processed/'mapping_audit.parquet', index=False)
    np.savez_compressed(processed/'canonical_embeddings.npz', gene_ids=np.asarray(genes), embeddings=matrix)
    write_json(out/'mapping_qc.json', qc)
    baseline = pd.read_parquet(ROOT/c['baseline_features'])
    training = pd.read_parquet(ROOT/c['training_assay'])
    logger.info('stage=genept action=fit_fixed_models covered=%s', len(genes))
    rankings, audit, parameters, train_receipt = fit_fixed_genept_models(
        genes, matrix, baseline, training, components=c['pca_components'], seed=c['seed'])
    audit.to_parquet(processed/'training_audit.parquet', index=False)
    np.savez_compressed(processed/'fitted_parameters.npz', **parameters)
    write_json(out/'training_receipt.json', train_receipt)
    legacy_protocol = json.loads((ROOT/c['legacy_protocol']).read_text(encoding='utf-8'))
    full_rankings = {name: normalize_ranking(pd.read_parquet(ROOT/path)) for name, path in legacy_protocol['rankings'].items()}
    full_rankings['legacy_linear'] = normalize_ranking(pd.read_parquet(ROOT/c['legacy_linear_ranking']))
    rankings = {**{name: restrict(ranked, covered) for name, ranked in full_rankings.items()}, **rankings}
    ranking_dir = out/'rankings'; ranking_dir.mkdir(exist_ok=True)
    for name, ranked in rankings.items():
        ranked.to_parquet(ranking_dir/(name+'.parquet'), index=False)
    prediction_files = list(ranking_dir.glob('*.parquet'))+[processed/'fitted_parameters.npz']
    freeze = out/'prediction_freeze.json'
    new_freeze = entries(prediction_files)
    if freeze.exists():
        if json.loads(freeze.read_text(encoding='utf-8'))['files'] != new_freeze:
            raise ValueError('Recomputed prediction differs from pre-evaluation freeze')
    else:
        write_json(freeze, {'utc': now(), 'files': new_freeze, 'pilot_evaluation_loaded_after_freeze': True,
                            'studies_already_exposed_in_prior_work': True, 'new_independent_holdout': False})
    # Evaluation outcomes are not supplied to the fitting function or transforms.
    assays_full = {name: pd.read_parquet(ROOT/path) for name, path in c['evaluation_assays'].items()}
    assays = {name: frame.loc[frame.gene_id.isin(covered)].copy() for name, frame in assays_full.items()}
    coverage_rows = []
    for name, frame in {'Emmer训练': training, **assays_full}.items():
        mask = frame.gene_id.isin(covered)
        hit = (pd.to_numeric(frame['neg|fdr'], errors='raise').lt(.05) if name == 'Emmer训练' else
               frame.author_hit.astype(bool)&frame.effect.lt(0) if 'author_hit' in frame else None)
        coverage_rows.append({'dataset': name, 'total': len(frame), 'covered': int(mask.sum()), 'uncovered': int((~mask).sum()),
                              'positive_total': int(hit.sum()) if hit is not None else -1,
                              'positive_covered': int((hit&mask).sum()) if hit is not None else -1})
        ca = frame[['gene_id']].copy(); ca['covered'] = mask; ca.to_parquet(processed/(name+'_coverage_audit.parquet'), index=False)
    coverage = pd.DataFrame(coverage_rows); coverage.to_csv(out/'coverage.csv', index=False, encoding='utf-8-sig')
    tests, correlations, aps = evaluate(assays, rankings)
    full_tests, full_correlations, full_aps = evaluate(assays_full, full_rankings)
    tests['comparison_universe'] = 'common_embedding_coverage'
    full_tests['comparison_universe'] = 'full_legacy_background'
    joint = pd.concat([tests, full_tests], ignore_index=True)
    joint['q_joint_nominal'] = benjamini_hochberg(joint.p_nominal.to_numpy(float))
    joint['q_joint_tie_worst'] = benjamini_hochberg(joint.p_tie_worst.to_numpy(float))
    tests = joint.loc[joint.comparison_universe.eq('common_embedding_coverage')].copy()
    full_tests = joint.loc[joint.comparison_universe.eq('full_legacy_background')].copy()
    tests.to_parquet(out/'evaluation_common.parquet', index=False)
    full_tests.to_parquet(out/'evaluation_full_baselines.parquet', index=False)
    pd.concat([correlations.assign(universe='common'), full_correlations.assign(universe='full')]).to_csv(out/'correlations.csv', index=False)
    aps.to_csv(out/'average_precision_common.csv', index=False)
    full_aps.to_csv(out/'average_precision_full_baselines.csv', index=False)
    decreased = tests.loc[tests.direction.eq('KO_decreases_uptake')]
    rows = []
    for name in rankings:
        binary = decreased.loc[decreased.method.eq(name)&decreased.test_type.eq('ranking_binary')].set_index('k')
        continuous = decreased.loc[decreased.method.eq(name)&decreased.test_type.eq('ranking_continuous')].set_index('k')
        rows.append({'method': name, 'goedeke_universe': int(binary.loc[100].measured_universe),
                     'goedeke_positive_genes': int(binary.loc[100].assay_hits_in_universe),
                     'goedeke_top100_hits': int(binary.loc[100].assay_hits_selected),
                     'goedeke_top500_hits': int(binary.loc[500].assay_hits_selected),
                     'top100_tie_min': int(binary.loc[100].tie_min_hits), 'top100_tie_max': int(binary.loc[100].tie_max_hits),
                     'top100_p_enrichment': float(binary.loc[100].p_nominal),
                     'top100_q_joint_tie_worst': float(binary.loc[100].q_joint_tie_worst),
                     'lucero_top100_median_effect': float(continuous.loc[100].selected_median_effect),
                     'lucero_top500_median_effect': float(continuous.loc[500].selected_median_effect)})
    comparison = pd.DataFrame(rows); comparison.to_csv(out/'comparison.csv', index=False, encoding='utf-8-sig')
    summaries = json.loads((raw/'NCBI_summary_of_genes.json').read_text(encoding='utf-8'))
    top = pd.concat([ranked.head(30).assign(method=name) for name, ranked in rankings.items()], ignore_index=True)
    top = top.merge(candidates[['gene_id', 'gene_symbol']], on='gene_id', validate='many_to_one')
    source_symbols = mapping.loc[mapping.eligible_assay, ['gene_id', 'source_symbol']]
    top = top.merge(source_symbols, on='gene_id', validate='many_to_one')
    top['source_gene_summary'] = top.source_symbol.map(lambda s: str(summaries.get(s, '')))
    top['summary_is_causal_evidence'] = False
    top.to_csv(out/'top_candidates.csv', index=False, encoding='utf-8-sig')
    api = json.loads((out/'api_smoke_receipt.json').read_text(encoding='utf-8'))
    make_report(out, qc, train_receipt, coverage, comparison, api)
    verify(protocol['inputs']); verify(json.loads(implementation.read_text(encoding='utf-8'))['files'])
    logger.info('stage=genept action=full_required_pytest')
    with (out/'pytest.log').open('w', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q'], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT, text=True)
    write_json(out/'validation_receipt.json', {'utc': now(), 'pytest_return_code': result.returncode,
               'command': 'python -B -m pytest -q', 'frozen_inputs_unchanged': True,
               'prediction_hashes_verified': True, 'private_data_used': False,
               'packages': {n: version(n) for n in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'pyarrow']}})
    if result.returncode:
        raise RuntimeError('Required tests failed; inspect pytest.log')
    verify(json.loads(freeze.read_text(encoding='utf-8'))['files'])
    files = static+[ROOT/item['path'] for item in protocol['inputs']]
    files += list(processed.rglob('*'))+[p for p in out.rglob('*') if p != manifest]
    files += [source, raw/'NCBI_summary_of_genes.json', raw/'zenodo_record.json', raw/'archive_tail.bin', raw/'archive_directory.json']
    files += list(raw.glob('*.receipt.json'))
    write_json(manifest, {'run_id': c['run_id'], 'completed_utc': now(), 'files': entries(files),
                         'default_algorithm_promoted': False, 'clinical_validation': False,
                         'independent_validation_claim': False, 'frozen_inputs_unchanged': True})
    verify(json.loads(manifest.read_text(encoding='utf-8'))['files'])
    logger.info('stage=genept status=complete_verified output=%s', out)


if __name__ == '__main__':
    main()
