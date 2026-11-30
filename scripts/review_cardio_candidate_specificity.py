"""Audit preselection bias and publish the final candidate evidence status."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from cardio_mechanism_system.candidate_selection_guard import apply_selection_guard
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from run_cardio_candidate_specificity import verify_record

OUT = ROOT / 'outputs/cardio_candidate_specificity/candidate_specificity_review_20261105_v1'
PROC = ROOT / 'data/processed/cardio_candidate_specificity/candidate_specificity_review_20261105_v1'
PARENT = ROOT / 'outputs/cardio_candidate_specificity/candidate_specificity_20261105_v1'
DATA = ROOT / 'data/processed/cardio_candidate_specificity/candidate_specificity_20261105_v1'
LOGGER = configure_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    seal = OUT / 'completion_manifest.json'
    if seal.exists():
        value = verify_record(seal)
        verify_record(PARENT / 'completion_manifest.json')
        LOGGER.info('selection_guard verified_read_only outputs=%s', len(value['outputs']))
        return
    if args.verify_only:
        raise ValueError('Final review has not completed')
    verify_record(PARENT / 'completion_manifest.json')
    OUT.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    mapping = ROOT / 'data/processed/external_gene_symbol_mapping.parquet'
    inputs = [Path(__file__), ROOT / 'src/cardio_mechanism_system/candidate_selection_guard.py',
        ROOT / 'src/cardio_mechanism_system/candidate_specificity.py',
        ROOT / 'tests/cardio_system/test_candidate_selection_guard.py',
        ROOT / 'docs/cardio_candidate_selection_review_20261105.md',
        PARENT / 'completion_manifest.json', DATA / 'measured_candidate_evidence.parquet',
        DATA / 'focus_path_source_cards.parquet', DATA / 'focus_path_disease_contributions.parquet', mapping]
    inputs += list((DATA / 'control_batches').glob('*.parquet'))
    inputs += list((DATA / 'control_batches').glob('*.json'))
    hashes = {str(p.resolve()): file_hash(p) for p in inputs}
    protocol = OUT / 'protocol.json'
    if protocol.exists():
        if verify_record(protocol)['inputs'] != hashes:
            raise ValueError('Selection review inputs changed')
    else:
        write_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(),
            'inputs': hashes, 'review_reason': '138_of_141_passed_after_same_graph_preselection',
            'method_frozen_before_maximum_null_results': True,
            'null_statistic': 'maximum_gene_normalized_support_over_all_65692_candidates',
            'null_draws': 199, 'fdr': .05, 'new_independent_validation': False,
            'previous_primary_results_overwritten': False})
    receipt = OUT / 'analysis_complete.json'
    if receipt.exists():
        verify_record(receipt)
    else:
        records = []
        for path in sorted((DATA / 'control_batches').glob('*.parquet')):
            meta = verify_record(path.with_suffix('.json'))
            frame = pd.read_parquet(path)
            query = path.stem.rsplit('_', 1)[0]
            if len(frame) != 65692 or frame.gene_id.duplicated().any():
                raise ValueError('Maximum control is missing candidate genes')
            expected_columns = ['draw_' + str(draw) for draw in meta['draws']]
            if list(frame.drop(columns='gene_id').columns) != expected_columns:
                raise ValueError('Control checkpoint draw order changed')
            for column, draw in zip(expected_columns, meta['draws'], strict=True):
                values = frame[column].to_numpy(float)
                if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.):
                    raise ValueError('Invalid whole-gene normalized control')
                records.append({'query': query, 'draw': draw,
                    'maximum_normalized_gene_support': float(values.max()),
                    'maximum_gene_id': str(frame.iloc[int(np.argmax(values))].gene_id),
                    'gene_count': len(frame), 'all_candidate_genes_included': True})
        maxima = pd.DataFrame(records)
        old = pd.read_parquet(DATA / 'measured_candidate_evidence.parquet')
        result = apply_selection_guard(old, maxima)
        if not np.allclose(result.selection_max_q, false_discovery_control(result.selection_max_empirical_p), atol=1e-12, rtol=0):
            raise ValueError('Independent selection BH check failed')
        focus_spec = pd.DataFrame([{'query':'lipid','gene_id':'3156','symbol':'HMGCR'},
                                  {'query':'urate','gene_id':'80222','symbol':'TARS2'}])
        focus = focus_spec.merge(result, on=['query','gene_id'], how='left', validate='one_to_one')
        if focus.selection_max_empirical_p.isna().any():
            raise ValueError('Fixed focus evidence missing')
        paths = pd.read_parquet(DATA / 'focus_path_source_cards.parquet')
        symbols = pd.read_parquet(mapping)
        good = symbols.loc[symbols.ambiguous_symbol.eq(False)].copy()
        good['gene_id'] = good.gene_id.astype(str)
        counts = good.groupby('gene_id').gene_symbol.nunique()
        good = good.loc[good.gene_id.isin(counts.index[counts.eq(1)])].drop_duplicates('gene_id')
        lookup = good.set_index('gene_id').gene_symbol.to_dict()
        unmapped = []
        for field in ['from', 'to']:
            for index, row in paths.iterrows():
                node = str(row[field + '_node'])
                if not node.startswith('HP:'):
                    paths.loc[index, field + '_label'] = lookup.get(node, node)
                    if node not in lookup:
                        unmapped.append({'field':field,'node_id':node,'reason':'missing_or_ambiguous_display_symbol'})
        files = []
        for name, frame in [('all_control_maxima', maxima), ('candidate_evidence_after_selection_review', result),
                            ('fixed_focus_after_selection_review', focus), ('focus_path_source_cards', paths),
                            ('display_mapping_audit', pd.DataFrame(unmapped, columns=['field','node_id','reason']))]:
            path = PROC / (name + '.parquet')
            frame.to_parquet(path, index=False)
            files.append(path)
        for name, frame in [('candidate_evidence_final', result), ('fixed_focus_final', focus), ('focus_path_sources_final', paths)]:
            path = OUT / (name + '.csv')
            frame.to_csv(path, index=False, encoding='utf-8-sig')
            files.append(path)
        qc = {'input_candidate_family': len(old), 'output_candidate_family': len(result),
            'removed_candidates':0, 'unresolved_candidate_ids':0,
            'before_selection_guard':int(old.candidate_comparative_support.sum()),
            'after_selection_guard':int(result.candidate_comparative_support.sum()),
            'internal_function_supported':int(result.internally_supported_programs.gt(0).sum()),
            'joint_followup_candidates':int(result.phenotype_and_internal_function_candidate.sum()),
            'control_queries':len(maxima), 'candidate_genes_per_control':65692,
            'display_mapping_unresolved':len(unmapped), 'independent_validation':False,
            'validated_mechanisms':0, 'new_propagations':0, 'training_graph_modified':False}
        qcpath = OUT / 'scientific_audit.json'
        write_json(qcpath,qc)
        lines = ['# 候选筛选改进与最终复核结果', '',
            '这轮补上了候选证据筛选，并发现和处理了一个重要的评价偏差：先用同一张图选出高分基因，再只与其他表型对这个固定基因的支持比较，容易高估表型针对性。', '',
            '已完成四组表型各199次对照，共796次传播；对99条旧模块记录里的141个实测表型与基因组合统一校正，再用涵盖全部65,692个基因的对照最大值作保守复核。没有重新训练患者分类器。', '',
            '## 两个候选现在应该怎么理解', '',
            '| 候选 | 原图排名 | 固定基因探索q | 考虑先筛选后的p | 保守复核q | 内部细胞功能支持 | 完整机制通过 |',
            '|---|---:|---:|---:|---:|---|---|']
        for row in focus.itertuples(index=False):
            lines.append(f'| {row.symbol} | {row.original_network_rank} | {row.candidate_exploratory_q:.4g} | '
                f'{row.selection_max_empirical_p:.4g} | {row.selection_max_q:.4g} | 有 | 否 |')
        lines += ['',
            f'初始固定基因比较有{qc["before_selection_guard"]}/141个组合通过；考虑基因预先筛选后的保守复核为{qc["after_selection_guard"]}/141个。'
            '这说明仅凭前一组q值容易把图内选择造成的优势当成证据。两候选的内部细胞功能响应仍然保留，但不能升级成已确认的疾病机制。', '',
            '最大值复核覆盖整个候选总体，门槛较保守；没有通过也不能据此否定某个基因有生物学作用。匹配HPO仍只是近似对照，所有结果属于已查看数据上的开发复核，不能称为独立验证。', '',
            '## 路径来源还暴露了什么', '',
            '| 查询 | 原图关系 | 涉及疾病来源数 | 最大疾病贡献占比 |',
            '|---|---|---:|---:|']
        for row in paths.itertuples(index=False):
            n = str(int(row.disease_source_count)) if pd.notna(row.disease_source_count) else '不适用'
            f = f'{row.largest_disease_fraction:.1%}' if pd.notna(row.largest_disease_fraction) else '不适用'
            lines.append(f'| {row.query} | {row.from_label} → {row.to_label} | {n} | {f} |')
        lines += ['',
            '血脂路径经PCSK9连接到HMGCR，尿酸路径先连接SARS2，再经PPI连接到TARS2。两条路径中的表型与基因投影边都只有一个疾病来源，贡献占比都是100%。这些属于间接知识支持，不能当作目标基因解释该表型的独立实验。疾病来源数也不是独立研究数。', '',
            '## 实际改进了哪些地方', '',
            '| 环节 | 改进前 | 改进后 |', '|---|---|---|',
            '| 候选评价 | 模块总体检验和细胞响应分别保存 | 对全部141个实测组合加入表型对照和筛选偏差复核 |',
            '| 功能证据 | 两种算法版本重复展示相同实验事实 | 16,560条链接合并成8,460条唯一查询与基因程序事实，保留原模块键 |',
            '| 路径解释 | 能列出真实网络边 | 补齐PCSK9与SARS2等名称、逐疾病来源和贡献依赖 |',
            '| 输出状态 | 有功能支持但针对性仍需人工解释 | 自动保留功能线索，并阻止缺乏针对性和独立证据的候选升级 |', '',
            '本轮提升的是候选筛选与评价的可靠性，没有证据说明预测准确率提高。历史患者四档分类35.87%和36.69%的开发结果不变。幅度保留在10月27日已完成，本轮没有把线性缩放重新当成算法突破。', '',
            '## 接下来最值得做的事', '',
            '优先核查表型到基因投影所依赖的疾病来源，寻找与当前表型、细胞环境和实验指标相符的独立证据。HMGCR保留为已知候选复核，TARS2保留为功能探索线索；现有证据不足以把TARS2归为尿酸机制。后续若修改网络来源，应在新运行中与原图配对比较，不能把用来验证的细胞效应写进图里再验证自身。', '',
            '项目继续沿draft的表型持续约束、细胞背景与模块、关键节点及真实路径、外部功能支持推进。私有数据入口仍为docs/cardio_cohort_gateway.md；同人三项化验、组学及IVUS的临床链条仍未验证。', '',
            '## 交付和复算', '',
            f'[最终候选表]({(OUT/"candidate_evidence_final.csv").as_posix()}) · '
            f'[两候选对比]({(OUT/"fixed_focus_final.csv").as_posix()}) · '
            f'[路径来源表]({(OUT/"focus_path_sources_final.csv").as_posix()})', '',
            '[主方案](D:/projects/phenotype-network-v0/docs/cardio_candidate_specificity_plan_20261105.md) · '
            '[筛选偏差复核方案](D:/projects/phenotype-network-v0/docs/cardio_candidate_selection_review_20261105.md)', '',
            '运行`.venv/python.exe -X utf8 scripts/run_cardio_candidate_specificity.py`完成主周期，'
            '再运行`.venv/python.exe -X utf8 scripts/review_cardio_candidate_specificity.py`完成最终复核；各自完成后重复命令只读校验。', '']
        report = OUT / 'summary_final_zh.md'
        report.write_text('\n'.join(lines), encoding='utf-8')
        files.append(report)
        write_json(receipt, {'status':'complete','outputs':{str(p.resolve()):file_hash(p) for p in files + [qcpath]}})
    test_receipt = OUT / 'pytest_receipt.json'
    if test_receipt.exists():
        verify_record(test_receipt)
    else:
        log = OUT / 'pytest_full.log'
        with log.open('w', encoding='utf-8') as stream:
            test = subprocess.run([str(ROOT / '.venv/python.exe'), '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        if test.returncode:
            raise RuntimeError('Full tests failed: ' + str(log))
        found = re.search(r'(\d+) passed', log.read_text(encoding='utf-8'))
        if not found:
            raise ValueError('Full-test count missing')
        write_json(test_receipt, {'tests_passed':int(found.group(1)), 'exit_code':0,
            'command':'.venv/python.exe -m pytest -q -p no:cacheprovider',
            'outputs':{str(log.resolve()):file_hash(log)}})
    verify_record(protocol)
    verify_record(PARENT / 'completion_manifest.json')
    entry = ROOT / 'CARDIO_CANDIDATE_SELECTION_REVIEW_ENTRY.md'
    entry.write_text('# 心血管项目候选筛选最终复核\n\n2026年11月5日，已完成。\n\n'
        f'[最终通俗总结]({(OUT/"summary_final_zh.md").as_posix()}) · '
        f'[重点候选表]({(OUT/"fixed_focus_final.csv").as_posix()})\n\n'
        '同图选基因后再作固定基因比较会偏乐观，最终以全候选总体最大值复核为准。'
        '原初比较和原功能事实均保留，不升级为独立机制或临床验证。\n\n'
        '运行`.venv/python.exe -X utf8 scripts/review_cardio_candidate_specificity.py`，完成后重复只读核验。\n',encoding='utf-8')
    current = ROOT / 'CARDIO_CURRENT_ENTRY.md'
    text = current.read_text(encoding='utf-8')
    update = ('2026-11-05 [候选筛选偏差的最终复核完成]'
        '(D:/projects/phenotype-network-v0/CARDIO_CANDIDATE_SELECTION_REVIEW_ENTRY.md)：'
        '固定基因比较138/141通过，考虑先筛选的保守复核及两重点候选的最终状态见报告；'
        '逐疾病来源和单一来源依赖已落表。应优先阅读本条。\n\n')
    if update not in text:
        current.write_text(text.replace('\n\n','\n\n'+update,1),encoding='utf-8')
    outputs = {str(p.resolve()):file_hash(p) for folder in [OUT,PROC] for p in folder.rglob('*')
               if p.is_file() and p.name != 'completion_manifest.json'}
    outputs[str(entry.resolve())] = file_hash(entry)
    write_json(seal, {'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
        'inputs':hashes, 'outputs':outputs, 'validated_mechanisms':0,
        'automatic_default_replacement':False, 'clinical_validation':False})
    verify_record(seal)
    LOGGER.info('selection_guard complete outputs=%s',len(outputs))


if __name__ == '__main__':
    main()
