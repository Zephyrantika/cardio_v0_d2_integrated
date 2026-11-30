"""Finish one frozen, retrospective RNA program-specificity audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin', '.venv/Scripts', '.venv'])+os.pathsep+os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy import sparse
from cardio_mechanism_system.program_specificity import (
    control_baseline, matched_gene_sets, member_sensitivity,
    program_overlaps, technical_family_reference,
)
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from run_cardio_candidate_specificity import verify_record

CONFIG = ROOT/'configs/cardio_program_specificity.json'
C = json.loads(CONFIG.read_text(encoding='utf-8'))
OUT = ROOT/'outputs/cardio_program_specificity'/C['run_id']
PROC = ROOT/'data/processed/cardio_program_specificity'/C['run_id']
SOURCE = ROOT/C['RNA_processed']
PREVIOUS = ROOT/C['processed_parent']
CODE = [Path(__file__), ROOT/'scripts/verify_cardio_program_specificity.py',
        ROOT/'src/cardio_mechanism_system/program_specificity.py',
        ROOT/'tests/cardio_system/test_program_specificity.py']
LOGGER = configure_logger()
NAMES = {'R-HSA-191273': '胆固醇合成', 'R-HSA-1655829': 'SREBP调控',
         'R-HSA-8964038': 'LDL清除', 'R-HSA-8856828': '网格蛋白内吞',
         'R-HSA-5368287': '线粒体翻译', 'R-HSA-1640170': '细胞周期',
         'R-HSA-109581': '凋亡', 'R-HSA-611105': '呼吸电子传递',
         'AUTHOR-K60_43-TOP50-PROXY': '旧K60_43前50基因代理'}


def save(name: str, frame: pd.DataFrame, *, csv: bool = True) -> None:
    frame.to_parquet(PROC/(name+'.parquet'), index=False)
    if csv:
        frame.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')


def build() -> None:
    verify_record(OUT/'analysis_protocol.json')
    verify_record(ROOT/C['parent']/'completion_manifest.json')
    PROC.mkdir(parents=True, exist_ok=True)
    notes = OUT/'implementation_notes.json'
    if not notes.exists():
        write_json(notes, {'recorded_before_first_compute': True,
            'bin_formula': 'min(4,floor((average_rank-.5)/n*5)); rank log1p(meanCPM) and detection separately across mapped source genes; ties shared',
            'MT': 'exact uppercase chromosome MT; missing chromosome excluded and audited',
            'exclude_focal': 'all canonical focal program members, all supported focal members, and perturbed gene',
            'family_eligibility': 'each method separately requires original coverage gate, all199finite, reference99sampleSD>0; both methods needed for pair flag',
            'no_new_threshold_tuning': True, 'matching_exact_no_fallback': True,
            'all_126_pairs_retained': True})
    matrix = sparse.load_npz(SOURCE/'mapped_gene_counts.npz')
    genes = pd.read_parquet(SOURCE/'mapped_gene_axis.parquet')
    cells = pd.read_parquet(SOURCE/'selected_cell_metadata.parquet')
    catalog = pd.read_parquet(ROOT/C['catalog'])
    baseline = control_baseline(matrix, cells, genes, catalog)
    save('control_matching_baseline', baseline)
    signature = pd.read_parquet(SOURCE/'signature_mapping_audit.parquet')
    save('source_signature_mapping_audit', signature)
    previous = pd.read_parquet(PREVIOUS/'program_comparison.parquet')
    effects = pd.read_parquet(PREVIOUS/'pooled_gene_effects.parquet')
    member_source = pd.read_parquet(PREVIOUS/'program_count_member_audit.parquet')
    save('source_program_count_member_audit', member_source)
    membership = pd.read_parquet(SOURCE/'program_membership.parquet')
    matching, strata, matched_draws, sensitivity, drivers = [], [], [], [], []
    member_sets = {}
    for pair in previous.itertuples(index=False):
        members = member_source.loc[member_source.target.eq(pair.target) & member_source.pathway_id.eq(pair.pathway_id)
                                    & member_source.used_for_count_program]
        ids = sorted(members.gene_id.tolist())
        member_sets[(pair.target, pair.pathway_id)] = set(ids)
        excluded = set(membership.loc[membership.pathway_id.eq(pair.pathway_id), 'gene_id'])
        summary, audit, samples = matched_gene_sets(baseline, effects.loc[effects.target.eq(pair.target)], ids,
            excluded, pair.gene_id, target=pair.target, pathway_id=pair.pathway_id,
            seed=C['seed'], draws=C['matched_gene_draws'])
        matching.append(summary)
        strata.append(audit)
        matched_draws.append(samples)
        driver, detail = member_sensitivity(members, target=pair.target, pathway_id=pair.pathway_id)
        sensitivity.append(driver)
        drivers.append(detail)
    all_draws = pd.concat([pd.read_parquet(PREVIOUS/(target+'_draws.parquet')) for target in sorted(previous.target.unique())], ignore_index=True)
    family, method_reference, calibration = technical_family_reference(previous, all_draws)
    result = previous.copy()
    for additional in [pd.DataFrame(matching), pd.DataFrame(sensitivity), family]:
        result = result.merge(additional, on=['target', 'pathway_id'], how='left', validate='1:1', sort=False)
    pd.testing.assert_frame_equal(previous, result[previous.columns])
    result['specificity_review_pass'] = (result.technically_consistent_exploratory & result.both_methods_beyond_technical_family
        & result.beyond_matched_gene_sets & result.driver_direction_stable)
    result['member_set_signature'] = ['|'.join(sorted(member_sets[(r.target, r.pathway_id)])) for r in result.itertuples(index=False)]
    result['specificity_failure_reasons'] = ['|'.join(label for ok, label in [
        (r.technically_consistent_exploratory, 'old_technical_consistency_not_met'),
        (r.both_methods_beyond_technical_family, 'simultaneous_technical_reference_not_exceeded'),
        (r.matching_evaluable, 'exact_gene_matching_unavailable'),
        (r.beyond_matched_gene_sets, 'matched_gene_specificity_not_met'),
        (r.driver_direction_stable, 'member_direction_not_robust')] if not ok) for r in result.itertuples(index=False)]
    result['specificity_new_independent_validation'] = False
    result['specificity_complete_mechanism'] = False
    old_cards = pd.read_parquet(PREVIOUS/'candidate_cards.parquet')
    cards = old_cards.copy()
    passed = result.loc[result.specificity_review_pass]
    support = passed.groupby('gene_id').size()
    unique_support = passed.groupby('gene_id').member_set_signature.nunique()
    cards['specificity_audit_RNA_target_evaluated'] = cards.gene_id.isin(set(previous.gene_id))
    cards['specificity_audit_program_count'] = cards.gene_id.map(support).fillna(0).astype(int)
    cards['specificity_audit_distinct_member_set_count'] = cards.gene_id.map(unique_support).fillna(0).astype(int)
    cards['specificity_audit_independent_validation'] = False
    cards['specificity_audit_complete_mechanism'] = False
    cards['specificity_audit_role'] = 'retrospective_technical_gene_set_review_not_biological_validation'
    pd.testing.assert_frame_equal(old_cards, cards[old_cards.columns])
    chain = pd.read_parquet(PREVIOUS/'mechanism_evidence_summary.parquet')
    old_chain = chain.copy()
    chain['specificity_review_program_count'] = chain.gene_id.map(support).fillna(0).astype(int)
    chain['specificity_distinct_member_set_count'] = chain.gene_id.map(unique_support).fillna(0).astype(int)
    chain['specificity_review_programs'] = chain.gene_id.map(passed.groupby('gene_id').pathway_id.agg('|'.join)).fillna('')
    chain['specificity_RNA_validates_original_query'] = False
    chain['specificity_independent_validation'] = False
    chain['specificity_complete_mechanism'] = False
    pd.testing.assert_frame_equal(old_chain, chain[old_chain.columns])
    overlaps = program_overlaps(previous.pathway_id.drop_duplicates().tolist(), member_sets)
    for name, frame in [('program_specificity', result), ('previous11_review', result.loc[result.technically_consistent_exploratory]),
        ('matching_stratum_audit', pd.concat(strata, ignore_index=True)),
        ('member_driver_audit', pd.concat(drivers, ignore_index=True)),
        ('technical_method_reference', method_reference), ('technical_family_calibration', calibration),
        ('program_overlap', overlaps), ('candidate_cards', cards), ('mechanism_evidence_summary', chain)]:
        save(name, frame)
    save('matched_gene_draws', pd.concat(matched_draws, ignore_index=True), csv=False)
    for name in ['genetic_crosscheck', 'uptake_crosscheck']:
        save(name, pd.read_parquet(PREVIOUS/(name+'.parquet')))
    counts = {'input_cells': len(cells), 'control_cells_for_baseline': int(cells.target.eq('non-targeting').sum()),
        'mapped_genes': len(genes), 'unresolved_chromosome_genes': int((~baseline.chromosome_resolved).sum()),
        'input_program_member_records': len(member_source),
        'excluded_program_member_records_expected_count_below10': int((~member_source.used_for_count_program).sum()),
        'input_proxy_signature_genes': len(signature),
        'unresolved_proxy_signature_genes': int(signature.gene_id.isna().sum()),
        'proxy_signature_genes_outside_measured_axis': int((~signature.measured_in_HepG2_axis).sum()),
        'chromosome_MT_genes_in_retained_axis': int(baseline.mitochondrial_chromosome.sum()),
        'input_target_genes': previous.target.nunique(), 'input_program_pairs': len(previous),
        'output_program_pairs': len(result), 'old_technical_consistent_pairs': int(result.technically_consistent_exploratory.sum()),
        'matchable_program_pairs': int(result.matching_evaluable.sum()),
        'unmatchable_program_pairs': int((~result.matching_evaluable).sum()),
        'program_pairs_beyond_matched_gene_sets': int(result.beyond_matched_gene_sets.sum()),
        'eligible_family_method_rows': int(method_reference.technical_reference_evaluable.sum()),
        'all_pairs_both_methods_beyond_technical_family': int(result.both_methods_beyond_technical_family.sum()),
        'old11_both_methods_beyond_technical_family': int((result.technically_consistent_exploratory & result.both_methods_beyond_technical_family).sum()),
        'old11_beyond_matched_gene_sets': int((result.technically_consistent_exploratory & result.beyond_matched_gene_sets).sum()),
        'old11_driver_stable': int((result.technically_consistent_exploratory & result.driver_direction_stable).sum()),
        'specificity_review_pass_pairs': int(result.specificity_review_pass.sum()),
        'specificity_review_pass_targets': passed.target.nunique(),
        'matched_gene_draw_records': sum(len(x) for x in matched_draws),
        'matching_stratum_records': sum(len(x) for x in strata), 'member_driver_records': sum(len(x) for x in drivers),
        'program_overlap_records': len(overlaps), 'identical_nonempty_program_pairs': int(overlaps.identical_nonempty_gene_sets.sum()),
        'input_candidate_cards': len(old_cards), 'output_candidate_cards': len(cards),
        'unique_candidate_genes_preserved': cards.gene_id.nunique(),
        'old_candidate_fields_preserved': True, 'new_datasets_downloaded': 0, 'new_blind_validation': False,
        'new_independent_validations': 0, 'new_complete_mechanisms': 0, 'default_model_replaced': False}
    # JSON rejects NaN and numpy integer scalars.
    counts = {k: int(v) if isinstance(v, np.integer) else v for k, v in counts.items()}
    write_json(OUT/'transformation_counts.json', counts)
    report(result, chain, overlaps, counts, calibration.technical_family_cutoff.iloc[0])
    outputs = {str(p.resolve()): file_hash(p) for folder in [PROC, OUT] for p in folder.glob('*')
               if p.is_file() and p.suffix in {'.md', '.parquet', '.csv'}}
    for name in ['transformation_counts.json', 'implementation_notes.json']:
        outputs[str((OUT/name).resolve())] = file_hash(OUT/name)
    write_json(OUT/'analysis_complete.json', {'status': 'complete', 'outputs': outputs,
        'implementation': {str(p.resolve()): file_hash(p) for p in CODE}})
    LOGGER.info('program specificity analysed old11=%s remaining=%s', counts['old_technical_consistent_pairs'], counts['specificity_review_pass_pairs'])


def report(result: pd.DataFrame, chain: pd.DataFrame, overlaps: pd.DataFrame, counts: dict, cutoff: float) -> None:
    old = result.loc[result.technically_consistent_exploratory]
    retained = result.loc[result.specificity_review_pass]
    yes = lambda value: '通过' if value else '未通过'
    lines = ['# 肝细胞表达程序：特异性和证据衔接复核', '', '2026-11-10', '',
        f'上轮11个技术上一致的目标—程序组合中，{counts["old11_beyond_matched_gene_sets"]}个超过匹配随机基因集范围，'
        f'{counts["old11_both_methods_beyond_technical_family"]}个同时通过两种方法的全组合技术参考，'
        f'{counts["old11_driver_stable"]}个在删除成员/主要驱动基因后保持原方向。三项连同上轮条件一起要求，最终保留{len(retained)}个组合、{retained.target.nunique()}个目标的探索线索。', '',
        '这次增加的是对表达线索的筛选，不是预测准确率提高，也没有新增生物学重复、独立外部验证或完整机制。旧排名和原表型门槛完整保留。', '',
        '## 原来11个组合，逐项结果', '',
        '| 目标 | 原表型分支 | 程序 | 计数比 | 匹配随机集均值及95%范围 | 程序特异性 | 全组合技术参考（两种均通过） | 去驱动后方向 | 本轮保留 |',
        '|---|---|---|---:|---|---|---|---|---|']
    traits = chain.set_index('target').original_queries.to_dict()
    for r in old.itertuples(index=False):
        random = f'{r.matched_set_mean:+.3f} [{r.matched_set_2p5:+.3f}, {r.matched_set_97p5:+.3f}]' if r.matching_evaluable else '精确匹配不足'
        trait_label = traits[r.target].replace('|', '、')
        lines.append(f'| {r.target} | {trait_label} | {NAMES[r.pathway_id]} | {r.pooled_count_delta:+.3f} | {random} | {yes(r.beyond_matched_gene_sets)} | {yes(r.both_methods_beyond_technical_family)} | {yes(r.driver_direction_stable)} | {yes(r.specificity_review_pass)} |')
    for r in retained.itertuples(index=False):
        lines += ['', f'{r.target}—{NAMES[r.pathway_id]}实际纳入{r.selected_target_cells}个目标细胞，分布在{r.sparse_batches}个稀疏建库批次；'
            f'程序原有{r.requested_members}个成员，{r.pooled_count_supported_members}个满足计数要求。'
            f'去掉最强{r.top_driver_removal_count}个成员后平均计数比为{r.top_driver_removed_mean:+.3f}。'
            '这些细胞和批次仍不足以提供独立生物学重复。']
    lines += ['', '“通过”仅对应本轮事先固定的描述性规则；超过随机基因集范围不表示该通路被特异因果调控，未通过也不等于无功能。计数比是同批对照校正后的平均log2比，衡量相对表达组成。', '',
        '## 实际计算和缺失情况', '',
        f'- 保留全部14个目标、126个组合，其中{counts["matchable_program_pairs"]}个可完成精确匹配，{counts["unmatchable_program_pairs"]}个不能完成；具体原因逐行列于program_specificity.csv和matching_stratum_audit.csv。',
        '- 本轮14个不可匹配项均来自原Cell Cycle程序：旧快照没有直接成员，属于缺失，不能当作程序不响应或生物学阴性。',
        f'- 源程序成员记录{counts["input_program_member_records"]}条，因对照预期计数不足10而排除{counts["excluded_program_member_records_expected_count_below10"]}条，保留{counts["member_driver_records"]}条进入成员敏感性检查；原排除理由完整复制。旧代理签名仍保留50个源基因分母，其中{counts["unresolved_proxy_signature_genes"]}个未解析，原基因映射审计完整保留。',
        '- 仅用4,976个非靶向对照计算基线；平均CPM分母包含作者保留的9,624特征计数。按基线表达、检出比例各分5档，同值不拆开；线粒体染色体单列。当前9,493个映射基因里无MT染色体基因，不能解释成未测到线粒体相关核基因。',
        '- 每个组合抽取199组同样大小、相同联合分层的随机基因集，候选池要求该目标的对照预期计数≥10；排除原程序全部已映射成员及被干预基因。每组内无重复；分层不足就记缺失。基因集间天然相关性没有被这种匹配完整控制，因此仅作描述性程序特异性检查。',
        f'- 在全部组合和两种方法上计算技术参考：旧空对照0–98轮估计每项均值/样本标准差，99–198轮校准每轮最大标准化偏离；共{counts["eligible_family_method_rows"]}个可用方法组合，95%上界={cutoff:.3f}。两种观测偏离都超过此界才通过。',
        '- 技术参考基于同一批细胞及旧抽样；不同目标也可能使用同一批控制细胞。它不是生物学多重检验校正后的显著性，也不是新的盲法验证。199轮和奇偶批次不能当199个独立实验。',
        '- 每个程序逐基因删除一次，并删除绝对变化最大的前min(5,ceil(10%×成员数))个成员。只检查非零方向能否保留，不能据此声称效应大小稳定。', '',
        '## 程序重叠和重复计数', '',
        f'全部程序间共有{counts["identical_nonempty_program_pairs"]}对使用完全相同的非空、可计数基因集合。program_overlap.csv保留交集、Jaccard和较小集合被覆盖的比例；候选卡另给distinct_member_set_count，完全相同集合只记一次。不同集合仍可能高度相关，不能把程序数写成独立证据数。', '',
        '| 目标 | 上轮11个中涉及的程序对 | 共享基因/各集合 | Jaccard | 较小集合覆盖比例 |',
        '|---|---|---|---:|---:|']
    oldkeys = set(zip(old.target, old.pathway_id))
    old_overlaps = overlaps.loc[[((r.target, r.pathway_a) in oldkeys and (r.target, r.pathway_b) in oldkeys) for r in overlaps.itertuples(index=False)]]
    for r in old_overlaps.itertuples(index=False):
        lines.append(f'| {r.target} | {NAMES[r.pathway_a]} / {NAMES[r.pathway_b]} | {r.shared_members}/{r.members_a}/{r.members_b} | {r.Jaccard:.3f} | {r.overlap_fraction_of_smaller:.3f} |')
    lines += ['', '## 接回draft的主线：表型→网络模块/真实路径→关键基因→表达→功能', '',
        '| 目标 | 原表型 | 原表型门槛 | 现有脂质L2G | 核心摄取作者检出研究数/有规则研究数 | 本轮保留RNA程序 |',
        '|---|---|---|---:|---:|---|']
    for r in chain.itertuples(index=False):
        lipid = f'{r.LDL_L2G_if_record_available:.4f}' if pd.notna(r.LDL_L2G_if_record_available) else '无匹配记录'
        programs = '、'.join(NAMES[p] for p in r.specificity_review_programs.split('|') if p) or '无'
        trait_label = r.original_queries.replace('|', '、')
        lines.append(f'| {r.target} | {trait_label} | {yes(r.original_phenotype_gate_any_pass)} | {lipid} | {r.core_uptake_binary_hit_study_count}/{r.core_hepatic_studies_defining_binary_hits} | {programs} |')
    lines += ['', 'HMGCR的已有脂质L2G约0.8242来自MVP且带原来源QC，没有效应方向；摄取增加仅有Goedeke2021的HuH7 RNAi作者检出。Emmer2021、Hamilton2023对应条件未检出；Lucero2022提供连续分数，没有二元命中规则。不能写成多个研究一致证实增加。', '',
        'BUD13、MYC、TARS2原卡为尿酸分支；PSMB4为炎症，PSMG3为炎症及脂质/炎症联合分支。肝细胞线粒体或胆固醇程序变化不能直接验证这些原表型。BUD13现有0.1145的遗传记录属于脂质而非尿酸；它的本轮RNA线索尚缺对应尿酸功能支持。0/2表示已测但未达到作者检出规则，不是确认无功能。没有遗传匹配记录也不是遗传阴性。', '',
        '仍有三个关键断点：原候选没有通过原表型针对性门槛；同一个候选的遗传性状与细胞程序不一定匹配；RNA与LDL摄取不是同批同条件，尿酸功能也未测。各来源可以在NCBI Gene ID层面连接，但不能拼成同一个体、同条件的机制实验。', '',
        '## 下一步执行方向', '',
        '1. 用已取得的DHCR24完整HepG2表达芯片展示“干预→程序响应”的流程，HMGCR作脂质遗传/摄取校准案例；分别列出各自覆盖的环节。两者不能合写成一个完整机制。',
        '2. 本轮保留的组合只进入后续表达线索列表；补对应原性状与对应细胞背景的公开功能资料，并同时记录已测未检出。BUD13的首要缺口是对应尿酸证据，不能直接改成脂质主候选。',
        '3. 对draft中的尿酸、炎症和联合表型，优先补与原性状一致的直接扰动和功能终点；优先候选PLTP/LIPG/SORT1/PSRC1仍缺可匹配的完整直接干预矩阵。保留docs/cardio_cohort_gateway.md的私有数据入口。',
        '4. 当前证据缺口不会因更换排名算法自动消失。待同一批完整公开对照/测试数据冻结后再比较算法；本轮不把新的外部结果写回图或训练标签。', '',
        '## 可复核文件', '',
        '- previous11_review.csv：最适合汇报的11行逐项结果；program_specificity.csv含全部126组合。',
        '- mechanism_evidence_summary.csv：原表型、遗传、摄取和RNA衔接。',
        '- control_matching_baseline.csv、matching_stratum_audit.csv、matched_gene_draws.parquet：基线、精确匹配池和每组基因身份。',
        '- member_driver_audit.csv、program_overlap.csv：驱动成员和重叠。',
        '- source_program_count_member_audit.csv、source_signature_mapping_audit.csv：原成员排除和未解析身份。',
        '- technical_method_reference.csv、technical_family_calibration.csv：分样本技术参考和上界。',
        '- candidate_cards.csv：完整141条候选及新增复核字段。',
        '- independent_review.json、pytest_receipt.json、completion_manifest.json：数值验证、测试及封存。']
    (OUT/'report_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    short = ['# 本轮结果：哪些表达线索经得住进一步检查', '',
        f'上轮有11个表达组合比较稳定。这轮增加了三个检查：和表达水平相近的随机基因比较、同时看很多程序时是否仍突出、删掉最强几个基因后方向是否还在。最后{len(retained)}个组合通过全部规则。', '',
        '可以理解为把候选线索再筛了一遍；当前还不能说已经证明某条心血管机制，也不能换算成预测准确率。', '',
        '这轮保留：'+('；'.join(f'{r.target}—{NAMES[r.pathway_id]}' for r in retained.itertuples(index=False)) or '无')+'。', '',
        '主要缺口仍是：原表型针对性不足，遗传性状、RNA变化与摄取结果没有在同条件下对上。尿酸候选的脂质表达变化，不能当尿酸功能改善。', '',
        f'[完整结果和11项比较表]({(OUT/"report_zh.md").as_posix()})',
        f'[证据链对应表]({(OUT/"mechanism_evidence_summary.csv").as_posix()})', '']
    (OUT/'read_first_zh.md').write_text('\n'.join(short), encoding='utf-8')


def finish() -> None:
    complete = verify_record(OUT/'analysis_complete.json')
    implementation = {str(p.resolve()): file_hash(p) for p in CODE}
    if complete['implementation'] != implementation:
        raise ValueError('Implementation changed since analysis; recompute unsealed analysis first')
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/verify_cardio_program_specificity.py')], cwd=ROOT, check=True)
    log = OUT/'pytest_full.log'
    with log.open('w', encoding='utf-8') as stream:
        tested = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if tested.returncode:
        raise RuntimeError('Full tests failed: '+str(log))
    write_json(OUT/'pytest_receipt.json', {'returncode': 0, 'implementation': implementation,
        'outputs': {str(log.resolve()): file_hash(log)}})
    counts = json.loads((OUT/'transformation_counts.json').read_text(encoding='utf-8'))
    entry = ROOT/'CARDIO_PROGRAM_SPECIFICITY_ENTRY.md'
    entry.write_text('# 肝细胞表达程序特异性复核完成\n\n2026-11-10\n\n'
        f'[通俗结果]({(OUT/"read_first_zh.md").as_posix()}) · [完整比较和证据链]({(OUT/"report_zh.md").as_posix()})\n\n'
        f'全14目标126组合完成匹配随机基因集、全组合技术参考、去驱动成员和程序重叠复核。上轮11组合中，最终{counts["specificity_review_pass_pairs"]}组合满足本轮全部探索规则。'
        '141条原卡、原表型门槛和排名已完整保留；新增独立验证0，新增完整机制0。\n\n'
        '只读核验：`.venv/python.exe -X utf8 scripts/run_cardio_program_specificity.py --verify-only`。\n', encoding='utf-8')
    current = ROOT/'CARDIO_CURRENT_ENTRY.md'
    update = f'2026-11-10 [表达程序特异性复核完成]({entry.as_posix()})：14目标126组合完成随机基因集及全组合技术参考；旧11组合最终{counts["specificity_review_pass_pairs"]}组合满足全部探索规则。独立验证和完整机制新增0。\n\n'
    text = current.read_text(encoding='utf-8')
    if update not in text:
        current.write_text(text.replace('\n\n', '\n\n'+update, 1), encoding='utf-8')
    protocol = verify_record(OUT/'analysis_protocol.json')
    outputs = {str(p.resolve()): file_hash(p) for folder in [OUT, PROC] for p in folder.rglob('*')
               if p.is_file() and p.name != 'completion_manifest.json'}
    outputs.update({str(p.resolve()): file_hash(p) for p in CODE+[CONFIG, entry]})
    write_json(OUT/'completion_manifest.json', {'status': 'complete', 'inputs': protocol['inputs'], 'outputs': outputs,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'default_model_replaced': False,
        'new_complete_mechanisms': 0, 'new_independent_validations': 0})
    verify_record(OUT/'completion_manifest.json')
    LOGGER.info('program specificity completed artifacts=%s', len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-only', action='store_true')
    parser.add_argument('--finish-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if (OUT/'completion_manifest.json').exists():
        sealed = verify_record(OUT/'completion_manifest.json')
        LOGGER.info('program specificity read_only_verified artifacts=%s', len(sealed['outputs']))
        return
    if args.verify_only:
        raise ValueError('Cycle not complete')
    if not args.finish_only:
        build()
    if not args.analysis_only:
        finish()


if __name__ == '__main__':
    main()
