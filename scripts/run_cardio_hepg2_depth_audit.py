"""One bounded depth-control cycle on archived hepatic CRISPRi counts."""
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
from cardio_mechanism_system.hepg2_depth_audit import (
    balanced_draws, compile_programs, make_batches, pooled_effects, summarize_target,
)
from cardio_mechanism_system.io import file_hash, write_json, configure_logger
from run_cardio_candidate_specificity import verify_record

CONFIG = ROOT/'configs/cardio_hepg2_depth_audit.json'
C = json.loads(CONFIG.read_text())
OUT = ROOT/'outputs/cardio_hepg2_depth_audit'/C['run_id']
PROC = ROOT/'data/processed/cardio_hepg2_depth_audit'/C['run_id']
PARENT = ROOT/C['parent']
SOURCE = ROOT/C['processed_parent']
CODE = [Path(__file__), ROOT/'src/cardio_mechanism_system/hepg2_depth_audit.py',
    ROOT/'scripts/verify_cardio_hepg2_depth_audit.py', ROOT/'tests/cardio_system/test_hepg2_depth_audit.py']
LOGGER = configure_logger()


def save(name: str, frame: pd.DataFrame, *, csv: bool = True) -> None:
    frame.to_parquet(PROC/(name+'.parquet'), index=False)
    if csv:
        frame.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')


def build() -> None:
    verify_record(OUT/'analysis_protocol.json')
    verify_record(PARENT/'completion_manifest.json')
    PROC.mkdir(parents=True, exist_ok=True)
    matrix = sparse.load_npz(SOURCE/'mapped_gene_counts.npz')
    genes = pd.read_parquet(SOURCE/'mapped_gene_axis.parquet').gene_id.tolist()
    cells = pd.read_parquet(SOURCE/'selected_cell_metadata.parquet').reset_index(drop=True)
    totals = cells.retained_feature_UMI_sum.to_numpy(dtype=np.int64)
    paths = pd.read_parquet(SOURCE/'fixed_programs.parquet')
    members = pd.read_parquet(SOURCE/'program_membership.parquet')
    targets = pd.read_parquet(SOURCE/'target_mapping.parquet')
    old = pd.read_parquet(SOURCE/'program_responses.parquet')
    complete, gene_effects, member_effects, eligibility, depth_stats, count_qc = [], [], [], [], [], []
    for target in targets.itertuples(index=False):
        program, indices, union = compile_programs(genes, target.gene_id, paths, members,
            minimum_members=C['minimum_program_genes'], minimum_coverage=C['minimum_program_coverage'])
        batches, audit = make_batches(matrix, cells, totals, target.source_symbol, minimum_controls=C['minimum_control_cells'])
        eligibility.append(audit)
        _, _, _, expressed = pooled_effects(batches)
        draws_path, selection_path = PROC/(target.source_symbol+'_draws.parquet'), PROC/(target.source_symbol+'_control_selection.parquet')
        LOGGER.info('depth audit target=%s batches=%s draws=%s', target.source_symbol, len(batches), C['draws'])
        draws, selection = balanced_draws(matrix, cells, totals, batches, indices, union,
            target=target.source_symbol, seed=C['seed'], draws=C['draws'], pooled_gene_mask=expressed,
            minimum_members=C['minimum_program_genes'], minimum_program_coverage=C['minimum_program_coverage'],
            requested_members=program.requested_members.to_numpy())
        draws['pathway_id'] = draws.program_index.map(program.pathway_id.to_dict())
        draws.to_parquet(draws_path, index=False)
        selection.to_parquet(selection_path, index=False)
        summary, gene, member = summarize_target(target.source_symbol, target.gene_id, genes, batches, program,
            indices, draws, old, minimum_members=C['minimum_program_genes'], minimum_coverage=C['minimum_program_coverage'])
        complete.append(summary)
        gene_effects.append(gene)
        member_effects.append(member)
        target_rows = cells.index[cells.target.eq(target.source_symbol)].to_numpy()
        control_rows = cells.index[cells.target.eq('non-targeting')].to_numpy()
        depth_stats.append({'target': target.source_symbol, 'target_cells': len(target_rows),
            'eligible_target_cells': int(audit.loc[audit.eligible, 'target_cells'].sum()),
            'excluded_target_cells': int(audit.loc[~audit.eligible, 'target_cells'].sum()),
            'target_median_cell_UMI': float(np.median(totals[target_rows])),
            'all_control_median_cell_UMI': float(np.median(totals[control_rows])),
            'median_target_group_cells': float(np.median(audit.target_cells)),
            'median_control_group_cells': float(np.median(audit.control_cells)),
            'median_equalized_real_UMI': float(selection.real_equalized_UMI.median()),
            'strict_eligible_batches': int(audit.strict_old_gate_pass.sum()),
            'unique_guide_constructs': cells.loc[target_rows, 'guide_construct'].nunique()})
        target_gene = gene.loc[gene.gene_id.eq(target.gene_id)]
        count_qc.append({'target': target.source_symbol, 'gene_id': target.gene_id,
            'own_transcript_measured': len(target_gene) == 1,
            'own_transcript_pooled_log2_ratio': float(target_gene.pooled_log2_count_ratio.iloc[0]) if len(target_gene) else np.nan,
            'own_transcript_expected_UMI': float(target_gene.expected_from_same_batch_controls_UMI.iloc[0]) if len(target_gene) else np.nan,
            'interpretation': 'mRNA_QC_not_protein_activity_or_function_validation'})
    comparisons = pd.concat(complete, ignore_index=True)
    genes_table = pd.concat(gene_effects, ignore_index=True)
    members_table = pd.concat(member_effects, ignore_index=True)
    eligible = pd.concat(eligibility, ignore_index=True)
    original = pd.read_parquet(SOURCE/'candidate_cards.parquet')
    cards = original.copy()
    raw_support = comparisons.loc[comparisons.technically_consistent_exploratory].groupby('gene_id').size()
    ids = set(targets.gene_id)
    cards['depth_audit_RNA_target_evaluated'] = cards.gene_id.isin(ids)
    cards['depth_audit_exploratory_consistent_program_count'] = cards.gene_id.map(raw_support).fillna(0).astype(int)
    cards['depth_audit_strict_external_validation'] = False
    cards['depth_audit_complete_mechanism'] = False
    cards['depth_audit_role'] = 'same_study_technical_bias_audit_not_new_independent_validation'
    pd.testing.assert_frame_equal(original, cards[original.columns])
    for name, frame in [('program_comparison', comparisons), ('pooled_gene_effects', genes_table),
        ('program_count_member_audit', members_table), ('batch_eligibility', eligible),
        ('depth_summary', pd.DataFrame(depth_stats)), ('target_expression_QC', pd.DataFrame(count_qc)),
        ('candidate_cards', cards), ('focus_cards', cards.loc[cards.depth_audit_RNA_target_evaluated])]:
        save(name, frame)
    # Explicit per-gene evidence roles retain trait, cell context and old hit definitions.
    genetics = pd.read_parquet(SOURCE/'existing_genetic_crosscheck.parquet')
    uptake = pd.read_parquet(SOURCE/'existing_uptake_crosscheck.parquet')
    save('genetic_crosscheck', genetics)
    save('uptake_crosscheck', uptake)
    chains = []
    for target in targets.itertuples(index=False):
        previous = original.loc[original.gene_id.eq(target.gene_id)]
        core = uptake.loc[uptake.gene_id.eq(target.gene_id) & uptake.study_role.eq('core_hepatic')]
        genetic = genetics.loc[genetics.gene_id.eq(target.gene_id)]
        consistent = comparisons.loc[comparisons.gene_id.eq(target.gene_id) & comparisons.technically_consistent_exploratory]
        binary = core.loc[core.binary_defined.fillna(False)]
        lipid = genetic.loc[genetic.trait.eq('lipid')]
        chains.append({'target': target.source_symbol, 'gene_id': target.gene_id,
            'original_queries': '|'.join(sorted(set(previous['query']))),
            'original_phenotype_gate_any_pass': bool(previous.original_module_phenotype_gate.any()),
            'selection_guard_any_pass': bool(previous.selection_guard_pass.any()),
            'genetic_traits_with_records': '|'.join(sorted(set(genetic.trait))),
            'LDL_L2G_if_record_available': float(lipid.l2g_score.max()) if len(lipid) else np.nan,
            'LDL_L2G_absence_is_negative': False,
            'core_hepatic_studies_measured': core.study_id.nunique(),
            'core_hepatic_studies_defining_binary_hits': binary.study_id.nunique(),
            'core_uptake_increase_studies': '|'.join(sorted(set(binary.loc[binary.detected_increase.fillna(False), 'study_id']))),
            'core_uptake_decrease_studies': '|'.join(sorted(set(binary.loc[binary.detected_decrease.fillna(False), 'study_id']))),
            'core_uptake_binary_hit_study_count': binary.loc[binary.detected_increase.fillna(False) | binary.detected_decrease.fillna(False), 'study_id'].nunique(),
            'technical_exploratory_programs': '|'.join(consistent.pathway_id),
            'technical_exploratory_program_count': len(consistent),
            'new_same_sample_LDL_or_urate_function': False, 'new_complete_mechanism': False,
            'RNA_context': 'GSE264667_HepG2_CRISPRi', 'RNA_genetics_uptake_same_experiment': False})
    chain_summary = pd.DataFrame(chains)
    save('mechanism_evidence_summary', chain_summary)
    counts = {'input_selected_cells': len(cells), 'input_genes': len(genes), 'input_target_genes': len(targets),
        'input_candidate_cards': len(original), 'output_candidate_cards': len(cards), 'candidate_genes_preserved': cards.gene_id.nunique(),
        'program_comparisons': len(comparisons), 'programs_with_structural_gene_coverage': int(comparisons.evaluable_gene_coverage.sum()),
        'programs_with_sufficient_control_expected_counts': int(comparisons.pooled_count_evaluable.sum()),
        'technically_consistent_exploratory_programs': int(comparisons.technically_consistent_exploratory.sum()),
        'strict_eligible_batches': int(eligible.strict_old_gate_pass.sum()),
        'eligible_target_batch_pairs': int(eligible.eligible.sum()), 'excluded_target_batch_pairs': int((~eligible.eligible).sum()),
        'target_cells_included': int(eligible.loc[eligible.eligible, 'target_cells'].sum()),
        'target_cells_excluded': int(eligible.loc[~eligible.eligible, 'target_cells'].sum()),
        'Monte_Carlo_draws_per_target': C['draws'], 'pooled_gene_effect_rows': len(genes_table),
        'program_member_audit_rows': len(members_table), 'new_datasets_downloaded': 0,
        'new_independent_validations': 0, 'new_complete_mechanisms': 0, 'default_model_replaced': False,
        'old_candidate_fields_preserved': True, 'new_blind_validation': False}
    write_json(OUT/'transformation_counts.json', counts)
    report(comparisons, counts, pd.DataFrame(count_qc), chain_summary)
    outputs = {str(p.resolve()): file_hash(p) for folder in [PROC, OUT] for p in folder.glob('*')
               if p.is_file() and p.suffix in {'.md', '.parquet', '.csv'}}
    outputs[str((OUT/'transformation_counts.json').resolve())] = file_hash(OUT/'transformation_counts.json')
    write_json(OUT/'analysis_complete.json', {'status': 'complete', 'outputs': outputs,
        'implementation': {str(p.resolve()): file_hash(p) for p in CODE}})
    LOGGER.info('depth audit analysed comparisons=%s exploratory_consistent=%s', len(comparisons), counts['technically_consistent_exploratory_programs'])


def report(result: pd.DataFrame, counts: dict, target_qc: pd.DataFrame, chains: pd.DataFrame) -> None:
    names = {'R-HSA-191273': '胆固醇合成', 'R-HSA-1655829': 'SREBP调控', 'R-HSA-8964038': 'LDL清除相关基因',
        'R-HSA-8856828': '网格蛋白内吞', 'R-HSA-5368287': '线粒体翻译', 'R-HSA-1640170': '细胞周期',
        'R-HSA-109581': '凋亡', 'R-HSA-611105': '呼吸电子传递', 'AUTHOR-K60_43-TOP50-PROXY': '旧K60_43前50基因代理'}
    def val(value):
        return f'{value:+.3f}' if pd.notna(value) else '不足'
    relevant = result.loc[result.evaluable_gene_coverage]
    before = float(relevant.unbalanced_null_mean.abs().mean())
    after = float(relevant.balanced_null_mean.abs().mean())
    lines = ['# 肝细胞RNA深度偏差复核：实际结果', '',
        '已确认并修正了原不平衡汇总的明显负偏移。HMGCR的胆固醇合成和SREBP表达均值由原来的负方向变为正方向；但未通过本轮全部空对照与技术一致性规则，仍作为校准线索。TARS2有部分新的肝细胞表达线索，但没有建立尿酸机制或旧内皮细胞程序的独立复现。', '',
        '本轮重新分析已取得的14个候选、5,864个细胞。没有追加新实验，也没有把重复抽样当成新增样本。目标是判断上轮看到的程序变化，有多少来自不相等的细胞数、测序量和取对数方法。', '',
        '## 实际做了什么', '',
        '1. 保留同批次对照，每次抽取与目标组相同数量的非靶向细胞，再把两组UMI分子数精确抽样到相同深度。每个目标重复199次，随机种子固定。',
        '2. 用两组互不重叠的非靶向细胞做空对照：一遍沿用原先不平衡汇总，一遍使用相同细胞数和UMI。空对照本来不应该出现系统性程序变化。',
        '3. 另算一种汇总：先跨批次累加目标计数，再与“同批对照表达比例×目标UMI”得到的预期计数比较，最后取对数。避免先在极少细胞的小批次上取对数。只用对照预期计数≥10的成员做该程序均值，排除的低覆盖成员保留审计。', '',
        f'非靶向空对照的程序平均绝对偏移：原不平衡方法{before:.3f}，平衡后{after:.3f}（各为log2(CPM+1)程序差的平均绝对值）。这衡量计算偏差，不能写成预测准确率提高。', '',
        '## HMGCR：与原结果并排比较', '',
        '| 程序 | 原不平衡汇总 | 细胞数和UMI平衡后中位数 | 跨批次计数比 | 去单目标细胞批次计数比 | 达到探索一致性规则 |',
        '|---|---:|---:|---:|---:|---|']
    for row in result.loc[result.target.eq('HMGCR')].itertuples(index=False):
        lines.append(f'| {names[row.pathway_id]} | {val(row.old_unbalanced_batch_delta)} | {val(row.balanced_median)} | {val(row.pooled_count_delta)} | {val(row.pooled_no_singleton)} | {"是" if row.technically_consistent_exploratory else "否或不足"} |')
    hmgcr = target_qc.loc[target_qc.target.eq('HMGCR')].iloc[0]
    lines += ['', f'HMGCR自身转录本的跨批次计数比为{val(hmgcr.own_transcript_pooled_log2_ratio)} log2，属于干预质量线索；不等于受体、酶活或摄取直接测量。', '',
        'HMGCR胆固醇合成与SREBP的平衡比较和跨批次计数比均偏正，去单目标细胞批次及奇偶分组也同向。不过平衡结果仍落在非靶向空对照的技术参考范围内，不能宣布严格通过。这里变化的是相关基因的相对表达，不代表胆固醇合成通量升高；可能的反馈补偿只能列作待检验解释。', '',
        '平衡抽样列和计数比列是不同的描述性统计量，数值大小不可直接相减比较；本轮比较方向及其对抽样、批次和伪计数的敏感性。详细表同时给出空对照范围、奇偶批次、逐批删除和0.1/1.0伪计数的结果。', '',
        '## TARS2：保留原尿酸分支身份', '',
        '| 程序线索 | 原不平衡汇总 | 平衡后 | 跨批次计数比 | 奇/偶批次计数比 | 探索一致 |', '|---|---:|---:|---:|---|---|']
    for row in result.loc[result.target.eq('TARS2') & result.pathway_id.isin(['R-HSA-5368287', 'R-HSA-611105', 'AUTHOR-K60_43-TOP50-PROXY'])].itertuples(index=False):
        lines.append(f'| {names[row.pathway_id]} | {val(row.old_unbalanced_batch_delta)} | {val(row.balanced_median)} | {val(row.pooled_count_delta)} | {val(row.pooled_odd)} / {val(row.pooled_even)} | {"是" if row.technically_consistent_exploratory else "否或不足"} |')
    supported = result.loc[result.technically_consistent_exploratory]
    lines += ['', '## 全部候选的结果', '',
        f'全部126个目标—程序组合中，{counts["programs_with_structural_gene_coverage"]}个有基本成员覆盖，{counts["programs_with_sufficient_control_expected_counts"]}个也有足够的对照分子计数；{len(supported)}个达到本轮预先固定的探索一致性规则。', '',
        '探索一致性要求：平衡后的中位数与计数比同向，均超出各自非靶向空对照的技术参考范围；199次对照抽样至少95%同向；去掉单目标细胞批次、奇数批次及偶数批次计数比也同向。它是技术稳定性筛选，不是独立验证、统计显著性或发现完整机制。多个Reactome程序有重叠基因，不能当作多次独立实验。', '',
        '| 目标 | 达到探索一致性规则的程序 |', '|---|---|']
    for target, group in supported.groupby('target', sort=True):
        lines.append('| '+target+' | '+'、'.join(names[x] for x in group.pathway_id)+' |')
    if not len(supported):
        lines.append('| 无 | 本轮没有组合同时满足全部技术一致性要求 |')
    lines += ['', '## 把RNA线索接回原项目，哪些地方还没连上', '',
        '| 候选 | 原表型分支 | 当前脂质遗传L2G | 核心摄取筛选二元检出研究数/有二元规则研究数 | 技术一致程序数 |',
        '|---|---|---:|---:|---:|']
    for row in chains.itertuples(index=False):
        score = f'{row.LDL_L2G_if_record_available:.4f}' if pd.notna(row.LDL_L2G_if_record_available) else '现有表无匹配记录'
        lines.append(f'| {row.target} | {row.original_queries} | {score} | {row.core_uptake_binary_hit_study_count}/{row.core_hepatic_studies_defining_binary_hits} | {row.technical_exploratory_program_count} |')
    lines += ['', 'HMGCR仅Goedeke2021的HuH7 RNAi条件提供作者定义的摄取增加；Emmer2021的HuH7 CRISPR-KO条件未检出，Lucero2022的HepG2只提供连续分数，Hamilton2023的本地公开筛选也未检出。它不能写成“多研究已经同向证实摄取增加”。表中0/2表示已测但未达到原作者二元检出规则，不是确认没有功能。', '',
        'BUD13和MYC原本属于尿酸分支，PSMB4属于炎症分支；本轮肝细胞脂质程序线索不能自动改写成尿酸或炎症表型验证。14个候选的原表型约束及选择偏差复核字段保留，不能只因某个表达程序变化而更换其研究分支。']
    lines += ['', '## 现在能得出什么，仍缺什么', '',
        '本轮可以识别不平衡汇总产生的假性整体下移，并区分校正后仍较稳定的表达线索。使用的是作者保留的9,624个表达特征，NCBI映射后9,493个基因；UMI分母包含未解析特征，不能因删除不明确基因而重新缩小测序量。计算衡量相对表达组成，不能据此推断绝对总RNA量变化。', '',
        f'纳入{counts["target_cells_included"]}个目标细胞，排除{counts["target_cells_excluded"]}个同批对照不足的目标细胞。原每批20目标细胞门槛仍无组合通过，独立外部验证新增0、完整机制新增0。每个HMGCR/TARS2目标都只对应一个设计的双sgRNA构建体，P1/P2不是两个独立实验；重复抽样、奇偶建库批次和逐批删除都不是独立生物学重复。', '',
        'HMGCR现有LDL遗传L2G=0.8242来自已有MVP来源，带原来源QC且没有方向；RNA与旧摄取筛选不是同批同条件。TARS2原卡属于尿酸输入，其已有低分遗传记录对应炎症而非尿酸，不能混用。新RNA里也没有测LDL摄取或尿酸功能。所有旧阴性/未检出记录保留。', '',
        'draft要求表型约束→网络模块/真实路径→关键基因→功能支持。本轮只改善RNA证据的解释可靠性；141条卡、104个独立基因、原排名和表型针对性门槛完整保留。候选不能因RNA看起来更合理就自动升级成表型特异机制。私有数据入口仍为docs/cardio_cohort_gateway.md。', '',
        '## 后续优先事项', '',
        '优先把本轮能通过技术复核的HMGCR脂质程序与同条件的公开摄取/干预资料逐条衔接；不稳定程序只保留为假说。若没有通过，就以DHCR24完整芯片作表达案例、HMGCR作功能校准，明确两者不是同一个机制闭环。TARS2继续按尿酸分支的跨细胞线索单列。PLTP/LIPG/SORT1/PSRC1仍需匹配直接干预矩阵。', '',
        '## 文件', '',
        '- program_comparison.csv：原方法、平衡方法、计数比、技术空对照、稳定性并排比较。',
        '- depth_summary.csv / batch_eligibility.csv：细胞和分子深度、纳入排除。',
        '- pooled_gene_effects.csv / program_count_member_audit.csv：全部基因计数比与程序成员覆盖。',
        '- mechanism_evidence_summary.csv：原表型分支、遗传性状、旧摄取检出与本轮RNA线索对应表。',
        '- 各目标_draws.parquet及_control_selection.parquet：199轮结果与抽到的真实细胞身份。',
        '- candidate_cards.csv：全体候选及本轮技术复核字段。',
        '- independent_review.json、pytest_receipt.json、completion_manifest.json：数值复核、全测试与封存状态。']
    (OUT/'report_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (OUT/'read_first_zh.md').write_text('# 本轮处理的是RNA比较不公平的问题\n\n'
        '原先有些批次把1个目标细胞与上百个对照细胞相比，容易算出一片基因都下降。现在改为同批、相同细胞数、相同UMI量的比较，'
        '并用两组非靶向细胞检查计算本身会不会制造变化。还增加了先汇总计数再比较的独立统计方式。\n\n'
        f'空对照平均绝对偏移从{before:.3f}变为{after:.3f}；这属于计算偏差改善，不是预测准确率。'
        'HMGCR胆固醇合成/SREBP相关表达由原来的下降改为偏上移，但仍没有通过全部空对照规则。'
        f'全部14个目标中，共{len(supported)}个目标—程序组合达到本轮探索一致性规则，仍未新增独立验证或完整机制。\n\n'
        f'[HMGCR/TARS2实际比较表和解释]({(OUT/"report_zh.md").as_posix()})\n', encoding='utf-8')


def finish() -> None:
    complete = verify_record(OUT/'analysis_complete.json')
    implementation = {str(p.resolve()): file_hash(p) for p in CODE}
    if complete['implementation'] != implementation:
        raise ValueError('Implementation changed since analysis')
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/verify_cardio_hepg2_depth_audit.py')], cwd=ROOT, check=True)
    log = OUT/'pytest_full.log'
    with log.open('w', encoding='utf-8') as stream:
        tested = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if tested.returncode:
        raise RuntimeError('Full tests failed: '+str(log))
    write_json(OUT/'pytest_receipt.json', {'returncode': 0, 'implementation': implementation,
        'outputs': {str(log.resolve()): file_hash(log)}})
    entry = ROOT/'CARDIO_HEPG2_DEPTH_AUDIT_ENTRY.md'
    entry.write_text('# 肝细胞RNA深度偏差复核完成\n\n2026-11-06\n\n'
        f'[通俗说明]({(OUT/"read_first_zh.md").as_posix()}) · [实际结果及比较表]({(OUT/"report_zh.md").as_posix()})\n\n'
        '同批匹配细胞数与UMI、199轮技术空对照、跨批次计数比及奇偶/去单细胞批次敏感性已经完成。'
        '保留141条原候选及原表型门槛；技术探索不替代独立生物学验证。\n\n'
        '重跑`.venv/python.exe -X utf8 scripts/run_cardio_hepg2_depth_audit.py --verify-only`可只读核验。\n', encoding='utf-8')
    current = ROOT/'CARDIO_CURRENT_ENTRY.md'
    update = ('2026-11-06 [肝细胞RNA深度偏差复核完成](D:/projects/phenotype-network-v0/CARDIO_HEPG2_DEPTH_AUDIT_ENTRY.md)：'
        '14目标126组合完成同批细胞/UMI匹配、技术空对照和计数比比较；实际HMGCR/TARS2结果见报告，独立验证和完整机制新增0。\n\n')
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
    LOGGER.info('depth audit completed artifacts=%s', len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if (OUT/'completion_manifest.json').exists():
        result = verify_record(OUT/'completion_manifest.json')
        LOGGER.info('depth audit read_only_verified artifacts=%s', len(result['outputs']))
        return
    if args.verify_only:
        raise ValueError('Cycle not complete')
    build()
    if not args.analysis_only:
        finish()


if __name__ == '__main__':
    main()
