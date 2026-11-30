"""Integrate complete hepatic perturbation arrays, review, test and seal once."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))

import numpy as np
import pandas as pd
from cardio_mechanism_system.bridge_cycle import resolve_symbols
from cardio_mechanism_system.io import configure_logger, file_hash, write_json, runtime_versions
from cardio_mechanism_system.perturbation_transcriptome import (
    read_series, read_platform, map_probes, aggregate_expression, sample_design,
    gene_effects, summarize_programs, attach_transcriptome,
)
from run_cardio_candidate_specificity import verify_record

CONFIG = ROOT/'configs/cardio_perturbation_transcriptome.json'
DESIGN = ROOT/'configs/cardio_transcriptome_analysis.json'
C = json.loads(CONFIG.read_text(encoding='utf-8'))
D = json.loads(DESIGN.read_text(encoding='utf-8'))
OUT = ROOT/'outputs/cardio_perturbation_transcriptome'/C['run_id']
RAW = ROOT/'data/raw/cardio_perturbation_transcriptome'/C['run_id']
PROC = ROOT/'data/processed/cardio_perturbation_transcriptome'/C['run_id']
END = ROOT/'data/processed/cardio_endpoint_concordance/endpoint_concordance_20261106_v1'
GENETICS = ROOT/'data/processed/cardio_connection_audit/connection_audit_20261105_v2/curated_genetic_facts.parquet'
CODE = [Path(__file__), ROOT/'scripts/acquire_cardio_transcriptome.py', ROOT/'scripts/verify_cardio_transcriptome.py',
        ROOT/'src/cardio_mechanism_system/perturbation_transcriptome.py', ROOT/'tests/cardio_system/test_perturbation_transcriptome.py']
LOGGER = configure_logger()


def save(name: str, frame: pd.DataFrame, *, review_csv: bool = True) -> None:
    """Write complete processed tables, with review copies outside the data store."""
    frame.to_parquet(PROC/(name+'.parquet'), index=False)
    if review_csv:
        frame.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')


def freeze() -> None:
    """Verify old cycles and freeze source bytes before running the analysis."""
    PROC.mkdir(parents=True, exist_ok=True)
    verify_record(ROOT/C['parent']/'completion_manifest.json')
    search = verify_record(OUT/'search_protocol.json')
    design = verify_record(OUT/'design_freeze.json')
    inputs = dict(search['inputs'], **design['inputs'])
    paths = [CONFIG, DESIGN, ROOT/C['catalog'], ROOT/C['candidates'], GENETICS,
             END/'endpoint_facts.parquet', END/'assay_registry.parquet',
             OUT/'search_protocol.json', OUT/'design_freeze.json']
    paths += [ROOT/C['reactome']/f'{name}.parquet' for name in ['pathways', 'gene_pathway']]
    for receipt in sorted(RAW.glob('*.receipt.json')):
        record = json.loads(receipt.read_text(encoding='utf-8'))
        raw_file = Path(str(receipt).removesuffix('.receipt.json'))
        if raw_file.stat().st_size != record['bytes'] or file_hash(raw_file) != record['sha256']:
            raise ValueError('Raw receipt mismatch')
        paths.extend([receipt, raw_file])
    inputs.update({str(path.resolve()): file_hash(path) for path in paths})
    path = OUT/'analysis_protocol.json'
    if path.exists():
        old = verify_record(path)
        if old['inputs'] != inputs:
            raise ValueError('Frozen inputs changed')
    else:
        write_json(path, {'inputs': inputs, 'runtime': runtime_versions(),
            'created_utc': datetime.now(timezone.utc).isoformat(), 'new_blind_validation': False,
            'retrospective': True, 'functional_data_in_training': False, 'design': D})


def coverage_archive(cards: pd.DataFrame) -> pd.DataFrame:
    """Check joint context/target row IDs, never infer coverage from feature genes."""
    meta = json.loads((RAW/'PIE_meta_pinned.json').read_text(encoding='utf-8'))
    context = np.load(RAW/'PIE_ctx_ids.npy', allow_pickle=False)
    perturbation = np.load(RAW/'PIE_pert_ids.npy', allow_pickle=False)
    if len(context) != meta['num_rows'] or context.shape != perturbation.shape:
        raise ValueError('PIE index dimensions differ')
    reverse = {int(value): key for key, value in meta['pert_to_id'].items()}
    targets = {reverse[int(value)] for value in perturbation[context == meta['context_to_id']['hepg2']]}
    rows = []
    for row in cards.drop_duplicates('gene_id').itertuples(index=False):
        rows.append({'gene_id': str(row.gene_id), 'symbol': row.symbol,
            'PIE_global_target_vocabulary': row.symbol in meta['pert_to_id'],
            'PIE_joint_HepG2_target_index': row.symbol in targets,
            'expression_downloaded_this_cycle': False,
            'coverage_scope': 'pinned_Arc_reprocessing_index_not_all_original_unfiltered_cells',
            'repository_commit': '5119439699a8a02b0f6ebe593cf0dd373891bd37',
            'source_study': 'GSE264667', 'interpretation': 'coverage_only_no_program_or_function_upgrade'})
    return pd.DataFrame(rows)


def build() -> None:
    """Preserve the full probe matrix, map genes and append external responses."""
    metadata, matrix = read_series(RAW/'GSE221582_series_matrix.txt.gz')
    platform = read_platform(RAW/'GSE221582_family.soft.gz')
    catalog = pd.read_parquet(ROOT/C['catalog'])
    audit, claims = map_probes(platform, catalog)
    expression, audit = aggregate_expression(matrix, audit)
    samples = sample_design(metadata, matrix)
    targets = resolve_symbols(pd.Series(D['main_targets']+D['auxiliary_targets']), catalog)
    if targets.gene_id.isna().any():
        raise ValueError('Unresolved intervention target')
    main_targets = targets.loc[targets.source_symbol.isin(D['main_targets'])]
    pathways = pd.read_parquet(ROOT/C['reactome']/'pathways.parquet')
    pathways = pathways.loc[pathways.pathway_id.isin(C['pathways'])].sort_values('pathway_id')
    if set(pathways.pathway_id) != set(C['pathways']):
        raise ValueError('Missing fixed pathway')
    membership = pd.read_parquet(ROOT/C['reactome']/'gene_pathway.parquet')
    membership['gene_id'] = membership.gene_id.astype(str)
    membership = membership.loc[membership.pathway_id.isin(C['pathways'])]
    responses, members, scores, stability = summarize_programs(expression, samples, membership, pathways,
        main_targets, minimum_members=D['minimum_program_members'], minimum_coverage=D['minimum_program_coverage'])
    effects = gene_effects(expression, samples, D['main_targets'])
    symbols = catalog.set_index('gene_id').gene_symbol.to_dict()
    effects['symbol'] = effects.gene_id.map(symbols)
    original = pd.read_csv(ROOT/C['candidates'], dtype={'gene_id': str})
    cards = attach_transcriptome(original, samples, expression, responses, targets)
    pd.testing.assert_frame_equal(original, cards[original.columns])
    focus = cards.loc[cards.transcriptome_GSE221582_direct_target].copy()
    focus_ids = set(focus.gene_id)
    old = pd.read_parquet(END/'endpoint_facts.parquet')
    old['gene_id'] = old.gene_id.astype(str)
    old = old.loc[old.gene_id.isin(focus_ids)].merge(pd.read_parquet(END/'assay_registry.parquet'),
        on='assay_id', validate='many_to_one')
    genetics = pd.read_parquet(GENETICS)
    genetics['gene_id'] = genetics.gene_id.astype(str)
    genetics = genetics.loc[genetics.gene_id.isin(focus_ids)].copy()
    qc = []
    control_ids = samples.loc[samples.role.eq('control'), 'sample_id'].tolist()
    for target in targets.itertuples(index=False):
        ids = samples.loc[samples.target.eq(target.source_symbol), 'sample_id'].tolist()
        measured = str(target.gene_id) in expression.index
        qc.append({'target': target.source_symbol, 'gene_id': str(target.gene_id),
            'primary_analysis': target.source_symbol in D['main_targets'], 'target_expression_measured': measured,
            'KO_mean_log2': float(expression.loc[target.gene_id, ids].mean()) if measured else np.nan,
            'control_mean_log2': float(expression.loc[target.gene_id, control_ids].mean()) if measured else np.nan,
            'target_delta_log2': float(expression.loc[target.gene_id, ids].mean()-expression.loc[target.gene_id, control_ids].mean()) if measured else np.nan,
            'interpretation': 'mRNA_not_protein_activity; primary_article_reports_SC5D_nonfunctional_with_persistent_transcript'})
    sample_qc = pd.DataFrame({'sample_id': matrix.columns,
        'probe_median_log2': matrix.median().to_numpy(), 'probe_Q25_log2': matrix.quantile(.25).to_numpy(),
        'probe_Q75_log2': matrix.quantile(.75).to_numpy(), 'nonfinite_values': (~np.isfinite(matrix)).sum().to_numpy(),
        'excluded_by_numeric_QC': False})
    correlation = expression.corr().rename_axis('sample_id').reset_index().melt(id_vars='sample_id',
        var_name='other_sample_id', value_name='Pearson_gene_profile_correlation')
    coverage = coverage_archive(original)
    # Preserve publication/source paragraphs relevant to design, without substituting their DEG results.
    article = ET.parse(RAW/'sterol2024_fulltext.xml').getroot()
    passages = pd.DataFrame([{'paragraph_id': element.get('id'), 'text': ' '.join(''.join(element.itertext()).split())}
        for element in article.findall('.//p') if element.get('id') in {'p0050', 'p0190', 'p0220', 'p0235'}])
    source_audit = pd.DataFrame([
        {'source': 'GSE221582', 'decision': 'integrated_full_author_RMA_array', 'reason': 'matched_human_HepG2_KO_control_3_wells; main12_of15',
         'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221582'},
        {'source': '10.1016/j.isci.2024.110651', 'decision': 'primary_design_and_KO_validation', 'reason': 'same_study_as_GSE221582_not_independent_replication',
         'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11387598/'},
        {'source': 'GSE221582_HSD17B7', 'decision': 'archived_auxiliary_only', 'reason': D['auxiliary_reason'],
         'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221582'},
        {'source': '10.1038/s41419-025-07871-y', 'decision': 'SORT1_RNAseq_identified_matrix_not_publicly_obtained',
         'reason': 'publisher_data_availability_corresponding_author_on_reasonable_request; no_matrix_accession_found; no_contact_sent',
         'url': 'https://www.nature.com/articles/s41419-025-07871-y'},
        {'source': 'GSE264667', 'decision': 'context_target_index_audited_expression_not_downloaded',
         'reason': 'HepG2_singlecell_h5ad_5_2GB; pinned_PIE_indices_joint_context_check; priority4_not_targets_in_this_index',
         'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667'},
    ])
    for name, frame in [('sample_design', samples), ('platform_annotation', platform), ('probe_mapping_audit', audit),
        ('identifier_claims', claims), ('target_mapping', targets), ('gene_effects', effects),
        ('program_responses', responses), ('program_member_audit', members), ('program_sample_scores', scores),
        ('program_leave_one_each', stability), ('candidate_cards', cards), ('focus_cards', focus),
        ('existing_uptake_crosscheck', old), ('focus_genetic_facts', genetics), ('target_expression_QC', pd.DataFrame(qc)),
        ('sample_QC', sample_qc), ('sample_correlations', correlation), ('PIE_target_coverage', coverage),
        ('primary_source_passages', passages), ('source_eligibility_audit', source_audit)]:
        save(name, frame, review_csv=name not in {'platform_annotation', 'identifier_claims'})
    save('probe_expression_author_RMA', matrix.rename_axis('probe_id').reset_index(), review_csv=False)
    save('gene_expression_author_RMA', expression.reset_index(), review_csv=False)
    counts = {'input_platform_probes': len(platform), 'input_matrix_probes': len(matrix),
        'platform_probes_absent_from_matrix': int((~audit.present_in_matrix).sum()),
        'input_samples': len(samples), 'main_analysis_samples': int(samples.primary_analysis.sum()),
        'auxiliary_samples_retained': int((~samples.primary_analysis).sum()),
        'accepted_matrix_probes': int(audit.used_for_gene_expression.sum()),
        'excluded_matrix_probes': int((audit.present_in_matrix & ~audit.used_for_gene_expression).sum()),
        'mapped_unique_genes': len(expression), 'identifier_claims': len(claims),
        'unresolved_identifier_claims': int(claims.gene_id.isna().sum()),
        'probe_mapping_status_counts': audit.mapping_status.value_counts().to_dict(),
        'input_candidate_cards': len(original), 'output_candidate_cards': len(cards),
        'candidate_genes_preserved': cards.gene_id.nunique(), 'new_direct_candidate_genes': focus.gene_id.nunique(),
        'new_direct_candidate_cards': len(focus), 'new_priority_four_direct_targets': int(focus.symbol.isin(C['priority_genes']).sum()),
        'new_complete_assayed_perturbation_datasets': 1, 'new_RNAseq_datasets_integrated': 0,
        'main_KO_targets': len(main_targets), 'gene_effect_records': len(effects),
        'fixed_program_comparisons': len(responses), 'evaluable_program_comparisons': int(responses.evaluable.sum()),
        'new_complete_mechanisms': 0, 'new_blind_validation': False, 'default_model_replaced': False,
        'focus_genetic_records': len(genetics), 'old_focus_uptake_records': len(old),
        'PIE_HepG2_targets_among_existing_candidates': coverage.loc[coverage.PIE_joint_HepG2_target_index, 'symbol'].tolist()}
    write_json(OUT/'transformation_counts.json', counts)
    report(counts, responses, coverage, pd.DataFrame(qc))
    outputs = {str(path.resolve()): file_hash(path) for folder in [OUT, PROC] for path in folder.glob('*')
               if path.is_file() and path.suffix in {'.csv', '.parquet', '.md'}}
    outputs[str((OUT/'transformation_counts.json').resolve())] = file_hash(OUT/'transformation_counts.json')
    write_json(OUT/'analysis_complete.json', {'status': 'complete', 'outputs': outputs,
        'implementation': {str(path.resolve()): file_hash(path) for path in CODE}})
    LOGGER.info('full perturbation matrix integrated genes=%s candidate_targets=%s', len(expression), len(focus))


def report(counts: dict, responses: pd.DataFrame, coverage: pd.DataFrame, target_qc: pd.DataFrame) -> None:
    """Explain the actual added layer and the condition-specific limits in Chinese."""
    names = {'R-HSA-191273': '胆固醇合成', 'R-HSA-1655829': 'SREBP调控',
             'R-HSA-8964038': '血浆LDL清除相关基因', 'R-HSA-8856828': '网格蛋白介导内吞'}
    lines = ['# 完整扰动转录组补充：实际结果', '',
        '已下载并接入GSE221582的完整作者处理表达矩阵，补上原有候选DHCR24的肝细胞敲除后整体表达。平台为Clariom S表达芯片，属于全转录组范围的实测表达，**不是RNA-seq，也不代表测到了所有人类转录本**。', '',
        f'原矩阵{counts["input_matrix_probes"]:,}个探针×15样本，严格映射后{counts["mapped_unique_genes"]:,}个唯一NCBI基因。保存全部探针和15样本；主分析12样本（Native/CYP51A1/DHCR24/SC5D各3孔）。HSD17B7的3样本保留为辅助资料，因为链接原文没有相应克隆与功能验证描述。', '',
        '## 能否补到重点四个候选', '',
        '| 对象 | 实际状态 |', '|---|---|',
        '| DHCR24（原有脂质候选，原排名272） | 新增完整直接KO表达矩阵；可计算固定程序变化。 |',
        '| PLTP、LIPG、SORT1、PSRC1 | 本轮仍未取得匹配肝细胞直接干预的完整公共矩阵。即使作为响应基因被芯片测量，也不等于被敲除。 |',
        '| SORT1 2025研究 | 原文进行了敲低后RNA-seq，但数据声明为向作者合理申请；未取得公开矩阵，未发邮件。 |', '',
        '## DHCR24敲除后观察到什么', '',
        '固定使用本轮检索前已指定的4个Reactome程序；每个程序先删除被敲除基因，再计算其余可唯一映射基因的平均log2表达变化。正值为整体平均上移，负值为平均下移，不等于通路活性、胆固醇通量或LDL摄取直接改变。这4个程序不冒充旧的60个作者细胞程序。', '',
        '| 程序 | 测到/请求基因数 | 平均log2变化 | 每组各去1孔后的范围 | 9次方向一致 |',
        '|---|---:|---:|---:|---|']
    for row in responses.loc[responses.target.eq('DHCR24')].itertuples(index=False):
        value = f'{row.delta_log2:+.3f}' if row.evaluable else '覆盖不足'
        span = f'{row.drop_one_each_min:+.3f} 至 {row.drop_one_each_max:+.3f}' if row.evaluable else '不计算'
        lines.append(f'| {names[row.pathway_id]} | {row.measured_genes}/{row.requested_genes} | {value} | {span} | {"是" if row.same_direction_all_9 else "否或不足"} |')
    target_delta = target_qc.loc[target_qc.target.eq('DHCR24'), 'target_delta_log2'].iloc[0]
    lines += ['', f'DHCR24自身探针的平均log2表达下降{abs(target_delta):.2f}，与干预方向相符。上面3项正向程序均值只有约0.10至0.12 log2，幅度较小；内吞程序接近0且去孔后方向会改变。程序之间有成员重叠，不能把3个上移程序当成3次独立验证。', '',
        '这里的范围是去孔敏感性分析，不是95%置信区间；方向一致也不等于统计显著。各组3个重复为已选细胞模型的不同培养孔，不是3个独立敲除克隆或3名患者。克隆差异与KO效应无法在该设计中完全分开，因此只报告描述性结果，不把程序里的多个基因当作实验重复来计算p值。', '',
        '## 数据条件与处理', '',
        '- HepG2细胞：10%去脂血清，再补30 μg/mL胆固醇，48小时。不能直接外推为缺胆固醇条件或患者体内效应。',
        '- 使用作者已做RMA的log2表达值；没有再次log变换，也没有重跑原始CEL。原始CEL压缩包本轮未下载。',
        f'- 平台注释共{counts["input_platform_probes"]:,}条，矩阵并不包含平台所有条目；{counts["platform_probes_absent_from_matrix"]:,}条缺席单列审计。实际矩阵接受{counts["accepted_matrix_probes"]:,}个唯一映射探针，排除{counts["excluded_matrix_probes"]:,}个控制/不明确探针。',
        '- 同一探针对应多个基因或仍含未解析身份时排除基因层计算；全部原值保留。例如LDLR探针同时注释了MIR6886，本轮不把该探针直接认作纯LDLR表达。',
        '- SC5D敲除的转录本可保留；原文用序列和甾醇测量支持其酶失活。因此“mRNA未下降”不能单独判定这个KO失败。', '',
        '## 和项目原证据链怎样衔接', '',
        '保持draft的“表型约束→细胞程序→关键基因/真实路径→功能支持”主线。本轮把DHCR24原候选卡及旧模块关系接到新的外部表达层；完整141条卡、104个独立基因及旧门槛均保留。', '',
        'DHCR24在当前已有遗传事实表中没有匹配记录；旧两项提供二元判定的核心肝细胞筛选均未检出其摄取改变，另有一项只有连续分数。这些原记录完整保留，不能把“没有检出”改成“确认无效”。新芯片没有同批LDL摄取，因此仍不能把遗传、程序和摄取写成已经闭合的机制，也不能据此声称排序精度提高。完整机制新增0条。', '',
        '## 另一个大型资源查到了什么', '',
        '核验了GSE264667相关Arc/PIE处理版本的联合细胞背景—干预索引（固定仓库提交5119439699a8a02b0f6ebe593cf0dd373891bd37）。必须同时看HepG2背景和被干预基因，不能用表达特征列表或跨细胞系总目标列表充当肝细胞覆盖。', '',
        '当前104个已有候选中，该索引的HepG2目标覆盖：'+ '、'.join(coverage.loc[coverage.PIE_joint_HepG2_target_index, 'symbol'])+'。四个重点候选均不在此索引目标中。原HepG2单细胞文件约5.2 GB，本轮只下载并核验索引，尚未下载或分析该表达矩阵，不能把这4个目标计作已补充转录组；Arc处理版还做了基因过滤，不称为原始全转录组。', '',
        '## 下一步该补什么', '',
        '本轮已经完成可直接取得的数据接入与程序分析。若优先已有模块证据，下一轮可针对该大型资源中的TARS2/ALDOA等实际覆盖目标下载对应细胞并核查重复结构；若坚持PLTP/LIPG/SORT1/PSRC1，则应继续找目标匹配的公开沉积，SORT1已有论文需作者释放数据。现有表达结果可以指导验证设计，但最终仍需同条件摄取或阻断/救援来连接功能；更换排序算法不能补出这些测量。私有数据入口继续为docs/cardio_cohort_gateway.md。', '',
        '## 文件与复核', '',
        '- gene_expression_author_RMA.parquet：18,288基因×15样本，位于data/processed对应目录。',
        '- gene_effects.csv：全部映射基因的3种主KO相对对照变化，不只保存显著基因。',
        '- program_responses.csv / program_member_audit.csv：固定程序结果、覆盖与未测成员。',
        '- probe_mapping_audit.csv / sample_design.csv：探针排除及重复、条件审计。',
        '- candidate_cards.csv：全体候选原字段及本轮新增覆盖字段。',
        '- completion_manifest.json、independent_review.json、pytest_receipt.json：封存和验收状态。', '',
        '本轮为有界检索，不声称穷尽公开库。GEO检索命中可包含系列和单个样本，不能将条目数当成独立研究数。新增完整数据集只有1份；其论文与GEO属于同一研究。', '',
        '原始来源：[GSE221582](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221582)、[Skubic等2024原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11387598/)、[SORT1 2025数据声明](https://www.nature.com/articles/s41419-025-07871-y)、[GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667)。']
    (OUT/'report_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (OUT/'read_first_zh.md').write_text('# 完整扰动表达已经补到一份\n\n'
        '原候选DHCR24现在有了HepG2敲除后的完整表达芯片矩阵：15个培养孔样本，严格映射后18,288个基因。'
        '已经按固定的胆固醇合成、SREBP、LDL清除和内吞程序算出响应，并接回候选证据表。\n\n'
        '这解决的是“敲掉基因后，其他基因怎样变化”的一部分缺口。它是表达芯片，不是RNA-seq；'
        'PLTP、LIPG、SORT1、PSRC1仍缺匹配的完整矩阵。新数据未同时测LDL摄取，暂不能说机制已证实或精度提高。\n\n'
        f'[具体结果和限制]({(OUT/"report_zh.md").as_posix()})\n', encoding='utf-8')


def finish() -> None:
    """Require independent numeric checks and the full repository test suite."""
    completed = verify_record(OUT/'analysis_complete.json')
    implementation = {str(path.resolve()): file_hash(path) for path in CODE}
    if completed['implementation'] != implementation:
        raise ValueError('Implementation changed since analysis')
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/verify_cardio_transcriptome.py')], cwd=ROOT, check=True)
    log = OUT/'pytest_full.log'
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Full pytest failed: '+str(log))
    write_json(OUT/'pytest_receipt.json', {'returncode': result.returncode,
        'outputs': {str(log.resolve()): file_hash(log)}, 'implementation': implementation})
    entry = ROOT/'CARDIO_TRANSCRIPTOME_ENTRY.md'
    entry.write_text('# 完整扰动表达补充已完成\n\n2026-11-06\n\n'
        f'[通俗说明]({(OUT/"read_first_zh.md").as_posix()}) · [实际结果]({(OUT/"report_zh.md").as_posix()}) · '
        f'[程序比较表]({(OUT/"program_responses.csv").as_posix()})\n\n'
        '新增GSE221582完整表达芯片，补上原候选DHCR24；15样本、18,288个唯一映射基因，主分析12个培养孔。'
        '重点四候选仍缺直接匹配完整矩阵，完整机制新增0条。\n\n'
        '重跑`.venv/python.exe -X utf8 scripts/run_cardio_transcriptome.py`，封存后仅只读校验。\n', encoding='utf-8')
    current = ROOT/'CARDIO_CURRENT_ENTRY.md'
    update = ('2026-11-06 [完整扰动表达补充完成](D:/projects/phenotype-network-v0/CARDIO_TRANSCRIPTOME_ENTRY.md)：'
        '新增DHCR24 HepG2完整表达芯片及固定程序响应；15样本、18,288基因。重点四候选仍缺完整直接干预矩阵，完整机制新增0。\n\n')
    content = current.read_text(encoding='utf-8')
    if update not in content:
        current.write_text(content.replace('\n\n', '\n\n'+update, 1), encoding='utf-8')
    outputs = {str(path.resolve()): file_hash(path) for folder in [OUT, RAW, PROC] for path in folder.rglob('*')
        if path.is_file() and path.name != 'completion_manifest.json'}
    outputs.update({str(path.resolve()): file_hash(path) for path in CODE+[CONFIG, DESIGN, entry]})
    protocol = verify_record(OUT/'analysis_protocol.json')
    write_json(OUT/'completion_manifest.json', {'status': 'complete', 'inputs': protocol['inputs'], 'outputs': outputs,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'new_complete_assayed_perturbation_datasets': 1,
        'new_RNAseq_datasets_integrated': 0, 'new_direct_candidate_genes': 1,
        'new_complete_mechanisms': 0, 'default_model_replaced': False, 'new_blind_validation': False})
    verify_record(OUT/'completion_manifest.json')
    LOGGER.info('transcriptome cycle complete artifacts=%s', len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if (OUT/'completion_manifest.json').exists():
        seal = verify_record(OUT/'completion_manifest.json')
        LOGGER.info('transcriptome read_only_verification artifacts=%s', len(seal['outputs']))
        return
    if args.verify_only:
        raise ValueError('Cycle incomplete')
    freeze()
    build()
    if not args.analysis_only:
        finish()


if __name__ == '__main__':
    main()
