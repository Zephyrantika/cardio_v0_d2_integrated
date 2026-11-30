"""Summarize fixed hepatic CRISPRi subsets, require review/tests, and seal."""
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
from cardio_mechanism_system.bridge_cycle import resolve_symbols
from cardio_mechanism_system.hepg2_followup import map_features, aggregate_genes, batch_profiles, program_responses
from cardio_mechanism_system.io import file_hash, write_json, runtime_versions, configure_logger
from run_cardio_candidate_specificity import verify_record

CONFIGS = [ROOT/'configs'/name for name in ['cardio_hepg2_followup.json', 'cardio_hepg2_analysis.json',
    'cardio_hepg2_depth_sensitivity.json', 'cardio_hepg2_raw_coverage_extension.json']]
C, D, DEPTH, EXT = [json.loads(path.read_text(encoding='utf-8')) for path in CONFIGS]
OUT = ROOT/'outputs/cardio_hepg2_followup'/C['run_id']
RAW = ROOT/'data/raw/cardio_hepg2_followup'/C['run_id']
PROC = ROOT/'data/processed/cardio_hepg2_followup'/C['run_id']
PRIOR = ROOT/C['parent']
CATALOG = ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet'
REACTOME = ROOT/'data/processed/reactome_snapshot/reactome_v97_complete_20261023_final'
END = ROOT/'data/processed/cardio_endpoint_concordance/endpoint_concordance_20261106_v1'
GENETICS = ROOT/'data/processed/cardio_connection_audit/connection_audit_20261105_v2/curated_genetic_facts.parquet'
CODE = [Path(__file__), ROOT/'scripts/acquire_cardio_hepg2_followup.py', ROOT/'scripts/extend_cardio_hepg2_coverage.py',
    ROOT/'scripts/verify_cardio_hepg2_followup.py', ROOT/'src/cardio_mechanism_system/hepg2_followup.py',
    ROOT/'src/cardio_mechanism_system/range_archive.py', ROOT/'tests/cardio_system/test_hepg2_followup.py',
    ROOT/'requirements/cardio_hepg2_acquisition.txt']
LOGGER = configure_logger()


def save(name: str, frame: pd.DataFrame, *, csv: bool = True) -> None:
    frame.to_parquet(PROC/(name+'.parquet'), index=False)
    if csv:
        frame.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')


def freeze() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for path in [PRIOR/'completion_manifest.json', OUT/'acquisition_protocol.json', OUT/'analysis_design_freeze.json',
                 OUT/'depth_sensitivity_freeze.json', OUT/'raw_coverage_extension_freeze.json',
                 OUT/'acquisition_complete.json', OUT/'coverage_extension_complete.json']:
        verified = verify_record(path)
        inputs.update(verified.get('inputs', {}))
        inputs.update(verified.get('outputs', {}))
        inputs[str(path.resolve())] = file_hash(path)
    paths = CONFIGS+[CATALOG, GENETICS, PRIOR/'candidate_cards.csv', END/'endpoint_facts.parquet',
        END/'assay_registry.parquet', REACTOME/'gene_pathway.parquet', REACTOME/'pathways.parquet',
        ROOT/D['original_spectrum'], ROOT/D['old_TARS2_result']]
    inputs.update({str(path.resolve()): file_hash(path) for path in paths})
    path = OUT/'analysis_protocol.json'
    if path.exists():
        if verify_record(path)['inputs'] != inputs:
            raise ValueError('Frozen analysis inputs changed')
    else:
        write_json(path, {'inputs': inputs, 'runtime': runtime_versions(), 'new_blind_validation': False,
            'retrospective': True, 'default_model_changes': False, 'functional_outcomes_in_training': False,
            'created_utc': datetime.now(timezone.utc).isoformat()})


def build() -> None:
    catalog = pd.read_parquet(CATALOG)
    features = pd.read_parquet(OUT/'source_feature_axis.parquet')
    feature_map = map_features(features, catalog)
    counts = sparse.load_npz(RAW/'all_candidate_counts.npz')
    cells = pd.read_parquet(OUT/'all_candidate_cell_metadata.parquet')
    total = np.asarray(counts.sum(axis=1)).ravel()
    if not np.allclose(total, cells.retained_feature_UMI_sum):
        raise ValueError('Source total mismatch')
    mapped, genes = aggregate_genes(counts, feature_map)
    profiles, alternative, groups = batch_profiles(mapped, cells, genes, total)
    targets = resolve_symbols(pd.Series(EXT['targets']), catalog)
    if targets.gene_id.isna().any():
        raise ValueError('Unresolved fixed targets')
    paths = pd.read_parquet(REACTOME/'pathways.parquet')
    paths = paths.loc[paths.pathway_id.isin(D['programs']), ['pathway_id', 'pathway_name']]
    if set(paths.pathway_id) != set(D['programs']):
        raise ValueError('Missing fixed pathway')
    membership = pd.read_parquet(REACTOME/'gene_pathway.parquet')
    membership = membership.loc[membership.pathway_id.isin(D['programs']), ['pathway_id', 'gene_id']].copy()
    membership['gene_id'] = membership.gene_id.astype(str)
    # A fixed 50-gene proxy is explicitly distinct from original fixed-H cNMF usage.
    spectra = pd.read_csv(ROOT/D['original_spectrum'], sep='\t', index_col=0)
    signature = spectra.loc[43].rename('source_weight').rename_axis('source_identifier').reset_index()
    signature = signature.loc[signature.source_weight.gt(0)].sort_values(['source_weight', 'source_identifier'], ascending=[False, True]).head(50).reset_index(drop=True)
    signature['source_gene_index'] = np.arange(len(signature))
    signature['source_symbol'] = signature.source_identifier.str.split(':').str[0]
    signature['source_ensembl'] = signature.source_identifier.str.split(':').str[1]
    sig_map = map_features(signature, catalog)
    signature = signature.merge(sig_map[['source_gene_index', 'gene_id', 'mapping_status']], on='source_gene_index', validate='one_to_one')
    signature['measured_in_HepG2_axis'] = signature.gene_id.isin(genes)
    signature['role'] = 'fixed_top50_proxy_not_original_cNMF_activity'
    signature_id = 'AUTHOR-K60_43-TOP50-PROXY'
    paths['source_requested_members'] = np.nan
    paths = pd.concat([paths, pd.DataFrame([{'pathway_id': signature_id, 'source_requested_members': 50,
        'pathway_name': 'K60_43 fixed top50 gene signature proxy; not original program projection'}])], ignore_index=True)
    membership = pd.concat([membership, signature.loc[signature.gene_id.notna(), ['gene_id']].drop_duplicates().assign(pathway_id=signature_id)], ignore_index=True)
    responses, details, eligibility = program_responses(profiles, alternative, groups, membership, paths, targets,
        strict_minimum_cells=C['minimum_cells_per_group_per_batch'], minimum_control_cells=20,
        minimum_members=D['program_minimum_genes'], minimum_coverage=D['program_minimum_coverage'])
    symbols = catalog.set_index('gene_id').gene_symbol.to_dict()
    effects = []
    for target in EXT['targets']:
        paired = eligibility.loc[eligibility.target.eq(target) & eligibility.sparse_exploratory_eligible]
        if len(paired):
            raw_delta = profiles.loc[paired.group_id].to_numpy()-profiles.loc[paired.control_group_id].to_numpy()
            cell_delta = alternative.loc[paired.group_id].to_numpy()-alternative.loc[paired.control_group_id].to_numpy()
            effects.append(pd.DataFrame({'target': target, 'gene_id': genes,
                'equal_batch_pseudobulk_delta': raw_delta.mean(axis=0),
                'target_cell_weighted_pseudobulk_delta': np.average(raw_delta, axis=0, weights=paired.target_cells),
                'equal_batch_cell_average_delta': cell_delta.mean(axis=0),
                'sparse_batches': len(paired), 'inference': 'sparse_descriptive_only'}))
    gene_effects = pd.concat(effects, ignore_index=True)
    gene_effects['symbol'] = gene_effects.gene_id.map(symbols)
    target_qc = targets.rename(columns={'source_symbol': 'target'}).merge(
        gene_effects, on=['target', 'gene_id'], how='left', validate='one_to_one')
    target_qc['target_expression_directly_measured'] = target_qc.gene_id.isin(genes)
    summary = []
    for target in EXT['targets']:
        group = cells.loc[cells.target.eq(target)]
        elig = eligibility.loc[eligibility.target.eq(target)]
        row = {'target': target, 'gene_id': str(targets.set_index('source_symbol').loc[target, 'gene_id']),
            'source_target_cells': len(group), 'source_gem_groups': group.gem_group.nunique(),
            'maximum_target_cells_in_one_gem_group': int(group.groupby('gem_group').size().max()),
            'source_guide_constructs': group.guide_construct.nunique(),
            'strict_eligible_batches': int(elig.strict_eligible.sum()),
            'sparse_exploratory_batches': int(elig.sparse_exploratory_eligible.sum()),
            'exploratory_target_cells_included': int(elig.loc[elig.sparse_exploratory_eligible, 'target_cells'].sum()),
            'exploratory_target_cells_excluded': int(elig.loc[~elig.sparse_exploratory_eligible, 'target_cells'].sum()),
            'biological_replicate_count': None, 'strict_external_replication_pass': False}
        summary.append(row)
    coverage = pd.DataFrame(summary)
    original = pd.read_csv(PRIOR/'candidate_cards.csv', dtype={'gene_id': str})
    cards = original.copy()
    info = coverage.set_index('gene_id')
    cards['hepg2_followup_direct_CRISPRi_RNA_target'] = cards.gene_id.isin(info.index)
    cards['hepg2_followup_source_target_cells'] = cards.gene_id.map(info.source_target_cells).fillna(0).astype(int)
    cards['hepg2_followup_strict_eligible_batches'] = cards.gene_id.map(info.strict_eligible_batches).fillna(0).astype(int)
    cards['hepg2_followup_strict_external_replication'] = False
    cards['hepg2_followup_same_sample_LDL_or_urate_endpoint'] = False
    cards['hepg2_followup_complete_mechanism'] = False
    cards['hepg2_followup_status'] = np.where(cards.hepg2_followup_direct_CRISPRi_RNA_target,
        'real_RNA_acquired_sparse_exploration_no_strict_batch_acceptance', 'not_covered_by_this_RNA_subset')
    pd.testing.assert_frame_equal(original, cards[original.columns])
    ids = set(coverage.gene_id)
    old = pd.read_parquet(END/'endpoint_facts.parquet')
    old['gene_id'] = old.gene_id.astype(str)
    old = old.loc[old.gene_id.isin(ids)].merge(pd.read_parquet(END/'assay_registry.parquet'), on='assay_id', validate='many_to_one')
    genetics = pd.read_parquet(GENETICS)
    genetics['gene_id'] = genetics.gene_id.astype(str)
    genetics = genetics.loc[genetics.gene_id.isin(ids)].copy()
    prior_index = pd.read_csv(PRIOR/'PIE_target_coverage.csv', dtype={'gene_id': str})
    raw_scope = original.drop_duplicates('gene_id')[['gene_id', 'symbol']].merge(
        coverage, on='gene_id', how='left', validate='one_to_one')
    raw_scope = raw_scope.merge(prior_index[['gene_id', 'PIE_joint_HepG2_target_index']], on='gene_id', validate='one_to_one')
    raw_scope['raw_source_direct_target'] = raw_scope.source_target_cells.notna()
    data_tables = [('feature_mapping_audit', feature_map), ('selected_cell_metadata', cells),
        ('source_feature_axis', features), ('target_mapping', targets), ('batch_groups', groups),
        ('batch_eligibility', eligibility), ('program_membership', membership), ('fixed_programs', paths),
        ('signature_mapping_audit', signature), ('program_responses', responses), ('program_batch_details', details),
        ('gene_effects', gene_effects), ('target_expression_QC', target_qc), ('target_coverage_summary', coverage),
        ('candidate_cards', cards), ('focus_cards', cards.loc[cards.hepg2_followup_direct_CRISPRi_RNA_target]),
        ('existing_uptake_crosscheck', old), ('existing_genetic_crosscheck', genetics), ('raw_vs_filtered_coverage', raw_scope)]
    for name, frame in data_tables:
        save(name, frame, csv=name not in {'selected_cell_metadata', 'source_feature_axis'})
    save('batch_pseudobulk_log2_CPMplus1', profiles.rename_axis('group_id').reset_index(), csv=False)
    save('batch_cell_average_log2_CPMplus1', alternative.rename_axis('group_id').reset_index(), csv=False)
    sparse.save_npz(PROC/'mapped_gene_counts.npz', mapped, compressed=True)
    save('mapped_gene_axis', pd.DataFrame({'gene_id': genes, 'symbol': [symbols.get(g) for g in genes]}))
    counts_summary = {'input_source_cells': 145473, 'selected_cells': len(cells),
        'source_cells_outside_subset': 145473-len(cells), 'selected_candidate_cells': int(cells.target.ne('non-targeting').sum()),
        'selected_control_cells': int(cells.target.eq('non-targeting').sum()),
        'input_source_gene_features': len(features), 'mapped_feature_rows': int(feature_map.gene_id.notna().sum()),
        'excluded_or_unresolved_feature_rows': int(feature_map.gene_id.isna().sum()), 'canonical_genes': len(genes),
        'input_candidate_cards': len(original), 'output_candidate_cards': len(cards),
        'candidate_genes_preserved': cards.gene_id.nunique(), 'new_direct_RNA_candidate_genes': len(coverage),
        'new_direct_RNA_candidate_cards': int(cards.hepg2_followup_direct_CRISPRi_RNA_target.sum()),
        'strict_eligible_target_batch_pairs': int(eligibility.strict_eligible.sum()),
        'sparse_exploratory_target_batch_pairs': int(eligibility.sparse_exploratory_eligible.sum()),
        'excluded_sparse_target_batch_pairs': int((~eligibility.sparse_exploratory_eligible).sum()),
        'feature_mapping_status_counts': feature_map.mapping_status.value_counts().to_dict(),
        'transformed_table_rows': {name: len(frame) for name, frame in data_tables},
        'new_complete_mechanisms': 0, 'new_strict_external_replications': 0,
        'default_model_replaced': False, 'new_blind_validation': False,
        'full_h5ad_downloaded': False, 'full_source_retained_gene_axis_acquired_for_selected_cells': True}
    write_json(OUT/'transformation_counts.json', counts_summary)
    report(counts_summary, coverage, responses, target_qc, genetics, old)
    artifacts = {str(p.resolve()): file_hash(p) for folder in [OUT, PROC] for p in folder.glob('*')
                 if p.is_file() and p.suffix in {'.md', '.csv', '.parquet', '.npz'}}
    artifacts[str((OUT/'transformation_counts.json').resolve())] = file_hash(OUT/'transformation_counts.json')
    write_json(OUT/'analysis_complete.json', {'status': 'complete', 'outputs': artifacts,
        'implementation': {str(p.resolve()): file_hash(p) for p in CODE}})
    LOGGER.info('HepG2 RNA summaries complete targets=%s cells=%s strict_pairs=%s', len(coverage), len(cells), int(eligibility.strict_eligible.sum()))


def report(counts: dict, coverage: pd.DataFrame, responses: pd.DataFrame, target_qc: pd.DataFrame,
           genetics: pd.DataFrame, old: pd.DataFrame) -> None:
    names = {'R-HSA-191273': '胆固醇合成', 'R-HSA-1655829': 'SREBP调控', 'R-HSA-8964038': 'LDL清除相关基因',
        'R-HSA-8856828': '网格蛋白内吞', 'R-HSA-5368287': '线粒体翻译', 'R-HSA-1640170': '细胞周期',
        'R-HSA-109581': '凋亡', 'R-HSA-611105': '呼吸电子传递', 'AUTHOR-K60_43-TOP50-PROXY': '旧K60_43前50基因签名代理'}
    lines = ['# 肝细胞真实扰动RNA：从索引覆盖推进到实际计数', '',
        f'已从GSE264667官方HepG2文件提取{counts["selected_cells"]:,}个细胞，其中{counts["selected_candidate_cells"]}个目标细胞、{counts["selected_control_cells"]:,}个同批次非靶向对照；覆盖14个原有候选。每个选定细胞保留官方文件全部9,624个基因特征，严格映射后{counts["canonical_genes"]:,}个NCBI基因。', '',
        '这是实际CRISPRi单细胞RNA计数，已下载数值并分析，不再只是数据集目录或干预索引。官方文件本身已筛选表达基因，因此不称为所有人类转录本的完整测量。下载采用可复核的官方HTTP字节范围，保存原始响应及哈希，没有下载整个5.61 GB文件。', '',
        '## 本轮最重要的结论', '',
        '**RNA覆盖确实增加了，但新增严格外部验证为0。**目标细胞分散在大量gem-group建库批次；没有任何目标—批次组合同时达到预设的20目标细胞和20对照细胞。该门槛是本项目本轮的保守门槛，不是宣称领域统一标准；保持它可避免事后看到结果再降低标准来宣布通过。', '',
        'gem-group用于控制同次建库背景，不等于独立供者或独立生物学实验；流式细胞数、测序细胞数也不能替代生物学重复。这里仅做稀疏探索：至少1个目标细胞、同批至少20个非靶向对照；排除的批次及细胞均落表。', '',
        '## 为什么原索引只有4个候选，原文件却有14个', '',
        '上轮的4个是Arc/PIE二次处理版保留下来的联合HepG2—目标索引，不能据此断言原始研究只有4个。本轮直接读官方文件所有细胞干预标签，发现14个旧候选，于计算程序响应前按元数据冻结扩展，把它们全部纳入。没有根据响应大小挑选目标。四个原重点PLTP/LIPG/SORT1/PSRC1仍未在该原文件标签中出现。', '',
        '| 原有候选 | 实测目标细胞 | 出现批次 | 单批最多目标细胞 | 稀疏探索纳入细胞 | 严格合格批次 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in coverage.itertuples(index=False):
        lines.append(f'| {row.target} | {row.source_target_cells} | {row.source_gem_groups} | {row.maximum_target_cells_in_one_gem_group} | {row.exploratory_target_cells_included} | {row.strict_eligible_batches} |')
    lines += ['', '## HMGCR：更贴近现有脂质主线，但这份RNA仍偏少', '',
        'HMGCR原有LDL遗传支持和跨研究摄取事实；本轮补到了29个目标细胞。可以把同一基因的证据放在一张表里，但RNA与摄取来自不同细胞系、培养条件和实验，不能写成同批细胞的中介链，更不能用29个细胞证明人体降脂效果。', '',
        '| 程序 | 覆盖基因 | 批次伪bulk平均变化 | 先逐细胞归一化后变化 | 去除单目标细胞批次后变化 |',
        '|---|---:|---:|---:|---:|']
    for row in responses.loc[responses.target.eq('HMGCR')].itertuples(index=False):
        def number(v):
            return f'{v:+.3f}' if pd.notna(v) else '覆盖不足或不可算'
        lines.append(f'| {names[row.pathway_id]} | {row.measured_members}/{row.requested_members} | {number(row.equal_batch_pseudobulk_delta)} | {number(row.equal_batch_cell_average_delta)} | {number(row.non_singleton_batch_pseudobulk_delta)} |')
    lines += ['', '单位均为各自汇总方式的log2(CPM+1)差；两种统计量不能比较绝对大小。伪bulk先按批次汇总计数；另一种先对每个细胞归一化再按批次取均值。稀疏目标和大量对照的测序深度不同，log+1会受零值和深度影响，故两种汇总都保留；方向相反时应解释为不稳。HMGCR的SREBP和胆固醇合成程序出现了这种反向，不能将伪bulk列里的下降直接解释为生物学抑制。没有据此计算显著性或宣布通路被激活。', '',
        '细胞周期这一Reactome上层节点在当前快照没有直接基因成员，所以0/0是注释覆盖不足，不是细胞周期没有变化；本轮不临时换成更容易得到结果的程序。旧K60_43签名的50个源基因中有12个身份未解析或有歧义，保持排除并落表，覆盖率仍以原50个为分母，不能缩小分母来提高覆盖。', '',
        '## TARS2：只检查跨细胞背景的程序线索，不改写成LDL或尿酸功能验证', '',
        'TARS2来自原尿酸查询，其旧K60_43响应来自TeloHAEC内皮细胞，不是THP-1或肝细胞。旧结果为原作者程序活动增加0.898，奇偶批次0.732/1.012，属于旧数据内部支持。', '',
        '本轮固定取旧K60_43正载荷最高的50个基因，在肝细胞中计算签名平均表达，作为跨背景探索。它不是重新拟合或原样投影60个cNMF程序，不能把新签名分数与旧0.898直接比较，也不能称为原程序严格复现。', '',
        '| 线索 | 批次伪bulk平均变化 | 逐细胞汇总敏感性 | 解释 |', '|---|---:|---:|---|']
    for row in responses.loc[responses.target.eq('TARS2') & responses.pathway_id.isin(['AUTHOR-K60_43-TOP50-PROXY', 'R-HSA-5368287', 'R-HSA-611105'])].itertuples(index=False):
        a = f'{row.equal_batch_pseudobulk_delta:+.3f}' if pd.notna(row.equal_batch_pseudobulk_delta) else '不可算'
        b = f'{row.equal_batch_cell_average_delta:+.3f}' if pd.notna(row.equal_batch_cell_average_delta) else '不可算'
        lines.append(f'| {names[row.pathway_id]} | {a} | {b} | {"汇总方向相同，仍属探索" if row.summary_methods_same_direction else "汇总方向不一致或覆盖不足"} |')
    lines += ['', 'TARS2的新签名代理均值偏负，与旧内皮细胞原程序增加的方向不同；且两者算法和细胞背景不同。因此没有建立跨细胞背景的同向复现。TARS2旧肝细胞二元摄取筛选未检出变化，另有一项只有连续分数；不能为了连线而改写为阳性。它在当前匹配遗传事实表中没有尿酸支持记录；新肝细胞RNA也没有直接测尿酸代谢、尿酸排泄或临床结局。', '',
        '## 与draft及项目主线的关系', '',
        '本轮保持“表型约束→真实网络模块/路径→关键基因→细胞响应→功能支持”的组织方式：141条卡、104个独立基因及原排名和表型门槛全部保留，只追加公开外部RNA层。原模块表型针对性仍未过关，本轮不能解除它。私有数据入口仍为docs/cardio_cohort_gateway.md。', '',
        '若以最快获得连贯成果为目标，优先保留HMGCR作为脂质主线的校准对象：先确认RNA响应是否在深度汇总和去单细胞批次后同向，再对接旧LDL摄取事实；DHCR24作为已有完整芯片的表达案例。TARS2单列为尿酸分支的跨细胞程序线索。PLTP/LIPG/SORT1/PSRC1继续明确标缺，不能用其他基因替代它们的直接扰动。', '',
        '眼下主要限制是目标细胞和可独立复核的实验重复不足，以及RNA与同条件功能测量未联合取得。换排序模型无法消除这些限制；应先完成现有候选证据表的条件核对和稳定性筛查，再决定保留哪些机制假说。', '',
        '## 可复核文件', '',
        '- target_coverage_summary.csv / batch_eligibility.csv：每个目标的细胞数、批次、纳入和排除。',
        '- program_responses.csv / program_batch_details.csv：9个固定程序/签名的描述性变化和敏感性。',
        '- target_expression_QC.csv：目标自身表达，用于检查是否与抑制方向相符，不替代蛋白/功能验证。',
        '- raw_vs_filtered_coverage.csv：104个候选的原始文件覆盖和二次处理索引差异。',
        '- feature_mapping_audit.csv：原基因名、Ensembl、NCBI身份冲突和未解析项。',
        '- candidate_cards.csv：141条完整卡，原字段不改动。',
        '- mapped_gene_counts.npz及mapped_gene_axis.parquet：处理后的真实计数和基因轴。',
        '- independent_review.json / pytest_receipt.json / completion_manifest.json：实际复核、全测试与封存状态。', '',
        '[官方GEO数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667) · [原始研究DOI](https://doi.org/10.1038/s41588-025-02169-3)。']
    (OUT/'report_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (OUT/'read_first_zh.md').write_text('# 下一步已经推进到真实RNA\n\n'
        f'从官方肝细胞扰动数据提取了14个原有候选的RNA，合计{counts["selected_candidate_cells"]}个目标细胞及{counts["selected_control_cells"]}个对照，覆盖官方保留的9,624个表达基因。'
        '其中HMGCR更贴近脂质主线；TARS2属于尿酸分支，单独检查其程序线索。\n\n'
        '这次补到了实际数值，但目标细胞分散，所有目标均未达到预设的单批目标细胞门槛；因此目前是探索性表达证据，新增严格验证0条、完整机制0条。'
        '已经保留按批次对照、表达深度敏感性及全部旧候选，不能据此声称精度或临床效果提高。\n\n'
        f'[实际结果、比较表与下一步]({(OUT/"report_zh.md").as_posix()})\n', encoding='utf-8')


def finish() -> None:
    completed = verify_record(OUT/'analysis_complete.json')
    implementation = {str(p.resolve()): file_hash(p) for p in CODE}
    if completed['implementation'] != implementation:
        raise ValueError('Code changed after analysis')
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/verify_cardio_hepg2_followup.py')], cwd=ROOT, check=True)
    log = OUT/'pytest_full.log'
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Full pytest failed: '+str(log))
    write_json(OUT/'pytest_receipt.json', {'returncode': 0, 'outputs': {str(log.resolve()): file_hash(log)}, 'implementation': implementation})
    entry = ROOT/'CARDIO_HEPG2_FOLLOWUP_ENTRY.md'
    entry.write_text('# 肝细胞真实RNA跟进已完成\n\n2026-11-06\n\n'
        f'[先读通俗版]({(OUT/"read_first_zh.md").as_posix()}) · [结果和比较表]({(OUT/"report_zh.md").as_posix()})\n\n'
        '原文件覆盖14个已有候选，已提取真实RNA计数、按批次对照并分析。原始文件保留9,624个基因特征；目标细胞稀疏，严格验证和完整机制均新增0条。'
        'HMGCR按脂质主线复核，TARS2按尿酸分支单列；原141条卡保留。\n\n'
        '复核命令：`.venv/python.exe -X utf8 scripts/run_cardio_hepg2_followup.py --verify-only`。\n', encoding='utf-8')
    current = ROOT/'CARDIO_CURRENT_ENTRY.md'
    update = ('2026-11-06 [肝细胞真实RNA跟进完成](D:/projects/phenotype-network-v0/CARDIO_HEPG2_FOLLOWUP_ENTRY.md)：'
        '官方原文件覆盖14个旧候选，已提取真实RNA计数和同批对照；HMGCR/TARS2分性状复核。目标细胞稀疏，严格验证与完整机制均新增0。\n\n')
    content = current.read_text(encoding='utf-8')
    if update not in content:
        current.write_text(content.replace('\n\n', '\n\n'+update, 1), encoding='utf-8')
    protocol = verify_record(OUT/'analysis_protocol.json')
    outputs = {str(p.resolve()): file_hash(p) for folder in [OUT, RAW, PROC] for p in folder.rglob('*')
               if p.is_file() and p.name != 'completion_manifest.json'}
    outputs.update({str(p.resolve()): file_hash(p) for p in CODE+CONFIGS+[entry]})
    write_json(OUT/'completion_manifest.json', {'status': 'complete', 'inputs': protocol['inputs'], 'outputs': outputs,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'new_direct_RNA_candidate_genes': 14,
        'new_complete_mechanisms': 0, 'new_strict_external_replications': 0, 'default_model_replaced': False})
    verify_record(OUT/'completion_manifest.json')
    LOGGER.info('HepG2 followup completed artifacts=%s', len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if (OUT/'completion_manifest.json').exists():
        seal = verify_record(OUT/'completion_manifest.json')
        LOGGER.info('HepG2 followup read_only_verified artifacts=%s', len(seal['outputs']))
        return
    if args.verify_only:
        raise ValueError('Cycle incomplete')
    freeze()
    build()
    if not args.analysis_only:
        finish()


if __name__ == '__main__':
    main()
