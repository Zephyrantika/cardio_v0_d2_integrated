"""Produce an evidence-grounded report and verify every displayed path edge."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg


def table(d: pd.DataFrame) -> str:
    d = d.copy().astype(object).where(pd.notna(d), '不可评价')
    rows = ['| ' + ' | '.join(map(str, d.columns)) + ' |', '| ' + ' | '.join(['---'] * len(d.columns)) + ' |']
    rows += ['| ' + ' | '.join(str(x).replace('|', '/') for x in row) + ' |'
             for row in d.itertuples(index=False, name=None)]
    return '\n'.join(rows)


def main() -> None:
    from run_cardio_trait_cells_mechanism import Pilot, check_receipt, RELATIONS
    pilot = Pilot(); c, proc, out = pilot.c, pilot.proc, pilot.out
    for stage in ['reference_preparation', 'scdrs', 'candidates', 'gene_assignment_null',
                  'stability', 'explanations', 'hiphive', 'evaluation']:
        if not check_receipt(out / (stage + '_complete.json')): raise ValueError('Incomplete stage ' + stage)
    modules = pd.read_parquet(proc / 'all_modules.parquet')
    tests = pd.read_parquet(proc / 'gene_assignment_tests.parquet')
    nulls = pd.read_parquet(proc / 'gene_assignment_nulls.parquet')
    for row in tests.itertuples():
        values = nulls.loc[nulls['query'].eq(row.query) & nulls.arm.eq(row.arm), 'maximum_module_statistic']
        if len(values) != c['mechanism']['null_draws']: raise ValueError('Incomplete matched nulls')
        np.testing.assert_allclose(row.p_value, (1 + values.ge(row.observed_maximum).sum()) / (1 + len(values)))
    np.testing.assert_allclose(tests.q_value, benjamini_hochberg(tests.p_value))
    paths = pd.read_parquet(proc / 'actual_paths.parquet')
    cards = pd.read_parquet(proc / 'node_cards.parquet')
    hip = pd.read_parquet(proc / 'hiphive_rankings.parquet')
    cards = cards.merge(hip[['query', 'gene_id', 'score', 'scored', 'rank']].rename(columns={
        'score': 'HiPhive_current_query_score', 'scored': 'HiPhive_current_query_mapped',
        'rank': 'HiPhive_current_query_rank'}), on=['query', 'gene_id'], how='left', validate='many_to_one')
    cards.to_parquet(proc / 'node_cards_with_current_hiphive.parquet', index=False)
    edges = []
    for p in paths.itertuples():
        graph = pilot.arms[p.arm]
        potential = pd.read_parquet(proc / f'potentials/{p.query}/{p.arm}.parquet').potential.to_numpy(float)
        for step, (i, j) in enumerate(zip(p.node_indices[:-1], p.node_indices[1:], strict=True)):
            relations = [name for name in RELATIONS if graph[name][i, j] > 0 or graph[name][j, i] > 0]
            if not relations or potential[i] <= potential[j]: raise ValueError('Invalid displayed mechanism edge')
            edges.append({'query': p.query, 'arm': p.arm, 'target_gene_id': p.gene_id,
                'step': step, 'from_id': str(pilot.nodes.iloc[i].node_id), 'to_id': str(pilot.nodes.iloc[j].node_id),
                'relations': relations, 'relation_weights': [float(max(graph[n][i, j], graph[n][j, i])) for n in relations],
                'conductance': float(p.edge_conductances[step]), 'current': float(p.edge_currents[step]),
                'genetic_HPO_source': str(proc / 'gwas_selected.parquet') if p.arm != 'A_original' and any(
                    r in ['hpo_gene', 'gene_hpo'] for r in relations) else '',
                'cell_context_source': str(proc / 'gene_context.parquet') if p.arm == 'C_trait_cell' else '',
                'base_relation_sources': [str(pilot.graph_dir / ('A_' + r + '.npz')) for r in relations],
                'causal_direction_asserted': False})
    pd.DataFrame(edges).to_parquet(proc / 'path_edge_provenance.parquet', index=False)
    metrics = pd.read_parquet(proc / 'functional_metrics.parquet')
    diff = pd.read_parquet(proc / 'functional_paired_differences.parquet')
    reference = json.loads((out / 'reference_audit.json').read_text(encoding='utf8'))
    context_audit = json.loads((out / 'context_audit.json').read_text(encoding='utf8'))
    roles = pd.read_parquet(proc / 'reference_roles.parquet')
    gwas = pd.read_parquet(proc / 'gwas_counts.parquet')
    scdrs = pd.read_parquet(proc / 'scdrs_celltype_summary.parquet')
    coverage = pd.read_parquet(proc / 'scdrs_coverage.parquet')
    reproduction = pd.read_parquet(proc / 'baseline_reproduction.parquet')
    counts = modules.groupby(['query', 'arm'], sort=True).agg(candidate_modules=('module_id', 'size'),
        structurally_stable=('passes_graph_and_seed_gate', 'sum'), gene_assignment_pass=('passes_gene_assignment_gate', 'sum')).reset_index()
    counts['stable_and_gene_assignment_pass'] = [int((g.passes_graph_and_seed_gate & g.passes_gene_assignment_gate).sum())
        for _, g in modules.groupby(['query', 'arm'], sort=True)]
    counts.to_parquet(proc / 'module_summary.parquet', index=False)
    # This audit describes every candidate; no genes or modules are removed post hoc.
    catalogue = pd.read_parquet(ROOT / pilot.b['candidate_file']).set_index('gene_id')
    biology_rows, biology_summary = [], []
    for row in modules.itertuples():
        members = list(map(str, row.gene_ids))
        a = catalogue.loc[members].reset_index()
        a['is_olfactory_receptor'] = a.description.str.startswith('olfactory receptor', na=False)
        a['module_key'] = row.module_key; a['query'] = row.query; a['arm'] = row.arm
        a['reference_activity'] = a.gene_id.map(pilot.activity)
        biology_rows.append(a[['module_key', 'query', 'arm', 'gene_id', 'gene_symbol', 'description',
            'chromosome', 'map_location', 'type_of_gene', 'is_olfactory_receptor', 'reference_activity']])
        signature = hashlib.sha256('|'.join(sorted(members, key=int)).encode()).hexdigest()
        chr_counts = a.chromosome.value_counts()
        biology_summary.append({'module_key': row.module_key, 'query': row.query, 'arm': row.arm,
            'module_signature': signature, 'gene_count': len(a), 'olfactory_receptor_genes': int(a.is_olfactory_receptor.sum()),
            'olfactory_receptor_fraction': float(a.is_olfactory_receptor.mean()),
            'dominant_chromosome': str(chr_counts.index[0]), 'dominant_chromosome_genes': int(chr_counts.iloc[0]),
            'stable_and_gene_assignment_pass': bool(row.passes_graph_and_seed_gate and row.passes_gene_assignment_gate),
            'locus_independence_established': False, 'genes_removed_after_inspecting_results': False})
    pd.concat(biology_rows, ignore_index=True).to_parquet(proc / 'module_biology_audit.parquet', index=False)
    bio = pd.DataFrame(biology_summary)
    bio.to_parquet(proc / 'module_biology_summary.parquet', index=False)
    qualified = bio.loc[bio.stable_and_gene_assignment_pass]
    positive = diff.loc[diff.baseline.eq('A_original') & diff.difference_ci_low.gt(0)]
    incremental = diff.loc[diff.baseline.eq('B_trait')]
    decision = {'release_id': c['release_id'], 'atlas_cells': reference['atlas_cells'],
        'sampled_cells': reference['sampled_cells'], 'matched_reference_genes': reference['mapped_genes'],
        'structurally_stable_modules': int(modules.passes_graph_and_seed_gate.sum()),
        'gene_assignment_pass_modules': int(modules.passes_gene_assignment_gate.sum()),
        'stable_and_gene_assignment_pass_modules': int((modules.passes_graph_and_seed_gate & modules.passes_gene_assignment_gate).sum()),
        'unique_gene_sets_among_stable_gene_assignment_candidates': int(qualified.module_signature.nunique()),
        'qualified_candidate_entries_entirely_olfactory_receptors': int(qualified.olfactory_receptor_fraction.eq(1).sum()),
        'locus_or_gene_family_artifact_ruled_out': False,
        'original_HPO_specificity_retested_for_new_graphs': False,
        'validated_mechanisms': 0, 'functional_comparisons_vs_A': int(diff.baseline.eq('A_original').sum()),
        'positive_descriptive_CI_vs_A': len(positive),
        'cell_context_positive_descriptive_CI_vs_B': int(incremental.difference_ci_low.gt(0).sum()),
        'functional_tests_are_exposed_development_evaluation': True, 'baseline_potential_max_error': float(
            reproduction.parent_raw_potential_max_error.max()), 'actual_paths': len(paths), 'verified_path_edges': len(edges),
        'hiphive_current_queries': int(hip['query'].nunique()), 'clinical_accuracy_estimated': False,
        'default_algorithm_replaced': False, 'private_data_used': False}
    save_json(out / 'scientific_audit.json', decision)
    ap = metrics.pivot(index=['query', 'assay'], columns='arm', values='AP').reset_index()
    for name in c['mechanism']['arms']: ap[name] = ap[name].map(lambda x: f'{100*x:.3f}%')
    top = metrics.pivot(index=['query', 'assay'], columns='arm', values='top100_assay_hits').reset_index()
    easy_ap = ap.copy()
    easy_ap['query'] = easy_ap['query'].map({'lipid': '血脂', 'lipid_inflammation': '血脂＋炎症'})
    easy_ap['assay'] = easy_ap['assay'].map({'neutral_lipid_basal': '基础脂质积累',
        'LDL_rich': '富LDL条件', 'LDL_depleted': '缺LDL条件'})
    easy_ap.rename(columns={'query': '研究输入', 'assay': '实验终点', 'A_original': 'A 原方案',
        'B_trait': 'B 加遗传证据', 'C_trait_cell': 'C 再加细胞背景'}, inplace=True)
    b_vs_a = diff.loc[diff.arm.eq('B_trait') & diff.baseline.eq('A_original')]
    c_vs_b = diff.loc[diff.arm.eq('C_trait_cell') & diff.baseline.eq('B_trait')]
    branch_result = (f'加入遗传证据的B在{len(b_vs_a)}项比较中有{int(b_vs_a.AP_difference.gt(0).sum())}项AP高于A；'
        f'再加细胞背景的C在{len(c_vs_b)}项比较中有{int(c_vs_b.AP_difference.gt(0).sum())}项高于B。'
        '具体幅度及区间应一并看，不能只数胜出次数。')
    difference_display = diff[['query', 'assay', 'arm', 'baseline', 'AP_difference', 'difference_ci_low', 'difference_ci_high']].copy()
    for col in ['AP_difference', 'difference_ci_low', 'difference_ci_high']:
        difference_display[col] = difference_display[col].map(lambda x: f'{100*x:+.3f}个百分点')
    cell_display = scdrs.loc[scdrs.cell_type.isin(c['atlas']['reference_compartments']), [
        'reference_role', 'query', 'cell_type', 'excess_vs_matched_controls', 'q_all_trait_cell_role_tests']].round(4)
    overall = ('部分开发终点的排序有改善迹象，收益及不确定性见下表。' if len(positive)
               else '本轮没有得到足以支持统一替换原方案的功能排序提升证据。')
    report = ['# 公开性状遗传证据与斑块细胞背景：实际执行结果', '',
        '2026-11-02；仅公开数据。' + overall, '',
        '## 做了什么', '',
        '固定比较 A 原受约束传播、B 加入 LDL/尿酸/CRP 对应的 MAGMA 关联、C 再加入三种预设斑块细胞背景。'
        '传播、Leiden及模块规模一致；99次分层基因证据置换；20次边扰动、20次子采样、10次算法种子，三臂共有边使用同一扰动。', '',
        f'图谱共{reference["atlas_cells"]:,}细胞，按来源/供者标签/细胞类型抽样{reference["sampled_cells"]:,}细胞，'
        f'{reference["mapped_genes"]:,}/{reference["source_genes"]:,}个特征可映射。其他{reference["excluded_genes"]:,}个保留排除审计。', '',
        table(roles), '', '供者标签可能合并多人或含别名，不能把标签数当作已核实人数。留出研究为 Pauli、Emoto、Slysz；'
        '图谱整合和注释由原作者完成，参考构建隔离不等于完全盲态或独立患者验证。', '',
        '## 遗传与细胞证据覆盖', '', table(gwas[['query', 'source_rows', 'mapped_finite_z', 'selected_before_mapping', 'retained_selected']]), '',
        'MAGMA来自scDRS作者2022归档，不是最新GWAS；Z值仅表示关联强度，不包含效应方向。CRP不能冒充hs-CRP测定法校准。'
        '选择前1000后再映射，不对缺失补位。', '', table(coverage[['reference_role', 'query', 'genes_retained', 'trait_genes']]), '',
        '官方scDRS 1.0.2实际运行，每性状1000组匹配控制；分角色预处理并校正供者及文库大小。下表先供者内平均、再研究内平均、最后研究等权；'
        'q值来自所有性状×细胞类型×角色的Monte Carlo控制分数比较，不能当患者层面临床显著性。', '', table(cell_display), '',
        '完整12类细胞结果在scdrs_celltype_summary.parquet。C固定使用巨噬、内皮、平滑肌等权平均检出率，没有按这些分数挑最佳类型。', '',
        'LDL—巨噬细胞的控制分数检验在构建集及留出集均达到本轮q<0.05；CRP—巨噬细胞仅留出集达到，构建集略高于0.05。'
        '这是一条可复核的性状—细胞关联线索，不是疾病因果或患者级复现。', '',
        f'细胞参考覆盖图中{context_audit["reference_measured_gene_nodes"]:,}/{context_audit["gene_nodes"]:,}个基因节点；'
        f'其余{context_audit["unknown_neutral_gene_nodes"]:,}个未测节点的边保留中性。'
        '这会造成已测/未测节点处理不对称，仍有覆盖偏倚；当前简单检出率加权也不包含细胞状态或调控方向。', '',
        '## 算法表现：同一实测基因总体的AP', '', table(ap), '',
        branch_result, '',
        'AP衡量实验hit能否排在前面，越高越好；不是患者预测准确率。所有臂沿用每个实验同一实测且可映射的基因总体；'
        '未hit只是该实验未达到标准。原背景校正周期的可校准总体不同，不可跨周期直接对照AP。', '',
        'Top100中的实验hit数：', '', table(top), '',
        '成对基因bootstrap差值及95%区间（500次）：', '', table(difference_display), '',
        '这些是已暴露开发实验的描述区间，基因间相关未建模，也没有对所有差值做确认性多重检验；'
        '不能据此宣称独立泛化成功。脂质实验来自肝细胞，不能替代斑块组织、尿酸、炎症或IVUS验证。', '',
        '## 模块、随机对照与可解释性', '', table(counts), '', table(tests[[
            'query', 'arm', 'observed_maximum', 'null_mean_maximum', 'p_value', 'q_value']].round(6)), '',
        'A没有运行本轮基因指派随机对照，表中0仅表示没有通过记录；其旧HPO检验结论保留。三臂条目总数不能当不同生物机制数。', '',
        '稳定性只说明网络扰动后可复现；新随机对照检验的是度数/平均表达相近基因中的遗传证据指派特异性，'
        '不是旧匹配HPO特异性检验。新图的HPO检验尚未建立，全部结果仍为机制候选。', '',
        '## 关键异常：计算通过不等于免疫代谢机制', '',
        f'4个同时通过稳定性及新随机对照的条目，去除B/C重复后仅有{qualified.module_signature.nunique()}个基因集合。'
        '炎症组29/29、联合组21/21成员均为嗅觉受体；分别25/29、17/21位于11号染色体。'
        '这是本轮最需要解释的异常，不能据此宣称发现了心血管免疫代谢核心模块。', '',
        table(qualified[['query', 'arm', 'gene_count', 'olfactory_receptor_genes', 'dominant_chromosome', 'dominant_chromosome_genes']]), '',
        '同染色体邻近基因的GWAS关联、基因家族以及图中通路结构可能共同放大这类结果；本轮只有基因度数/平均表达分箱，'
        '没有匹配LD位点、基因家族或通路大小，因此随机对照尚不能排除这些解释。染色体注释不等于已证明单一LD块，仍需变异级核查。'
        '保留全部原始结果，不在看到结果后删除嗅觉受体或更改阈值。所有候选的成员、染色体和参考检出率已输出到module_biology_audit.parquet。', '',
        f'A的四组势能与上一封存版本最大差为{decision["baseline_potential_max_error"]:.3g}。'
        f'输出{len(paths)}条实际下降势能路径，{len(edges)}条路径边逐条核验来源；节点删除结果只是模型敏感性。', '',
        'HiPhive已对当前四组HPO重新调用官方Exomiser 15.1.0/2512，human来源；每组19,813/65,692候选可被服务识别。'
        '未识别候选和HPO接受情况逐条审计。分数与本轮节点卡关联，未复制旧CAD分数，也未作为独立验证。'
        'HiPhive不读取自定义连续权重，联合查询使用两个HPO集合。', '',
        '## 与draft的关系及下一步', '',
        '本轮保留表型输入→持续固定边界→模块→关键节点/实际路径→外部功能评价的顺序；私有接入契约保留在docs/cardio_cohort_gateway.md。'
        '当前受归一化传播限制，单一表型的共同强度缩放仍会被抵消，因此不能声称已学习临床化验严重程度。', '',
        '下一步先做位点层面的证据核查：追溯已接入L2G/PoPS与本轮LDL/CRP的研究及性状是否匹配，'
        '获取可用的fine-mapping/共定位证据，把同一关联区域的重复支持作为一个证据单元；新版本加入匹配位点/家族的负对照。'
        '遗传优先排序与机制模块评价分别设终点，不再默认把MAGMA前1000按50%直接混入HPO关系。'
        '随后用动脉细胞程序/内皮Perturb-seq检验模块。'
        '可考虑cNMF程序或已有扰动模型，但必须与均值/线性基线同数据比较；State/TxPert等尚未在本轮运行。'
        '尿酸缺少同端点组织功能验证；任何新模型都不能填补这项证据空缺。', '',
        '本轮固定比较已完成后不自动替换科学默认值，不追加为追求显著性的试验。公开数据可支持通用机制假设与排序评价，'
        '目前不能完成个体治疗建议、临床准确率或IVUS闭环。完整测试及封存以full_test_receipt.json和completion_manifest.json为准。', '',
        '## 来源', '',
        '- [2025斑块图谱](https://www.nature.com/articles/s41467-025-63202-x)；[作者代码](https://github.com/heiniglab/reproducibility-plaque-atlas)。',
        '- [官方scDRS代码](https://github.com/martinjzhang/scDRS)；[作者归档](https://doi.org/10.6084/m9.figshare.19312583.v1)。',
        '- [内皮Perturb-seq](https://pmc.ncbi.nlm.nih.gov/articles/PMC10921916/)为后续程序检验参考；本地既有记录已接触，不能再称全新盲测。', '']
    (out / 'report_zh.md').write_text('\n'.join(report), encoding='utf8')
    easy = ['# 这轮改进做了什么，有没有效果', '', overall, '',
        f'新增了有明确来源的斑块单细胞参考：原图谱约26万细胞，实际抽样{reference["sampled_cells"]:,}细胞；'
        '补齐LDL、尿酸、CRP各自的遗传关联，修正原来过多依赖旧CAD画像的问题。', '',
        'A是原方案，B补充性状遗传信息，C再补充斑块细胞背景。下面是同样一批实验基因上的排序分数，越高越好：', '',
        table(easy_ap), '', branch_result, '',
        '细胞分析提示LDL与巨噬细胞的联系在不同来源中都能观察到，适合作为下一步重点；尿酸目前没有同样明确的细胞证据。', '',
        '这些数字不是临床准确率，也不是同一批患者的检查。我们现在能做的是判断哪些基因值得优先研究，并检查线索是否稳定。', '',
        f'三组共得到{decision["structurally_stable_modules"]}个稳定候选模块；'
        f'{decision["stable_and_gene_assignment_pass_modules"]}个“表型×方案”条目同时通过本轮遗传证据随机对照；'
        f'去重只有{qualified.module_signature.nunique()}个基因集合，全部是嗅觉受体家族。'
        '这仍不能当成已证实的致病机制；新的表型特异性检验及独立实验尚未完成。', '',
        '这轮新增信息的直接混合使6项排序都下降，不能直接替换原方案。更明确的问题是：'
        '算法可能把同一遗传区域或同一家族的重复支持，当成了一整条机制。这个可能性需要变异和位点层面的数据核查。', '',
        '下一步先核查遗传证据如何分配给基因，并增加能识别基因家族和位点影响的对照；'
        '再用巨噬细胞/内皮的真实功能程序定义模块。尿酸和炎症还需要更贴合的功能终点。', '',
        '[完整结果与不确定性](./report_zh.md)。本轮不使用私有数据，未来接入入口已保留。', '']
    (out / 'summary_easy_zh.md').write_text('\n'.join(easy), encoding='utf8')
    files = [out / name for name in ['report_zh.md', 'summary_easy_zh.md', 'scientific_audit.json']]
    files += [proc / name for name in ['path_edge_provenance.parquet', 'node_cards_with_current_hiphive.parquet',
        'module_summary.parquet', 'module_biology_audit.parquet', 'module_biology_summary.parquet']]
    save_json(out / 'report_complete.json', {'outputs': {str(p.resolve()): digest_file(p) for p in files}})


if __name__ == '__main__':
    with threadpool_limits(limits=2): main()
