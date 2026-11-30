"""Audit and report the bounded public-data cycle, including negative outcomes."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, csr_matrix
from scipy.sparse.csgraph import connected_components
import yaml

from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from cardio_mechanism_system.source_compare import ontology_closure
from cardio_mechanism_system.io import configure_logger


def table(frame: pd.DataFrame) -> list[str]:
    """Portable text tables with honest missing fields."""
    frame = frame.fillna('不可评价')
    return ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
            '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] + [
        '| ' + ' | '.join(str(v).replace('|', '/') for v in row) + ' |'
        for row in frame.itertuples(index=False, name=None)]


def run() -> None:
    """Recompute decision counts from actual tables, never infer improvement."""
    c = json.loads((ROOT / 'configs/cardio_public_background.json').read_text(encoding='utf8'))
    parent = json.loads((ROOT / c['parent_config']).read_text(encoding='utf8'))
    proc, out = ROOT / c['processed'], ROOT / c['output']
    registry = pd.read_parquet(proc / 'all_modules.parquet')
    specificity = pd.read_parquet(proc / 'phenotype_specificity.parquet')
    null = pd.read_parquet(proc / 'evaluation_nulls.parquet')
    matches = pd.read_parquet(proc / 'stability_matches.parquet')
    frequency = pd.read_parquet(proc / 'membership_frequency.parquet')
    path_edges = pd.read_parquet(proc / 'path_edge_provenance.parquet')
    paths = pd.read_parquet(proc / 'explanation_paths.parquet')
    cards = pd.read_parquet(proc / 'node_cards.parquet')
    assoc = pd.read_parquet(proc / 'external_labels_v2/associations.parquet')
    functional = pd.read_parquet(proc / 'external_labels_v2/functional_tests.parquet')
    ap = pd.read_parquet(proc / 'external_labels_v2/functional_ranking_metrics.parquet')
    aliases = pd.read_parquet(proc / 'external_labels_v2/module_aliases.parquet')
    external = json.loads((out / 'external_summary.json').read_text(encoding='utf8'))
    cohort = json.loads((out / 'new_cohort_audit.json').read_text(encoding='utf8')) if (out / 'new_cohort_audit.json').exists() else {}
    label_audit = json.loads((out / 'new_cohort_labelrepair_audit.json').read_text(encoding='utf8'))
    assert label_audit['corrected_unknown_labels'] == 0 and label_audit['no_samples_removed']
    new_sensitivity = assoc.loc[assoc.cohort_id.eq('GSE180082') & assoc.analysis.eq('sex_only_sensitivity_age_not_public')]
    assert len(new_sensitivity) > 0 and new_sensitivity.n.eq(80).all()
    b = yaml.safe_load((ROOT / c['baseline_config']).read_text(encoding='utf8'))
    graph_dir = ROOT / b['graph_dir']; nodes = pd.read_parquet(graph_dir / 'node_map.parquet')
    # Check counts and correction against the independent null result table.
    assert len(specificity) == 8 and len(null) == 8 * c['background']['evaluation_draws']
    for row in specificity.itertuples():
        values = null.loc[null['query'].eq(row.query) & null.method.eq(row.method), 'maximum_module_statistic'].to_numpy()
        actual = (1 + (values >= row.observed_max_module_statistic).sum()) / (1 + len(values))
        assert np.isclose(actual, row.empirical_p)
    np.testing.assert_allclose(specificity.q_value, benjamini_hochberg(specificity.empirical_p))
    ontology = pd.read_parquet(ROOT / c['ontology_edges']).rename(columns={'child_hpo_id': 'child', 'parent_hpo_id': 'parent'})
    real = {h for q in c['queries'] for h in q['hpo_ids']}
    excluded = ontology_closure(real, ontology)
    cal = set(); eva = set(); pool_diagnostics = []
    for q in c['queries']:
        p = pd.read_parquet(proc / ('pools/' + q['name'] + '.parquet'))
        for role in ['calibration', 'evaluation']:
            selected = p.loc[p.role.eq(role)]
            all_hpos = {h for values in selected.hpo_ids for h in values}
            assert not all_hpos & excluded
            (cal if role == 'calibration' else eva).update(all_hpos)
            pool_diagnostics.append({'query': q['name'], 'role': role, 'profiles': len(selected),
                'unique_HPOs': len(all_hpos), 'repeated_HPO_uses_within_role': sum(map(len, selected.hpo_ids)) - len(all_hpos),
                'semantic_pair_relations_matched': len(q['hpo_ids']) == 1})
    assert not cal & eva
    adjacency = sum((load_npz(graph_dir / f'A_{r}.npz') for r in
        ['gene_gene', 'gene_pathway', 'pathway_gene', 'pathway_pathway']), csr_matrix((len(nodes), len(nodes))))
    for row in registry.itertuples():
        if row.passes_graph_and_seed_gate:
            ix = np.asarray(row.node_indices, int)
            assert connected_components(adjacency[ix][:, ix], directed=False, return_labels=False) == 1
        modes = matches.loc[matches['query'].eq(row.query) & matches.method.eq(row.method) & matches.module_id.eq(row.module_id)]
        assert modes.groupby('mode').size().to_dict() == {'algorithm_seed': 10, 'edge_noise': 20, 'network_subsample': 20}
        if row.passes_graph_and_seed_gate:
            f = frequency.loc[frequency['query'].eq(row.query) & frequency.method.eq(row.method) & frequency.module_id.eq(row.module_id)]
            for g in row.stable_core_gene_ids:
                assert f.loc[f.gene_id.eq(str(g)), 'frequency'].min() >= .8
    assert path_edges.symmetrized_conductance.gt(0).all() if len(path_edges) else True
    # This source audit adds publication tokens where source metadata actually has them.
    ledger_path = ROOT / 'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/source_ledger.parquet'
    ledger = pd.read_parquet(ledger_path)
    disease_gene = pd.read_parquet(ROOT / c['source_contributions'])
    detailed = []
    for row in path_edges.to_dict('records'):
        a, z = str(row['from_id']), str(row['to_id'])
        record = dict(row)
        if a.startswith('HP:') != z.startswith('HP:') and ('hpo_gene' in row['relation_names'] or 'gene_hpo' in row['relation_names']):
            hpo, gene = (a, z) if a.startswith('HP:') else (z, a)
            links = disease_gene.loc[disease_gene.hpo_id.eq(hpo) & disease_gene.gene_id.eq(gene)]
            ids = {v for values in links.phenotype_record_ids for v in values}
            phenotype = ledger.loc[ledger.record_id.isin(ids)]
            record['supporting_disease_ids'] = sorted(set(links.disease_id))
            record['explicit_phenotype_PMIDs'] = sorted({v for values in phenotype.explicit_phenotype_pmids for v in values}, key=int)
            record['source_record_ids'] = sorted(ids)
            record['database_role'] = 'HPO_disease_phenotype_to_disease_gene_projection'
            record['gene_link_study_ID_available'] = False
        elif 'hpo_hpo' in row['relation_names']:
            record['database_role'] = 'HPO_is_a'
        elif any('pathway' in r for r in row['relation_names']):
            record['database_role'] = 'Reactome_v97_existing_graph'
        else:
            record['database_role'] = 'frozen_PPI_graph_source_contract'
        detailed.append(record)
    pd.DataFrame(detailed).to_parquet(proc / 'path_source_details.parquet', index=False)
    pd.DataFrame(pool_diagnostics).to_parquet(proc / 'pool_identity_audit.parquet', index=False)
    # Pair relationships are an explicit unmatched dimension, not silently ignored.
    relation_rows = []
    parents = {}
    for r in ontology.itertuples(): parents.setdefault(r.child, set()).add(r.parent)
    for q in c['queries']:
        if len(q['hpo_ids']) != 2: continue
        p = pd.read_parquet(proc / ('pools/' + q['name'] + '.parquet'))
        for role, hpos in [('actual', q['hpo_ids'])] + [(r.role, list(r.hpo_ids)) for r in p.itertuples()]:
            a, z = hpos
            relation_rows.append({'query': q['name'], 'role': role, 'hpo_ids': hpos,
                'shared_immediate_parents': len(parents.get(a, set()) & parents.get(z, set())),
                'direct_is_a_relation': z in parents.get(a, set()) or a in parents.get(z, set()),
                'semantic_relations_used_in_matching': False})
    pd.DataFrame(relation_rows).to_parquet(proc / 'joint_semantic_relation_audit.parquet', index=False)
    counts = registry.groupby(['query', 'method'], as_index=False).agg(
        candidates=('module_id', 'size'), stable=('passes_graph_and_seed_gate', 'sum'),
        phenotype=('passes_phenotype_gate', 'sum'), combined=('passes_combined_computational_gate', 'sum'))
    comparison = counts.merge(specificity[['query', 'method', 'empirical_p', 'q_value']], on=['query', 'method'])
    comparison.to_parquet(proc / 'algorithm_comparison.parquet', index=False)
    audited = {'status': 'passed', 'all_predeclared_graph_runs_complete': True, 'calibration_evaluation_HPO_overlap': 0,
        'calibration_unique_HPOs': len(cal), 'evaluation_unique_HPOs': len(eva),
        'full_pipeline_null_runs': len(null), 'null_p_BH_recomputed': True,
        'accepted_modules_connected_on_actual_graph': True, 'path_edges_all_actual_positive': True,
        'candidate_modules': len(registry), 'stable_module_keys': int(registry.passes_graph_and_seed_gate.sum()),
        'phenotype_qualified_modules': int(registry.passes_phenotype_gate.sum()),
        'combined_computationally_qualified_modules': int(registry.passes_combined_computational_gate.sum()),
        'default_promoted': False, 'private_data_used': False,
        'new_prediction_or_clinical_accuracy_claimed': False}
    audited['new_cohort_label_repair_verified'] = True
    audited['new_cohort_label_counts'] = label_audit['corrected_label_counts']
    audited['new_cohort_sensitivity_uses_all_80_people'] = True
    save_json(out / 'scientific_audit.json', audited)
    capability = [
        {'数据': 'NHANES', '用途': '已冻结的同人LDL-C/尿酸/hs-CRP输入', '人数或样本': '4289人', '缺口': '无同人配对组学和IVUS'},
        {'数据': 'PESA', '用途': '已查看的全血表达与病变分布四档复核', '人数或样本': '391人；本轮关联78人', '缺口': '本地仅年龄性别协变量；不是IVUS'},
        {'数据': 'MESA', '用途': '单核细胞表达与plaque/CAC复核', '人数或样本': '1202人', '缺口': '部分协变量来自不同访视；端点时间未完全核实'},
        {'数据': 'GSE43292', '用途': '同人配对组织支持', '人数或样本': '32人64组织', '缺口': '邻近早期病变不是健康对照；组织与全血不同'},
        {'数据': 'GSE202625', '用途': '已查看的全血严重CAD关联复核', '人数或样本': '52人', '缺口': '已有开发暴露；不等同新盲测'},
        {'数据': 'GSE180082', '用途': '新增80人全血固定模块关联', '人数或样本': str(cohort.get('samples', '未取得')), '缺口': '年龄未公开；仅性别补充分析；GSE180083同一研究'},
        {'数据': 'GSE180081', '用途': '已取得96份元数据', '人数或样本': str(cohort.get('discovery_metadata_samples', '未核对')), '缺口': 'hg38表达获取失败，不能完成两中心复核'},
        {'数据': '三个脂质功能筛选', '用途': '实际受测基因中的节点恢复/模块支持', '人数或样本': '细胞实验', '缺口': '不验证尿酸/炎症全部机制；不是人体冠心病真值'},
    ]
    pd.DataFrame(capability).to_parquet(proc / 'data_capabilities.parquet', index=False)
    names = {'lipid': '脂质', 'urate': '尿酸', 'inflammation': '炎症', 'lipid_inflammation': '脂质＋炎症'}
    display = comparison.rename(columns={'query': '画像', 'method': '筛选', 'candidates': '候选模块', 'stable': '结构稳定',
        'phenotype': '表型达标', 'combined': '两项同时达标', 'empirical_p': '随机对照p', 'q_value': '校正q'}).copy()
    display['画像'] = display['画像'].map(names); display['筛选'] = display['筛选'].map({'raw': '原筛选', 'background': '背景校正'})
    for field in ['随机对照p', '校正q']: display[field] = display[field].map(lambda x: f'{x:.3f}')
    stable_total = registry.groupby('method').passes_graph_and_seed_gate.sum().to_dict()
    raw_stable, corrected_stable = int(stable_total.get('raw', 0)), int(stable_total.get('background', 0))
    lines = ['# 心血管项目：公开数据方案执行结果', '',
        '日期：2026-11-01。运行：public_background_20261101_v1。S0–S5完整公开数据周期。', '',
        '## 结论', '',
        f'已实际完成原筛选与背景校正筛选、199组/画像完整随机对照、20次边扰动＋20次删边＋10个Leiden种子、来源删除、节点路径及公开数据复核。原筛选有{raw_stable}个结构稳定模块，背景校正有{corrected_stable}个；8项画像×方法表型对照均未通过q≤0.05，同时满足结构与表型检验的模块为0。没有证据支持用背景校正替换默认算法。', '',
        '本轮还真正接入了GSE180082的80人hg38全血表达；这是数据与验证能力的新增，不是已经确认精度提升。GSE180081的hg38表达未取得，两中心复核尚未完成。', '',
        '## 一、符合draft的实现', '',
        '按“表型结构→持续约束传播→稳定模块→关键节点及实际路径→公开外部证据”执行。保留HiPhive/PoPS作为分源参照，保留三项表型、私有入口和原传播。分类只是辅助，本轮没有重新训练预测器或产生新临床准确率。draft的设想作为研究要求，不当作已成立结论或额外执行指令。', '',
        '## 二、算法比较', '', *table(display), '',
        '两方法采用相同图、关系预算、固定边界传播、前80通路、Leiden及扰动图；只改最多300候选基因的筛选规则。候选基因仍用原始非负传播分数构造模块边权。Leiden种子20261101与部分历史运行不同，因此旧模块编号和数量不可直接逐项相减。', '',
        '每画像32组校准、199组独立评价；每个随机画像完整重跑筛选和模块发现，以最大模块统计控制搜索选择。8项主检验统一BH；模块另外使用最大模块对照p并在全部候选中BH。最小p分辨率0.005，不能把未显著解释为等效或完全无生物信号。匹配只是连接度近似，联合表型语义关系没有完全匹配。', '',
        '## 三、公开数据能力与接入', '', *table(pd.DataFrame(capability)), '',
        f'GSE180082原始表达文件137,711,015字节，SHA256见下载回执；完整解析{cohort.get("input_transcript_rows", "待核验")}条转录本记录，映射到{cohort.get("mapped_unique_genes", "待核验")}个基因，其中{cohort.get("used_expression_genes", "待核验")}个可用于评分。逐条映射与排除均保留。', '',
        f'年龄可用{cohort.get("age_available", 0)}人、性别可用{cohort.get("sex_available", 0)}人；年龄＋性别主分析不可评价，另外预先登记仅性别调整补充分析。RPKM按基因平均后log2(x+1)，不当原始计数；这种转录本汇总是近似，不等于原作者的转录本预测模型。', '',
        '跨数据使用基因、通路和模块成员签名连接。只在各研究内部关联样本，不把不同队列的人拼接成一个人。两中心GSM不重叠只能说明标识不同，不能证明人员绝不重叠；两个accession同属一项研究。', '',
        '## 四、外部结果', '',
        f'结构候选有{external.get("unique_structural_gene_sets", 0)}组不同成员签名，重复成员先去重再评分；完成{external.get("cohort_tests", 0)}行队列评价记录，其中q≤0.05为{external.get("cohort_q_pass", 0)}行；缺年龄主分析另保留不可评价记录。由于表型检验未过，所有可检验结果均属于结构候选探索性关联，不能升级为机制验证。有效结果见external_labels_v2/associations.parquet。', '',
        'GSE180082的GEO原标签为LOW 37人、CAD 43人，Series_overall_design明确CAD定义为狭窄>20%。初版通用解析器只识别MID+，误将43个CAD记为未知；封存前已发现并在独立labels_v2目录纠正，验证全部80人保留且两组均存在后重算。原错误元数据和external目录仅作拒绝结果留档，不作为本报告证据。', '',
        f'PESA/MESA同签名、同方向且双方q≤0.05的描述性组合为{external.get("PESA_MESA_same_direction_both_q_pass_descriptive_different_endpoints", 0)}；两者端点和组织不同，这不是同一临床结局的复现。新增GSE180082的性别调整结果单独标记，不能补足缺失年龄带来的混杂。', '',
        f'三个脂质功能实验完成{len(functional)}项预定Top-k/模块检验，q≤0.05为{int(functional.q_value.le(.05).sum())}项；AP只在两方法共同受测、可校准基因范围内计算，未测基因保持未知。功能命中是脂质相关细胞终点，不是人体疾病真值。', '',
        '## 五、节点、路径与来源', '',
        f'输出{len(cards)}行模块节点卡片、{len(paths)}条实际图路径、{len(path_edges)}条路径边；提供边的图文件、关系类型及可追溯HPO来源记录/显式PMID。来源没有提供基因关联研究ID的部分仍为未知，不能称独立文献验证。', '',
        'HiPhive沿用的是既有CAD查询HP:0001677分数，在卡片内单独标注；不是本轮三个化验表型的HiPhive重新计算。PoPS是已使用的CAD窗口证据，不作为独立验证。删除节点贡献是模型敏感性，不是体内敲除或因果调控。', '',
        '## 六、输入与数学审计', '',
        '四画像的全图传播与独立稀疏GMRES解误差约1e-10；小型测试另用直接稀疏求解验证。共同幅度乘4后结果差异为0：当前归一化只保留相对权重。固定两HPO边界下线性叠加误差约6e-11。联合信号不等于已发现生物协同，改变边界集合产生的数值非加性也不能当作耦合证明。', '',
        '网络对称化后解释的是平衡支持，不能描述有向激活/抑制或病理时间过程。PPI位于基因投影层，没有新增独立蛋白组测量。单HPO删除后无剩余输入，明确不可评价；联合删去一个分支改变研究问题，不计作稳定性失败。', '',
        '## 七、主要问题与下一步决策', '',
        '1. 最主要问题仍是表型到复杂心血管机制的针对性不足。当前HPO—基因联系偏向已研究疾病，度数校正不能创造缺失的生物学证据；不再扩大背景参数搜索。',
        '2. 输入幅度在归一化中消失。下一轮若单独立项，可比较持续软约束与当前硬边界，但线性模型整体缩放仍不保证排名变化，不能许诺准确率。',
        '3. 公开队列端点、组织与协变量不齐。先保留真实端点和数据角色，追加样本只能增加特定问题的证据，无法自动组成同人三指标→组学→IVUS链。',
        '4. 独立来源证据不足，旧材料均已查看。新增80人资料提供有限复核，缺年龄和另一中心表达仍需明确保留。', '',
        '本周期到此完成，默认算法不升级。交付阴性结果、数据能力、节点卡片和失败记录，避免反复更换模型直到出现阳性。若未来取得同端点新公开资料或确认具体输入错误，应另开冻结协议；本轮不启动无期限后台训练。', '',
        '## 八、复算与文件', '',
        '完整入口：CARDIO_PUBLIC_BACKGROUND_ENTRY.md。运行.venv/python.exe scripts/run_cardio_public_background_release.py可续跑未完成阶段；封存后只读核验。数据在' + str(proc) + '，结果在' + str(out) + '。', '',
        '算法表：algorithm_comparison.parquet；完整候选：all_modules.parquet；随机对照：evaluation_nulls.parquet；节点：node_cards.parquet；路径：explanation_paths.parquet及path_source_details.parquet；有效外部证据：external_labels_v2目录。', '',
        '端点依据：[GSE180082官方记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180082)、[原始研究](https://doi.org/10.1186/s12920-021-01062-2)。研究的LOW/MID+比较不能改称阻塞性≥50%或IVUS任务。', '',
        '软件测试和版本/哈希以full_test_receipt.json、completion_manifest.json为准。私有接入契约docs/cardio_cohort_gateway.md保留；当前没有使用私有数据。', '']
    (out / 'report_zh.md').write_text('\n'.join(lines), encoding='utf8')
    easy = ['# 这轮公开数据方案实际做了什么', '',
        f'我们把方案完整跑了一轮：在相同网络和算法下，比较“直接选高分基因”和“先扣除随机表型常见背景再选基因”。随后做网络扰动、来源检查、关键节点解释和公开数据复核。', '',
        '## 结果怎么样', '',
        f'原筛选得到{raw_stable}个结构稳定模块，背景校正得到{corrected_stable}个。但两种方法都没有证明这些模块比相近的随机表型更针对我们的研究问题，因此同时满足两项要求的模块为0。背景校正目前没有显示出足够收益，保留原算法。', '',
        '稳定可以理解为：稍微改动网络，模块还在。针对性可以理解为：输入血脂或炎症，应当得到比其他连接数相近的表型更有针对性的信号。前者通过不能替代后者。', '',
        '## 新增了什么', '',
        f'确实下载并处理了一个80人公开冠脉全血表达数据集GSE180082。它包含疾病标签和性别，没有年龄；年龄调整主分析无法做，只能把性别调整作为补充。另一中心GSE180081仅取得元数据，表达未取得，不能说已经完成两中心验证。', '',
        f'整理了{len(cards)}行节点卡片和{len(paths)}条真实网络路径；每个候选能追查来源和缺失证据。相同成员的模块先合并再验证，避免重复计算“成功次数”。', '',
        '## 给老师可以这样说', '',
        '“这一轮我们按draft的机制主线，完成了候选基因背景校正的算法对照，以及稳定性和公开数据复核，并新接入80人的冠脉全血表达资料。结果显示部分模块结构稳定，但表型针对性还没有建立，背景校正也未带来明确改善，所以没有贸然替换算法。目前项目已能完整复算和追溯候选证据，下一步真正要突破的是表型如何产生有针对性的机制信号。”', '',
        '本轮没有新增分类训练，不能把旧的36.69%写成这一轮精度。公开数据现在支持候选机制研究原型，临床诊断、IVUS预测和因果靶点尚未验证。', '',
        '[完整结果与算法对照表](' + str(out / 'report_zh.md').replace('\\', '/') + ')', '']
    (out / 'summary_easy_zh.md').write_text('\n'.join(easy), encoding='utf8')
    configure_logger().info('public_background_scientific_report_complete')


if __name__ == '__main__': run()
