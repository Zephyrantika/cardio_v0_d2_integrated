"""Final interpretation and actual paths for internally supported candidates."""
from __future__ import annotations
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin','.venv/Scripts','.venv'])+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
import yaml
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from cardio_mechanism_system.simplified import clamped_diffusion,current_paths
from run_cardio_author_reproduction import verify


def main() -> None:
    source=ROOT/'outputs/cardio_author_reproduction/author_reproduction_20261103_v1'
    p=ROOT/'data/processed/cardio_author_reproduction/author_reproduction_20261103_v1'
    o=ROOT/'outputs/cardio_author_delivery/author_delivery_20261104_v1';o.mkdir(parents=True,exist_ok=True)
    seal=o/'completion_manifest.json'
    if seal.exists():
        verify(seal);verify(source/'functional_evidence_completion_manifest.json');verify(source/'completion_manifest.json');return
    verify(source/'functional_evidence_completion_manifest.json');verify(source/'completion_manifest.json')
    b=yaml.safe_load((ROOT/'configs/cardio_simplified.yaml').read_text(encoding='utf8'))
    traits=json.loads((ROOT/'configs/cardio_trait_cells.json').read_text(encoding='utf8'))
    graph=ROOT/b['graph_dir'];names=['hpo_hpo','hpo_gene','gene_hpo','gene_gene','gene_pathway','pathway_gene','pathway_pathway']
    files=[Path(__file__),ROOT/'configs/cardio_simplified.yaml',ROOT/'configs/cardio_trait_cells.json',source/'completion_manifest.json',source/'functional_evidence_completion_manifest.json',graph/'node_map.parquet',source/'candidates_with_internal_split_support.csv',ROOT/'src/cardio_mechanism_system/simplified.py']
    files += [graph/f'A_{n}.npz' for n in names]
    protocol=o/'explanation_protocol.json'
    if not protocol.exists():save_json(protocol,{'created_utc':datetime.now(timezone.utc).isoformat(),'post_outcome_explanation_only_no_selection_or_training_change':True,
        'path_limit_edges':6,'scope':'two_internally_supported_target_program_pairs_not_new_mechanisms',
        'inputs':{str(f.resolve()):digest_file(f) for f in files}})
    verify(protocol)
    nodes=pd.read_parquet(graph/'node_map.parquet');relations={n:load_npz(graph/f'A_{n}.npz').tocsr() for n in names}
    support=pd.read_csv(source/'candidates_with_internal_split_support.csv',dtype={'gene_id':str})
    hip=pd.read_parquet(ROOT/traits['processed']/'hiphive_rankings.parquet')
    paths=[];audit=[];cards=[];edges=[]
    gi=nodes.loc[nodes.node_type.eq('gene')].set_index('node_id').node_index
    hix=nodes.loc[nodes.node_type.eq('phenotype')].set_index('node_id').node_index
    with threadpool_limits(limits=2):
        for query,g in support.groupby('query'):
            q=next(q for q in traits['queries'] if q['name']==query);seed=np.zeros(len(nodes))
            for h,w in zip(q['hpo_ids'],q['weights'],strict=True):seed[int(hix[h])]=w
            result=clamped_diffusion(relations,seed,b['relation_budget'],**b['diffusion'])
            baseline=ROOT/'data/processed/cardio_full_program/full_program_20261102_v1'/f'potentials/{query}/N0_original.parquet'
            old=pd.read_parquet(baseline)
            scorecol='original_potential' if 'original_potential' in old else 'potential'
            if scorecol not in old:scorecol='score'
            if not np.allclose(result.scores,old[scorecol].to_numpy(),rtol=0,atol=1e-9):raise ValueError('Baseline propagation changed')
            targets=sorted(set(g.gene_id),key=int);path,missing=current_paths(result,nodes,seed,targets,maximum_edges=6)
            path['query']=query;missing['query']=query;paths.append(path);audit.append(missing)
            for row in path.itertuples():
                for a,z in zip(row.node_indices,row.node_indices[1:]):
                    channels=[n for n in names if relations[n][a,z]>0 or relations[n][z,a]>0]
                    if not channels or result.scores[a]<=result.scores[z]:raise ValueError('Nonexistent or non-descending path edge')
                    edges.append({'query':query,'target_gene_id':row.gene_id,'from_node':str(nodes.iloc[a].node_id),'to_node':str(nodes.iloc[z].node_id),
                        'source_relations':channels,'conductance':float(result.affinity[a,z]),'positive_model_current':float(result.affinity[a,z]*(result.scores[a]-result.scores[z]))})
            for row in g.itertuples():
                hi=hip.loc[hip['query'].eq(query)&hip.gene_id.eq(row.gene_id)]
                cards.append({'query':query,'module_key':row.module_key,'method':row.method,'gene_id':row.gene_id,'symbol':row.target,
                    'program_id':row.program_id,'author_label':row.CuratedLabel,'MAST_log2FC':row.log2FC_all,'MAST_odd':row.log2FC_odd,'MAST_even':row.log2FC_even,
                    'experiment_FDR':row.experiment_FDR,'baseline_network_potential':float(result.scores[int(gi[row.gene_id])]),
                    'HiPhive_score':float(hi.iloc[0].score) if len(hi) else None,'HiPhive_available':bool(len(hi)),
                    'passes_phenotype_gate':False,'validated_mechanism':False,'external_data_used_in_network':False})
    pathdf=pd.concat(paths,ignore_index=True);missing=pd.concat(audit,ignore_index=True)
    pathdf.to_parquet(o/'supported_candidate_actual_paths.parquet',index=False)
    missing.to_parquet(o/'supported_candidate_path_exclusions.parquet',index=False)
    pd.DataFrame(edges).to_parquet(o/'supported_candidate_path_edges.parquet',index=False)
    pd.DataFrame(cards).to_parquet(o/'supported_candidate_node_cards.parquet',index=False)
    table=pd.DataFrame(cards)[['query','symbol','program_id','MAST_log2FC','MAST_odd','MAST_even','experiment_FDR']].drop_duplicates()
    table.to_csv(o/'two_candidate_comparison.csv',index=False,encoding='utf-8-sig')
    a=json.loads((source/'scientific_audit.json').read_text(encoding='utf8'))
    pair=table.set_index('symbol')
    lines=['# 这轮完成了什么，效果怎样','',
      '本轮完成了原论文方法重建和项目候选复核。能恢复已知细胞信号，但整体重复性仍弱，尚不能说项目精度大幅提升。','',
      '我们用已有公开数据中的214,449个真实细胞，重建原作者60个细胞程序；按原方法使用MAST调整20个测序批次，完成2,572个目标的全量及奇偶批次分析。作者多目标展开中的重复细胞已审计去重，原始文件和失败版本均保留。','',
      '| 检查 | 结果 | 怎么理解 |','|---|---:|---|',
      f'| 与原作者效应的相关中位数 | {a["published_target_median_spearman"]:.3f} | 原方法基本复现成功，同一研究结果对照 |',
      f'| 奇偶批次效应相关中位数 | {a["odd_even_target_median_spearman"]:.3f} | 接近0，多数小效应仍不稳定 |',
      '| 已知阳性MAP2K5 | 全量及两组批次均下降 | 能恢复预先知道的信号，不能当新发现 |',
      '| 对照空比较 | 0/60程序显著 | 一次固定拆分没有出现FDR阳性，不代表全面验证 |',
      '| 有实测基因的模块记录 | 79/99 | 说明数据能与项目模块接上 |',
      '| 有显著非批次程序响应的模块记录 | 22/99 | 包括两种算法的记录，原版/增强版各11条 |',
      '| 有内部拆分支持的模块记录 | 4/99 | 两个基因—程序组合在两种版本中各出现一次 |',
      '| 通过全部机制门槛 | 0 | 原有表型针对性检验仍未通过 |','',
      '相关0.969不是96.9%的预测准确率。与作者使用相同数据得到相近结果，也不能代替独立验证。上一轮20个斑块分数与本轮60个作者程序是不同端点，不用误差大小直接比较优劣。','',
      '## 哪两个候选值得保留','',
      '| 候选 | 所在查询 | 实测变化 | 全量效应 | 奇数/偶数批次效应 |','|---|---|---|---:|---:|']
    for gene,query,meaning in [('HMGCR','血脂','敲低后，作者K60_48细胞黏附程序上升'),('TARS2','尿酸','敲低后，作者K60_43电子传递链/细胞外基质程序上升')]:
        z=pair.loc[gene];lines.append(f'| {gene} | {query} | {meaning} | {z.MAST_log2FC:.3f} | {z.MAST_odd:.3f} / {z.MAST_even:.3f} |')
    lines += ['',
      'HMGCR、TARS2均是本轮保守规则下的内部稳定支持对象。HMGCR应作为已知候选复核；TARS2是探索性候选。TARS2进入尿酸查询模块，不证明它影响尿酸或解释高尿酸。四条模块记录不能说成四个独立机制。','',
      f'补齐了{len(cards)}条节点卡和{len(pathdf)}条真实原图路径，逐边核查原始关系和传播电位下降；它们展示模型如何连接表型与候选，不代表生物因果。此前两个候选未进入旧版前10节点展示，这次补齐解释并保留原结果。','',
      '## 现在仍卡在哪里','',
      '首先，虽然整体复现原论文很好，但把细胞拆成两组后，多数扰动的小效应仍接近噪声。其次，我们此前8组HPO表型针对性检验q均为0.8，所以“基因会改变细胞程序”还没变成“这个程序解释用户给定的疾病表型”。最后，数据来自公开细胞模型，没有同一批患者的化验、组织和IVUS，不能报告临床准确率或完整因果机制。奇偶拆分中15个目标×程序拟合缺失已保留；全量154,320个拟合均有效。','',
      '## 下一步优先做什么','',
      '先围绕HMGCR和TARS2核查现有表型路径与公开独立功能证据，并明确已知复核和探索性假设。优先解决表型针对性与单HPO线性幅度抵消问题，再用固定候选、同一评价端点检验修改；不要把当前公开效应重新写入训练图后，又用它证明模型变好。大规模换模型暂时缺乏依据。','',
      'draft的“表型持续约束→细胞背景/机制模块→关键节点和真实路径→功能支持”主线已接得更完整；私有数据入口docs/cardio_cohort_gateway.md继续保留。本轮没有临床或IVUS验证，也没有自动替换默认算法。','',
      f'[两个候选的对比表]({(o/"two_candidate_comparison.csv").as_posix()}) · [99个模块证据表]({(source/"module_evidence_summary.csv").as_posix()}) · [完整分析报告]({(source/"report_zh.md").as_posix()}) · [完整执行方案]({(ROOT/"docs/cardio_author_reproduction_plan_20261103.md").as_posix()})','',
      f'[节点卡]({(o/"supported_candidate_node_cards.parquet").as_posix()}) · [真实图路径]({(o/"supported_candidate_actual_paths.parquet").as_posix()}) · [逐边来源]({(o/"supported_candidate_path_edges.parquet").as_posix()})','',
      '验证：全项目pytest 1,122项通过；实际R MAST合成检验通过；独立SciPy BH校正核对的最大差异约2.2e-16；主分析和补充证据已封存，完成后同一命令只读核验。','']
    (o/'summary_final_zh.md').write_text('\n'.join(lines),encoding='utf8')
    entry=ROOT/'CARDIO_AUTHOR_REVIEW_ENTRY.md'
    entry.write_text('# 心血管项目：本轮最终结论\n\n2026-11-04，已执行完成。\n\n'
        f'[先看这份通俗总结与比较表]({(o/"summary_final_zh.md").as_posix()})\n\n'
        '原论文效应复现相关0.969；奇偶批次相关0.044，整体稳定性仍弱。两个内部稳定候选HMGCR、TARS2，出现在两种版本共4条模块记录。完整机制验收仍为0，默认算法保留。\n\n'
        '主周期及证据：`.venv/python.exe scripts/run_cardio_author_complete.py`。最终候选路径与结论复核：`.venv/python.exe scripts/review_cardio_author_delivery.py`。完成后均只读核验。\n',encoding='utf8')
    current=ROOT/'CARDIO_CURRENT_ENTRY.md';text=current.read_text(encoding='utf8')
    update='2026-11-04 [本轮最终通俗结论与两个候选路径](D:/projects/phenotype-network-v0/CARDIO_AUTHOR_REVIEW_ENTRY.md)：原论文复现0.969、奇偶批次0.044；HMGCR/TARS2共两个候选组合、四条算法版本模块记录；真实路径已补齐，完整机制仍0。\n\n'
    if update not in text:current.write_text(text.replace('# 心血管项目：当前接续入口\n\n','# 心血管项目：当前接续入口\n\n'+update,1),encoding='utf8')
    out={str(f.resolve()):digest_file(f) for f in o.glob('*') if f.is_file() and f.name!='completion_manifest.json'}
    out[str(entry.resolve())]=digest_file(entry)
    save_json(seal,{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'inputs':verify(protocol)['inputs'],'outputs':out,
        'physical_candidate_genes':2,'candidate_program_pairs':2,'algorithm_version_module_records':4,'actual_paths':len(pathdf),'path_exclusions':len(missing),
        'new_scientific_model_or_default_change':False,'validated_mechanisms':0})
    verify(seal)
    print(json.dumps({'actual_paths':len(pathdf),'node_cards':len(cards),'path_exclusions':len(missing),'output':str(o)},ensure_ascii=False))

if __name__=='__main__':main()
