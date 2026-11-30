"""Conservative internal split support, added without changing primary analysis."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from cardio_mechanism_system.modular_pilot import save_json,digest_file


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_author_reproduction.json').read_text(encoding='utf8'))
    p,o=[ROOT/c[k] for k in ['processed','output']]
    protocol=o/'internal_split_support_protocol.json'
    if not protocol.exists():raise ValueError('Supplemental evidence rules not frozen')
    record=json.loads(protocol.read_text(encoding='utf8'))
    for name,sha in record['inputs'].items():
        if digest_file(Path(name))!=sha:raise ValueError('Evidence protocol changed: '+name)
    results=pd.read_parquet(p/'MAST_all_results.parquet')
    pair=results.pivot(index=['target','program_id'],columns='split',values=['log2FC','within_target_FDR'])
    pair.columns=['_'.join(x) for x in pair.columns]
    pair=pair.reset_index()
    pair['direction_consistent']=np.sign(pair.log2FC_all).eq(np.sign(pair.log2FC_odd))&np.sign(pair.log2FC_all).eq(np.sign(pair.log2FC_even))
    pair['both_halves_within_target_FDR']=pair.within_target_FDR_odd.lt(.05)&pair.within_target_FDR_even.lt(.05)
    links=pd.read_parquet(p/'module_program_perturbation_links.parquet').merge(pair,on=['target','program_id'],how='left',validate='many_to_one')
    links['internal_split_support']=links.external_functional_support&links.direction_consistent&links.both_halves_within_target_FDR
    links['independent_validation']=False
    links.to_parquet(p/'module_internal_split_support.parquet',index=False)
    stable=links.loc[links.internal_split_support].copy()
    stable.sort_values(['experiment_FDR','module_key','target','program_id']).to_csv(o/'candidates_with_internal_split_support.csv',index=False,encoding='utf-8-sig')
    summary=pd.read_parquet(p/'module_functional_coverage.parquet')
    counts=stable.groupby('module_key').agg(genes_with_internal_split_support=('gene_id','nunique'),programs_with_internal_split_support=('program_id','nunique'))
    summary=summary.merge(counts,on='module_key',how='left')
    for col in counts.columns:summary[col]=summary[col].fillna(0).astype(int)
    summary.to_parquet(p/'module_evidence_summary.parquet',index=False)
    summary.to_csv(o/'module_evidence_summary.csv',index=False,encoding='utf-8-sig')
    audit={'modules':len(summary),'modules_with_measured_genes':int(summary.measured_unique_genes.gt(0).sum()),
        'modules_with_significant_biological_support':int(summary.genes_with_experiment_FDR_support.gt(0).sum()),
        'modules_with_internal_split_support':int(summary.genes_with_internal_split_support.gt(0).sum()),
        'unique_genes_with_internal_split_support':stable.gene_id.nunique(),
        'unique_target_programs_with_internal_split_support':len(stable[['target','program_id']].drop_duplicates()),
        'validated_mechanisms':0,'new_training_or_default_change':False,'internal_split_support_is_independent_validation':False}
    save_json(o/'internal_split_support_audit.json',audit)
    text=['# 候选模块的功能证据','',
        f'{audit["modules_with_measured_genes"]}/{len(summary)}个冻结候选模块含实测单基因目标，{audit["modules_with_significant_biological_support"]}个有非批次程序显著响应，{audit["modules_with_internal_split_support"]}个进一步有内部拆分支持。','',
        '内部拆分支持要求全量全家族FDR<0.05、三次效应同号、奇偶lane各自目标内FDR<0.05，并排除作者标记的批次程序。通过只代表该细胞系和本研究内部稳定；未通过不代表基因没有作用。','',
        f'共{audit["unique_genes_with_internal_split_support"]}个唯一NCBI基因、{audit["unique_target_programs_with_internal_split_support"]}个目标×程序组合符合这一规则。','',
        '这些模块此前均未通过表型针对性检验，所以完整机制验收仍为0。下一步应优先核查其中与LDL/炎症/尿酸输入和真实图路径一致的少量候选，而不是把全部显著响应都写成疾病机制。','',
        f'[稳定支持候选表]({(o/"candidates_with_internal_split_support.csv").as_posix()}) · [99模块覆盖表]({(o/"module_evidence_summary.csv").as_posix()}) · [固定规则]({(ROOT/"docs/cardio_author_evidence_protocol_20261104.md").as_posix()})','']
    (o/'candidate_evidence_zh.md').write_text('\n'.join(text),encoding='utf8')

if __name__=='__main__':main()
