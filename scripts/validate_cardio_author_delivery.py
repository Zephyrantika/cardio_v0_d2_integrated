"""Independent cardinality/FDR/identity audit; does not change scientific outcomes."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from cardio_mechanism_system.modular_pilot import save_json


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_author_reproduction.json').read_text(encoding='utf8'))
    p,o=[ROOT/c[k] for k in ['processed','output']]
    results=pd.read_parquet(p/'MAST_all_results.parquet')
    eligibility=pd.read_parquet(p/'target_eligibility.parquet')
    targets=set(eligibility.loc[eligibility.eligible,'target'])
    if set(results.target)!=targets or len(results)!=len(targets)*60*3:
        raise ValueError('Incomplete target/program/split family')
    if results.duplicated(['target','program_id','split']).any():raise ValueError('Duplicate hypothesis')
    errors=[]
    for split,g in results.groupby('split'):
        valid=np.isfinite(g.p_value)
        expected=false_discovery_control(g.loc[valid,'p_value'].to_numpy(),method='bh')
        errors.append(float(np.max(np.abs(expected-g.loc[valid,'experiment_FDR'].to_numpy()))))
    if max(errors)>1e-12:raise ValueError('Independent SciPy BH mismatch')
    members=pd.read_parquet(p/'author_memberships.parquet')
    if members.duplicated(['source_cell_index','target']).any():raise ValueError('Repeated physical cells within target')
    controls=members.loc[members.is_control]
    if controls.source_cell_index.nunique()!=5506:raise ValueError('Control identity/count changed')
    links=pd.read_parquet(p/'module_internal_split_support.parquet')
    hit=links.loc[links.internal_split_support]
    if hit.author_batch_program.any() or not hit.experiment_FDR.lt(.05).all():raise ValueError('Invalid biological support')
    if hit.target.str.contains('-and-|_multiTarget|Enhancer',regex=True).any():raise ValueError('Multi-target evidence attributed to single gene')
    if not hit.within_target_FDR_odd.lt(.05).all() or not hit.within_target_FDR_even.lt(.05).all():raise ValueError('Split support FDR gate failed')
    if not np.sign(hit.log2FC_all).eq(np.sign(hit.log2FC_odd)).all() or not np.sign(hit.log2FC_all).eq(np.sign(hit.log2FC_even)).all():raise ValueError('Split support direction gate failed')
    role=eligibility.merge(pd.read_parquet(p/'downstream_target_mapping_audit.parquet'),on='target',how='left',validate='one_to_one')
    role['evidence_role']=np.select([
        role.target.str.contains('-and-',regex=False),role.target.str.contains('_multiTarget',regex=False),
        role.target.str.contains('Enhancer',regex=False),role.unique_mapping.eq(True)],
        ['joint_target_not_single_gene','multi_target_component_not_isolated_single_gene','enhancer_not_single_gene','uniquely_mapped_single_gene'],default='no_unique_source_gene_mapping')
    role.to_parquet(p/'all_target_evidence_role_audit.parquet',index=False)
    audit={'status':'passed','hypotheses':len(results),'targets':len(targets),'split_families':3,'programs':60,
        'maximum_independent_SciPy_BH_absolute_difference':max(errors),'within_target_duplicate_physical_cells':0,
        'unique_control_cells':5506,'target_role_counts_including_excluded':role.evidence_role.value_counts().to_dict(),
        'all_source_target_roles_recorded':len(role),'biological_support_contains_batch_or_joint_targets':False,
        'clinical_or_causal_validation':False}
    save_json(o/'delivery_validation.json',audit)

if __name__=='__main__':main()
