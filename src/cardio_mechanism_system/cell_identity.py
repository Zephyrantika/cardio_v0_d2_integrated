"""Named-cell identity, nontrivial program readouts, and control-only features."""
from __future__ import annotations
import hashlib
import re
from typing import Any
import numpy as np
import pandas as pd
from scipy import sparse


def parse_cell_name(cell_id: str) -> dict[str,Any]:
    """Parse real author names; never infer identities from row positions."""
    match=re.fullmatch(r'([^:]+):([^:]+):([ACGTN]+)(?:-1)?-(?:scRNAseq_2kG_)?(11AMDox|2PMDox1|2PMDox2)_(\d+)',cell_id)
    if match is None:return {'cell_id':cell_id,'parsed':False,'reason':'unrecognized_author_cell_name'}
    target,guide,barcode,group,local=match.groups();local=int(local)
    if not 1<=local<=(6 if group=='11AMDox' else 7):return {'cell_id':cell_id,'parsed':False,'reason':'invalid_collection_lane'}
    lane=local+{'11AMDox':0,'2PMDox1':6,'2PMDox2':13}[group]
    return {'cell_id':cell_id,'source_target':target,'guide':guide,'barcode':barcode,'collection':group,
        'local_lane':local,'lane':lane,'guide_CBC':barcode+'-'+str(lane),'parsed':True,'reason':'parsed_real_identity'}


def identity_eligible(cells: pd.DataFrame,guides: pd.DataFrame,*,controls: list[str]) -> pd.DataFrame:
    """Require explicit named CBC and matching target; retain every cell audit."""
    if cells.cell_id.duplicated().any() or guides.X10x_cbc.duplicated().any():raise ValueError('Duplicate identity join key')
    columns=['gene_symbol','X10x_cbc','max_umi_ct','X2nd_place_umi_ct']
    result=cells.merge(guides[columns],left_on='guide_CBC',right_on='X10x_cbc',how='left',validate='many_to_one',sort=False)
    if result.loc[result.parsed,'guide_CBC'].duplicated().any():raise ValueError('Duplicate parsed cell CBC')
    # Author scripts combine safe-targeting and negative-control only.
    rds=result.source_target.fillna('').str.replace(r'-TSS2$','',regex=True)
    label=result.gene_symbol.fillna('').str.replace(r'-TSS2$','',regex=True)
    same=rds.eq(label)|(rds.isin(controls)&label.isin(controls))
    singlet=result.max_umi_ct.ge(4)&result.X2nd_place_umi_ct.le(result.max_umi_ct*.25)
    result['is_control']=rds.isin(controls)&label.isin(controls)
    result['identity_matches_guide_target']=same
    result['included_identity']=result.parsed&result.X10x_cbc.notna()&same&singlet
    result['identity_reason']=np.select([~result.parsed,result.X10x_cbc.isna(),~same,~singlet],
        ['unparsed','CBC_not_in_guide_file','target_label_conflict','not_author_guide_singlet'],default='included')
    return result


def log_normalize_counts(counts: sparse.csr_matrix,total_counts: np.ndarray) -> sparse.csr_matrix:
    """Normalize by all source transcripts, retaining unmapped genes in totals."""
    totals=np.asarray(total_counts,float)
    if len(totals)!=counts.shape[0] or not np.isfinite(totals).all() or (totals<=0).any():raise ValueError('Invalid all-gene library totals')
    if not np.isfinite(counts.data).all() or (counts.data<0).any():raise ValueError('Invalid counts')
    result=(sparse.diags(10000/totals)@counts).tocsr()
    result.data=np.log1p(result.data)
    return result


def remove_target_contribution(raw_difference: np.ndarray,*,target_mean: float,
                               control_mean: float,weights: np.ndarray) -> np.ndarray:
    """Remove own-transcript expression from both sides of a program contrast."""
    x=np.asarray(raw_difference,float);w=np.asarray(weights,float)
    if x.shape!=w.shape or not np.isfinite(x).all() or not np.isfinite(w).all():raise ValueError('Invalid self-removal inputs')
    return x-(target_mean-control_mean)*w


def control_embedding(control_expression: sparse.csr_matrix,components: int=20) -> tuple[np.ndarray,dict[str,Any]]:
    """Gene coexpression features from control cells only, via a small Gram matrix."""
    x=control_expression.astype(np.float64)
    if x.shape[0]<=components or not np.isfinite(x.data).all():raise ValueError('Insufficient valid controls')
    means=np.asarray(x.mean(axis=0)).ravel()
    gram=(x@x.T).toarray();row_mean=np.asarray(x@means).ravel()
    gram-=row_mean[:,None]+row_mean[None,:];gram+=float(means@means)
    from scipy.linalg import eigh
    values,vectors=eigh(gram,subset_by_index=[len(gram)-components,len(gram)-1],check_finite=False)
    order=np.argsort(values)[::-1];values=values[order];vectors=vectors[:,order]
    if (values<=1e-10).any():raise ValueError('Insufficient control covariance rank')
    features=np.asarray(x.T@vectors)-means[:,None]*vectors.sum(axis=0)[None,:]
    features/=np.sqrt(values)[None,:]
    for j in range(components):
        pivot=np.argmax(np.abs(features[:,j]))
        if features[pivot,j]<0:features[:,j]*=-1
    return features,{'control_cells':x.shape[0],'genes':x.shape[1],'components':components,
        'fit_uses_perturbation_cells':False,'centered_controls':True,'positive_eigenvalues':values.tolist()}


def hash_controls(cells: pd.DataFrame,*,per_lane: int=150,maximum: int=3000,seed: int) -> list[int]:
    """Pick controls without looking at gene expression or perturbation responses."""
    selected=[]
    for _,g in cells.loc[cells.included_identity&cells.is_control].groupby('lane',sort=True):
        order=sorted(g.index,key=lambda i:hashlib.sha256(f'{seed}:{cells.loc[i,"cell_id"]}'.encode()).hexdigest())
        selected+=order[:per_lane]
    return selected[:maximum]
