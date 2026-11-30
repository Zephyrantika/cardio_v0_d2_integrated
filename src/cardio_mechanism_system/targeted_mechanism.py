"""Explicit disease-budget sensitivity and phenotype-matched negative controls."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def limit_disease_contributions(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cap a disease's HPO budget to other diseases' total, without fake sources.

    A single-source phenotype is left unchanged and flagged; no reweighting
    can turn one disease assertion into independent evidence.
    """
    keys = ['hpo_id', 'disease_id']
    if frame.duplicated(keys + ['gene_id']).any() or not np.isfinite(frame.contribution).all() or frame.contribution.lt(0).any():
        raise ValueError('Invalid disease contribution records')
    budget = frame.groupby(keys, as_index=False).contribution.sum().rename(columns={'contribution': 'original_total'})
    budget['phenotype_total'] = budget.groupby('hpo_id').original_total.transform('sum')
    budget['disease_count'] = budget.groupby('hpo_id').disease_id.transform('size')
    budget['other_disease_total'] = np.maximum(0., budget.phenotype_total-budget.original_total)
    budget['single_disease_source'] = budget.disease_count.eq(1)
    numerator = np.minimum(budget.original_total, budget.other_disease_total)
    budget['factor'] = np.divide(numerator,budget.original_total,out=np.ones(len(budget)),where=budget.original_total.to_numpy()>0)
    budget.loc[budget.single_disease_source, 'factor'] = 1.
    result = frame.merge(budget[keys+['factor']],on=keys,validate='many_to_one')
    result['contribution_before'] = result.contribution
    result['contribution'] *= result.factor
    result['independent_study_contribution'] = False
    return result, budget


def matched_phenotype_pool(
    nodes: pd.DataFrame, relations: dict[str, csr_matrix], query: str, excluded: set[str], *, pool_size: int=100,
) -> pd.DataFrame:
    """Match direct gene degree and ontology degree; preserve all match distances."""
    hpo = nodes.loc[nodes.node_type.eq('phenotype')].copy()
    ix=hpo.node_index.to_numpy(int)
    hpo['direct_gene_degree']=relations['hpo_gene'].getnnz(axis=1)[ix]
    hpo['ontology_degree']=relations['hpo_hpo'].getnnz(axis=1)[ix]
    original=hpo.loc[hpo.node_id.eq(query)]
    if len(original)!=1: raise ValueError('Query phenotype absent or ambiguous')
    axes=np.log1p(hpo[['direct_gene_degree','ontology_degree']].to_numpy(float))
    scale=np.maximum(axes.std(axis=0),1e-12)
    target=np.log1p(original[['direct_gene_degree','ontology_degree']].to_numpy(float)[0])
    hpo['distance']=np.linalg.norm((axes-target)/scale,axis=1)
    hpo=hpo.loc[~hpo.node_id.isin(excluded|{query}) & hpo.direct_gene_degree.gt(0)]
    return hpo.sort_values(['distance','node_id'],kind='stable').head(pool_size).reset_index(drop=True)


def concentration_statistic(scores: np.ndarray, gene_indices: np.ndarray, *, top: int=300) -> float:
    """Predeclared network concentration, without using a disease outcome."""
    values=np.asarray(scores)[gene_indices]
    if not np.isfinite(values).all() or (values<0).any(): raise ValueError('Invalid potentials')
    total=values.sum()
    return float(np.sort(values)[-top:].sum()/total) if total>0 else 0.


def source_dependency(members: set[str], hpo: str, contributions: pd.DataFrame) -> dict[str, Any]:
    """Describe direct disease dependence, never claim study independence."""
    selected=contributions.loc[contributions.hpo_id.eq(hpo)&contributions.gene_id.isin(members)]
    totals=selected.groupby('disease_id').contribution.sum().sort_values(ascending=False)
    if not len(totals) or totals.sum()<=0:
        return {'dominant_disease':'','dominant_fraction':None,'direct_support':0.,'disease_count':0,'source_independence_proven':False}
    best=sorted(totals.index,key=lambda name:(-totals[name],name))[0]
    return {'dominant_disease':best,'dominant_fraction':float(totals[best]/totals.sum()),
            'direct_support':float(totals.sum()),'disease_count':len(totals),'source_independence_proven':False}
