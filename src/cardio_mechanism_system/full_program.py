"""Full frozen program support and grouped perturbation learning contracts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def positive_full_weights(raw: pd.DataFrame, *, source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize all positive gene scores; audit negatives instead of truncating."""
    if raw.index.has_duplicates or raw.columns.has_duplicates or raw.empty:
        raise ValueError('Unique genes and program identifiers required')
    values=raw.to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite full program score')
    rows=[]
    for j,program in enumerate(raw.columns):
        scores=values[:,j];total=float(np.maximum(scores,0).sum())
        if total<=0:
            raise ValueError('Program has no positive scores')
        rows.append(pd.DataFrame({'program_id':str(program),'gene_id':raw.index.astype(str),
            'raw_program_score':scores,'weight':np.maximum(scores,0)/total,
            'included':scores>0,'reason':np.where(scores>0,'positive_full_score','nonpositive_score'),
            'source':source}))
    audit=pd.concat(rows,ignore_index=True)
    return audit.loc[audit.included].reset_index(drop=True),audit


@dataclass
class FrozenProgramSupport:
    """A small gene-by-program matrix; no outcomes fit weights or scale."""
    weights: csr_matrix
    gene_indices: np.ndarray
    supported: np.ndarray
    strength: float

    @classmethod
    def from_frame(cls,frame: pd.DataFrame,nodes: pd.DataFrame,*,strength: float=.25) -> FrozenProgramSupport:
        if not 0<=strength<=1 or frame.duplicated(['program_id','gene_id']).any():
            raise ValueError('Invalid additional support contract')
        if not np.isfinite(frame.weight).all() or frame.weight.le(0).any():
            raise ValueError('Positive finite program weights required')
        if not np.allclose(frame.groupby('program_id').weight.sum(),1):
            raise ValueError('Program weights must sum to one')
        genes=nodes.loc[nodes.node_type.eq('gene')].copy()
        lookup=pd.Series(np.arange(len(genes)),index=genes.node_id.astype(str))
        rows=frame.gene_id.astype(str).map(lookup)
        if rows.isna().any():
            raise ValueError('Program gene outside canonical graph')
        programs=sorted(frame.program_id.unique());mapping={p:i for i,p in enumerate(programs)}
        w=csr_matrix((frame.weight.to_numpy(float),(rows.to_numpy(int),frame.program_id.map(mapping).to_numpy(int))),
                     shape=(len(genes),len(programs)))
        return cls(w,genes.node_index.to_numpy(int),np.asarray(w.sum(axis=1)).ravel()>0,strength)

    def apply(self,potentials: np.ndarray) -> tuple[np.ndarray,np.ndarray,dict[str,Any]]:
        """Add support on its fitted scale; unsupported genes remain bitwise equal."""
        v=np.asarray(potentials,float)
        if v.ndim!=1 or not np.isfinite(v).all() or (v<0).any() or len(v)<=int(self.gene_indices.max()):
            raise ValueError('Invalid potential vector')
        raw=v[self.gene_indices]
        support=np.asarray(self.weights @ (self.weights.T @ raw)).ravel()
        eligible=(support>0)&(raw>0)
        scale=float(np.median(raw[eligible])/np.median(support[eligible])) if eligible.any() else 0.
        extra=self.strength*scale*support
        out=v.copy();out[self.gene_indices]=raw+extra
        if not np.array_equal(out[self.gene_indices[~self.supported]],raw[~self.supported]):
            raise ValueError('Unsupported baseline fallback changed')
        return out,extra,{'scale':scale,'strength':self.strength,'supported_genes':int(self.supported.sum()),
                         'zero_program_support_genes':int((~self.supported).sum())}


def target_folds(targets: list[str],*,folds: int,seed: int) -> pd.DataFrame:
    """Assign each canonical target once; all its cells and lanes inherit fold."""
    if len(set(targets))!=len(targets) or folds<2 or len(targets)<folds:
        raise ValueError('Unique targets and sufficient groups required')
    ordered=sorted(targets,key=lambda g:hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    return pd.DataFrame({'gene_id':ordered,'fold':np.arange(len(ordered))%folds})


def lane_responses(sums: pd.DataFrame,programs: list[str],*,minimum_target_cells: int,
                   minimum_control_cells: int,minimum_lanes: int) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Subtract same-lane explicit controls, preserving every rejected target-lane."""
    if sums.duplicated(['lane','target']).any() or not set(['lane','target','n_cells','is_control']+programs)<=set(sums):
        raise ValueError('Invalid target-lane aggregate')
    if sums.n_cells.le(0).any():
        raise ValueError('Nonpositive aggregate count')
    controls=sums.loc[sums.is_control].groupby('lane')[['n_cells']+programs].sum()
    means=controls[programs].div(controls.n_cells,axis=0)
    audit=sums.loc[~sums.is_control,['lane','target','n_cells']].copy()
    audit['control_cells']=audit.lane.map(controls.n_cells).fillna(0).astype(int)
    audit['included_initial']=audit.n_cells.ge(minimum_target_cells)&audit.control_cells.ge(minimum_control_cells)
    counts=audit.loc[audit.included_initial].groupby('target').lane.nunique()
    audit['eligible_lanes_per_target']=audit.target.map(counts).fillna(0).astype(int)
    audit['included']=audit.included_initial&audit.eligible_lanes_per_target.ge(minimum_lanes)
    audit['reason']=np.select([audit.control_cells.lt(minimum_control_cells),audit.n_cells.lt(minimum_target_cells),
        audit.eligible_lanes_per_target.lt(minimum_lanes)],['insufficient_same_lane_controls','insufficient_target_cells','insufficient_target_lanes'],default='included')
    included=sums.merge(audit.loc[audit.included,['lane','target']],on=['lane','target'],validate='one_to_one')
    for program in programs:
        included[program]=included[program]/included.n_cells-included.lane.map(means[program])
    return included[['lane','target','n_cells']+programs],audit


def grouped_ridge(features: pd.DataFrame,responses: pd.DataFrame,folds: pd.DataFrame,
                  *,alpha: float=10.) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Predict entire unseen targets; fit scaling and target mean on training only."""
    if (features.index.has_duplicates or responses.index.has_duplicates or
            set(features.index)!=set(responses.index) or folds.gene_id.duplicated().any() or
            set(folds.gene_id)!=set(features.index)):
        raise ValueError('One row and one fold per target required')
    x=features.loc[responses.index].to_numpy(float);y=responses.to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite learning input')
    assignment=responses.index.to_series().map(folds.set_index('gene_id').fold).to_numpy(int)
    predictions=[];audits=[]
    for fold in sorted(set(assignment)):
        test=assignment==fold;train=~test
        scale=StandardScaler().fit(x[train]);ridge=Ridge(alpha=alpha).fit(scale.transform(x[train]),y[train])
        output=np.asarray(ridge.predict(scale.transform(x[test]))).reshape(int(test.sum()),y.shape[1])
        baseline=np.tile(y[train].mean(axis=0),(test.sum(),1))
        audits.append({'fold':int(fold),'train_targets':int(train.sum()),'test_targets':int(test.sum()),
            'target_overlap':0,'scale_fit_train_only':True,'ridge_alpha':alpha})
        for method,pred in [('training_target_mean',baseline),('ridge',output)]:
            for i,gene in enumerate(responses.index[test]):
                for j,program in enumerate(responses.columns):
                    predictions.append({'gene_id':str(gene),'fold':int(fold),'method':method,
                        'program_id':str(program),'observed':float(y[test][i,j]),'predicted':float(pred[i,j])})
    return pd.DataFrame(predictions),pd.DataFrame(audits)
