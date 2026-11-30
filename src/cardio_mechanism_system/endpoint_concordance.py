"""Keep LDL endpoint evidence conditional on study, trait and measurement role."""
from __future__ import annotations

import numpy as np
import pandas as pd


def endpoint_directions(
    effects: np.ndarray, *, binary_kind: str, hit: np.ndarray | None = None,
    decrease_fdr: np.ndarray | None = None, increase_fdr: np.ndarray | None = None,
    threshold: float = .05,
) -> pd.DataFrame:
    """Separate missing hit definitions from measured author non-detections."""
    x=np.asarray(effects,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all() or not 0<threshold<1:
        raise ValueError('Finite signed endpoint values required')
    if binary_kind=='directional_fdr':
        a,b=np.asarray(decrease_fdr,dtype=float),np.asarray(increase_fdr,dtype=float)
        if any(v.shape!=x.shape or not np.isfinite(v).all() or (v<0).any() or (v>1).any() for v in [a,b]):
            raise ValueError('Complete valid direction FDRs required')
        dec,inc=a<threshold,b<threshold
    elif binary_kind=='author_hit_signed':
        values=np.asarray(hit)
        if values.shape!=x.shape or not pd.Series(values).isin([True,False]).all():
            raise ValueError('Complete author binary classifications required')
        dec,inc=values.astype(bool)&(x<0),values.astype(bool)&(x>0)
        if (values.astype(bool)&(x==0)).any():
            raise ValueError('Detected result has no defined direction')
    elif binary_kind=='none':
        dec,inc=np.zeros(len(x),bool),np.zeros(len(x),bool)
    else:
        raise ValueError('Unknown endpoint binary definition')
    defined=binary_kind!='none'
    return pd.DataFrame({'effect':x,'binary_defined':defined,
        'detected_decrease':pd.array(dec if defined else [None]*len(x),dtype='boolean'),
        'detected_increase':pd.array(inc if defined else [None]*len(x),dtype='boolean'),
        'detection_status':np.select([dec&inc,dec,inc],['both_directions','decrease','increase'],
            default='measured_not_detected' if defined else 'continuous_only_no_hit_definition')})


def build_endpoint_links(
    candidates: pd.DataFrame, facts: pd.DataFrame, registry: pd.DataFrame,
) -> pd.DataFrame:
    """Construct the complete candidate-condition grid without filling outcomes."""
    if (candidates.duplicated(['query','gene_id']).any() or registry.assay_id.duplicated().any()
            or facts.duplicated(['assay_id','gene_id']).any() or not set(facts.assay_id)<=set(registry.assay_id)):
        raise ValueError('Duplicate identity or unregistered assay')
    grid=candidates[['query','gene_id']].merge(registry,how='cross')
    links=grid.merge(facts,on=['assay_id','gene_id'],how='left',validate='many_to_one',indicator=True)
    links['measurement_available']=links['_merge'].eq('both')
    links['trait_match']=links['query'].isin(['lipid','lipid_inflammation'])
    links['supported_query_component']=np.where(links.trait_match,'lipid','none')
    links['endpoint_covers_all_query_components']=links['query'].eq('lipid')
    links['evidence_status']=np.select([~links.trait_match,~links.measurement_available],
        ['not_applicable_to_input_trait','not_available_in_eligible_measured_scope'],
        default='eligible_measurement')
    links['is_confirmed_disease_negative']=False
    links['independent_validation']=False
    return links.drop(columns='_merge')


def summarize_endpoint_support(links: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Count studies once and retain within/across-study directional conflict."""
    if links.duplicated(['query','gene_id','assay_id']).any():
        raise ValueError('Duplicated candidate-condition links')
    study=[]
    for (query,gene,study_id),group in links.groupby(['query','gene_id','study_id'],sort=True):
        roles=set(group.study_role)
        if len(roles)!=1:
            raise ValueError('A study cannot be both core and auxiliary')
        measured=group.loc[group.measurement_available & group.trait_match]
        binary=measured.loc[measured.binary_defined.eq(True)]
        inc=bool(binary.detected_increase.fillna(False).any())
        dec=bool(binary.detected_decrease.fillna(False).any())
        study.append({'query':query,'gene_id':gene,'study_id':study_id,'study_role':next(iter(roles)),
            'eligible_conditions':len(measured),'binary_conditions':len(binary),
            'detected_increase':inc,'detected_decrease':dec,
            'within_study_direction_conflict':inc and dec,'trait_match':bool(group.trait_match.all())})
    studies=pd.DataFrame(study)
    summaries=[]
    for (query,gene),group in studies.groupby(['query','gene_id'],sort=True):
        core=group.loc[group.study_role.eq('core_hepatic')]
        inc=int(core.detected_increase.sum());dec=int(core.detected_decrease.sum())
        conflict=inc>0 and dec>0
        repeated=(inc>=2 and dec==0) or (dec>=2 and inc==0)
        summaries.append({'query':query,'gene_id':gene,
            'core_studies_measured':int(core.eligible_conditions.gt(0).sum()),
            'core_studies_with_binary_definition':int(core.binary_conditions.gt(0).sum()),
            'core_increase_detected_studies':inc,'core_decrease_detected_studies':dec,
            'core_direction_conflict':conflict,'multi_study_directional_detection':repeated,
            'auxiliary_detected_studies':int(group.loc[group.study_role.ne('core_hepatic')]
                .eval('detected_increase or detected_decrease').sum()),
            'functional_endpoint_status':('input_trait_not_LDL' if not group.trait_match.all() else
                'opposing_detections_across_conditions_or_studies' if conflict else
                'multiple_core_studies_same_detected_direction' if repeated else
                'one_core_study_detected' if inc+dec>0 else
                'measured_without_core_binary_detection' if core.eligible_conditions.gt(0).any() else
                'not_available_in_core_measured_scope'),
            'validated_mechanism':False,'independent_validation':False,'global_module_gate_overridden':False})
    return pd.DataFrame(summaries),studies
