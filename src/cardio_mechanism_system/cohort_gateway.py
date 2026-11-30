"""Local cohort ingestion with explicit time, units, missingness and scale gates.

No outcome labels, remote calls, diagnostic thresholds or model fitting occur.
"""
from __future__ import annotations
from hashlib import sha256
from typing import Any
import numpy as np
import pandas as pd
from cardio_mechanism_system.public_research_signal import FEATURES, reference_cdf

KEYS = ['subject_id', 'site_id', 'visit_id']
REQUIRED = KEYS + ['index_time', 'measurement_time', 'feature', 'value', 'unit', 'assay_scale']
CANONICAL_UNITS = {'ldl_c': 'mg/dL', 'uric_acid': 'mg/dL', 'hs_crp': 'mg/L'}
FACTORS = {('ldl_c','mg/dL'): 1., ('ldl_c','mmol/L'): 1/.02586,
    ('uric_acid','mg/dL'):1., ('uric_acid','umol/L'):1/59.48,
    ('hs_crp','mg/L'):1., ('hs_crp','mg/dL'):10.}

def compatibility_template() -> dict[str, Any]:
    """Return a disabled laboratory comparability gate, not clinical calibration."""
    return {'schema_version':1,'approved':False,'reviewer':'','reference_id':'','population':'',
        'assay_scale':'local_lab','target_scale':'NHANES_2017','purpose':'research_reference_encoding_only',
        'rules':[{'feature':f,'slope':None,'intercept':None,'minimum':None,'maximum':None} for f in FEATURES],
        'clinical_calibration_approved':False}

def _compatibility(policy: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    if policy is None: return {}
    if not isinstance(policy.get('approved'), bool): raise ValueError('Compatibility approval must be an explicit boolean')
    if policy['approved'] is not True: return {}
    if policy.get('schema_version')!=1 or policy.get('target_scale')!='NHANES_2017' or policy.get('purpose')!='research_reference_encoding_only':
        raise ValueError('Invalid laboratory compatibility contract')
    if any(not isinstance(policy.get(k),str) or not policy[k].strip() for k in ['reviewer','reference_id','population','assay_scale']):
        raise ValueError('Approved compatibility needs reviewer, reference, population and assay scale')
    rules={}
    for r in policy.get('rules',[]):
        if r.get('feature') not in FEATURES or r['feature'] in rules: raise ValueError('Invalid/duplicate compatibility feature')
        try: x={k:float(r[k]) for k in ['slope','intercept','minimum','maximum']}
        except (KeyError,TypeError,ValueError) as e: raise ValueError('Missing numeric compatibility fields') from e
        if not np.isfinite(list(x.values())).all() or x['slope']<=0 or x['minimum']<0 or x['maximum']<=x['minimum']:
            raise ValueError('Invalid compatibility transform or support')
        rules[r['feature']]=x
    if set(rules)!=set(FEATURES): raise ValueError('All three compatibility rules required')
    return rules

def encode_cohort(
    measurements: pd.DataFrame, reference: pd.DataFrame, *, lookback_days: int=365,
    compatibility: dict[str, Any] | None=None, trusted_public: bool=False,
) -> tuple[pd.DataFrame,pd.DataFrame,dict[str, Any]]:
    """Select latest eligible observation per visit-feature with complete row audit.

    Tied latest measurements are all rejected. An episode is inferred only with
    all three calibrated research proxies; no missing values become zero.
    The caller must establish that trusted_public is a public preharmonized set.
    """
    if not set(REQUIRED)<=set(measurements): raise ValueError('Missing cohort columns: '+str(sorted(set(REQUIRED)-set(measurements))))
    if measurements.empty or not isinstance(lookback_days,int) or lookback_days<=0: raise ValueError('Nonempty cohort and positive lookback required')
    forbidden={c for c in measurements.columns if any(token in c.lower() for token in ['outcome','label','ivus','plaque','event']) or c.lower() in {'case','target'}}
    if forbidden: raise ValueError('Outcomes must be supplied separately: '+str(sorted(forbidden)))
    d=measurements.copy().reset_index(drop=True);d['input_row']=np.arange(len(d))
    for k in KEYS:
        if d[k].isna().any() or d[k].astype(str).str.strip().eq('').any(): raise ValueError('Missing cohort key: '+k)
        d[k]=d[k].astype(str)
    # subject_id is globally unique across sites; same person cannot be re-keyed by visit.
    if d.groupby('subject_id').site_id.nunique().gt(1).any(): raise ValueError('Subject occurs at multiple sites; reconcile identities first')
    # Explicit offsets avoid silently treating local wall-clock dates as UTC.
    for k in ['index_time','measurement_time']:
        raw_time=d[k].astype(str);has_offset=raw_time.str.contains(r'(?:Z|[+-]\d{2}:\d{2})$',regex=True)
        d[k]=pd.to_datetime(raw_time.where(has_offset),format='mixed',errors='coerce',utc=True)
    if d.index_time.isna().any(): raise ValueError('Invalid index_time prevents episode registration')
    if d.groupby(KEYS).index_time.nunique().gt(1).any(): raise ValueError('Inconsistent index_time within visit')
    rules=_compatibility(compatibility)
    if not set(FEATURES)<=set(reference.feature): raise ValueError('Reference lacks required features')
    # Validate reference even when no local row can pass its input gate.
    for f in FEATURES: reference_cdf(np.array([np.nan]),reference.loc[reference.feature.eq(f)])
    d['canonical_value']=np.nan;d['reference_value']=np.nan;d['research_signal']=np.nan
    d['clinical_HPO_assertion']=False;d['status']='pending'
    d['source_value']=d.value.astype(str)
    d['numeric_value']=pd.to_numeric(d.value,errors='coerce')
    d['elapsed_days']=(d.index_time-d.measurement_time).dt.total_seconds()/86400
    def reject(mask: pd.Series, reason: str) -> None:
        d.loc[d.status.eq('pending') & mask,'status']=reason
    reject(~d.feature.isin(FEATURES),'unsupported_feature')
    reject(d.measurement_time.isna(),'invalid_measurement_time')
    reject(d.elapsed_days.lt(0),'measurement_after_index')
    reject(d.elapsed_days.gt(lookback_days),'measurement_outside_lookback')
    reject(~np.isfinite(d.numeric_value),'missing_or_nonfinite_value')
    reject(d.numeric_value.lt(0),'negative_measurement')
    for i in d.index[d.status.eq('pending')]:
        row=d.loc[i];factor=FACTORS.get((row.feature,row.unit))
        if factor is None: d.loc[i,'status']='unsupported_unit';continue
        value=float(row.numeric_value)*factor;d.loc[i,'canonical_value']=value
        if trusted_public and row.assay_scale=='NHANES_2017': converted=value
        elif row.assay_scale==str((compatibility or {}).get('assay_scale','')) and row.feature in rules:
            r=rules[row.feature]
            if not r['minimum']<=value<=r['maximum']: d.loc[i,'status']='outside_reviewed_laboratory_support';continue
            converted=r['slope']*value+r['intercept']
        else: d.loc[i,'status']='laboratory_comparability_not_approved';continue
        if not np.isfinite(converted) or converted<0: d.loc[i,'status']='invalid_transformed_measurement';continue
        if row.feature=='hs_crp' and converted>20:
            d.loc[i,'status']='outside_public_common_support_hsCRP';continue
        d.loc[i,'reference_value']=converted
    # Apply same selection to eligible measurements only, retaining every discarded row.
    for _,group in d.loc[d.status.eq('pending')].groupby(KEYS+['feature'],sort=True):
        latest=group.measurement_time.max();at_latest=group.measurement_time.eq(latest)
        d.loc[group.index[~at_latest],'status']='superseded_by_later_eligible_measurement'
        d.loc[group.index[at_latest],'status']='duplicate_latest_measurement' if at_latest.sum()>1 else 'selected'
    for f in FEATURES:
        mask=d.status.eq('selected') & d.feature.eq(f);ref=reference.loc[reference.feature.eq(f)]
        if mask.any():
            cdf=reference_cdf(d.loc[mask,'reference_value'].to_numpy(float),ref)
            signal=np.maximum(0,2*cdf-1);signal[signal<=1e-12]=0
            d.loc[mask,'research_signal']=signal
    episodes=[]
    for key,g in d.groupby(KEYS,sort=True):
        row=dict(zip(KEYS,key));row['index_time']=g.index_time.iloc[0]
        selected=g.loc[g.status.eq('selected')].set_index('feature')
        for f in FEATURES: row[f]=float(selected.loc[f,'research_signal']) if f in selected.index else np.nan
        vector=np.array([row[f] for f in FEATURES]);complete=bool(np.isfinite(vector).all())
        total=float(vector.sum()) if complete else np.nan
        row.update(complete_features=complete,signal_total=total,
            active_pattern=''.join('?' if not np.isfinite(v) else '1' if v>0 else '0' for v in vector),
            network_evaluable=complete and total>0,clinical_HPO_assertion=False,clinical_prediction_validated=False,
            status='ready_research_only' if complete and total>0 else 'no_positive_reference_deviation' if complete else 'missing_or_unapproved_features')
        for f in FEATURES:row[f+'_proportion']=row[f]/total if complete and total>0 else np.nan
        episodes.append(row)
    result=pd.DataFrame(episodes)
    counts={'input_rows':len(d),'audit_rows':len(d),'selected_measurements':int(d.status.eq('selected').sum()),
        'not_selected_rows':int(d.status.ne('selected').sum()),'row_accounting_passed':len(d)==len(measurements),
        'episodes':len(result),'complete_episodes':int(result.complete_features.sum()),
        'network_evaluable_episodes':int(result.network_evaluable.sum()),'status_counts':{str(k):int(v) for k,v in d.status.value_counts().items()},
        'unresolved_identifiers':int(d.status.eq('unsupported_feature').sum()),'imputed_measurements':0,
        'reference_refitted':False,'clinical_validity_established':False,'outcomes_used':False}
    return result,d,counts

def subject_partitions(
    episodes: pd.DataFrame, *, seed: int=42, mode: str='subject_hash',
    cutoff: str | None=None, holdout_sites: list[str] | None=None,
) -> pd.DataFrame:
    """Preassign subjects reproducibly, with every visit kept in the same partition.

    This is a split registry for future studies; it does not train a model or
    establish temporal or external-site validation by itself.
    """
    if episodes.subject_id.isna().any():raise ValueError('Missing subject')
    rows=episodes[KEYS+['index_time']].drop_duplicates().copy()
    def part(subject: str) -> str:
        value=int(sha256((str(seed)+':'+str(subject)).encode('utf-8')).hexdigest()[:16],16)/2**64
        return 'train' if value<.6 else 'validation' if value<.8 else 'test'
    rows['partition']=rows.subject_id.map(part)
    if mode=='temporal':
        if cutoff is None or not pd.Series([cutoff]).str.contains(r'(?:Z|[+-]\d{2}:\d{2})$',regex=True).all():raise ValueError('Temporal cutoff needs an explicit timezone offset')
        when=pd.to_datetime(cutoff,errors='raise',utc=True)
        dates=pd.to_datetime(rows.index_time,errors='raise',utc=True)
        span=pd.DataFrame({'subject_id':rows.subject_id,'time':dates}).groupby('subject_id').time.agg(['min','max'])
        choice={s:'train' if r['max']<=when else 'test' if r['min']>when else 'excluded_spans_temporal_boundary' for s,r in span.iterrows()}
        rows['partition']=rows.subject_id.map(choice)
    elif mode=='site_holdout':
        if not holdout_sites or not set(holdout_sites)<=set(rows.site_id):raise ValueError('Named holdout sites must occur in cohort')
        if rows.groupby('subject_id').site_id.nunique().gt(1).any():raise ValueError('Cross-site subject conflict')
        rows.loc[rows.site_id.isin(holdout_sites),'partition']='test'
        other=~rows.site_id.isin(holdout_sites)
        rows.loc[other & rows.partition.eq('test'),'partition']='validation'
    elif mode!='subject_hash':raise ValueError('Unknown split mode')
    rows['split_mode']=mode;rows['training_performed']=False
    return rows

def validate_outcomes(outcomes: pd.DataFrame, episodes: pd.DataFrame) -> tuple[pd.DataFrame,dict[str, Any]]:
    """Register separate future outcomes without exposing them to the encoder."""
    required=set(KEYS+['outcome_time','endpoint','value','unit'])
    if not required<=set(outcomes):raise ValueError('Missing outcome columns')
    d=outcomes.copy()
    for k in KEYS:d[k]=d[k].astype(str)
    if d[KEYS+['endpoint','outcome_time']].duplicated().any():raise ValueError('Duplicate outcomes require explicit adjudication')
    if d.endpoint.isna().any() or d.endpoint.astype(str).str.strip().eq('').any() or d.unit.isna().any() or d.unit.astype(str).str.strip().eq('').any():raise ValueError('Outcome endpoint and units required')
    d=d.merge(episodes[KEYS+['index_time']],on=KEYS,how='left',validate='many_to_one',indicator=True)
    raw_time=d.outcome_time.astype(str);has_offset=raw_time.str.contains(r'(?:Z|[+-]\d{2}:\d{2})$',regex=True)
    d['outcome_time']=pd.to_datetime(raw_time.where(has_offset),format='mixed',errors='coerce',utc=True)
    d['numeric_value']=pd.to_numeric(d.value,errors='coerce')
    d['status']=np.select([d._merge.ne('both'),d.outcome_time.isna(),~np.isfinite(d.numeric_value),d.outcome_time.le(d.index_time)],
        ['unknown_episode','invalid_outcome_time','invalid_outcome_value','outcome_not_after_index'],default='registered_not_used_for_prediction')
    return d,{'input_rows':len(outcomes),'audit_rows':len(d),'registered_future_outcomes':int(d.status.eq('registered_not_used_for_prediction').sum()),'outcomes_in_predictor':False,'clinical_validation_performed':False}
