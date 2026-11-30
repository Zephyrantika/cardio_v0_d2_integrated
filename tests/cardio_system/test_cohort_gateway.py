"""Synthetic ingestion tests; all values are artificial, not clinical guidance."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from cardio_mechanism_system.cohort_gateway import (FEATURES,REQUIRED,compatibility_template,encode_cohort,subject_partitions,validate_outcomes)

@pytest.fixture
def cohort():
    d=pd.DataFrame([{'subject_id':'synthetic_001','site_id':'test','visit_id':'v1','index_time':'2020-02-01T00:00:00Z',
        'measurement_time':'2020-01-01T00:00:00Z','feature':f,'value':8.,'unit':'mg/L' if f=='hs_crp' else 'mg/dL','assay_scale':'synthetic_lab'} for f in FEATURES])
    reference=pd.concat([pd.DataFrame({'feature':f,'value':[1.,5.,10.],'cdf':[.1,.5,.9]}) for f in FEATURES],ignore_index=True)
    policy=compatibility_template();policy.update(approved=True,reviewer='synthetic_test_reviewer',reference_id='synthetic_fixture',population='synthetic_only',assay_scale='synthetic_lab')
    for r in policy['rules']:r.update(slope=1.,intercept=0.,minimum=0.,maximum=100.)
    return d,reference,policy

def test_private_default_disabled_even_with_spoofed_public_scale(cohort):
    d,ref,_=cohort;d['assay_scale']='NHANES_2017'
    e,a,q=encode_cohort(d,ref)
    assert not e.network_evaluable.any() and not a.research_signal.notna().any()
    assert a.status.eq('laboratory_comparability_not_approved').all() and q['imputed_measurements']==0

def test_approved_comparability_is_not_clinical_calibration(cohort):
    d,ref,policy=cohort;e,a,q=encode_cohort(d,ref,compatibility=policy)
    assert e.network_evaluable.all() and np.isclose(e.signal_total.iloc[0],1.44)
    assert np.allclose(e[[f+'_proportion' for f in FEATURES]],1/3)
    assert not e.clinical_HPO_assertion.any() and not q['clinical_validity_established']
    assert q['row_accounting_passed'] and len(a)==3

@pytest.mark.parametrize('feature,unit,raw,expected',[('ldl_c','mmol/L',.02586*8,8),('uric_acid','umol/L',59.48*8,8),('hs_crp','mg/dL',.8,8)])
def test_unit_conversion_is_explicit(cohort,feature,unit,raw,expected):
    d,ref,policy=cohort;d.loc[d.feature.eq(feature),['unit','value']]=[unit,raw]
    _,audit,_=encode_cohort(d,ref,compatibility=policy)
    assert np.isclose(audit.loc[audit.feature.eq(feature),'canonical_value'].iloc[0],expected)

@pytest.mark.parametrize('column,value,reason',[('value',np.nan,'missing_or_nonfinite_value'),('value',np.inf,'missing_or_nonfinite_value'),
    ('value',-1,'negative_measurement'),('unit','unknown','unsupported_unit'),('measurement_time','wrong','invalid_measurement_time'),
    ('measurement_time','2021-01-01T00:00:00Z','measurement_after_index'),('measurement_time','2010-01-01T00:00:00Z','measurement_outside_lookback'),
    ('feature','unsupported','unsupported_feature'),('assay_scale','unknown','laboratory_comparability_not_approved')])
def test_rejected_measurements_keep_row_audit_without_zero_imputation(cohort,column,value,reason):
    d,ref,p=cohort;d.loc[0,column]=value;e,a,q=encode_cohort(d,ref,compatibility=p)
    assert a.status.iloc[0]==reason and pd.isna(a.research_signal.iloc[0])
    assert not e.network_evaluable.any() and q['input_rows']==q['audit_rows']==3

def test_latest_past_only_selection_and_tie_rejection(cohort):
    d,ref,p=cohort;older=d.iloc[[0]].copy();older['measurement_time']='2019-12-31T00:00:00Z'
    future=d.iloc[[0]].copy();future['measurement_time']='2020-02-02T00:00:00Z'
    e,a,_=encode_cohort(pd.concat([d,older,future],ignore_index=True),ref,compatibility=p)
    assert e.network_evaluable.all();assert a.status.tolist()[-2:]==['superseded_by_later_eligible_measurement','measurement_after_index']
    tied=pd.concat([d,d.iloc[[0]]],ignore_index=True);e,a,_=encode_cohort(tied,ref,compatibility=p)
    assert not e.network_evaluable.any() and a.status.eq('duplicate_latest_measurement').sum()==2

def test_missing_feature_and_zero_signal_have_distinct_states(cohort):
    d,ref,p=cohort;e,_,_=encode_cohort(d.iloc[:2],ref,compatibility=p)
    assert e.status.iloc[0]=='missing_or_unapproved_features' and pd.isna(e.signal_total.iloc[0])
    d['value']=1.;e,_,_=encode_cohort(d,ref,compatibility=p)
    assert e.status.iloc[0]=='no_positive_reference_deviation' and e.signal_total.iloc[0]==0

def test_hsCRP_public_support_gate_and_lab_support(cohort):
    d,ref,p=cohort;d.loc[d.feature.eq('hs_crp'),'value']=21
    _,a,_=encode_cohort(d,ref,compatibility=p);assert a.status.eq('outside_public_common_support_hsCRP').sum()==1
    d.loc[0,'value']=101;_,a,_=encode_cohort(d,ref,compatibility=p);assert a.status.iloc[0]=='outside_reviewed_laboratory_support'

@pytest.mark.parametrize('patch',[{'reviewer':''},{'reference_id':''},{'population':''},{'target_scale':'unknown'},{'schema_version':2}])
def test_invalid_approved_contract_rejected(cohort,patch):
    d,ref,p=cohort;p.update(patch)
    with pytest.raises(ValueError):encode_cohort(d,ref,compatibility=p)

@pytest.mark.parametrize('field,value',[('slope',0),('minimum',-1),('maximum',0),('intercept',np.nan),('slope',None)])
def test_bad_numeric_transform_rejected(cohort,field,value):
    d,ref,p=cohort;p['rules'][0][field]=value
    with pytest.raises(ValueError):encode_cohort(d,ref,compatibility=p)

def test_subject_partitions_hold_all_visits_and_sites_conflicts_fail(cohort):
    d,ref,p=cohort;second=d.copy();second['visit_id']='v2';both=pd.concat([d,second],ignore_index=True)
    e,_,_=encode_cohort(both,ref,compatibility=p);split=subject_partitions(e)
    assert split.partition.nunique()==1 and split.equals(subject_partitions(e))
    both.loc[3:,'site_id']='another'
    with pytest.raises(ValueError,match='multiple sites'):encode_cohort(both,ref,compatibility=p)

def test_outcomes_remain_separate_and_future_only(cohort):
    d,ref,p=cohort;e,_,_=encode_cohort(d,ref,compatibility=p)
    outcome=pd.DataFrame([{'subject_id':'synthetic_001','site_id':'test','visit_id':'v1','outcome_time':'2021-02-01T00:00:00Z',
        'endpoint':'synthetic_IVUS','value':3.,'unit':'synthetic_units'}])
    a,q=validate_outcomes(outcome,e);assert q['registered_future_outcomes']==1 and not q['outcomes_in_predictor']
    outcome.loc[0,'outcome_time']='2020-01-01T00:00:00Z';a,q=validate_outcomes(outcome,e)
    assert a.status.iloc[0]=='outcome_not_after_index' and q['registered_future_outcomes']==0
    d['label']=1
    with pytest.raises(ValueError,match='separately'):encode_cohort(d,ref,compatibility=p)

def test_inconsistent_visit_time_or_empty_keys_rejected(cohort):
    d,ref,p=cohort;d.loc[0,'index_time']='2020-03-01T00:00:00Z'
    with pytest.raises(ValueError,match='Inconsistent'):encode_cohort(d,ref,compatibility=p)
    d.loc[0,'subject_id']=''
    with pytest.raises(ValueError,match='Missing cohort key'):encode_cohort(d,ref,compatibility=p)

def test_temporal_subject_overlap_is_excluded_not_leaked():
    e=pd.DataFrame({'subject_id':['a','a','b','c'],'site_id':['x']*4,'visit_id':['v1','v2','v1','v1'],
        'index_time':['2020-01-01T00:00:00Z','2022-01-01T00:00:00Z','2019-01-01T00:00:00Z','2023-01-01T00:00:00Z']})
    split=subject_partitions(e,mode='temporal',cutoff='2021-01-01T00:00:00Z')
    assert split.partition.tolist()==['excluded_spans_temporal_boundary']*2+['train','test']
    assert split.groupby('subject_id').partition.nunique().eq(1).all()

def test_named_site_is_held_out_without_subject_crossing():
    e=pd.DataFrame({'subject_id':['a','b','c'],'site_id':['one','two','one'],'visit_id':['v1']*3,
        'index_time':['2020-01-01T00:00:00Z']*3})
    split=subject_partitions(e,mode='site_holdout',holdout_sites=['two'])
    assert split.loc[split.site_id.eq('two'),'partition'].eq('test').all()
    assert not split.loc[split.site_id.ne('two'),'partition'].eq('test').any()
    with pytest.raises(ValueError,match='occur'):subject_partitions(e,mode='site_holdout',holdout_sites=['unknown'])

def test_naive_dates_are_not_silently_accepted_as_UTC(cohort):
    d,ref,p=cohort;d.loc[0,'measurement_time']='2020-01-01 00:00:00'
    _,audit,_=encode_cohort(d,ref,compatibility=p)
    assert audit.status.iloc[0]=='invalid_measurement_time'
    d['index_time']='2020-02-01'
    with pytest.raises(ValueError,match='index_time'):encode_cohort(d,ref,compatibility=p)

def test_truthy_approval_string_does_not_enable_private_mapping(cohort):
    d,ref,p=cohort;p['approved']='true'
    with pytest.raises(ValueError,match='boolean'):encode_cohort(d,ref,compatibility=p)
