"""Do not turn cell conditions, continuous values or missingness into replication."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.endpoint_concordance import (
    endpoint_directions,build_endpoint_links,summarize_endpoint_support,
)


def _links():
    registry=pd.DataFrame(dict(assay_id=['a','b','c','d'],study_id=['s1','s1','s2','s3'],
        study_role=['core_hepatic']*3+['auxiliary']))
    candidates=pd.DataFrame(dict(query=['lipid','urate','lipid_inflammation'],gene_id=['1']*3))
    facts=pd.DataFrame(dict(assay_id=['a','b','c','d'],gene_id=['1']*4,effect=[1.]*4,
        binary_defined=[True]*4,detected_increase=[True]*4,detected_decrease=[False]*4))
    return candidates,facts,registry


def test_two_conditions_from_one_study_do_not_make_two_studies():
    c,f,r=_links();f.loc[f.assay_id.eq('c'),'detected_increase']=False
    s,st=summarize_endpoint_support(build_endpoint_links(c,f,r))
    x=s.loc[s['query'].eq('lipid')].iloc[0]
    assert x.core_increase_detected_studies==1 and not x.multi_study_directional_detection
    assert x.auxiliary_detected_studies==1


def test_same_direction_in_two_core_studies_is_descriptive_support_only():
    c,f,r=_links();s,_=summarize_endpoint_support(build_endpoint_links(c,f,r))
    x=s.loc[s['query'].eq('lipid')].iloc[0]
    assert x.multi_study_directional_detection
    assert not s.validated_mechanism.any() and not s.independent_validation.any()


def test_opposite_detections_block_multi_study_same_direction_label():
    c,f,r=_links();f.loc[f.assay_id.eq('b'),['detected_increase','detected_decrease']]=[False,True]
    s,st=summarize_endpoint_support(build_endpoint_links(c,f,r))
    x=s.loc[s['query'].eq('lipid')].iloc[0]
    assert x.core_direction_conflict and not x.multi_study_directional_detection
    assert st.within_study_direction_conflict.any()


def test_missing_and_continuous_only_results_do_not_become_nonhits():
    c,f,r=_links();f=f.iloc[:1].copy();f['binary_defined']=False
    f[['detected_increase','detected_decrease']]=pd.NA
    links=build_endpoint_links(c,f,r);s,_=summarize_endpoint_support(links)
    assert links.loc[links.assay_id.eq('b'),'detected_increase'].isna().all()
    assert not links.is_confirmed_disease_negative.any()
    assert not s.multi_study_directional_detection.any()
    assert s.loc[s['query'].eq('lipid'),'core_studies_with_binary_definition'].iloc[0]==0


def test_urate_cannot_borrow_LDL_support_and_joint_query_only_matches_lipid():
    c,f,r=_links();links=build_endpoint_links(c,f,r);s,_=summarize_endpoint_support(links)
    assert not s.loc[s['query'].eq('urate'),'multi_study_directional_detection'].any()
    assert not links.loc[links['query'].eq('lipid_inflammation'),'endpoint_covers_all_query_components'].any()


def test_binary_outcomes_respect_author_rule_and_leave_continuous_unclassified():
    f=endpoint_directions(np.array([1.,-2.]),binary_kind='none')
    assert f.detected_increase.isna().all()
    f=endpoint_directions(np.array([1.,-2.]),binary_kind='author_hit_signed',hit=np.array([True,False]))
    assert f.detected_increase.tolist()==[True,False] and not f.detected_decrease.any()
    f=endpoint_directions(np.array([1.,-2.]),binary_kind='directional_fdr',
        decrease_fdr=np.array([.2,.01]),increase_fdr=np.array([.02,.9]))
    assert f.detected_decrease.tolist()==[False,True]


def test_invalid_direction_probabilities_and_duplicate_facts_are_rejected():
    with pytest.raises(ValueError):
        endpoint_directions(np.array([1.]),binary_kind='directional_fdr',
            decrease_fdr=np.array([np.nan]),increase_fdr=np.array([.01]))
    c,f,r=_links()
    with pytest.raises(ValueError):
        build_endpoint_links(c,pd.concat([f,f.iloc[:1]]),r)
