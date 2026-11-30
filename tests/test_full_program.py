"""Small fixtures for full support and target-isolated learning."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from cardio_mechanism_system.full_program import (positive_full_weights,FrozenProgramSupport,target_folds,lane_responses,grouped_ridge)


def test_full_weights_preserve_more_than_100_and_audit_nonpositive():
    raw=pd.DataFrame({'p':np.r_[np.arange(1,103),0,-1]},index=[str(i) for i in range(104)])
    included,audit=positive_full_weights(raw,source='fixture')
    assert len(included)==102 and len(audit)==104
    assert included.weight.sum()==pytest.approx(1)
    assert set(audit.loc[~audit.included,'reason'])=={'nonpositive_score'}


def test_full_weights_reject_duplicate_or_nonfinite():
    with pytest.raises(ValueError):positive_full_weights(pd.DataFrame({'p':[1,2]},index=['1','1']),source='x')
    with pytest.raises(ValueError):positive_full_weights(pd.DataFrame({'p':[np.nan]},index=['1']),source='x')


def test_full_support_keeps_unsupported_and_non_gene_exact():
    w=pd.DataFrame({'gene_id':['1','2'],'program_id':['p','p'],'weight':[.25,.75]})
    nodes=pd.DataFrame({'node_id':['HP:1','1','2','3'],'node_index':[0,1,2,3],'node_type':['phenotype','gene','gene','gene']})
    s=FrozenProgramSupport.from_frame(w,nodes)
    v=np.array([1.,.1,.3,.2]);out,extra,a=s.apply(v)
    assert np.array_equal(out[[0,3]],v[[0,3]])
    expected=np.array([.25,.75])*(.25*.1+.75*.3)
    scale=np.median(v[1:3])/np.median(expected)
    np.testing.assert_allclose(out[1:3],v[1:3]+.25*scale*expected)
    np.testing.assert_array_equal(out,s.apply(v)[0]);assert a['supported_genes']==2


def test_full_support_rejects_unknown_or_duplicate_mapping():
    nodes=pd.DataFrame({'node_id':['1'],'node_index':[0],'node_type':['gene']})
    with pytest.raises(ValueError):FrozenProgramSupport.from_frame(pd.DataFrame({'gene_id':['9'],'program_id':['p'],'weight':[1.]}),nodes)
    with pytest.raises(ValueError):FrozenProgramSupport.from_frame(pd.DataFrame({'gene_id':['1','1'],'program_id':['p','p'],'weight':[.5,.5]}),nodes)


def test_target_folds_deterministic_balanced_and_all_lanes_in_one_fold():
    targets=[str(i) for i in range(53)]
    f=target_folds(targets,folds=5,seed=12)
    pd.testing.assert_frame_equal(f,target_folds(list(reversed(targets)),folds=5,seed=12))
    cells=pd.DataFrame({'gene_id':np.repeat(targets,4),'lane':list(range(4))*53}).merge(f,on='gene_id',validate='many_to_one')
    assert cells.groupby('gene_id').fold.nunique().eq(1).all()
    assert f.groupby('fold').size().max()-f.groupby('fold').size().min()<=1


def test_lane_responses_use_only_same_lane_controls_and_audit_missing():
    x=pd.DataFrame({'lane':[1,1,2,2,3],'target':['control','g','control','g','g'],'n_cells':[100,20,100,20,20],
        'is_control':[True,False,True,False,False],'p':[20.,10.,80.,10.,10.]})
    y,a=lane_responses(x,['p'],minimum_target_cells=20,minimum_control_cells=100,minimum_lanes=2)
    np.testing.assert_allclose(y.p,[.3,-.3])
    assert a.loc[a.lane.eq(3),'reason'].item()=='insufficient_same_lane_controls'
    z,b=lane_responses(x,['p'],minimum_target_cells=20,minimum_control_cells=100,minimum_lanes=3)
    assert z.empty and not b.included.any()


def test_ridge_matches_train_only_fit_with_extreme_heldout_value():
    x=pd.DataFrame({'x':[0.,1.,2.,3.,1000.,1001.]},index=[str(i) for i in range(6)])
    y=pd.DataFrame({'p':[0.,2.,4.,6.,8.,10.]},index=x.index)
    folds=pd.DataFrame({'gene_id':x.index,'fold':[0,0,1,1,2,2]})
    pred,a=grouped_ridge(x,y,folds,alpha=10)
    train=np.array([True,True,True,True,False,False]);scale=StandardScaler().fit(x.to_numpy()[train])
    expected=Ridge(alpha=10).fit(scale.transform(x.to_numpy()[train]),y.to_numpy()[train]).predict(scale.transform(x.to_numpy()[~train])).ravel()
    actual=pred.loc[pred.fold.eq(2)&pred.method.eq('ridge'),'predicted'].to_numpy()
    np.testing.assert_allclose(actual,expected)
    assert pred.loc[pred.fold.eq(2)&pred.method.eq('training_target_mean'),'predicted'].eq(3).all()
    assert a.target_overlap.eq(0).all()


def test_ridge_rejects_target_leakage_duplicates():
    x=pd.DataFrame({'a':[1,2]},index=['1','1']);y=pd.DataFrame({'p':[1,2]},index=['1','1'])
    with pytest.raises(ValueError):grouped_ridge(x,y,pd.DataFrame({'gene_id':['1','1'],'fold':[0,1]}))
