"""Synthetic checks for named identities and response construction."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from cardio_mechanism_system.cell_identity import (parse_cell_name,identity_eligible,log_normalize_counts,remove_target_contribution,control_embedding,hash_controls)


def test_author_names_encode_global_lane_without_position():
    a=parse_cell_name('LDLR:ACGT:AAACCCAAGAAGTCAT-scRNAseq_2kG_2PMDox1_6')
    assert a['lane']==12 and a['guide_CBC']=='AAACCCAAGAAGTCAT-12'
    b=parse_cell_name('negative-control:ACGT:AAACCCAAGAAGTCAT-scRNAseq_2kG_11AMDox_2')
    assert b['lane']==2
    assert not parse_cell_name('12345')['parsed']
    assert not parse_cell_name('g:x:ACGT-scRNAseq_2kG_11AMDox_7')['parsed']


def test_conflicting_named_target_rejected_and_explicit_controls_only():
    cells=pd.DataFrame([parse_cell_name(s) for s in ['LDLR:g:AAAA-scRNAseq_2kG_11AMDox_1','negative-control:g:CCCC-scRNAseq_2kG_11AMDox_1','APOE:g:GGGG-scRNAseq_2kG_11AMDox_1']])
    guides=pd.DataFrame({'X10x_cbc':['AAAA-1','CCCC-1','GGGG-1'],'gene_symbol':['APOE','safe-targeting','APOE'],'max_umi_ct':[8,8,3],'X2nd_place_umi_ct':[1,1,0]})
    x=identity_eligible(cells,guides,controls=['negative-control','safe-targeting'])
    assert x.included_identity.tolist()==[False,True,False]
    assert x.identity_reason.tolist()==['target_label_conflict','included','not_author_guide_singlet']
    with pytest.raises(ValueError):identity_eligible(cells,pd.concat([guides,guides.iloc[:1]]),controls=[])


def test_normalization_uses_all_source_transcripts_including_unmapped():
    x=sparse.csr_matrix([[2.,3.],[0.,4.]])
    y=log_normalize_counts(x,np.array([10.,20.]))
    np.testing.assert_allclose(y.toarray(),np.log1p([[2000.,3000.],[0.,2000.]]))
    assert sparse.issparse(y)


def test_self_transcript_only_change_is_removed_from_both_sides():
    w=np.array([.3,.7]);target=.2;control=1.1
    raw=(target-control)*w
    np.testing.assert_allclose(remove_target_contribution(raw,target_mean=target,control_mean=control,weights=w),0,atol=1e-15)
    real_other=np.array([.08,-.02])
    np.testing.assert_allclose(remove_target_contribution(raw+real_other,target_mean=target,control_mean=control,weights=w),real_other)


def test_control_gram_matches_centered_svd_gene_subspace():
    x=np.random.default_rng(4).uniform(size=(12,7))
    features,a=control_embedding(sparse.csr_matrix(x),components=3)
    _,_,vt=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    np.testing.assert_allclose(features@features.T,vt[:3].T@vt[:3],atol=1e-10)
    assert a['fit_uses_perturbation_cells'] is False


def test_control_hash_sampling_excludes_perturbed_and_conflicted_cells():
    x=pd.DataFrame({'cell_id':['a','b','c','d'],'included_identity':[True,True,False,True],'is_control':[True,False,True,True],'lane':[1,1,2,2]})
    take=hash_controls(x,per_lane=2,maximum=10,seed=1)
    assert set(take)=={0,3}
