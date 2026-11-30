"""Small synthetic sources and study-separated linear comparator contracts."""
import itertools
import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu,hypergeom
from cardio_mechanism_system.functional_transfer import (
    parse_lucero_word_pages,pubchem_primary_frames,rank_feature_matrix,
    train_linear_comparator,continuous_rank_tests,tie_sensitivity,
)
from cardio_mechanism_system.ranking import rank_scores
from cardio_mechanism_system.translation_validation import map_functional_table,ranking_tests


def words(rank,symbol,guides,summary,y=20):
    tokens=[str(rank),symbol,*guides,str(summary)];centers=[80,155,220,270,320,370,470]
    return [(x-5,y,x+5,y+10,str(t),0,0,0) for x,t in zip(centers,tokens) if t!='']


def test_pdf_blanks_keep_guide_positions_and_published_summary():
    rows,q= parse_lucero_word_pages([words(1,'A',[4,2,'',''],3)+words(2,'B',[3,2,1,0],2,y=40)],expected_count=2)
    assert rows.available_guide_count.tolist()==[2,4]
    assert np.isnan(rows.guide_3_lfc.iloc[0]) and rows.effect.tolist()==[-3,-2]
    assert q['complete_contiguous_ranks'] and q['published_average_disagreement_rows']==0


@pytest.mark.parametrize('ranks',[[1,3],[2],[1]])
def test_pdf_rejects_missing_primary_ranks(ranks):
    with pytest.raises(ValueError):
        parse_lucero_word_pages([sum([words(r,'A',[3,2,1,0],2,y=20+i*20) for i,r in enumerate(ranks)],[])],expected_count=2)


def test_pdf_selected_secondary_table_not_part_of_primary_universe():
    rows,q=parse_lucero_word_pages([words(1,'A',[3,2,1,0],2)+words(1,'SELECTED',[99,99,99,99],99,y=40)],expected_count=1)
    assert len(rows)==1 and rows.published_symbol.tolist()==['A'] and q['secondary_selected_tables_excluded']


def test_pdf_published_anomalies_are_flagged_without_recomputing_endpoint():
    r,q=parse_lucero_word_pages([words(1,'A',[1,3,2,0],7)],expected_count=1)
    assert r.effect.iloc[0]==-7 and q['guide_order_non_descending_rows']==1 and q['published_average_disagreement_rows']==1


@pytest.mark.parametrize('summary',['nan','','bad'])
def test_pdf_missing_or_nonfinite_summary_fails(summary):
    with pytest.raises(ValueError):parse_lucero_word_pages([words(1,'A',[3,2,1,0],summary)],expected_count=1)


def source(outcomes=('Active','Inactive','Probe')):
    return pd.DataFrame({'PUBCHEM_RESULT_TAG':['1','2','3'],'PUBCHEM_SID':['10','11','12'],
        'PUBCHEM_ACTIVITY_OUTCOME':list(outcomes),'PUBCHEM_NCBI_GENE_ID':['1','2','1'],'Gene Symbol':['A','B','A'],
        'Robust Z-Score 1':['0','-3','-10'],'Robust Z-Score 2':['0','-3','-10'],'Robust Z-Score 3':['0','0','-10']})


def test_depositor_class_not_redefined_by_replicate_rule():
    primary,controls,q=pubchem_primary_frames([source()])
    assert primary.author_hit.tolist()==[True,False] and q['author_rule_disagreement_rows']==2
    assert len(controls)==1 and q['row_accounting_passed']


def test_probe_removed_before_duplicate_resolution_preserves_ordinary_gene():
    p,ctrl,q=pubchem_primary_frames([source()])
    c=pd.DataFrame({'gene_id':['1','2'],'gene_symbol':['A','B'],'Synonyms':['-','-']})
    _,m,audit=map_functional_table(p,c,symbol='Gene Symbol',ncbi_id='PUBCHEM_NCBI_GENE_ID')
    assert m.gene_id.tolist()==['1','2'] and audit['duplicate_canonical_rows']==0


def test_source_metadata_and_missing_replicates_accounted():
    d=source();d.loc[0,'Robust Z-Score 2']='';meta=d.iloc[[0]].copy();meta['PUBCHEM_RESULT_TAG']='RESULT_TYPE'
    p,ctrl,q=pubchem_primary_frames([pd.concat([meta,d])])
    assert q['input_source_rows']==3 and not p.numeric_valid.iloc[0] and np.isnan(p.effect.iloc[0])


@pytest.mark.parametrize('kind',['duplicate_sid','unknown_outcome'])
def test_pubchem_invalid_identity_or_category_fails(kind):
    d=source()
    if kind=='duplicate_sid':d.loc[1,'PUBCHEM_SID']='10'
    else:d.loc[1,'PUBCHEM_ACTIVITY_OUTCOME']='invented'
    with pytest.raises(ValueError):pubchem_primary_frames([d])


def test_feature_ties_equal_and_invariant_to_numeric_gene_order():
    a=rank_scores(['1','2','3','4'],np.array([5,0,0,0]))
    f=rank_feature_matrix({'a':a},['a']).set_index('gene_id')
    assert f.loc['1','a']==1 and f.loc[['2','3','4'],'a'].nunique()==1
    assert np.isclose(f.loc['2','a'],1/3)


def test_feature_universe_mismatch_fails():
    a=rank_scores(['1','2'],np.array([1,0]));b=rank_scores(['2','3'],np.array([1,0]))
    with pytest.raises(ValueError):rank_feature_matrix({'a':a,'b':b},['a','b'])


def config():
    return {'features':['a','b'],'model':{'algorithm':'LogisticRegression','C':1.,'class_weight':'balanced','solver':'lbfgs','max_iter':1000,'random_state':42,'fit_intercept':True}}


def training_fixture():
    f=pd.DataFrame({'gene_id':[str(i) for i in range(1,21)],'a':np.linspace(0,1,20),'b':np.linspace(1,0,20)**2})
    train=pd.DataFrame({'gene_id':f.gene_id[:10],'neg|fdr':[.001,.01,.5,.8,.7,.2,.3,.4,.6,.9]})
    return train,f


def test_legacy_fit_is_deterministic_and_score_matches_saved_coefficients():
    t,f=training_fixture();r,w,q=train_linear_comparator(t,f,config());r2,w2,q2=train_linear_comparator(t,f,config())
    assert r.equals(r2) and w.equals(w2) and q==q2
    expected=f[['a','b']].to_numpy()@w.coefficient.to_numpy()+q['intercept']
    assert np.allclose(r.set_index('gene_id').reindex(f.gene_id).score,expected)
    assert q['training_rows']==10 and q['training_positive_genes']==2 and not q['new_test_study_outcomes_used']
    assert len(r)==20 and not q['clinical_probability']


@pytest.mark.parametrize('kind',['duplicate','invalid_fdr','missing_feature','single_class'])
def test_legacy_training_contract_rejects_bad_inputs(kind):
    t,f=training_fixture()
    if kind=='duplicate':t=pd.concat([t,t.iloc[[0]]])
    elif kind=='invalid_fdr':t.loc[0,'neg|fdr']=np.nan
    elif kind=='missing_feature':f=f.iloc[1:]
    else:t['neg|fdr']=.9
    with pytest.raises(ValueError):train_linear_comparator(t,f,config())


def test_new_assay_columns_do_not_enter_legacy_fit():
    t,f=training_fixture();base=train_linear_comparator(t,f,config())[0]
    t['new_assay_hit']=True;t['future_clinical_event']=np.arange(len(t))
    assert train_linear_comparator(t,f,config())[0].equals(base)


def test_binary_tie_bounds_match_every_possible_selection():
    genes=[str(i) for i in range(1,7)];r=rank_scores(genes,np.zeros(6))
    a=pd.DataFrame({'gene_id':genes,'author_hit':[True,True,False,False,False,False],'effect':[-1.]*6})
    t=pd.DataFrame([{'endpoint':'x','method':'m','k':3,'direction':'KO_decreases_uptake','test_type':'ranking_binary','p_nominal':.5}])
    b=tie_sensitivity(t,{'x':a},{'m':r}).iloc[0]
    ps=[hypergeom.sf(sum(a.set_index('gene_id').loc[list(ids)].author_hit)-1,6,2,3) for ids in itertools.combinations(genes,3)]
    assert b.tie_min_hits==0 and b.tie_max_hits==2 and np.isclose(b.p_tie_best,min(ps)) and np.isclose(b.p_tie_worst,max(ps))


@pytest.mark.parametrize('direction,alt',[('KO_decreases_uptake','less'),('KO_increases_uptake','greater')])
def test_continuous_tie_bounds_match_every_possible_selection(direction,alt):
    genes=[str(i) for i in range(1,7)];r=rank_scores(genes,np.array([2,1,1,1,1,0]))
    a=pd.DataFrame({'gene_id':genes,'effect':[-3,-2,0,0,2,3]})
    t=pd.DataFrame([{'endpoint':'x','method':'m','k':3,'direction':direction,'test_type':'ranking_continuous','p_nominal':.5}])
    b=tie_sensitivity(t,{'x':a},{'m':r}).iloc[0];ps=[]
    for pair in itertools.combinations(genes[1:5],2):
        sel=a.gene_id.isin(['1',*pair]);ps.append(mannwhitneyu(a.loc[sel,'effect'],a.loc[~sel,'effect'],alternative=alt,method='asymptotic').pvalue)
    assert np.isclose(b.p_tie_best,min(ps)) and np.isclose(b.p_tie_worst,max(ps))


def test_continuous_tests_keep_fixed_measured_universe_and_readout_sign():
    genes=[str(i) for i in range(1,601)];r=rank_scores(genes,np.arange(600.,0,-1))
    a=pd.DataFrame({'gene_id':genes[20:],'effect':np.arange(580.)})
    tests,c=continuous_rank_tests(a,{'fixed':r},'x')
    assert len(tests)==4 and all(t['measured_universe']==580 for t in tests)
    assert tests[0]['p_nominal']<1e-20 and tests[1]['p_nominal']>.9
    assert c.rho_score_vs_signed_effect.iloc[0]<-.99
