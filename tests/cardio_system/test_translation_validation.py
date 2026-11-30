"""Synthetic mapping, universe and frozen-ranking external assay checks."""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from cardio_mechanism_system.translation_validation import map_functional_table,module_tests,ranking_tests

def test_explicit_entrez_date_corrupted_symbol_and_conflict_mapping():
    candidates=pd.DataFrame({'gene_id':['1','2','3'],'gene_symbol':['A','B','C'],'Synonyms':['OLD_A|SHARED','SHARED','-']})
    source=pd.DataFrame({'symbol':['43525','A','OLD_A','SHARED','UNKNOWN'],'entrez':['1','2','','','999'],
        'numeric_valid':[True]*5,'effect':[1.]*5})
    full,measured,qc=map_functional_table(source,candidates,symbol='symbol',ncbi_id='entrez')
    assert full.mapping_status.iloc[0]=='explicit_canonical_NCBI'
    assert full.exclusion_reason.iloc[1]=='published_NCBI_symbol_conflict'
    assert full.exclusion_reason.iloc[3]=='ambiguous_symbol'
    assert measured.empty and qc['duplicate_canonical_rows']==2 and qc['row_accounting_passed']

def test_no_numeric_symbol_as_gene_id_and_no_best_duplicate_selection():
    c=pd.DataFrame({'gene_id':['1','2'],'gene_symbol':['A','B'],'Synonyms':['OLD_A','-']})
    d=pd.DataFrame({'symbol':['A','OLD_A','1','B'],'numeric_valid':[True,True,True,False],'effect':[1,100,1,np.nan]})
    full,measured,q=map_functional_table(d,c,symbol='symbol')
    assert measured.empty and full.exclusion_reason.iloc[2]=='unresolved_symbol' and q['input_rows']==4

def test_measured_module_universe_and_direction_tests():
    d=pd.DataFrame({'gene_id':['1','2','3','4','5'],'effect':[-5,-4,1,2,3],'author_hit':[True,True,False,False,True]})
    tests,card=module_tests(d,{'1','2','UNMEASURED'},'synthetic',binary=True)
    neg=next(r for r in tests if r['test_type']=='module_binary' and r['direction']=='KO_decreases_uptake')
    assert neg['measured_selected']==2 and neg['assay_hits_selected']==2
    assert np.isclose(neg['p_nominal'],hypergeom.sf(1,5,2,2))
    cont=[r for r in tests if r['test_type']=='module_continuous']
    assert cont[0]['p_nominal']<cont[1]['p_nominal'] and set(card.gene_id)=={'1','2'}

def test_zero_module_coverage_is_not_nonhit_or_positive_result():
    d=pd.DataFrame({'gene_id':['1','2'],'effect':[-1,1],'author_hit':[True,True]})
    rows,card=module_tests(d,{'3'},'synthetic',binary=True)
    assert card.empty and all(not r['evaluable'] and pd.isna(r['p_nominal']) for r in rows)

def test_fixed_ranking_excludes_unmeasured_and_retains_boundary_ties():
    genes=[str(i) for i in range(600)]
    ranks=pd.DataFrame({'gene_id':genes,'score':np.zeros(600),'rank':np.arange(1,601)})
    assay=pd.DataFrame({'gene_id':genes[50:],'effect':[-1.]*550,'author_hit':[True]+[False]*549})
    tests=ranking_tests(assay,{'fixed':ranks},'synthetic')
    assert len(tests)==4 and all(r['measured_universe']==550 for r in tests)
    assert tests[0]['boundary_crosses_tie'] and np.isclose(tests[0]['tie_expected_hits'],100/550)
