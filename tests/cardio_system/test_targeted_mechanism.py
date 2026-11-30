"""Synthetic disease-budget and phenotype-null tests."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.targeted_mechanism import limit_disease_contributions,matched_phenotype_pool,concentration_statistic,source_dependency


def test_cap_limits_multiple_disease_budget_and_flags_single_source() -> None:
    frame=pd.DataFrame({'hpo_id':['H1']*3+['H2'],'disease_id':['D1','D1','D2','D3'],
        'gene_id':['1','2','3','1'],'contribution':[4.,4.,2.,5.]})
    changed,audit=limit_disease_contributions(frame)
    assert changed.loc[changed.hpo_id.eq('H1')].groupby('disease_id').contribution.sum().to_dict()=={'D1':2.,'D2':2.}
    assert changed.loc[changed.hpo_id.eq('H2'),'contribution'].iloc[0]==5
    assert audit.loc[audit.hpo_id.eq('H2'),'single_disease_source'].all()
    assert not changed.independent_study_contribution.any()
    d=source_dependency({'1','2','3'},'H1',changed)
    assert d['dominant_fraction']==.5
    with pytest.raises(ValueError): limit_disease_contributions(pd.concat([frame,frame.iloc[:1]]))


def test_null_matching_excludes_query_and_forbidden_terms() -> None:
    nodes=pd.DataFrame({'node_id':['H1','H2','H3','H4','1','2'],'node_type':['phenotype']*4+['gene']*2,'node_index':np.arange(6)})
    hg=csr_matrix(([1,1,1,1,1],([0,0,1,1,2],[4,5,4,5,4])),shape=(6,6))
    pool=matched_phenotype_pool(nodes,{'hpo_gene':hg,'hpo_hpo':csr_matrix((6,6))},'H1',{'H2'},pool_size=100)
    assert pool.node_id.tolist()==['H3']
    assert pool.direct_gene_degree.tolist()==[1]
    assert concentration_statistic(np.array([0.,0.,0.,0.,3.,1.]),np.array([4,5]),top=1)==.75
