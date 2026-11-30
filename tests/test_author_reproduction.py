import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.optimize import nnls
from cardio_mechanism_system.author_reproduction import (
    project_fixed_spectra, normalize_author_programs, source_memberships, control_half)


def test_fixed_H_projection_matches_independent_nnls():
    h=np.array([[.8,.2,0],[0,.3,.7]])
    x=np.array([[4.,1.,0.],[0.,2.,5.],[2.,3.,2.]])
    sd=np.array([2.,1.,3.])
    w,it,kkt=project_fixed_spectra(csr_matrix(x),sd,h,tol=1e-10,max_iter=2000)
    expected=np.array([nnls(h.T,row/sd)[0] for row in x])
    np.testing.assert_allclose(w,expected,atol=1e-7)
    assert kkt<1e-7
    with pytest.raises(ValueError):project_fixed_spectra(csr_matrix(x),np.array([0.,1.,3.]),h)


def test_author_normalization_uses_program_across_cell_denominator():
    w=np.array([[1.,3.],[6.,2.]])
    f=np.array([[.25,.75],[.75,.25]])
    np.testing.assert_allclose(normalize_author_programs(w),np.log2(1+f*1e6))
    np.testing.assert_allclose(normalize_author_programs(w*np.array([[2.],[7.]])),np.log2(1+f*1e6))
    with pytest.raises(ValueError):normalize_author_programs(np.zeros((2,2)))


def test_multitarget_expansion_preserves_physical_origins():
    c=pd.DataFrame({'cell_id':['AAA:g:c','AAA-and-BBB:g:d','BBB-TSS2:g:e','safe-targeting:g:f','CSNK2B-and-CSNK2B:g:h']})
    m=source_memberships(c)
    assert not m.duplicated(['source_cell_index','target']).any()
    assert set(m.loc[m.source_cell_index.eq(1),'target'])=={'AAA_multiTarget','BBB_multiTarget'}
    assert set(m.loc[m.target.eq('AAA-and-BBB'),'source_cell_index'])=={0,2}
    assert m.loc[m.source_cell_index.eq(4),'target'].tolist()==['CSNK2B']
    assert m.loc[m.source_cell_index.eq(3),'target'].tolist()==['negative-control']
    assert control_half('actual-cell',42)==control_half('actual-cell',42)
