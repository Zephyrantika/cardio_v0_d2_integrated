"""Regression: a tie must not invalidate an otherwise reproduced baseline."""
import numpy as np

from cardio_mechanism_system.connection_audit_ranking import audited_ranking


def test_historical_tie_ranks_and_deterministic_top_k_are_both_retained():
    result = audited_ranking(['30','20','10','40'], np.array([.4,.8,.4,0.]))
    assert result.gene_id.tolist()==['20','10','30','40']
    assert result['rank'].tolist()==[1,2,2,4]
    assert result.sequential_rank.tolist()==[1,2,3,4]
    assert len(result.loc[result.sequential_rank.le(2)])==2


def test_tie_ranks_are_preserved_when_linear_potentials_are_rescaled():
    first = audited_ranking(['1','2','3'],np.array([1.,1.,0.]))
    second = audited_ranking(['1','2','3'],np.array([4.,4.,0.]))
    assert first['rank'].tolist()==second['rank'].tolist()==[1,1,3]
