"""Scientific contracts for optional frozen-cell-program selectors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from cardio_mechanism_system.program_repair import (
    member_signature, program_components, program_gene_scores, score_fixed_members,
)


def fixture():
    nodes = pd.DataFrame({'node_type': ['gene'] * 6 + ['phenotype'],
        'node_id': [str(i) for i in range(1, 7)] + ['HP:1'], 'node_index': range(7)})
    weights = pd.DataFrame({'program_id': ['p'] * 6, 'gene_id': [str(i) for i in range(1, 7)], 'weight': [1 / 6] * 6})
    graph = csr_matrix((np.ones(8), ([0,1,1,2,2,3,3,4], [1,0,2,1,3,2,4,3])), shape=(7,7))
    return nodes, weights, graph


def test_components_preserve_only_real_edges_and_audit_isolated_gene():
    nodes, weights, graph = fixture()
    modules, audit = program_components(weights, nodes, graph, np.ones(7))
    assert modules.gene_ids.iloc[0] == ['1','2','3','4','5']
    assert set(audit.gene_id) == set(weights.gene_id)
    assert not audit.loc[audit.gene_id.eq('6'), 'included'].item()
    graph.data[:] = 0  # sparse explicit zeros cannot create physical edges
    modules, audit = program_components(weights, nodes, graph, np.ones(7))
    assert modules.empty and not audit.included.any()


def test_program_support_does_not_invent_missing_genes_or_leak_phenotype_nodes():
    nodes, weights, _ = fixture()
    potentials = pd.Series(np.arange(1,8,dtype=float), index=[str(i) for i in range(1,8)])
    result = program_gene_scores(weights, potentials).set_index('gene_id')
    assert result.loc['7','M0_Leiden'] == 7
    assert result.loc['7','M1_program_connected'] == 0
    assert not result.loc['7','program_supported']
    assert result.loc['1','M1_program_connected'] == pytest.approx(3.5 / 6)
    assert member_signature(['2','1']) == member_signature(['1','2','1'])


def test_duplicate_program_gene_cannot_double_count_support():
    nodes, weights, graph = fixture()
    with pytest.raises(ValueError, match='repeated'):
        program_components(pd.concat([weights, weights.iloc[:1]]), nodes, graph, np.ones(7))
    broken = weights.copy(); broken.loc[0,'weight'] = -1
    with pytest.raises(ValueError, match='positive'):
        program_gene_scores(broken, pd.Series(np.ones(6), index=weights.gene_id))


def test_heldout_extreme_expression_cannot_change_train_scale():
    genes = [str(i) for i in range(1,6)]
    x = pd.DataFrame({'gene_id': genes, 'train1': [0.] * 5, 'train2': [2.] * 5, 'test': [101.] * 5})
    members = pd.DataFrame({'module_key': ['p'] * 5, 'gene_id': genes})
    score, audit = score_fixed_members(x, members, train_samples=['train1','train2'])
    assert score.set_index('sample_id').loc['test','score'] == 100
    x['test'] = 1001.
    score2, _ = score_fixed_members(x, members, train_samples=['train1','train2'])
    assert np.allclose(score.loc[score.sample_id.ne('test'),'score'], score2.loc[score2.sample_id.ne('test'),'score'])
    assert audit.evaluable.all()


def test_coverage_gate_retains_exclusions_without_zero_filling():
    x = pd.DataFrame({'gene_id':['1','2'], 'a':[0.,1.], 'b':[1.,2.]})
    members = pd.DataFrame({'module_key':['p']*5, 'gene_id':['1','2','3','4','5']})
    score, audit = score_fixed_members(x, members)
    assert score.empty and len(audit) == 5 and not audit.used.any()
