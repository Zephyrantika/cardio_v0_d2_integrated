"""Candidate-only fixtures for missingness-aware ensemble consensus."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.consensus import coassignment_counts, complete_partition, consensus_modules


def fixtures(n=6):
    nodes = pd.DataFrame({"node_index": range(n), "node_type": ["gene"]*n, "node_id": [str(i+1) for i in range(n)]})
    graph = csr_matrix(np.ones((n,n))-np.eye(n))
    return nodes, graph, {"minimum_genes": 2, "maximum_genes": 5}


def test_missing_candidates_never_create_false_coassignment():
    partitions = [pd.DataFrame({"node_index": [0,1], "community": [0,0]}),
                  pd.DataFrame({"node_index": [0,2], "community": [1,1]})]
    same, joint = coassignment_counts(np.arange(4), partitions)
    assert same[1,2] == joint[1,2] == 0
    assert same[0,1] == joint[0,1] == 1
    assert same[3,3] == 0 and same[0,0] == 2
    assert same[0,1]/2 == .5  # Conditional 1/1 is never the selection weight.


def test_complete_linkage_prevents_threshold_chain():
    nodes, graph, config = fixtures(3)
    count = np.array([[10,9,2],[9,10,9],[2,9,10]])
    modules, audit = consensus_modules(np.ones(3), np.arange(3), graph, nodes, count, 10, config)
    assert len(modules) == 1 and modules.iloc[0].gene_count == 2
    assert not any(set([0,2]) <= set(x) for x in audit.node_indices)
    assert sum(map(len, audit.node_indices)) == 3


def test_exact_eighty_percent_included_and_deterministic():
    nodes, graph, config = fixtures(4)
    count = np.full((4,4),8); np.fill_diagonal(count,10)
    a, audit = consensus_modules(np.arange(4,0,-1.), np.arange(4), graph, nodes, count,10,config)
    b, _ = consensus_modules(np.arange(4,0,-1.), np.arange(4), graph, nodes,count,10,config)
    pd.testing.assert_frame_equal(a,b)
    assert a.iloc[0].gene_count == 4 and audit.iloc[0].minimum_pair_coassignment == .8


def test_physical_connectivity_splits_consensus_group_and_audits_small_parts():
    nodes, _, config = fixtures(5)
    graph = csr_matrix([[0,1,0,0,0],[1,0,0,0,0],[0,0,0,1,0],[0,0,1,0,0],[0,0,0,0,0]])
    modules, audit = consensus_modules(np.ones(5),np.arange(5),graph,nodes,np.full((5,5),20),20,config)
    assert modules.gene_count.tolist() == [2,2]
    assert len(audit) == 3 and sum(not r for r in audit.included) == 1
    assert set(i for group in audit.node_indices for i in group) == set(range(5))


def test_no_eligible_modules_is_explicit():
    nodes, graph, config = fixtures(6)
    modules,audit = consensus_modules(np.ones(6),np.arange(6),graph,nodes,np.full((6,6),20),20,config)
    assert modules.empty and audit.iloc[0].exclusion_reason == 'above_maximum_genes'


def test_full_partition_keeps_isolated_and_size_excluded_vertices():
    table = complete_partition(np.arange(4),csr_matrix((4,4)),resolution=1,seed=42)
    assert len(table) == 4 and table.community.nunique() == 4
    nodes, graph, _ = fixtures(6)
    a = complete_partition(np.arange(6),graph,resolution=1,seed=42)
    b = complete_partition(np.arange(6),graph,resolution=1,seed=42)
    pd.testing.assert_frame_equal(a,b)
    assert set(a.node_index) == set(range(6))


@pytest.mark.parametrize('invalid', ['asymmetric','too_large','negative'])
def test_invalid_count_matrix_rejected(invalid):
    nodes,graph,config=fixtures(3);count=np.eye(3,dtype=int)*10
    if invalid=='asymmetric': count[0,1]=2
    if invalid=='too_large': count[0,0]=11
    if invalid=='negative': count[0,0]=-1
    with pytest.raises(ValueError):
        consensus_modules(np.ones(3),np.arange(3),graph,nodes,count,10,config)


def test_malformed_partitions_rejected():
    with pytest.raises(ValueError):
        coassignment_counts(np.arange(2),[pd.DataFrame({'node_index':[0,0],'community':[0,1]})])
    with pytest.raises(ValueError):
        coassignment_counts(np.arange(2),[])
