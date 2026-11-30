"""Small tests for study-level isolation, positive priors and sparse transfer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.functional_transfer_data import canonical_doi
from cardio_mechanism_system.study_functional_prior import (
    METHODS, diffuse_positive_prior, evaluation_scopes, fuse_percentiles,
    ppi_transition, shuffled_prior, study_prior,
)
from cardio_mechanism_system.study_functional_cycle import StudyFunctionalCycle


def training_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        dict(study_id=study, assay_id=assay, gene_id=gene, binary_defined=True,
            detected_increase=hit, detected_decrease=False)
        for study, assay, gene, hit in [("A","a1","1",True), ("A","a2","1",False),
            ("A","a3","1",False), ("A","a4","1",False), ("B","b1","1",True),
            ("A","a1","2",False), ("B","b1","2",False)]
    ])


def test_study_average_is_not_dominated_by_paper_with_more_conditions() -> None:
    prior, ledger = study_prior(training_fixture(), pd.Series(["1","2","3"]), heldout_study="T", allowed_studies=["A","B"])
    assert prior.confidence.iloc[0] == .625  # mean(1/4, 1), not 2/5
    assert prior.confidence.iloc[1] == 0
    assert pd.isna(prior.confidence.iloc[2])
    assert prior.training_measured.tolist() == [True,True,False]
    assert prior.positive_seed.tolist() == [True,False,False]
    assert prior.source_value.tolist() == [.625,0,0]
    assert not ledger.confirmed_disease_negative.any()


def test_heldout_paper_presence_fails_instead_of_silently_filtering() -> None:
    with pytest.raises(ValueError, match="Heldout"):
        study_prior(training_fixture(), pd.Series(["1","2","3"]), heldout_study="A", allowed_studies=["A","B"])


def test_unregistered_sources_and_duplicate_conditions_are_rejected() -> None:
    frame = training_fixture()
    with pytest.raises(ValueError, match="unregistered"):
        study_prior(frame, pd.Series(["1","2","3"]), heldout_study="T", allowed_studies=["A"])
    with pytest.raises(ValueError, match="duplicate"):
        study_prior(pd.concat([frame,frame.iloc[:1]]), pd.Series(["1","2","3"]), heldout_study="T", allowed_studies=["A","B"])


def test_continuous_assays_and_unknown_gene_cannot_become_binary_prior() -> None:
    frame = training_fixture()
    frame.loc[0,"binary_defined"] = False
    with pytest.raises(ValueError, match="binary"):
        study_prior(frame,pd.Series(["1","2","3"]),heldout_study="T",allowed_studies=["A","B"])
    with pytest.raises(ValueError, match="canonical"):
        study_prior(training_fixture(),pd.Series(["1","3"]),heldout_study="T",allowed_studies=["A","B"])


def test_ppi_normalization_and_isolated_gene_dimensions() -> None:
    adjacency = csr_matrix([[0.,2.,0.],[2.,0.,0.],[0.,0.,0.]])
    transition = ppi_transition(adjacency)
    np.testing.assert_allclose(np.asarray(transition.sum(axis=1)).ravel(), [1,1,0])
    assert transition.shape == (3,3)
    assert adjacency[0,1] == 2  # no input mutation
    with pytest.raises(ValueError, match="Self loops"):
        ppi_transition(csr_matrix(np.eye(3)))


def test_sparse_propagation_converges_deterministically_to_known_fixed_point() -> None:
    transition = ppi_transition(csr_matrix([[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]]))
    source = np.array([1.,0.,0.])
    kwargs = dict(continuation=.7,tolerance=1e-12,max_iterations=500)
    first,diag = diffuse_positive_prior(transition,source,**kwargs)
    second,_ = diffuse_positive_prior(transition,source,**kwargs)
    np.testing.assert_array_equal(first,second)
    np.testing.assert_allclose(first,[1/1.7,.7/1.7,0.],atol=1e-11)
    assert diag["converged"] and diag["residual"] < 1e-12


def test_empty_source_and_unconverged_solver_cannot_be_silently_accepted() -> None:
    transition = ppi_transition(csr_matrix([[0.,1.],[1.,0.]]))
    with pytest.raises(ValueError,match="input"):
        diffuse_positive_prior(transition,np.zeros(2),continuation=.7,tolerance=1e-12,max_iterations=500)
    with pytest.raises(ValueError,match="converge"):
        diffuse_positive_prior(transition,np.array([1.,0.]),continuation=.7,tolerance=1e-12,max_iterations=1)


def test_source_shuffle_preserves_stratum_values_and_seeded_determinism() -> None:
    source = np.array([1.,.5,0.,0.,.2,0.])
    strata = np.array(["a","a","a","b","b","b"])
    first = shuffled_prior(source,strata,seed=6)
    np.testing.assert_array_equal(first,shuffled_prior(source,strata,seed=6))
    for group in ["a","b"]:
        np.testing.assert_array_equal(np.sort(first[strata==group]),np.sort(source[strata==group]))


def test_percentile_fusion_uses_complete_catalog_and_average_ties() -> None:
    result = fuse_percentiles(np.array([0.,0.,3.,4.]),np.array([0.,0.,0.,1.]),phenotype_fraction=.5)
    np.testing.assert_allclose(result,[.3125,.3125,.5,.875])
    with pytest.raises(ValueError,match="impute"):
        fuse_percentiles(np.array([np.nan]),np.array([0.]),phenotype_fraction=.5)


def test_evaluation_full_scope_and_no_borrowed_label_scope_remain_distinct() -> None:
    prior,_ = study_prior(training_fixture(),pd.Series(["1","2","3"]),heldout_study="T",allowed_studies=["A","B"])
    scopes = evaluation_scopes(prior,pd.Series(["3","1","2"]))
    assert scopes["all_measured"].tolist() == [True,True,True]
    assert scopes["no_borrowed_positive"].tolist() == [True,False,True]
    assert scopes["never_measured_in_training"].tolist() == [True,False,False]


def test_doi_prefix_case_and_whitespace_normalize_for_paper_dedup() -> None:
    assert canonical_doi(" HTTPS://doi.org/10.1234/ABC ")=="10.1234/abc"
    assert canonical_doi("http://dx.doi.org/10.1/ABC")=="10.1/abc"


def test_predict_reads_only_other_complete_studies_for_each_fold(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path/"data"
    data.mkdir()
    genes = ["1","2","3"]
    features = pd.DataFrame(dict(gene_id=genes,degree_stratum=["pc:a"]*3,C0_score=[.1,.2,.3],
        PPI_degree=[1,2,1],degree_percentile=[.25,.75,.25],
        expression_percentile_HuH7=[.2,.5,.8],expression_percentile_HepG2=[.8,.5,.2],
        conditioned_percentile_HuH7=[.2,.5,.8],conditioned_percentile_HepG2=[.8,.5,.2],
        conditioned_percentile_primary_hepatocyte=[.2,.5,.8]))
    features.to_parquet(data/"context_features.parquet",index=False)
    (data/"features").mkdir()
    features.to_parquet(data/"features/lipid.parquet",index=False)
    pd.DataFrame(dict(node_index=[0,1,2],node_id=genes,node_type=["gene"]*3)).to_parquet(data/"node_map.parquet",index=False)
    save_npz(data/"A_gene_gene.npz",csr_matrix([[0,1,0],[1,0,1],[0,1,0]]))
    pd.DataFrame(dict(study_id=["A","B","C","D"],assay_id=["a","b","c","d"],
        binary_kind=["author"]*3+["none"],cell_context=["HuH7"]*4)).to_parquet(data/"functional_assay_registry.parquet",index=False)
    pd.DataFrame([dict(study_id=study,assay_id=study.lower(),gene_id=gene,binary_defined=True,
        detected_increase=gene=="1",detected_decrease=False) for study in ["A","B","C"] for gene in genes]).to_parquet(data/"functional_endpoint_facts.parquet",index=False)
    config = tmp_path/"config.json"
    config.write_text(json.dumps(dict(methods=list(METHODS),processed="processed",output="output",graph="data",
        context_processed="data",data_processed="data",binary_studies=["A","B","C"],queries=["lipid"],
        seed=3,solver=dict(continuation=.7,tolerance=1e-12,max_iterations=500),fusion=dict(phenotype_fraction=.5))),encoding="utf-8")
    original = pd.read_parquet
    label_reads=[]

    def guarded(path: Path,*args: object,**kwargs: object) -> pd.DataFrame:
        if Path(path).name=="functional_endpoint_facts.parquet":
            assert "filters" in kwargs
            selected=kwargs["filters"][0][2]
            label_reads.append(set(selected))
        return original(path,*args,**kwargs)

    monkeypatch.setattr(pd,"read_parquet",guarded)
    cycle=StudyFunctionalCycle(tmp_path,config)
    cycle.predict()
    assert label_reads==[{"B","C"},{"A","C"},{"A","B"},{"A","B","C"}]
    ledger=original(tmp_path/"processed/fold_ledger.parquet")
    assert ledger.test_label_rows_used.eq(0).all()
    for row in ledger.itertuples(index=False):
        assert not set(row.training_studies) & set(row.test_studies)
    predictions=original(tmp_path/"processed/predictions/A_lipid_HuH7.parquet")
    assert len(predictions)==3 and not predictions.test_labels_used_for_prediction.any()
