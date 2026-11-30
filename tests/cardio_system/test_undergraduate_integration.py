"""Small synthetic contracts for the isolated D2 transfer, without downloads."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.undergraduate_integration import (
    background_diseases, import_modules, paired_family_bootstrap, ppi_adjacency,
    refine_module, specificity, topology, validate_fold_receipt,
)


def test_import_preserves_provenance_quarantines_ids_and_flags_folds():
    table = pd.DataFrame([
        dict(disease_id="MONDO:0000001",fold=1,n_genes=5,grade="A",gene_ids="1,2,2,bad,999"),
        dict(disease_id="MONDO:0000002",fold=0,n_genes=1,grade="A",gene_ids="3")])
    folds = pd.DataFrame([dict(disease_id="MONDO:0000001",fold=0)])
    registry,members,audit,counts = import_modules(table,folds,{"1","2","3"},source="pinned")
    assert members.gene_id.tolist() == ["1","2"]
    assert registry.iloc[0].author_grade == "A"
    assert not registry.iloc[0].fold_agrees
    assert not registry.iloc[0].usable_as_local_cv_prediction
    assert registry.iloc[0].validation_status == "unverified_external_module"
    assert set(audit.reason) == {"duplicate_member","malformed_gene","gene_outside_candidate_catalog",
        "declared_size_mismatch","fold_disagreement","disease_outside_local_cohort"}
    assert counts["input_member_tokens"] == 6 and counts["output_members"] == 2
    assert counts["unresolved_records"] == 3


def test_duplicate_source_disease_rejected():
    table = pd.DataFrame([dict(disease_id="x",fold=0,n_genes=1,grade="A",gene_ids="1")]*2)
    with pytest.raises(ValueError,match="One source"):
        import_modules(table,pd.DataFrame(),{"1"},source="test")


def test_ppi_duplicates_are_symmetric_audited_and_max_weight():
    edges = pd.DataFrame([("1","2",.7),("2","1",.9),("1","1",1.),("bad","3",.8)],
        columns=["gene_a","gene_b","weight"])
    adjacency,audit = ppi_adjacency(edges)
    assert adjacency == {"1":{"2":.9},"2":{"1":.9}}
    assert set(audit.reason) == {"duplicate_edge","self_edge","malformed_edge"}
    result = topology({"1","2","3"},adjacency)
    assert result["components"] == 2 and result["density"] == pytest.approx(1/3)
    assert result["hub"] == 1. and result["connected"] == 0


def test_backgrounds_exclude_same_family_and_ties_are_deterministic():
    diseases = ["a","b","c","d","e"]
    families = dict(a="f1",b="f1",c="f2",d="f3",e="f4")
    terms = {x:{"HP:1"} for x in diseases}
    selected = background_diseases(diseases,families,terms,{"HP:1":1.},count=2)
    assert selected["a"] == ["c","d"]
    assert "b" not in selected["a"]
    with pytest.raises(ValueError,match="Insufficient"):
        background_diseases(["a","b","c"],families,terms,{},count=2)


def test_refinement_changes_members_with_improving_objective_and_fixed_size():
    genes = list(map(str,range(1,9)))
    own = np.array([.1,.5,.6,.7,.8,.9,.95,.99])
    back = np.array([np.repeat(.2,8),np.repeat(.3,8),np.repeat(.4,8)])
    adjacency = {g:{h:1. for h in genes if h != g} for g in genes}
    initial = {"1","2","3","4","5"}
    new,trace = refine_module(initial,own,back,genes,{},adjacency,top_k=8,steps=3)
    assert len(new) == len(initial) and "8" in new and "1" not in new
    assert all(row["objective_after"] > row["objective_before"] for row in trace)
    permuted = dict(reversed(list(adjacency.items())))
    again = refine_module(set(reversed(sorted(initial))),own,back,genes,{},permuted,top_k=8,steps=3)
    assert (new,trace) == again


@pytest.mark.parametrize("change",["nan","unmapped","frequency","size"])
def test_refinement_rejects_invalid_inputs(change):
    genes = list(map(str,range(1,9))); own = np.arange(8,dtype=float)/8
    back = np.vstack([own,own*.9]); initial = set(genes[:5]); frequency = {}
    if change == "nan": own[0] = np.nan
    if change == "unmapped": initial = {"100",*genes[:4]}
    if change == "frequency": frequency = {"1":1.1}
    if change == "size": initial = {"1","2"}
    with pytest.raises(ValueError):
        refine_module(initial,own,back,genes,frequency,{})


def test_specificity_matches_definition_and_rejects_missing_background():
    own = np.repeat(.8,5); back = np.vstack([np.repeat(.1,5),np.repeat(.3,5)])
    assert specificity(own,back,list(range(5))) == pytest.approx(.6/(np.std([.1,.3],ddof=1)+1e-9))
    with pytest.raises(ValueError): specificity(own,back[:1],list(range(5)))


def test_family_bootstrap_is_seeded_and_does_not_split_family():
    paired = pd.DataFrame(dict(disease_id=["a","b","c"],disease_family_id=["f","f","g"],delta=[.1,.1,.1]))
    one = paired_family_bootstrap(paired,seed=7,draws=40)
    assert one == paired_family_bootstrap(paired,seed=7,draws=40)
    assert one["families"] == 2 and one["ci_low"] == pytest.approx(.1)


def test_leakage_receipt_requires_all_checks_and_convergence():
    checks = {key:True for key in ["disease_sets_disjoint","family_sets_disjoint","hpo_gene_edges_train_only",
        "no_direct_answer_edges","no_test_contributors","no_validation_contributors"]}
    validate_fold_receipt({"converged":True},dict(checks=checks,direct_answer_edge_count=0))
    for bad in [{},dict(checks=checks,direct_answer_edge_count=1),dict(checks={**checks,"no_test_contributors":False},direct_answer_edge_count=0)]:
        with pytest.raises(ValueError): validate_fold_receipt({"converged":True},bad)
