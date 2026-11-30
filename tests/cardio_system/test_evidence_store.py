"""Synthetic contracts for platform-inspired data organization."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from cardio_mechanism_system.evidence_store import (
    FEATURE_COLUMNS, gene_entity, load_ldl_task, make_assertions,
    stable_id, validate_screen_roles, validate_tables,
)


def test_namespaces_and_stable_record_identity() -> None:
    assert gene_entity('3949') == 'NCBIGene:3949'
    assert stable_id('x','a','b') == stable_id('x','a','b')
    assert stable_id('x','a','b') != stable_id('x','b','a')
    with pytest.raises(ValueError): gene_entity('LDLR')


def test_contract_rejects_orphans_and_duplicate_keys() -> None:
    a=pd.DataFrame({'id':['a']}); b=pd.DataFrame({'key':['1'],'id':['a']})
    c={'a':{'primary_key':['id']},'b':{'primary_key':['key'],'foreign_keys':[{'columns':['id'],'table':'a'}]}}
    assert len(validate_tables({'a':a,'b':b},c)) == 2
    with pytest.raises(ValueError,match='Orphan'): validate_tables({'a':a,'b':b.assign(id='z')},c)
    with pytest.raises(ValueError,match='primary key'): validate_tables({'a':pd.concat([a,a]),'b':b},c)


def test_publication_for_phenotype_is_not_assigned_to_gene_relation() -> None:
    ledger=pd.DataFrame(dict(record_id=['p','g'],processed_sha256=['p1','g1'],
        relation_kind=['phenotype','gene'],disease_id=['MONDO:1']*2,
        gene_id=[None,'1'],hpo_id=['HP:1',None],source_database=['OMIM','OMIM'],
        source=[None,'database'],explicit_phenotype_pmids=[['123'],['123']]))
    out=make_assertions(ledger)
    assert out.publication_ids.tolist() == [['PMID:123'],[]]
    assert out.subject_id.tolist() == ['MONDO:1','NCBIGene:1']
    assert not out.gene_association_study_verified.any()


def test_conditions_of_one_study_do_not_cross_roles() -> None:
    screens=pd.DataFrame(dict(screen_id=['a','b'],study_id=['s','s'],previously_exposed=True))
    assignments=pd.DataFrame(dict(screen_id=['a','b'],protocol_id='x',split_role=['dev','dev']))
    validate_screen_roles(screens,assignments)
    with pytest.raises(ValueError,match='boundaries'):
        validate_screen_roles(screens,assignments.assign(split_role=['dev','transfer']))
    with pytest.raises(ValueError,match='Exposed'):
        validate_screen_roles(screens,assignments.assign(split_role='untouched_final'))


def fixture_store(path: Path) -> None:
    for folder in ['catalog','benchmark']: (path/folder).mkdir()
    pd.DataFrame(dict(screen_id=['a'],study_id=['s'],primary_LDL_task=[True],effect_scale=['native'])).to_parquet(path/'catalog/screens.parquet')
    pd.DataFrame(dict(gene_id=['1','2','3'],gene_type='protein-coding',lipid_support_score=[.2,.1,0.],
        lipid_support_rank=[1,2,3],lipid_support_scored=[True,True,False])).to_parquet(path/'benchmark/candidate_features.parquet')
    pd.DataFrame(dict(gene_id=['1','2'],observation_id=['o1','o2'],screen_id='a',
        assay_hit=[True,False],hit_decreases_readout=[True,False],hit_increases_readout=[False,False],
        effect_signed=[None,None])).to_parquet(path/'benchmark/ldl_outcomes.parquet')
    pd.DataFrame(dict(gene_id=['1'])).to_parquet(path/'benchmark/common_gene_universe.parquet')


def test_reader_keeps_outcomes_out_of_features_and_uses_fixed_universe(tmp_path: Path) -> None:
    fixture_store(tmp_path)
    data=load_ldl_task(tmp_path,'a')
    assert list(data.features.gene_id)==['1'] and set(data.features.columns)==set(FEATURE_COLUMNS)
    assert data.outcomes.outcome.tolist()==[True]
    assert data.metadata['untouched_final_test'] is False
    assert len(load_ldl_task(tmp_path,'a',universe='measured').features)==2
    with pytest.raises(ValueError,match='undefined'): load_ldl_task(tmp_path,'a',outcome='native_effect')
    features=pd.read_parquet(tmp_path/'benchmark/candidate_features.parquet').assign(assay_hit=False)
    features.to_parquet(tmp_path/'benchmark/candidate_features.parquet')
    with pytest.raises(ValueError,match='Feature contract'): load_ldl_task(tmp_path,'a')
