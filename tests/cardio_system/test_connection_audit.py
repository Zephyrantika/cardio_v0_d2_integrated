"""Connections must retain phenotype identity and original evidence roles."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.connection_audit import (
    curate_genetic_facts, intervene_contributions, link_candidates,
)


def _facts():
    facts = pd.DataFrame([
        dict(fact_id='f1',trait='lipid',study_id='s1',canonical_locus_id='l1',gene_id='1',
             l2g_score=.8,study_complete=True,source_complete=None,
             mapping_status='unique_current_ensembl',study_QC=[],pmid='123'),
        dict(fact_id='f2',trait='inflammation',study_id='s2',canonical_locus_id='l2',gene_id='2',
             l2g_score=.9,study_complete=True,source_complete=None,
             mapping_status='unique_current_ensembl',study_QC=[],pmid='456'),
    ])
    studies = pd.DataFrame(dict(trait=['lipid','inflammation'],id=['s1','s2'],
        exact_mapped_id_verified=[True,True],studyType=['gwas','gwas']))
    return facts, studies


def _candidates():
    return pd.DataFrame(dict(query=['lipid','urate','lipid_inflammation'],gene_id=['1','2','1'],
        internally_supported_programs=[1,1,1],candidate_comparative_support=[False]*3,
        original_module_phenotype_gate=[False]*3))


def test_duplicate_locus_predictions_are_one_fact_without_score_summing():
    facts, studies = _facts()
    facts = pd.concat([facts, facts.iloc[:1].assign(fact_id='copy')],ignore_index=True)
    result, audit, qc = curate_genetic_facts(facts, studies, {'1','2'})
    assert len(result)==2 and result.l2g_score.max()==.9
    assert len(result.loc[result.gene_id.eq('1')].iloc[0].source_fact_ids)==2
    assert audit.exclusion_reason.tolist()==['duplicate_same_fact']
    assert qc['input_rows']==qc['output_unique_facts']+qc['removed_or_merged_rows']


def test_conflicting_predictions_are_audited_without_choosing_the_larger():
    facts, studies = _facts()
    facts = pd.concat([facts, facts.iloc[:1].assign(fact_id='conflict',l2g_score=.95)],ignore_index=True)
    result, audit, _ = curate_genetic_facts(facts, studies, {'1','2'})
    assert result.gene_id.tolist()==['2']
    assert audit.exclusion_reason.eq('conflicting_duplicate_score').sum()==2


def test_incomplete_unmapped_and_nonfinite_records_remain_auditable():
    facts, studies = _facts()
    bad = pd.concat([facts.iloc[:1].assign(fact_id='incomplete',study_complete=False),
        facts.iloc[:1].assign(fact_id='unmapped',gene_id=None),
        facts.iloc[:1].assign(fact_id='nonfinite',l2g_score=np.nan)],ignore_index=True)
    result, audit, qc = curate_genetic_facts(bad, studies, {'1','2'})
    assert result.empty and len(audit)==3 and qc['unresolved_ids']==1


def test_CRP_support_cannot_be_used_for_urate_and_absence_is_not_a_negative():
    facts, studies = _facts()
    facts, _, _ = curate_genetic_facts(facts, studies, {'1','2'})
    result, links = link_candidates(_candidates(), facts,
        {'lipid':['lipid'],'urate':['urate'],'lipid_inflammation':['lipid','inflammation']})
    urate = result.loc[result['query'].eq('urate')].iloc[0]
    assert not urate.genetic_function_review_priority
    assert np.isnan(urate.matched_genetic_max_l2g)
    assert not links.is_confirmed_negative.any()
    assert not result.validated_mechanism.any()
    assert not result.candidate_comparative_support.any()
    assert not result.global_module_gate_overridden.any()


def test_joint_query_does_not_claim_both_traits_from_one_genetic_signal():
    facts, studies = _facts()
    facts, _, _ = curate_genetic_facts(facts, studies, {'1','2'})
    result, links = link_candidates(_candidates(), facts,
        {'lipid':['lipid'],'urate':['urate'],'lipid_inflammation':['lipid','inflammation']})
    joint = result.loc[result['query'].eq('lipid_inflammation')].iloc[0]
    assert joint.genetic_function_review_priority and joint.qualifying_trait_count==1
    assert joint.input_trait_count==2 and not joint.all_input_traits_have_qualifying_genetics


def test_missing_summary_statistics_is_limited_evidence_not_priority_support():
    facts, studies = _facts()
    facts.at[0,'study_QC']=['Harmonized summary statistics are not available or empty']
    facts, _, _ = curate_genetic_facts(facts, studies, {'1','2'})
    result, _ = link_candidates(_candidates().iloc[:1], facts, {'lipid':['lipid']})
    assert result.matched_traits_with_records.iloc[0]==1
    assert not result.genetic_function_review_priority.any()


def test_disease_and_edge_interventions_have_distinct_correct_scopes():
    facts = pd.DataFrame(dict(disease_id=['d1','d1','d2'],hpo_id=['h1','h2','h1'],
        gene_id=['1','1','1'],contribution=[1.,2.,3.]))
    kept, removed = intervene_contributions(facts, disease_id='d1')
    assert removed.index.tolist()==[0,1] and kept.index.tolist()==[2]
    kept, removed = intervene_contributions(facts, edge=('h1','1'))
    assert removed.index.tolist()==[0,2] and kept.index.tolist()==[1]
    assert len(kept)+len(removed)==len(facts)


def test_absent_or_ambiguous_interventions_are_rejected():
    facts = pd.DataFrame(dict(disease_id=['d1'],hpo_id=['h1'],gene_id=['1']))
    for args in [{},{'disease_id':'missing'},{'disease_id':'d1','edge':('h1','1')}]:
        with pytest.raises(ValueError):
            intervene_contributions(facts, **args)
