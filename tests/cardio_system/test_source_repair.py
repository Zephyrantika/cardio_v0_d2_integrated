"""Small regression fixtures for provenance, weighting and safe continuation."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.source_repair import aggregate_contributions, disease_contributions, pmid_tokens, raw_line_links, remap_assay


def fixture_tables():
    p=pd.DataFrame({"disease_id":["D","D","D"],"hpo_id":["H","H","J"],"frequency_weight":[.2,.8,1.]})
    g=pd.DataFrame({"disease_id":["D","D","D"],"gene_id":["1","1","99"]})
    ic=pd.DataFrame({"hpo_id":["H","J"],"ic":[2.,0.]})
    return p,g,ic


def test_duplicates_do_not_inflate_weight_and_outside_gene_keeps_denominator():
    p,g,ic=fixture_tables()
    contributions=disease_contributions(p,g,ic,{"1"})
    assert len(contributions)==4
    row=contributions.loc[contributions.hpo_id.eq("H")&contributions.gene_id.eq("1")].iloc[0]
    assert row.contribution==pytest.approx(.4)
    assert row.phenotype_record_ids==["phenotype:0","phenotype:1"]
    assert row.gene_record_ids==["gene:0","gene:1"]
    edges,qc=aggregate_contributions(contributions,.99)
    assert set(edges.gene_id)=={"1"}
    assert qc["outside_candidate_edges"]==2
    assert qc["zero_weight_edges"]==1
    dedup=disease_contributions(p.groupby(["disease_id","hpo_id"],as_index=False).frequency_weight.max(),g.drop_duplicates(),ic,{"1"})
    edges2,_=aggregate_contributions(dedup,.99)
    pd.testing.assert_frame_equal(edges,edges2)


def test_fixed_cap_does_not_rescale_surviving_source_to_full_strength():
    frame=pd.DataFrame({"disease_id":["A","B"],"hpo_id":["H","H"],"gene_id":["1","1"],"contribution":[9.,1.],"in_candidate_scope":[True,True]})
    _,qc=aggregate_contributions(frame,1.)
    after,_=aggregate_contributions(frame.loc[frame.disease_id.eq("B")],1.,fixed_cap=qc["clip_cap"])
    assert after.weight.iloc[0]==pytest.approx(np.log(2)/np.log(11))


def test_duplicate_disease_contributions_rejected():
    p,g,ic=fixture_tables(); frame=disease_contributions(p,g,ic,{"1"})
    with pytest.raises(ValueError,match="Duplicate"):
        aggregate_contributions(pd.concat([frame,frame]),.99)


def test_missing_ic_rejected_instead_of_dropping_edge():
    p,g,ic=fixture_tables()
    with pytest.raises(ValueError,match="IC"):
        disease_contributions(p,g,ic.head(1),{"1"})


def test_pmid_tokens_do_not_promote_numeric_database_ids():
    assert pmid_tokens("OMIM:123456;ORPHA:9;PMID:77;PMID:77;pmid:88")==["77","88"]
    assert pmid_tokens(None)==[]


def test_raw_links_preserve_ambiguity_and_physical_line_numbers():
    raw=pd.DataFrame({"database_id":["O","O"],"hpo_id":["H","H"],"reference":["PMID:1"]*2,"evidence":["PCS"]*2,"frequency":[""]*2,"source_row":[6,12]})
    frame=pd.DataFrame({"original_disease_id":["O","X"],"original_hpo_id":["H","H"],"reference":["PMID:1"]*2,"evidence":["PCS"]*2,"frequency_raw":[""]*2})
    assert raw_line_links(frame,raw,"phenotype")==[[6,12],[]]


def test_background_frequency_column_is_used_when_training_frequency_raw_missing():
    raw=pd.DataFrame({"database_id":["O"],"hpo_id":["H"],"reference":["PMID:1"],"evidence":["PCS"],"frequency":["1/2"],"source_row":[6]})
    frame=pd.DataFrame({"original_disease_id":["O"],"original_hpo_id":["H"],"reference":["PMID:1"],"evidence":["PCS"],"frequency_raw":[np.nan],"frequency":["1/2"]})
    assert raw_line_links(frame,raw,"phenotype")==[[6]]


def catalogue():
    return pd.DataFrame({"gene_id":["1","2"],"gene_symbol":["NEW","B"],"tax_id":["9606"]*2,
                         "Synonyms":["OLD|AMB","AMB"],"dbXrefs":["Ensembl:ENSG00001","Ensembl:ENSG00002"]})


def test_alias_mapping_conflicts_are_audited_not_guessed():
    frame=pd.DataFrame({"symbol":["OLD","AMB","B"],"ensembl":["ENSG00001","","ENSG00001"],
                        "numeric_valid":[True]*3,"numeric_exclusion":[""]*3,"assay_hit":[True,False,True]})
    full,selected,qc=remap_assay(frame,catalogue(),"symbol",ensembl_column="ensembl")
    assert selected.gene_id.tolist()==["1"]
    assert full.loc[1,"mapping_status"]=="ambiguous_current_identifier"
    assert full.loc[2,"identifier_conflict"]
    assert qc["row_accounting_passed"] and qc["identifier_conflicts"]==1


def test_alias_collision_excludes_all_duplicate_current_gene_rows():
    frame=pd.DataFrame({"symbol":["NEW","OLD"],"numeric_valid":[True]*2,"numeric_exclusion":[""]*2,"assay_hit":[True,False]})
    full,selected,qc=remap_assay(frame,catalogue(),"symbol")
    assert selected.empty
    assert full.exclusion_reason.eq("multiple_source_rows_for_current_gene").all()


def runner_module():
    path=Path(__file__).resolve().parents[2]/"scripts/run_cardio_source_repair_cycle.py"
    spec=importlib.util.spec_from_file_location("repair_cycle_fixture",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_resume_receipt_rejects_tampering(tmp_path,monkeypatch):
    module=runner_module();monkeypatch.setattr(module,"ROOT",tmp_path)
    cycle=module.Cycle.__new__(module.Cycle);cycle.out=tmp_path
    path=tmp_path/"result.txt";path.write_text("ok")
    receipt={"status":"complete","artifacts":{"result.txt":module.file_hash(path)}}
    (tmp_path/"P1_receipt.json").write_text(json.dumps(receipt))
    cycle.verify_receipt("P1")
    path.write_text("changed")
    with pytest.raises(ValueError,match="artifact changed"):
        cycle.verify_receipt("P1")


def test_completed_cycle_only_verifies_no_stage_execution(tmp_path):
    module=runner_module();cycle=module.Cycle.__new__(module.Cycle)
    cycle.out=tmp_path;cycle.c={"run_id":"fixture"}
    cycle.logger=module.logging.getLogger("fixture")
    (tmp_path/"completion_manifest.json").write_text("{}")
    calls=[]
    cycle.freeze=lambda:calls.append("freeze")
    cycle.verify_seal=lambda:calls.append("verify")
    cycle.run()
    assert calls==["freeze","verify"]
