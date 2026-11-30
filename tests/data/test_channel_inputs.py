import pandas as pd

from phenotype_network_v0.data.channel_inputs import canonicalize_gene_sources, canonicalize_string


def test_gene_sources_keep_provenance_and_outside_denominators():
    source = pd.DataFrame({"disease_id": ["D"] * 4, "gene_id": ["1", "10", "3", "999"],
                           "original_gene_id": ["NCBIGene:1", "NCBIGene:10", "NCBIGene:3", "NCBIGene:999"]})
    kept, audit, qc = canonicalize_gene_sources(source, {"1": "1", "10": "1", "3": "3"}, {"1"})
    assert kept.gene_id.tolist() == ["1", "1", "3"]
    assert kept.original_gene_id.tolist() == ["NCBIGene:1", "NCBIGene:10", "NCBIGene:3"]
    assert qc["input_records"] == qc["output_records"] + qc["removed_records"]
    assert qc["unresolved_identifiers"] == 1
    assert qc["outside_candidate_records_retained_in_denominator"] == 1
    assert qc["duplicate_canonical_disease_gene_records"] == 1
    assert audit.identity_decision.iloc[-1] == "unresolved_quarantined"


def test_string_canonical_duplicate_max_not_sum_and_audits_all_rows():
    source = pd.DataFrame([
        ["1", "2", .5], ["2", "10", .8], ["1", "10", .9], ["1", "999", 1.],
    ], columns=["gene_a", "gene_b", "weight"])
    edges, audit, qc = canonicalize_string(source, {"1": "1", "10": "1", "2": "2"}, {"1", "2"})
    assert edges[["gene_a", "gene_b", "weight"]].to_dict("records") == [
        {"gene_a": "1", "gene_b": "2", "weight": .8},
    ]
    assert len(audit) == 4
    assert qc["removed_records"] == 3
    assert qc["unresolved_identifiers"] == 1
    assert set(audit.decision) == {"accepted", "collapsed_duplicate_pair", "canonical_self_edge", "unresolved_identifier"}
