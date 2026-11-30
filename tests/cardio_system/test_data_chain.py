"""Protect evidence populations, source isolation, additive edges and bridge identity."""
from io import BytesIO
import json
import struct
import zlib

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.data_chain import (
    add_genetic_relations, assert_evidence_roles, current_candidate_keys,
    curate_genetic_sources, program_endpoint_links,
    geo_sample_characteristics,
)
from cardio_mechanism_system.data_chain_acquisition import PublicAcquisition, resource_links
from cardio_mechanism_system.regional_tabix import bgzf_blocks, read_tbi, region_chunks, virtual_chunk_text


def _catalog():
    return pd.DataFrame(dict(gene_id=["1", "2"], gene_symbol=["A", "B"]))


def _facts():
    return pd.DataFrame([dict(fact_id="x", trait="lipid", gene_id="2", l2g_score=.8, pmid="12",
        prioritization_eligible_source=True, included_as_gene_evidence=True,
        exact_mapped_id_verified=True, missing_summary_statistics=False)])


def test_current_denominator_uses_all_modules_and_retains_uncovered_genes():
    modules = pd.DataFrame([dict(query="lipid", method="C0_clamped_Leiden", module_key="a", gene_ids=["1", "2"]),
        dict(query="lipid", method="C0_clamped_Leiden", module_key="b", gene_ids=["1"]),
        dict(query="lipid", method="I1_module_feedback", module_key="c", gene_ids=["1"])])
    result = current_candidate_keys(modules, _catalog())
    assert result.gene_id.tolist() == ["1", "2"]
    assert result.iloc[0].module_key == ["a", "b"]
    assert result.iloc[1].module_key == ["a"]


@pytest.mark.parametrize("column,value,reason", [
    ("gene_id", None, "unmapped"), ("gene_id", "999", "outside_catalog"),
    ("l2g_score", 1.01, "invalid_l2g"), ("l2g_score", "broken", "invalid_l2g"),
    ("missing_summary_statistics", True, "missing_summary_statistics"),
    ("exact_mapped_id_verified", False, "source_reject"), ("pmid", "99", "functional_evaluation_source_overlap"),
    ("trait", "generic_inflammation_not_CRP", "unmatched_trait"),
])
def test_source_audit_retains_every_invalid_record(column, value, reason):
    facts = _facts()
    facts[column] = value
    result = curate_genetic_sources(facts, _catalog(), blocked_pmids={"99"}, minimum_l2g=.5)
    assert len(result) == 1 and not result.source_eligible.iloc[0]
    assert reason in result.source_rejection_reason.iloc[0]
    assert not result.graph_priority_eligible.iloc[0]


def test_low_priority_remains_a_source_fact_without_entering_graph():
    facts = _facts(); facts["l2g_score"] = .2
    result = curate_genetic_sources(facts, _catalog(), blocked_pmids=set(), minimum_l2g=.5)
    assert result.source_eligible.iloc[0] and not result.graph_priority_eligible.iloc[0]


def _graph():
    nodes = pd.DataFrame(dict(node_index=[0, 1, 2], node_type=["phenotype", "gene", "gene"], node_id=["HP:0000001", "1", "2"]))
    direct = csr_matrix(([2.], ([0], [1])), shape=(3, 3))
    return nodes, {"hpo_gene": direct, "gene_hpo": direct.T.tocsr(), "gene_gene": csr_matrix((3, 3))}


def test_extension_preserves_original_matrix_and_adds_symmetric_novel_pair_only():
    nodes, graph = _graph()
    facts = _facts(); facts["graph_priority_eligible"] = True
    duplicate = facts.assign(fact_id="second_locus", l2g_score=.7)
    old = graph["hpo_gene"].copy()
    result, audit = add_genetic_relations(graph, nodes, pd.concat([facts, duplicate]), {"lipid": "HP:0000001"})
    assert (graph["hpo_gene"] != old).nnz == 0
    assert result["hpo_gene"][0, 1] == 2.
    assert result["hpo_gene"][0, 2] == pytest.approx(1.6)
    assert result["gene_hpo"][2, 0] == pytest.approx(1.6)
    assert result["gene_gene"] is graph["gene_gene"]
    assert len(audit) == 1 and audit.source_fact_ids.iloc[0] == ["second_locus", "x"]


def test_existing_pair_never_double_counts_genetics_and_dimensions_are_checked():
    nodes, graph = _graph()
    facts = _facts().assign(gene_id="1", graph_priority_eligible=True)
    result, audit = add_genetic_relations(graph, nodes, facts, {"lipid": "HP:0000001"})
    assert (result["hpo_gene"] != graph["hpo_gene"]).nnz == 0
    assert not audit.included.iloc[0]
    graph["gene_gene"] = csr_matrix((2, 2))
    with pytest.raises(ValueError, match="dimensions"):
        add_genetic_relations(graph, nodes, facts, {"lipid": "HP:0000001"})


def test_equivalent_source_family_cannot_supply_graph_and_evaluation():
    roles = pd.DataFrame(dict(source_family=["paper", "paper"], used_to_extend_graph=[True, False], evaluation_outcome=[False, True]))
    with pytest.raises(ValueError, match="leaks"):
        assert_evidence_roles(roles)
    roles.loc[1, "source_family"] = "other"
    assert_evidence_roles(roles)


def _bridge():
    programs = pd.DataFrame([dict(target="A", gene_id="1", pathway_id="P", condition="SER", cell_context="HepG2",
        perturbation="CRISPR_KO", evaluable=True, mean_log2_expression_delta=.1),
        dict(target="B", gene_id="2", pathway_id="P", condition="SER", cell_context="HepG2",
        perturbation="CRISPR_KO", evaluable=True, mean_log2_expression_delta=.2)])
    facts = pd.DataFrame([dict(gene_id="1", assay_id="same", effect=-1., detected_increase=False, detected_decrease=True)])
    registry = pd.DataFrame([dict(assay_id="same", condition="SER_b37_t37", cell_context="HepG2",
        perturbation="CRISPR_KO", study_id="Hamilton2023", endpoint="LDL_uptake")])
    return programs, facts, registry


def test_parallel_assays_keep_missing_targets_and_never_assert_same_sample_or_mediation():
    result = program_endpoint_links(*_bridge())
    assert len(result) == 2
    assert result.iloc[0].condition_match and result.iloc[0].matching_cell
    assert result.iloc[0].link_grade.startswith("same_study_parallel")
    assert result.iloc[1].link_grade == "no_measured_functional_endpoint"
    assert not result.same_measured_sample.any() and not result.mediation_proven.any()


@pytest.mark.parametrize("field,value", [("condition", "SS_b37_t37"), ("cell_context", "HuH7"), ("perturbation", "RNAi")])
def test_different_condition_cell_or_intervention_cannot_form_matched_bridge(field, value):
    programs, facts, registry = _bridge(); registry[field] = value
    result = program_endpoint_links(programs, facts, registry)
    assert result.iloc[0].link_grade == "different_context_or_condition_partial_support"


def test_html_links_handle_official_uppercase_hrefs():
    text = '<A HREF="LDL_EUR.gz">data</A><a href="?C=N">sort</a>'
    assert resource_links(text, "https://example.org/data/") == ["https://example.org/data/LDL_EUR.gz"]


def test_raw_acquisition_is_exclusive_bounded_and_reuses_hash_receipt(tmp_path, monkeypatch):
    import cardio_mechanism_system.data_chain_acquisition as acquisition

    class Response(BytesIO):
        headers = {"Content-Length": "3"}
        url = "https://example.org/data"

    cfg = dict(raw="data/raw/new", output="outputs/new", run_id="new", acquisition=dict(
        maximum_metadata_bytes=10, maximum_file_bytes=10, attempts=1, timeout_seconds=1))
    monkeypatch.setattr(acquisition, "urlopen", lambda *a, **k: Response(b"abc"))
    client = PublicAcquisition(tmp_path, cfg)
    source = dict(id="x", url="https://example.org/data", filename="x.txt")
    first = client.fetch(source)
    assert first["bytes"] == 3 and first["acquired"]
    monkeypatch.setattr(acquisition, "urlopen", lambda *a, **k: pytest.fail("Should reuse frozen bytes"))
    assert client.fetch(source)["sha256"] == first["sha256"]
    with pytest.raises(ValueError, match="Unsafe"):
        client.fetch({**source, "filename": "../escape"})


def _bgzf(payload):
    compressor = zlib.compressobj(wbits=-15)
    body = compressor.compress(payload) + compressor.flush()
    total = 18 + len(body) + 8
    header = b"\x1f\x8b\x08\x04" + b"\0" * 4 + b"\0\xff" + struct.pack("<H", 6) + b"BC" + struct.pack("<HH", 2, total - 1)
    return header + body + struct.pack("<II", zlib.crc32(payload), len(payload))


def test_regional_index_and_bgzf_virtual_offsets_preserve_exact_lines():
    first, second = _bgzf(b"a\t10\n"), _bgzf(b"a\t20\n")
    end = (len(first) << 16) | len(b"a\t20\n")
    encoded = b"TBI\x01" + struct.pack("<8i", 1, 0, 1, 2, 2, 35, 1, 2) + b"a\0"
    encoded += struct.pack("<iIiQQi", 1, 0, 1, 0, end, 0)
    index = read_tbi(encoded)
    assert region_chunks(index, "a", 1, 30) == [(0, end)]
    assert virtual_chunk_text(first + second, 0, end) == "a\t10\na\t20\n"
    assert bgzf_blocks(first)[0] == (0, b"a\t10\n")


def test_regional_reader_rejects_truncation_corruption_and_other_index_formats():
    block = _bgzf(b"a\t10\n")
    with pytest.raises(ValueError, match="Unsupported"):
        read_tbi(b"CSI\x01")
    with pytest.raises(ValueError):
        virtual_chunk_text(block[:-4], 0, 5)
    corrupt = block[:-8] + b"\0\0\0\0" + block[-4:]
    with pytest.raises(OSError):
        bgzf_blocks(corrupt)


def test_geo_metadata_keeps_unparsed_fields_and_does_not_assert_person_identity():
    result = geo_sample_characteristics("^SAMPLE = GSM1\n!Sample_characteristics_ch1 = age: 50\n!Sample_characteristics_ch1 = unstructured\n", "GSE1")
    assert len(result) == 2 and result.parsed.tolist() == [True, False]
    assert not result.person_identity_verified.any()


def test_http_range_cache_mismatch_is_rejected_before_creating_raw_data(tmp_path, monkeypatch):
    import cardio_mechanism_system.data_chain_acquisition as acquisition

    class Response(BytesIO):
        status = 206
        headers = {"Content-Length": "3", "Content-Range": "bytes 0-2/8"}
        url = "https://example.org/data"

    cfg = dict(raw="data/raw/new", output="outputs/new", run_id="new", acquisition=dict(
        maximum_metadata_bytes=10, maximum_file_bytes=10, attempts=1, timeout_seconds=1))
    monkeypatch.setattr(acquisition, "urlopen", lambda *a, **k: Response(b"abc"))
    client = PublicAcquisition(tmp_path, cfg)
    result = client.fetch(dict(id="x", url="https://example.org/data", filename="part.bin", range="bytes=3-5"))
    assert not result["acquired"] and not (tmp_path / "data/raw/new/part.bin").exists()


def test_test_receipt_handles_chinese_child_output_with_legacy_parent_encoding(tmp_path, monkeypatch):
    import subprocess
    import sys
    import cardio_mechanism_system.data_chain_cycle as cycle_module

    original_run = subprocess.run
    monkeypatch.setenv("PYTHONIOENCODING", "gbk")
    monkeypatch.setenv("PYTHONUTF8", "0")

    def emit_child_output(command, **kwargs):
        return original_run([sys.executable, "-c",
            "import sys; sys.stdout.write('中文日志\\n1 passed\\n')"], **kwargs)

    monkeypatch.setattr(cycle_module.subprocess, "run", emit_child_output)
    cycle = cycle_module.DataChainCycle.__new__(cycle_module.DataChainCycle)
    cycle.root = tmp_path
    cycle.out = tmp_path / "outputs"
    cycle.out.mkdir()
    cycle.inputs = {}
    cycle.counts = []
    cycle.test()
    assert "中文日志" in (cycle.out / "pytest_full.log").read_text(encoding="utf-8")
    receipt = json.loads((cycle.out / "pytest_receipt.json").read_text(encoding="utf-8"))
    assert receipt["returncode"] == 0 and receipt["summary"] == "1 passed"
    assert cycle.done("test")
