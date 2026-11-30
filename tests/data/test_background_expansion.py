from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pronto
import pytest

from phenotype_network_v0.data.background_expansion import (
    build_background_edges,
    build_disease_embargo,
    load_all_disease_background,
    source_fingerprint,
)
from phenotype_network_v0.graph.graph_builder import build_heterogeneous_graph
from phenotype_network_v0.models.rwr import run_rwr

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _ontology() -> pronto.Ontology:
    text = """format-version: 1.2
ontology: mondo

[Term]
id: MONDO:1
name: root

[Term]
id: MONDO:2
name: family one
is_a: MONDO:1

[Term]
id: MONDO:3
name: held out
xref: OMIM:1
is_a: MONDO:2
is_a: MONDO:6

[Term]
id: MONDO:4
name: held out sibling
is_a: MONDO:2

[Term]
id: MONDO:5
name: unrelated training disease
xref: OMIM:9
is_a: MONDO:1

[Term]
id: MONDO:6
name: second family anchor
is_a: MONDO:1

[Term]
id: MONDO:7
name: second family sibling
is_a: MONDO:6

[Term]
id: MONDO:8
name: obsolete disease
xref: OMIM:8
is_obsolete: true
replaced_by: MONDO:5

[Term]
id: MONDO:9
name: unique orphan disease
xref: ORPHANET:2
xref: OMIM:99
is_a: MONDO:1

[Term]
id: MONDO:10
name: ambiguous disease
xref: OMIM:99
is_a: MONDO:1

"""
    return pronto.Ontology(BytesIO(text.encode("utf-8")))


def test_all_anchor_candidates_and_ancestor_embargo() -> None:
    assignments = pd.DataFrame({
        "disease_id": ["MONDO:3", "MONDO:5"],
        "disease_family_id": ["MONDO:2", "MONDO:5"],
        "family_anchor_candidates": [["MONDO:2", "MONDO:6"], ["MONDO:5"]],
    })
    result = build_disease_embargo({"MONDO:3"}, assignments, _ontology())
    assert set(result.disease_id) == {"MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4", "MONDO:6", "MONDO:7"}
    assert "MONDO:5" not in set(result.disease_id)
    with pytest.raises(ValueError, match="absent from fold assignments"):
        build_disease_embargo({"MONDO:missing"}, assignments, _ontology())


def test_mapping_obsolete_replacement_duplicates_and_audits(tmp_path: Path) -> None:
    hpoa = tmp_path / "phenotype.hpoa"
    hpoa.write_text(
        "#version: synthetic\n"
        "database_id\thpo_id\tqualifier\tfrequency\treference\tevidence\n"
        "OMIM:1\tHP:old\t\t50%\tPMID:1\tPCS\n"
        "OMIM:1\tHP:old\t\t50%\tPMID:1\tPCS\n"
        "OMIM:1\tHP:2\tNOT\t\tPMID:2\tPCS\n"
        "OMIM:1\tHP:2\t\tbad\tPMID:2\tPCS\n"
        "OMIM:1\tHP:missing\t\t\tPMID:3\tPCS\n"
        "OMIM:99\tHP:2\t\t\tPMID:4\tPCS\n"
        "UNKNOWN:1\tHP:2\t\t\tPMID:5\tPCS\n"
        "OMIM:8\tHP:2\t\t\tPMID:6\tPCS\n"
        "ORPHA:2\tHP:2\t\t\tPMID:7\tPCS\n"
        "too\tfew\n", encoding="utf-8",
    )
    genes = tmp_path / "genes_to_disease.txt"
    genes.write_text(
        "ncbi_gene_id\tgene_symbol\tassociation_type\tdisease_id\tsource\n"
        "NCBIGene:10\tA\tMENDELIAN\tOMIM:1\tTEST\n"
        "NCBIGene:10\tA\tMENDELIAN\tOMIM:1\tTEST\n"
        "bad\tB\tMENDELIAN\tOMIM:1\tTEST\n"
        "20\tC\tMENDELIAN\tOMIM:8\tTEST\n", encoding="utf-8",
    )
    before = source_fingerprint(hpoa)
    result = load_all_disease_background(
        hpoa, genes, _ontology(), pd.DataFrame({"hpo_id": ["HP:1", "HP:2"]}),
        pd.DataFrame({"original_hpo_id": ["HP:old"], "replacement_hpo_id": ["HP:1"]}),
    )
    assert before == source_fingerprint(hpoa)
    assert len(result.phenotypes) == 3
    assert len(result.genes) == 2
    assert result.qc["input_counts"] == {"phenotypes": 10, "genes": 4}
    assert result.qc["removed_records"] == 9
    assert {"malformed_column_count", "negative_phenotype", "unresolved_frequency",
            "unresolved_hpo", "unresolved_disease", "duplicate_phenotype",
            "duplicate_gene", "invalid_ncbi_gene_id"} <= set(result.audit.reason)
    mapping = result.mapping.set_index("original_disease_id")
    assert mapping.loc["OMIM:8", "disease_id"] == "MONDO:5"
    assert mapping.loc["ORPHA:2", "disease_id"] == "MONDO:9"
    assert mapping.loc["OMIM:99", "reason"] == "ambiguous_mondo_mapping"
    assert result.phenotypes.loc[result.phenotypes.original_hpo_id.eq("HP:old"), "hpo_id"].tolist() == ["HP:1"]
    assert result.phenotypes.loc[result.phenotypes.hpo_id.eq("HP:1"), "frequency_weight"].tolist() == [.5]
    assert "source_row" in result.audit
    result.audit.to_parquet(tmp_path / "audit.parquet", index=False)
    pd.testing.assert_frame_equal(result.audit, pd.read_parquet(tmp_path / "audit.parquet"), check_dtype=False)


def test_existing_small_fixture_remains_supported() -> None:
    ontology = pronto.Ontology(FIXTURES / "mondo_small.obo", encoding="utf-8")
    result = load_all_disease_background(
        FIXTURES / "phenotype_small.hpoa", FIXTURES / "genes_to_disease_small.txt", ontology,
        pd.DataFrame({"hpo_id": ["HP:0000001", "HP:0000002", "HP:0000003"]}),
        pd.DataFrame({"original_hpo_id": ["HP:0000100"], "replacement_hpo_id": ["HP:0000003"]}),
    )
    assert "MONDO:2000001" in set(result.phenotypes.disease_id)
    assert not result.genes.gene_id.eq("bad").any()


def test_allowed_contributors_candidate_audit_and_determinism() -> None:
    phenotype = pd.DataFrame({
        "disease_id": ["train", "background", "heldout"],
        "hpo_id": ["HP:1", "HP:1", "HP:1"], "frequency_weight": [.5, 1., 1.],
    })
    genes = pd.DataFrame({
        "disease_id": ["train", "background", "background", "heldout"],
        "gene_id": ["1", "1", "99", "2"],
    })
    args = (phenotype, genes, {"train", "background"}, pd.DataFrame({"hpo_id": ["HP:1"], "ic": [2.]}),
            {"1", "2"}, .99)
    first, audit, qc = build_background_edges(*args)
    second, _, _ = build_background_edges(*args)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 1
    assert set(first.iloc[0].contributing_disease_ids) == {"train", "background"}
    assert first.iloc[0].contributing_disease_count == 2
    assert set(audit.gene_id) == {"99"}
    assert qc["output_connected_genes"] == 1
    assert qc["removed_edges_outside_candidates"] == 1


def test_expansion_keeps_graph_dimensions_normalization_and_rwr_determinism() -> None:
    phenotype = pd.DataFrame({
        "disease_id": ["train", "extra"], "hpo_id": ["HP:1", "HP:2"], "frequency_weight": [1., 1.],
    })
    genes = pd.DataFrame({"disease_id": ["train", "extra"], "gene_id": ["1", "2"]})
    ic = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 2.]})
    budget = {
        "phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6,
                 "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3},
    }
    graphs = []
    for allowed in ({"train"}, {"train", "extra"}):
        edges, _, _ = build_background_edges(phenotype, genes, allowed, ic, {"1", "2"}, .99)
        graph = build_heterogeneous_graph(
            pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "hpo_name": ["a", "b"]}),
            pd.DataFrame({"child_hpo_id": ["HP:2"], "parent_hpo_id": ["HP:1"]}),
            pd.DataFrame({"gene_id": ["1", "2"]}), edges,
            pd.DataFrame({"gene_a": ["1"], "gene_b": ["2"], "weight": [1.]}),
            pd.DataFrame(columns=["gene_id", "pathway_id", "weight"]),
            pd.DataFrame(columns=["pathway_id", "pathway_name", "included_in_primary_graph"]),
            pd.DataFrame(columns=["parent_pathway_id", "child_pathway_id"]), budget,
        )
        graphs.append(graph)
        assert graph.transition.shape == (4, 4)
        np.testing.assert_allclose(np.asarray(graph.transition.sum(axis=1)).ravel(), 1.)
        seeds = np.array([0., 1., 0., 0.])
        a = run_rwr(graph.transition, seeds, max_iterations=500)
        b = run_rwr(graph.transition, seeds, max_iterations=500)
        assert a.converged
        np.testing.assert_array_equal(a.scores, b.scores)
    pd.testing.assert_frame_equal(graphs[0].node_map, graphs[1].node_map)
