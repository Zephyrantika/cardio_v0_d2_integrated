from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.phenotype_ontology import parse_phenotype_obo
from phenotype_network_v0.evaluation.cross_species_coverage import fold_profiles, query_coverage, _roots, _safe
from phenotype_network_v0.models.cross_species import CrossSpeciesIndex


def ontology(tmp_path: Path):
    path = tmp_path / "small.obo"
    path.write_text(
        "data-version: synthetic\n"
        "[Term]\nid: UPHENO:1\nname: phenotype root\n"
        "[Term]\nid: UPHENO:2\nname: heart phenotype\nis_a: UPHENO:1\n"
        "[Term]\nid: UPHENO:3\nname: unrelated phenotype\nis_a: UPHENO:1\n"
        "[Term]\nid: HP:0000001\nis_a: UPHENO:2\n"
        "[Term]\nid: HP:0000002\nis_a: UPHENO:3\n"
        "[Term]\nid: HP:0000003\nis_a: UPHENO:2\n"
        "[Term]\nid: MP:0000001\nis_a: UPHENO:1\n"
        'property_value: vocab:crossSpeciesExactMatch UPHENO:2 {sssom:mapping_justification="vocab:LogicalReasoning"}\n'
        "[Term]\nid: MP:0000002\nis_a: UPHENO:3\n"
        "[Term]\nid: MP:0000003\nequivalent_to: MP:0000001\n"
        "[Term]\nid: MP:0000004\nis_obsolete: true\nreplaced_by: MP:0000001\n"
        "[Term]\nid: MP:0000005\nis_obsolete: true\nconsider: MP:0000001\n"
        "[Term]\nid: MP:0000006\nintersection_of: has_part UBERON:1\n"
        "is_a: MP:0000006\nBROKEN_LINE",
        encoding="utf-8",
    )
    return parse_phenotype_obo(path, prefixes=("HP:", "MP:", "UPHENO:"))


def test_ontology_safe_obsolete_replacement_eof_and_audit(tmp_path: Path) -> None:
    result = ontology(tmp_path)
    assert result.replacements == {"MP:0000004": "MP:0000001"}
    assert "MP:0000005" not in set(result.nodes.term_id)
    assert {"unresolved_obsolete_term", "self_named_axiom", "unparsed_nonempty_line",
            "logical_or_non_subclass_axiom_not_interpreted"} <= set(result.audit.reason)
    assert "cross_species_exact_projection" in set(result.edges.relation)


def test_equivalent_cycle_condensation_and_directed_projection(tmp_path: Path) -> None:
    index = CrossSpeciesIndex(ontology(tmp_path))
    assert index.component["MP:0000003"] == index.component["MP:0000001"]
    assert index.component["UPHENO:2"] in index.ancestors("MP:0000001")
    assert index.component["MP:0000001"] not in index.ancestors("UPHENO:2")
    assert not index.ancestors("HP:9999999")


def test_training_only_nontrivial_semantics_and_determinism(tmp_path: Path) -> None:
    index = CrossSpeciesIndex(ontology(tmp_path))
    training = pd.DataFrame({
        "disease_id": ["train1", "train2", "train3"],
        "hpo_id": ["HP:0000001", "HP:0000003", "HP:0000002"],
    })
    ic = index.information_content(training, minimum_diseases=2)
    matches = index.match(["HP:0000001", "HP:0000003"], ["MP:0000001", "MP:0000002"], ic)
    assert len(matches) == 2
    assert set(matches.common_ancestor_id) == {"UPHENO:2"}
    assert set(matches.mp_id) == {"MP:0000001"}
    assert matches.resnik_ic.gt(0).all()
    assert not ic.set_index("ancestor_id").loc["UPHENO:1", "eligible"]
    pd.testing.assert_frame_equal(matches, index.match(
        ["HP:0000003", "HP:0000001"], ["MP:0000002", "MP:0000001"], ic,
    ))
    assert index.path("HP:0000001", "UPHENO:2") == ["HP:0000001", "UPHENO:2"]


@pytest.mark.parametrize("blocked,val,test", [({"held"}, set(), set()), (set(), {"held"}, set()),
                                           (set(), set(), {"held"})])
def test_training_profiles_reject_all_held_out_sources(blocked, val, test) -> None:
    frame = pd.DataFrame({"disease_id": ["held"], "hpo_id": ["HP:1"],
                          "evidence_decision": ["eligible_positive_parent"]})
    with pytest.raises(ValueError, match="Held-out"):
        fold_profiles(frame, blocked, val, test)


def test_training_profiles_reject_not_or_unresolved_parent() -> None:
    frame = pd.DataFrame({"disease_id": ["train"], "hpo_id": ["HP:1"],
                          "evidence_decision": ["unresolved_parent"]})
    with pytest.raises(ValueError, match="Nonpositive"):
        fold_profiles(frame, set(), set(), set())


def test_coverage_counts_support_not_accuracy() -> None:
    queries = pd.DataFrame({"disease_id": ["d", "d", "e"], "hpo_id": ["HP:1", "HP:2", "HP:3"]})
    matches = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "mp_id": ["MP:1", "MP:2"]})
    mouse = pd.DataFrame({"mp_id": ["MP:1", "MP:1", "MP:2"], "gene_id": ["1", "2", "1"]})
    exact = pd.DataFrame({"hpo_id": ["HP:1"], "subject_id": ["MP:1"]})
    result = query_coverage(queries, matches, mouse, {"1"}, exact).set_index("disease_id")
    assert result.loc["d", "semantic_supported_genes"] == 2
    assert result.loc["d", "semantic_genes_without_human_annotation"] == 1
    assert result.loc["e", "semantic_supported_genes"] == 0
    assert not any("mrr" in col or "recall" in col for col in result)


def test_experiment_paths_are_confined(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _roots(tmp_path, "../old")
    with pytest.raises(ValueError):
        _safe(tmp_path, "../outside")
