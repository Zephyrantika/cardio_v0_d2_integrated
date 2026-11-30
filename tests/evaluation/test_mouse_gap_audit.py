from __future__ import annotations

import logging
from pathlib import Path
import runpy
import shutil

import pandas as pd
import pytest

from phenotype_network_v0.data.mouse_phenotypes import ORTHOLOG_COLUMNS
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology
from phenotype_network_v0.evaluation.mouse_gap_audit import (
    assertion_decisions, semantic_pair_trace, source_gene_coverage,
)
from phenotype_network_v0.models.cross_species import CrossSpeciesIndex

ROOT = Path(__file__).resolve().parents[2]
RUNNER = runpy.run_path(str(ROOT / "scripts/audit_mouse_evidence_gaps.py"))
LOGGER = logging.getLogger(__name__)


def assertion(row: int, mouse: str, sex: str = "both") -> dict:
    return {
        "source_row": row, "marker_accession_id": mouse, "mp_term_id": "MP:0000001",
        "statistical_method": "Supplied as data", "sex": sex, "zygosity": "homozygote",
        "allele_accession_id": "MGI:1", "colony_id": "colony", "procedure_stable_id": "IMPC_VIA_001",
        "parameter_stable_id": "IMPC_VIA_001_001",
    }


def ontology() -> CrossSpeciesIndex:
    ids = ["HP:1", "HP:2", "MP:0000001", "UPHENO:1", "UPHENO:2"]
    edges = pd.DataFrame([
        {"child_id": "HP:1", "parent_id": "UPHENO:1", "relation": "is_a", "source_row": 1},
        {"child_id": "HP:2", "parent_id": "UPHENO:2", "relation": "is_a", "source_row": 2},
        {"child_id": "MP:0000001", "parent_id": "UPHENO:1", "relation": "is_a", "source_row": 3},
        {"child_id": "MP:0000001", "parent_id": "UPHENO:2", "relation": "is_a", "source_row": 4},
    ])
    return CrossSpeciesIndex(PhenotypeOntology(
        pd.DataFrame({"term_id": ids}), edges, {}, pd.DataFrame(), {},
    ))


def neutral_ic(index: CrossSpeciesIndex) -> pd.DataFrame:
    return pd.DataFrame([
        {"component": index.component["UPHENO:1"], "training_disease_count": 8,
         "training_diseases": 10, "ic": .2231435513142097, "eligible": False},
        {"component": index.component["UPHENO:2"], "training_disease_count": 2,
         "training_diseases": 10, "ic": 1.6094379124341003, "eligible": True},
    ])


def test_assertions_reconcile_and_explicit_sex_is_not_silently_repaired():
    raw = pd.DataFrame([assertion(2, "MGI:1"), assertion(3, "MGI:2", "not_considered")])
    kept = pd.DataFrame({"source_row": [2], "gene_id": ["1"], "mp_id": ["MP:0000001"]})
    audit = pd.DataFrame({"source_row": [3], "source": ["assertions"],
                          "reason": ["incomplete_supplied_experimental_provenance"]})
    result = assertion_decisions(raw, kept, audit)
    assert result.reason.tolist() == ["retained", "incomplete_supplied_experimental_provenance"]
    assert result.sex.tolist() == ["both", "not_considered"]
    assert result.sex_only_provenance_rejection.tolist() == [False, True]
    assert result.supplied_provenance_failures.tolist() == [[], ["sex"]]
    with pytest.raises(ValueError, match="reconcile"):
        assertion_decisions(raw, kept, audit.iloc[:0])
    with pytest.raises(ValueError, match="reconcile"):
        assertion_decisions(raw, kept, pd.concat([audit, audit], ignore_index=True))


def test_global_coverage_classifies_export_absence_not_negative_result():
    raw = pd.DataFrame([assertion(2, "MGI:1"), assertion(3, "MGI:4", "not_considered")])
    decisions = assertion_decisions(
        raw, pd.DataFrame({"source_row": [2], "gene_id": ["1"], "mp_id": ["MP:0000001"]}),
        pd.DataFrame({"source_row": [3], "source": ["assertions"],
                      "reason": ["incomplete_supplied_experimental_provenance"]}),
    )
    orth = pd.DataFrame({"source_row": [1, 2, 3, 4], "gene_id": ["1", "2", "3", "4"],
                         "mouse_id": ["MGI:1", "MGI:2", "MGI:3", "MGI:4"]})
    cat = pd.DataFrame({"gene_id": list("12345"), "gene_symbol": list("ABCDE"),
                        "type_of_gene": ["protein-coding"] * 5})
    coverage, orth_audit = source_gene_coverage(
        cat, orth, orth.loc[orth.gene_id.ne("3")], {n: n for n in "12345"}, decisions,
        pd.DataFrame({"gene_id": ["1"], "mp_id": ["MP:0000001"]}),
    )
    assert coverage.coverage_stage.tolist() == [
        "native_mp_evidence", "no_assertion_in_frozen_positive_export",
        "ortholog_not_accepted_one_to_one", "all_exported_assertions_rejected",
        "no_ortholog_in_frozen_protein_coding_snapshot",
    ]
    assert coverage.loc[coverage.gene_id.eq("4"), "sex_only_rejected_rows"].item() == 1
    assert orth_audit.accepted_one_to_one.tolist() == [True, True, False, True]


def test_semantic_broad_ancestor_is_a_gate_not_a_missing_source_row():
    index = ontology()
    pairs, summary = semantic_pair_trace(
        index, pd.DataFrame({"hpo_id": ["HP:1"], "weight": [1.]}), ["MP:0000001"],
        neutral_ic(index), minimum_diseases=2, maximum_prevalence=.5,
    )
    assert pairs.reason.item() == "only_overly_prevalent_shared_ancestors"
    assert pairs.shared_ancestor_ids.item() == ["UPHENO:1"]
    assert summary["recomputed_mouse_score"] == 0
    assert summary["semantic_stage"] == "only_overly_prevalent_shared_ancestors"


def test_zero_weight_does_not_count_as_a_recovered_match_and_unknown_hpo_is_traced():
    index = ontology()
    pairs, summary = semantic_pair_trace(
        index, pd.DataFrame({"hpo_id": ["HP:2", "HP:999"], "weight": [0., 1.]}),
        ["MP:0000001"], neutral_ic(index), minimum_diseases=2, maximum_prevalence=.5,
    )
    assert set(pairs.reason) == {"eligible_match_but_zero_query_weight", "query_hpo_absent_from_upheno"}
    assert summary["recomputed_mouse_score"] == 0
    assert summary["semantic_stage"] == "no_eligible_active_pair"
    bad_ic = neutral_ic(index)
    bad_ic.loc[bad_ic.eligible, "eligible"] = False
    with pytest.raises(ValueError, match="eligibility"):
        semantic_pair_trace(
            index, pd.DataFrame({"hpo_id": ["HP:2"], "weight": [1.]}), ["MP:0000001"],
            bad_ic, minimum_diseases=2, maximum_prevalence=.5,
        )


def synthetic_project(root: Path) -> tuple[dict, dict]:
    root.mkdir(parents=True, exist_ok=True)
    paths = {}

    def table(name, frame):
        path = root / f"inputs/{name}.parquet"
        path.parent.mkdir(exist_ok=True)
        frame.to_parquet(path, index=False)
        paths[name] = path

    assertions = pd.DataFrame([assertion(2, "MGI:1")]).drop(columns="source_row")
    paths["assertions"] = root / "assertions.csv"
    assertions.to_csv(paths["assertions"], index=False)
    paths["orthologs"] = root / "orthologs.tsv"
    pd.DataFrame([["MGI:1", "one", "10", "HGNC:1", "ONE", "1"]], columns=ORTHOLOG_COLUMNS).to_csv(
        paths["orthologs"], sep="\t", index=False, header=False,
    )
    table("catalogue", pd.DataFrame({"gene_id": ["1", "2"], "gene_symbol": ["ONE", "TWO"],
                                     "type_of_gene": ["protein-coding", "ncRNA"]}))
    table("mapping", pd.DataFrame({"original_gene_id": ["1", "2"], "gene_id": ["1", "2"], "retained": [True, True]}))
    table("accepted_orthologs", pd.DataFrame({"source_row": [1], "mouse_id": ["MGI:1"], "gene_id": ["1"]}))
    table("evidence", pd.DataFrame({"source_row": [2], "gene_id": ["1"], "mp_id": ["MP:0000001"]}))
    table("audit", pd.DataFrame(columns=["source_row", "source", "reason"]))
    table("edges", pd.DataFrame({"gene_id": ["1"], "mp_id": ["MP:0000001"]}))
    index = ontology()
    table("upheno_nodes", pd.DataFrame({"term_id": index.nodes}))
    table("upheno_edges", pd.DataFrame([
        {"child_id": child, "parent_id": parent, "relation": "is_a", "source_row": i}
        for i, (child, parent) in enumerate([
            ("HP:1", "UPHENO:1"), ("HP:2", "UPHENO:2"),
            ("MP:0000001", "UPHENO:1"), ("MP:0000001", "UPHENO:2"),
        ], 1)
    ]))
    table("references", pd.DataFrame({"disease_id": ["D1", "D1", "D1", "D2", "D2"],
                                      "evaluation_gene_id": ["1", "1", "2", "1", "UNRESOLVED:999"]}))
    table("assignments", pd.DataFrame({"disease_id": ["D1", "D2"], "fold": [0, 0]}))
    table("positive_ranks", pd.DataFrame({
        "disease_id": ["D1", "D1", "D2"], "gene_id": ["1", "2", "1"], "fold": [0, 0, 0],
        "scope": ["all_human"] * 3, "arm": ["mouse_only"] * 3,
        "score": [0., 0., 1.6094379124341003], "rank": [1, 2, 1],
    }))
    table("queries", pd.DataFrame({"disease_id": ["D1", "D2"], "hpo_id": ["HP:1", "HP:2"],
                                   "frequency_weight": [1., 1.]}))
    table("fold_0_nodes", pd.DataFrame({"node_id": ["HP:1", "HP:2"], "node_index": [0, 1],
                                       "node_type": ["phenotype", "phenotype"]}))
    table("fold_0_hpo_ic", pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 1.]}))
    table("fold_0_neutral_ic", neutral_ic(index))
    return paths, {
        "parent_run": "parent", "fold_count": 1, "minimum_diseases": 2, "maximum_prevalence": .5,
        "external_validation_read": False,
    }


def test_end_to_end_unknown_references_retained_and_portable_verification(tmp_path, monkeypatch):
    old, new = tmp_path / "local", tmp_path / "server"
    paths, policy = synthetic_project(old)

    def sources(root, parent):
        assert parent == "parent"
        return {key: root / path.relative_to(old) for key, path in paths.items()}, policy

    monkeypatch.setitem(RUNNER["run"].__globals__, "source_inputs", sources)
    RUNNER["run"](old, "audit", "parent", LOGGER)
    result = RUNNER["verify"](old, "audit", LOGGER)
    assert result["status"] == "passed"
    assert result["reference_relations"] == 4
    summary = RUNNER["read_json"](old / "outputs/mouse_gap_audit/audit/summary.json")
    assert summary["reference_relations_with_nonzero_score"] == 1
    assert summary["missing_gene_evidence"]["relations"] == 2
    assert summary["missing_query_match"]["relations"] == 1
    with pytest.raises(FileExistsError):
        RUNNER["run"](old, "audit", "parent", LOGGER)
    shutil.copytree(old, new)
    assert RUNNER["verify"](new, "audit", LOGGER)["status"] == "passed"
    changed = new / "data/processed/mouse_gap_audit/audit/reference_relation_audit.parquet"
    frame = pd.read_parquet(changed)
    frame.loc[0, "frozen_mouse_score"] = 123.
    frame.to_parquet(changed, index=False)
    manifest_path = new / "outputs/mouse_gap_audit/audit/manifest.json"
    manifest = RUNNER["read_json"](manifest_path)
    manifest["artifacts"][changed.relative_to(new).as_posix()] = RUNNER["source_fingerprint"](changed)
    # Overwrite only this synthetic manifest, to prove a fresh hash is not enough.
    import json
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from recomputation"):
        RUNNER["verify"](new, "audit", LOGGER)


def test_audit_rejects_source_tamper_and_escaping_paths(tmp_path, monkeypatch):
    paths, policy = synthetic_project(tmp_path)
    monkeypatch.setitem(RUNNER["run"].__globals__, "source_inputs", lambda root, parent: (paths, policy))
    RUNNER["run"](tmp_path, "audit", "parent", LOGGER)
    frame = pd.read_parquet(paths["queries"])
    frame.loc[0, "frequency_weight"] = .5
    frame.to_parquet(paths["queries"], index=False)
    with pytest.raises(ValueError, match="changed"):
        RUNNER["verify"](tmp_path, "audit", LOGGER)
    with pytest.raises(ValueError, match="escapes"):
        RUNNER["safe"](tmp_path, "../secret")
    with pytest.raises(ValueError, match="Unsafe"):
        RUNNER["folders"](tmp_path, "../previous")


def test_disease_without_any_covered_positive_is_still_audited(tmp_path):
    paths, policy = synthetic_project(tmp_path)
    additions = {
        "references": {"disease_id": "D3", "evaluation_gene_id": "UNRESOLVED:1000"},
        "assignments": {"disease_id": "D3", "fold": 0},
        "queries": {"disease_id": "D3", "hpo_id": "HP:1", "frequency_weight": 1.},
    }
    for name, row in additions.items():
        frame = pd.read_parquet(paths[name])
        pd.concat([frame, pd.DataFrame([row])], ignore_index=True).to_parquet(paths[name], index=False)
    tables, summary = RUNNER["analyze"](paths, policy, LOGGER)
    relation = tables["reference_relation_audit"].loc[lambda frame: frame.disease_id.eq("D3")]
    assert len(relation) == 1
    assert relation.fold.item() == 0
    assert not relation.in_candidate_scope.item()
    assert relation.coverage_stage.item() == "unresolved_reference_identifier"
    assert relation.frozen_mouse_score.item() == 0.
    assert summary["reference_diseases"] == 3
    assert summary["reference_relations"] == 5
    assert summary["source_counts"]["reference_deduplication"]["unresolved_identifiers"] == 2
    assert set(tables["query_weights"].disease_id) == {"D1", "D2", "D3"}
