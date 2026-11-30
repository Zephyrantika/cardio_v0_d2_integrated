"""Independent donor expansion checks against a fully frozen synthetic cycle."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.shared_supervision import SharedSupervisionCycle
from cardio_mechanism_system.expanded_donor_supervision import ExpandedDonorSupervisionCycle


def _add_donor_sources(root: Path) -> tuple[str, str]:
    """Add valid but development-ineligible sources before reference freezing."""
    shared = root / "data/processed/shared"
    phenotypes = pd.read_parquet(shared / "shared_phenotypes.parquet")
    genes = pd.read_parquet(shared / "shared_genes.parquet")
    # One development query has a positive absent from all other development
    # labels. Only the legitimate extra donor can restore its held-out support.
    genes.loc[genes.disease_id.eq("MONDO:2000018") & genes.association_type.eq("MENDELIAN"), "gene_id"] = "12"
    extra_phenotypes: list[dict[str, Any]] = []
    extra_genes: list[dict[str, Any]] = []
    ontology: list[str] = []
    # A labelled parent has three annotated descendants including itself, so
    # it cannot be an anchor under the frozen maximum-descendants=2 rule.
    # Its label must still be embargoed when either child is a query.
    parent_donors = [f"MONDO:{1000001+i:07d}" for i in range(9)]
    for index, disease in enumerate(parent_donors):
        extra_phenotypes.append(dict(disease_id=disease, hpo_id=f"HP:{1001+2*index:07d}", frequency_weight=1.))
        extra_genes.append(dict(disease_id=disease, gene_id="11", association_type="MENDELIAN", source_database="synthetic_ancestor"))
    legal, outside_fold = "MONDO:4000001", "MONDO:4000011"
    # Three phenotype-only children prevent these two parent donors from
    # entering development while retaining a reliable explicit MONDO mapping.
    for parent, offset, gene in ((legal, 4000002, "12"), (outside_fold, 4000012, "10")):
        ontology.extend(["[Term]", f"id: {parent}", "is_a: MONDO:0000001", ""])
        extra_phenotypes.append(dict(disease_id=parent, hpo_id="HP:0000010", frequency_weight=1.))
        extra_genes.append(dict(disease_id=parent, gene_id=gene, association_type="MENDELIAN", source_database="synthetic_extra_donor"))
        for index in range(3):
            child = f"MONDO:{offset+index:07d}"
            ontology.extend(["[Term]", f"id: {child}", f"is_a: {parent}", ""])
            extra_phenotypes.append(dict(disease_id=child, hpo_id="HP:0000010", frequency_weight=1.))
    pd.concat([phenotypes, pd.DataFrame(extra_phenotypes)], ignore_index=True).to_parquet(shared / "shared_phenotypes.parquet", index=False)
    pd.concat([genes, pd.DataFrame(extra_genes)], ignore_index=True).to_parquet(shared / "shared_genes.parquet", index=False)
    path = root / "data/raw/toy_mondo.obo"
    # This fixture is constructed once, before any source is frozen.
    path.write_text(path.read_text(encoding="utf-8") + "\n".join(ontology) + "\n", encoding="utf-8")
    for fold in range(5):
        path = root / f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet"
        allowed = pd.read_parquet(path)
        additions = parent_donors + [legal] + ([] if fold == 3 else [outside_fold])
        pd.concat([allowed, pd.DataFrame({"disease_id": additions})], ignore_index=True).to_parquet(path, index=False)
    return legal, outside_fold


def _reference_with_extra_sources(
    root: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[SharedSupervisionCycle, list[str], str, str]:
    root = root.resolve()
    specification = importlib.util.spec_from_file_location(
        "isolated_shared_reference_fixture", Path(__file__).with_name("test_shared_supervision_cycle.py"),
    )
    assert specification is not None and specification.loader is not None
    fixture_module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(fixture_module)
    initial, diseases = fixture_module._synthetic_cycle(root, monkeypatch)
    legal, outside_fold = _add_donor_sources(root)
    reference = SharedSupervisionCycle(root, initial.config_path)
    input_paths = [p for p in root.rglob("*") if p.is_file()]
    monkeypatch.setattr(reference, "input_paths", lambda: input_paths)
    reference.run()
    reference.verify()
    assert reference.families is not None
    assert set(reference.families.loc[reference.families.eligible, "disease_id"]) == set(diseases)
    assert not reference.families.set_index("disease_id").loc[[legal, outside_fold], "eligible"].any()
    return reference, diseases, legal, outside_fold


def _expanded_cycle(
    reference: SharedSupervisionCycle, monkeypatch: pytest.MonkeyPatch, *, suffix: str,
) -> ExpandedDonorSupervisionCycle:
    root = reference.root
    config = dict(reference.c, run_id="expanded_"+suffix,
        processed="data/processed/expanded_"+suffix, output="outputs/expanded_"+suffix,
        reference_config=reference.config_path.relative_to(root).as_posix(),
        reference_processed=reference.proc.relative_to(root).as_posix(),
        reference_output=reference.out.relative_to(root).as_posix(), protocol_document="plan.md")
    config_path = root / ("configs/expanded_"+suffix+".json")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cycle = ExpandedDonorSupervisionCycle(root, config_path)
    manifest_path = reference.out / "completion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs = sorted({config_path, manifest_path, *(root / name for name in manifest["inputs"]),
                     *(root / name for name in manifest["outputs"])})
    # Only filesystem registration is adapted to the temporary fixture tree.
    # The real donor selection, semantic matrices, propagation and fit run.
    monkeypatch.setattr(cycle, "input_paths", lambda: inputs)
    monkeypatch.setattr(cycle, "extension_paths", lambda: [config_path, root / "plan.md"])
    return cycle


def test_expansion_preserves_nested_query_isolation_and_fixed_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference, diseases, legal, outside_fold = _reference_with_extra_sources(tmp_path, monkeypatch)
    cycle = _expanded_cycle(reference, monkeypatch, suffix="full")
    cycle.run()
    cycle.verify()
    reference.verify()
    pd.testing.assert_frame_equal(cycle.families, reference.families)
    gate = json.loads((cycle.out / "coverage_gate.json").read_text(encoding="utf-8"))
    assert gate["coverage_increased"]
    assert gate["development_diseases"] == 18
    assert gate["after_supported_diseases"] > gate["before_supported_diseases"]
    assert legal in cycle.donor_universe and outside_fold not in cycle.donor_universe
    scope = pd.read_parquet(cycle.proc / "shared_donor_original_fold_audit.parquet")
    assert scope[["outside_original_allowed", "original_embargo_overlap", "original_query_overlap"]].eq(0).all().all()
    development = pd.read_parquet(cycle.proc / "per_disease_metrics.parquet")
    assert set(development.disease_id) == set(diseases)
    identities = ["disease_id", "positive_gene_id", "comparison_gene_id", "seed", "sample_kind", "sampling_probability"]
    for outer in range(3):
        assignment = pd.read_parquet(reference.proc / f"outer_{outer}/crossfit_assignment.parquet")
        pd.testing.assert_frame_equal(assignment, pd.read_parquet(cycle.proc / f"outer_{outer}/crossfit_assignment.parquet"))
        outer_queries = set(reference.families.loc[reference.families.eligible & reference.families.outer_fold.eq(outer), "disease_id"])
        for inner in range(3):
            name = f"outer_{outer}/inner_{inner}"
            inner_queries = set(assignment.loc[assignment.inner_fold.eq(inner), "disease_id"])
            queries = outer_queries | inner_queries
            allowed = set(pd.read_parquet(cycle.proc / name / "allowed_diseases.parquet").disease_id)
            recorded_queries = set(pd.read_parquet(cycle.proc / name / "donor_query_set.parquet").disease_id)
            assert recorded_queries == queries
            assert legal in allowed and outside_fold not in allowed
            assert not allowed & queries
            contributors = {str(d) for row in pd.read_parquet(cycle.proc / name / "phenotype_gene_edges.parquet").contributing_disease_ids for d in row}
            assert legal in contributors and contributors <= allowed
            ic = pd.read_parquet(cycle.proc / name / "train_hpo_ic.parquet").set_index("hpo_id")
            for disease in queries:
                private_hpo = f"HP:{1001+diseases.index(disease):07d}"
                assert ic.loc[private_hpo, "annotation_disease_count"] == 0
                ancestor_donor = f"MONDO:{1000001+diseases.index(disease)//2:07d}"
                assert ancestor_donor not in allowed and ancestor_donor not in contributors
            old = pd.read_parquet(reference.proc / name / "sampled_comparisons.parquet")
            new = pd.read_parquet(cycle.proc / name / "sampled_comparisons.parquet")
            pd.testing.assert_frame_equal(old[identities], new[identities])
        old = pd.read_parquet(reference.proc / f"outer_{outer}/validation_comparisons.parquet")
        new = pd.read_parquet(cycle.proc / f"outer_{outer}/validation_comparisons.parquet")
        pd.testing.assert_frame_equal(old[identities], new[identities])
    # A separate, unsealed inspection run lets us inspect the actual semantic
    # sparse matrices without writing inside the completed scientific run.
    inspection = _expanded_cycle(reference, monkeypatch, suffix="inspect")
    inspection.prepare()
    name = "outer_0/inner_0"
    original_allowed = set(pd.read_parquet(reference.proc / name / "allowed_diseases.parquet").disease_id)
    background = inspection.background(original_allowed, name)
    queries = set(pd.read_parquet(inspection.proc / name / "donor_query_set.parquet").disease_id)
    for disease in queries:
        hpo_index = inspection.hpo_lookup[f"HP:{1001+diseases.index(disease):07d}"]
        assert background.disease_ancestor[:, hpo_index].nnz == 0
        assert background.gene_ancestor[:, hpo_index].nnz == 0
        assert background.gene_direct[:, hpo_index].nnz == 0
    donor_index = inspection.gene_lookup["12"]
    assert background.gene_degree[donor_index] > 0
    features = background.features({"HP:0000010"}, np.zeros(len(inspection.candidates)))
    assert features[donor_index, 0] > 0
    # A context that cannot identify the exact reference query split fails
    # closed rather than guessing forbidden diseases from training omissions.
    with pytest.raises(ValueError, match="Unregistered expanded background"):
        inspection.background(original_allowed, "unregistered_context")


def test_explicit_nested_context_blocks_unlisted_anchor_descendants_and_ineligible_family(
    tmp_path: Path,
) -> None:
    """The embargo is derived from explicit queries and the full source closure."""
    outer, inner, other = "MONDO:2000001", "MONDO:2000002", "MONDO:2000003"
    outer_anchor, inner_anchor = "MONDO:1000001", "MONDO:1000002"
    ineligible_sibling = "MONDO:4000001"
    unlisted_outer, unlisted_inner, legal = "MONDO:4000002", "MONDO:4000003", "MONDO:4000004"
    cycle = object.__new__(ExpandedDonorSupervisionCycle)
    cycle.reference_proc = tmp_path / "reference"
    cycle.families = pd.DataFrame(dict(
        disease_id=[outer, inner, other, ineligible_sibling],
        eligible=[True, True, True, False], outer_fold=[0, 1, 2, -1],
        family_id=["outer_family", "inner_family", "other_family", "inner_family"],
        anchor_candidates=[[outer_anchor], [inner_anchor], ["MONDO:1000003"], [inner_anchor]],
    ))
    cycle.mondo_ancestors = {
        outer: {outer, outer_anchor, "MONDO:0000001"},
        inner: {inner, inner_anchor, "MONDO:0000001"},
        other: {other, "MONDO:1000003", "MONDO:0000001"},
        ineligible_sibling: {ineligible_sibling, inner_anchor, "MONDO:0000001"},
        unlisted_outer: {unlisted_outer, outer_anchor, "MONDO:0000001"},
        unlisted_inner: {unlisted_inner, inner_anchor, "MONDO:0000001"},
        legal: {legal, "MONDO:1000004", "MONDO:0000001"},
    }
    path = cycle.reference_proc / "outer_0"
    path.mkdir(parents=True)
    pd.DataFrame(dict(disease_id=[inner, other], inner_fold=[0, 1])).to_parquet(path / "crossfit_assignment.parquet", index=False)
    folder = path / "inner_0"
    folder.mkdir()
    # Intentionally minimal old registry: newly available descendant donors
    # still have to be rejected by recomputing the full MONDO closure.
    pd.DataFrame({"disease_id": [outer, inner]}).to_parquet(folder / "embargo.parquet", index=False)
    queries, forbidden, reference_name = cycle._reference_context("outer_0/inner_0")
    assert queries == {outer, inner}
    assert reference_name == "outer_0/inner_0"
    assert {outer, inner, outer_anchor, inner_anchor, ineligible_sibling,
            unlisted_outer, unlisted_inner, "MONDO:0000001"} <= forbidden
    assert legal not in forbidden and other not in forbidden
