"""Five inherited ontology exclusions cannot weaken disease graph contracts."""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from cardio_mechanism_system import typed_graph_contract as contract_module
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.next_delivery import relative_files
from cardio_mechanism_system.typed_graph_contract import TypedGraphContractError, TypedRelationInputs
from cardio_mechanism_system.typed_graph_trial import TypedGraphTrial
from cardio_mechanism_system.typed_graph_trial_assets import TrialContext
from cardio_mechanism_system.typed_graph_trial_compatibility import (
    CompatibleTypedGraphTrial, KNOWN_NON_DISEASE_EXCLUSIONS, isolated_scope_validator, scope_compatible_validation,
)


def fixture() -> tuple:
    path = Path(__file__).with_name("test_typed_graph_contract.py")
    spec = importlib.util.spec_from_file_location("scope_compatibility_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    nodes, relations, budget, provenance = module.toy()
    scope = TypedRelationInputs(relations, provenance, frozenset({"MONDO:0000002"}),
        frozenset({"MONDO:0000003"}) | KNOWN_NON_DISEASE_EXCLUSIONS)
    return nodes, scope, budget


def test_exact_five_exclusions_separated_with_original_scope_unchanged(tmp_path: Path) -> None:
    nodes, scope, budget = fixture(); before = scope.embargo_diseases
    with pytest.raises(TypedGraphContractError):
        contract_module.validate_typed_relations(nodes, scope, budget)
    summary, rejected = scope_compatible_validation(nodes, scope, budget, audit_path=tmp_path/"scope.parquet")
    assert len(summary) == 7 and rejected.empty and scope.embargo_diseases == before
    audit = pd.read_parquet(tmp_path/"scope.parquet")
    assert set(audit.identifier) == before and audit.original_embargo_retained.all()
    adapted = audit.loc[audit.separated_from_disease_contract]
    assert set(adapted.identifier) == KNOWN_NON_DISEASE_EXCLUSIONS
    assert not adapted.in_allowed.any() and not adapted.in_projection_contributors.any()
    assert adapted.role.eq("non_disease_ontology_scope_exclusion_retained").all()


@pytest.mark.parametrize("identifier", ["BFO:0000099", "OTHER:0000001", "MONDO:bad"])
def test_unknown_exclusions_still_rejected(tmp_path: Path, identifier: str) -> None:
    nodes, scope, budget = fixture()
    with pytest.raises(TypedGraphContractError) as error:
        scope_compatible_validation(nodes, replace(scope, embargo_diseases=scope.embargo_diseases | {identifier}), budget,
            audit_path=tmp_path/"scope.parquet")
    assert "noncanonical_scope_disease" in set(error.value.audit.reason)


def test_allowed_and_contributing_bfo_not_filtered(tmp_path: Path) -> None:
    nodes, scope, budget = fixture()
    with pytest.raises(TypedGraphContractError) as error:
        scope_compatible_validation(nodes, replace(scope, allowed_diseases=scope.allowed_diseases | {"BFO:0000001"}), budget,
            audit_path=tmp_path/"allowed.parquet")
    assert "noncanonical_scope_disease" in set(error.value.audit.reason)
    provenance = scope.projection_provenance.copy()
    provenance.at[0, "contributing_disease_ids"] = ["BFO:0000001"]
    with pytest.raises(TypedGraphContractError) as error:
        scope_compatible_validation(nodes, replace(scope, projection_provenance=provenance), budget,
            audit_path=tmp_path/"contributor.parquet")
    assert {"noncanonical_contributing_disease", "contributor_outside_allowed"} <= set(error.value.audit.reason)


def test_context_patch_restored_after_success_and_exception(tmp_path: Path) -> None:
    nodes, scope, budget = fixture(); original = contract_module.validate_typed_relations
    with isolated_scope_validator(tmp_path/"scope.parquet"):
        assert contract_module.validate_typed_relations is not original
        assert contract_module.validate_typed_relations(nodes, scope, budget)[1].empty
    assert contract_module.validate_typed_relations is original
    with pytest.raises(RuntimeError):
        with isolated_scope_validator(tmp_path/"scope.parquet"):
            raise RuntimeError("deliberate")
    assert contract_module.validate_typed_relations is original


def test_execution_freeze_binds_failure_without_changing_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = CompatibleTypedGraphTrial.__new__(CompatibleTypedGraphTrial)
    cycle.root, cycle.proc, cycle.out = tmp_path, tmp_path/"proc", tmp_path/"out"
    cycle.out.mkdir(); cycle.proc.mkdir(); cycle.inputs = {}
    parent = cycle.out/"input_freeze.json"; write_json(parent, dict(inputs={}))
    parent_hash = file_hash(parent)
    monkeypatch.setattr(TypedGraphTrial, "freeze", lambda self: setattr(self, "inputs", {}))
    for name in ("src/cardio_mechanism_system/typed_graph_trial_compatibility.py", "scripts/run_cardio_typed_graph_trial_compatible.py",
            "tests/cardio_system/test_typed_graph_trial_compatibility.py", "docs/cardio_typed_graph_trial_compatibility_20261125.md"):
        path = tmp_path/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("frozen", encoding="utf-8")
    # __file__ is the actual adapter source and must also lie within test root.
    import cardio_mechanism_system.typed_graph_trial_compatibility as module
    monkeypatch.setattr(module, "__file__", str(tmp_path/"src/cardio_mechanism_system/typed_graph_trial_compatibility.py"))
    failure = cycle.proc/"D1/final"; failure.mkdir(parents=True)
    rejected = pd.DataFrame(dict(reason=["noncanonical_scope_disease"]*5,
        detail=["embargo:"+identifier for identifier in sorted(KNOWN_NON_DISEASE_EXCLUSIONS)]))
    rejected.to_parquet(failure/"relation_contract_rejections.parquet", index=False)
    cycle.freeze(); assert file_hash(parent) == parent_hash
    record = json.loads((cycle.out/"execution_compatibility_freeze.json").read_text(encoding="utf-8"))
    assert len(record["original_failure_snapshot"]) == 1
    assert "out/execution_compatibility_freeze.json" in cycle.inputs
    # Later success can replace the working audit without altering the snapshot.
    rejected.iloc[:0].to_parquet(failure/"relation_contract_rejections.parquet", index=False)
    cycle.freeze(); assert file_hash(parent) == parent_hash
    snapshot = cycle.out/"execution_compatibility/initial_failure/relation_contract_rejections.parquet"
    assert len(pd.read_parquet(snapshot)) == 5
    snapshot.write_bytes(snapshot.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="changed"):
        cycle.freeze()


def test_final_graph_contract_binds_adapter_and_complete_scope_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nodes, scope, budget = fixture()
    cycle = CompatibleTypedGraphTrial.__new__(CompatibleTypedGraphTrial)
    cycle.root, cycle.out = tmp_path, tmp_path/"out"; cycle.out.mkdir()
    execution = cycle.out/"execution_compatibility_freeze.json"; write_json(execution, dict(inputs={}))
    def original_build(background: str, context: str) -> TrialContext:
        contract_module.validate_typed_relations(nodes, scope, budget)
        return TrialContext(context, background, scope.matrices, scope.projection_provenance,
            set(scope.allowed_diseases), set(scope.embargo_diseases), [], [])
    cycle.assets = SimpleNamespace(build=original_build)
    monkeypatch.setattr(CompatibleTypedGraphTrial, "freeze", lambda self: None)
    observed = []
    def inspect_asset(self: TypedGraphTrial, background: str, context: str) -> object:
        asset = self.assets.build(background, context); observed.append(asset); yield "checked"
    monkeypatch.setattr(TypedGraphTrial, "score_batches", inspect_asset)
    assert list(cycle.score_batches("D1", "final")) == ["checked"]
    assert execution in observed[0].input_paths
    assert set(observed[0].embargo) == scope.embargo_diseases
    audit = cycle.out/"execution_compatibility/D1_final_scope_exclusions.parquet"
    assert audit in observed[0].paths and len(pd.read_parquet(audit)) == 6
    assert cycle.assets.build is original_build
