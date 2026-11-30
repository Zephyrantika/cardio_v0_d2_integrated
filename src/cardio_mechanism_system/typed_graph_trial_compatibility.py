"""Separate five inherited BFO scope exclusions from the MONDO contract view."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd

from cardio_mechanism_system import typed_graph_contract as contract_module
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files
from cardio_mechanism_system.typed_graph_contract import TypedRelationInputs
from cardio_mechanism_system.typed_graph_trial import TypedGraphTrial

KNOWN_NON_DISEASE_EXCLUSIONS = frozenset({"BFO:0000001", "BFO:0000002", "BFO:0000016", "BFO:0000017", "BFO:0000020"})
ORIGINAL_VALIDATE = contract_module.validate_typed_relations


def scope_compatible_validation(
    nodes: pd.DataFrame, relations: Any, budget: Any, *, audit_path: Path,
    validator: Callable[..., Any] = ORIGINAL_VALIDATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain complete exclusions; isolate only the five exact non-disease IDs.

    Allowed sets, contributors, weights and all unknown exclusions pass through
    unchanged to the original strict validator. No records enter training here.
    """
    if not isinstance(relations, TypedRelationInputs) or relations.embargo_diseases is None:
        return validator(nodes, relations, budget)
    embargo = relations.embargo_diseases
    if not isinstance(embargo, (set, frozenset)):
        return validator(nodes, relations, budget)
    separated = embargo & KNOWN_NON_DISEASE_EXCLUSIONS
    if not separated:
        return validator(nodes, relations, budget)
    provenance = relations.projection_provenance
    contributors: set[str] = set()
    if isinstance(provenance, pd.DataFrame) and "contributing_disease_ids" in provenance:
        for values in provenance.contributing_disease_ids:
            if isinstance(values, (list, tuple, np.ndarray)):
                contributors.update(str(value) for value in values)
    allowed = relations.allowed_diseases or frozenset()
    rows = [dict(identifier=str(identifier), original_embargo_retained=True,
        separated_from_disease_contract=identifier in separated, in_allowed=identifier in allowed,
        in_projection_contributors=identifier in contributors,
        role="non_disease_ontology_scope_exclusion_retained" if identifier in separated else "original_scope_exclusion_checked_unchanged")
        for identifier in sorted(embargo)]
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    if audit_path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(audit_path), table)
    else:
        table.to_parquet(audit_path, index=False)
    # Only the contract's temporary view changes; helper keeps its original set.
    adapted = replace(relations, embargo_diseases=frozenset(embargo-separated))
    return validator(nodes, adapted, budget)


@contextmanager
def isolated_scope_validator(audit_path: Path) -> Iterator[None]:
    """Limit the compatibility adapter to one helper operation and restore it."""
    previous = contract_module.validate_typed_relations
    def adapted(nodes: pd.DataFrame, relations: Any, budget: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        return scope_compatible_validation(nodes, relations, budget, audit_path=audit_path, validator=previous)
    contract_module.validate_typed_relations = adapted
    try:
        yield
    finally:
        contract_module.validate_typed_relations = previous


class CompatibleTypedGraphTrial(TypedGraphTrial):
    """Resume the frozen scientific trial with an additional execution contract."""

    def freeze(self) -> None:
        super().freeze()
        target = self.out/"execution_compatibility_freeze.json"
        if target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
            verify_files(self.root, record["inputs"])
        else:
            # Preserve the original failure artifacts before helper.build can
            # replace its working audit with a successful canonical view.
            source = self.proc/"D1/final"
            snapshot = self.out/"execution_compatibility/initial_failure"
            snapshot.mkdir(parents=True, exist_ok=True)
            originals = [source/name for name in ("relation_contract_rejections.parquet", "relation_contract_summary.parquet", "projection_endpoint_rejections.parquet")]
            if not originals[0].is_file():
                raise ValueError("Compatibility requires preserved original D1/final failure audit")
            rejected = pd.read_parquet(originals[0])
            allowed_details = {"embargo:"+identifier for identifier in KNOWN_NON_DISEASE_EXCLUSIONS}
            if (rejected.empty or not rejected.reason.eq("noncanonical_scope_disease").all()
                    or not set(rejected.detail).issubset(allowed_details)):
                raise ValueError("Original failure contains unregistered contract violations")
            copied = []
            for original in originals:
                if original.is_file():
                    destination = snapshot/original.name
                    if destination.exists():
                        if file_hash(destination) != file_hash(original):
                            raise ValueError("Original failure snapshot changed")
                    else:
                        shutil.copyfile(original, destination)
                    copied.append(destination)
            files = [Path(__file__).resolve(), self.root/"scripts/run_cardio_typed_graph_trial_compatible.py",
                self.root/"tests/cardio_system/test_typed_graph_trial_compatibility.py",
                self.root/"docs/cardio_typed_graph_trial_compatibility_20261125.md", self.out/"input_freeze.json", *copied]
            record = dict(status="frozen", reason="five_BFO_ontology_scope_exclusions_are_not_MONDO_disease_identifiers",
                original_scientific_freeze_changed=False, original_scientific_files_changed=False,
                exact_separated_identifiers=sorted(KNOWN_NON_DISEASE_EXCLUSIONS), complete_embargo_tables_retained=True,
                allowed_or_contributing_identifiers_relaxed=False, graph_scores_or_selection_changed=False,
                original_failure_snapshot=relative_files(self.root, copied), inputs=relative_files(self.root, files))
            write_json(target, record)
        self.inputs.update(record["inputs"])
        self.inputs[target.relative_to(self.root).as_posix()] = file_hash(target)

    def score_batches(self, background: str, context: str) -> Iterator[Any]:
        """Adapt only the rejected final D1 construction; every other arm is base."""
        if (background, context) != ("D1", "final"):
            yield from super().score_batches(background, context)
            return
        self.freeze()
        path = self.out/"execution_compatibility/D1_final_scope_exclusions.parquet"
        original_build = self.assets.build
        def adapted_build(selected_background: str, selected_context: str) -> Any:
            asset = original_build(selected_background, selected_context)
            execution_freeze = self.out/"execution_compatibility_freeze.json"
            extension = json.loads(execution_freeze.read_text(encoding="utf-8"))
            inputs = [*asset.input_paths, execution_freeze, *[self.root/name for name in extension["inputs"]]]
            return replace(asset, input_paths=sorted(set(inputs)), paths=[*asset.paths, path])
        self.assets.build = adapted_build
        try:
            with isolated_scope_validator(path):
                yield from super().score_batches(background, context)
        finally:
            self.assets.build = original_build
