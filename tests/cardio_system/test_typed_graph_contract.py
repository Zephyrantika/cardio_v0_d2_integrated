"""Small typed sparse graphs test schema errors and preserved rejection audits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.typed_graph_contract import (
    RELATION_TYPES, TypedGraphContractError, TypedRelationInputs, validate_typed_relations,
)
from phenotype_network_v0.graph.graph_builder import RELATION_BUDGET_KEYS


def toy() -> tuple[pd.DataFrame, dict[str, csr_matrix], dict[str, dict[str, float]], pd.DataFrame]:
    nodes = pd.DataFrame(dict(node_index=range(4), node_type=["phenotype", "gene", "gene", "pathway"],
        node_id=["HP:0000001", "1", "2", "R-HSA-123"]))
    relations = {r: csr_matrix((4, 4), dtype=float) for r in RELATION_TYPES}
    relations["hpo_gene"] = csr_matrix(([.5], ([0], [1])), shape=(4, 4))
    relations["gene_hpo"] = relations["hpo_gene"].T.tocsr()
    relations["gene_gene"] = csr_matrix(([.2, .2], ([1, 2], [2, 1])), shape=(4, 4))
    relations["gene_pathway"] = csr_matrix(([1.], ([1], [3])), shape=(4, 4))
    relations["pathway_gene"] = relations["gene_pathway"].T.tocsr()
    budget: dict[str, dict[str, float]] = {k: {} for k in ("phenotype", "gene", "pathway")}
    for _, (kind, key) in RELATION_BUDGET_KEYS.items():
        total = sum(owner == kind for owner, _ in RELATION_BUDGET_KEYS.values())
        budget[kind][key] = 1. / total
    provenance = pd.DataFrame(dict(hpo_id=["HP:0000001"], gene_id=["1"], weight=[.5],
        contributing_disease_ids=[["MONDO:0000002"]], contributing_disease_count=[1], source=["trusted"]))
    return nodes, relations, budget, provenance


def test_valid_graph_preserves_inputs_and_reports_seven_typed_relations() -> None:
    nodes, relations, budget, provenance = toy()
    before = {r: m.copy() for r, m in relations.items()}
    summary, audit = validate_typed_relations(nodes, TypedRelationInputs(relations, provenance,
        frozenset({"MONDO:0000002"}), frozenset({"MONDO:0000003"}),
        source_allowlist=frozenset({"trusted"})), budget)
    assert len(summary) == 7 and audit.empty
    assert summary[["dimensions_valid", "nonnegative", "finite", "direction_valid", "reverse_consistent"]].to_numpy().all()
    assert summary.self_loops.sum() == 0
    assert all((relations[r] != before[r]).nnz == 0 for r in relations)
    assert provenance.contributing_disease_ids.iloc[0] == ["MONDO:0000002"]


def test_bad_dimensions_dense_inputs_and_unknown_relation_raise_with_audit() -> None:
    nodes, relations, budget, _ = toy()
    relations["hpo_gene"] = csr_matrix((3, 4))
    relations["gene_gene"] = np.zeros((4, 4))  # type: ignore[assignment]
    relations["unregistered"] = csr_matrix((4, 4))
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, relations, budget)
    assert {"invalid_matrix_dimensions", "relation_matrix_is_not_sparse", "unknown_relation"} <= set(exc.value.audit.reason)
    assert len(exc.value.summary) == 7


def test_unknown_ids_duplicate_nodes_and_wrong_endpoint_types_are_not_silenced() -> None:
    nodes, relations, budget, _ = toy()
    nodes.loc[2, "node_id"] = "not-a-gene"
    relations["gene_pathway"] = csr_matrix(([1.], ([0], [3])), shape=(4, 4))
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, relations, budget)
    assert {"noncanonical_node_identifier", "relation_endpoint_type_mismatch", "reverse_relation_weight_mismatch"} <= set(exc.value.audit.reason)
    nodes.loc[2, "node_id"] = "1"
    nodes.loc[2, "node_index"] = 1
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, relations, budget)
    assert {"duplicate_node_index", "duplicate_typed_node_identifier"} <= set(exc.value.audit.reason)


def test_nonfinite_negative_and_invalid_relation_budgets_fail_closed() -> None:
    nodes, relations, budget, _ = toy()
    relations["gene_gene"] = csr_matrix(([-1., np.nan], ([1, 2], [2, 1])), shape=(4, 4))
    budget["gene"]["gene_interacts_with_gene"] = float("nan")
    budget["phenotype"]["phenotype_is_a_phenotype"] = .9
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, relations, budget)
    assert {"nonfinite_or_negative_weight", "missing_or_invalid_relation_budget", "source_budget_does_not_sum_to_one"} <= set(exc.value.audit.reason)


def test_provenance_rejects_embargoed_outside_scope_and_unknown_node_rows() -> None:
    nodes, relations, budget, provenance = toy()
    provenance.loc[0, "gene_id"] = "999"
    provenance.at[0, "contributing_disease_ids"] = ["MONDO:0000003", "bad-id"]
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, TypedRelationInputs(relations, provenance,
            frozenset({"MONDO:0000002"}), frozenset({"MONDO:0000003"})), budget)
    assert {"unknown_projection_node_identifier", "embargoed_contributor", "contributor_outside_allowed",
        "noncanonical_contributing_disease", "positive_matrix_edge_without_provenance"} <= set(exc.value.audit.reason)


def test_projection_provenance_requires_exact_weights_and_declared_sources() -> None:
    nodes, relations, budget, provenance = toy()
    provenance.loc[0, "weight"] = .6
    provenance.loc[0, "source"] = "unknown"
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, TypedRelationInputs(relations, provenance,
            frozenset({"MONDO:0000002"}), frozenset(), source_allowlist=frozenset({"trusted"})), budget)
    assert {"projection_matrix_weight_mismatch", "source_outside_registered_allowlist"} <= set(exc.value.audit.reason)


def test_positive_projection_needs_complete_provenance_and_explicit_scope() -> None:
    nodes, relations, budget, provenance = toy()
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, TypedRelationInputs(relations, provenance.iloc[:0]), budget)
    assert {"missing_explicit_allowed_or_embargo_scope", "positive_matrix_edge_without_provenance"} <= set(exc.value.audit.reason)


def test_registered_node_allowlists_are_enforced_without_remapping() -> None:
    nodes, relations, budget, _ = toy()
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, TypedRelationInputs(relations,
            node_allowlists={"gene": frozenset({"1"})}), budget)
    assert exc.value.audit.reason.tolist() == ["node_outside_registered_allowlist"]


def test_malformed_node_indices_and_provenance_count_keep_structured_audits() -> None:
    nodes, relations, budget, provenance = toy()
    nodes["node_index"] = np.array([0, 1j, 2, 3], dtype=complex)
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, relations, budget)
    assert "invalid_node_index" in set(exc.value.audit.reason)
    nodes, relations, budget, provenance = toy()
    provenance["contributing_disease_count"] = pd.Series([pd.NA], dtype="Int64")
    with pytest.raises(TypedGraphContractError) as exc:
        validate_typed_relations(nodes, TypedRelationInputs(relations, provenance,
            frozenset({"MONDO:0000002"}), frozenset()), budget)
    assert "contributing_disease_count_mismatch" in set(exc.value.audit.reason)
