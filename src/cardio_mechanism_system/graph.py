"""Verified read-only reuse of fold-specific heterogeneous graphs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from phenotype_network_v0.graph.graph_builder import build_heterogeneous_graph
from cardio_mechanism_system.io import audit_frame, file_hash


@dataclass(frozen=True)
class FoldGraph:
    """A graph with verified train-only edge lineage and input checksums."""

    node_map: pd.DataFrame
    relations: dict[str, csr_matrix]
    hpo_ic: pd.DataFrame
    train: frozenset[str]
    validation: frozenset[str]
    test: frozenset[str]
    manifest: dict[str, Any]
    audit: pd.DataFrame
    qc: dict[str, Any]


def matrix_hash(matrix: csr_matrix) -> str:
    """Use V0's canonical CSR hash representation."""
    matrix = matrix.tocsr()
    digest = hashlib.sha256()
    for array, dtype in (
        (np.asarray(matrix.shape), np.int64), (matrix.indptr, np.int64),
        (matrix.indices, np.int64), (matrix.data, np.float64),
    ):
        digest.update(np.asarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def load_fold_graph(
    paths: dict[str, Path], fold: int, budget: dict[str, dict[str, float]],
    disease_id: str | None,
) -> FoldGraph:
    """Rebuild a new graph from verified inputs, never trust a stale old graph."""
    folder = paths["folds"] / f"fold_{fold}"
    hashes = {}

    def remember(path: Path) -> Path:
        hashes[path.relative_to(paths["data_root"]).as_posix()] = file_hash(path)
        return path

    splits = []
    for filename in ("train_diseases.txt", "val_diseases.txt", "test_diseases.txt"):
        lines = remember(folder / filename).read_text(encoding="utf-8").splitlines()
        if len(lines) != len(set(lines)) or any(not line.strip() for line in lines):
            raise ValueError("Duplicate/empty split identifiers")
        splits.append(frozenset(lines))
    train, validation, test = splits
    if train & validation or train & test or validation & test:
        raise ValueError("Training, validation and test diseases overlap")
    if disease_id in train:
        raise ValueError("Query disease is in this graph's training split; select its held-out fold")
    leakage = json.loads(remember(folder / "leakage_report.json").read_text(encoding="utf-8"))
    required_checks = {
        "disease_sets_disjoint", "family_sets_disjoint", "hpo_gene_edges_train_only",
        "no_test_contributors", "no_validation_contributors", "no_direct_answer_edges",
    }
    if any(leakage.get("checks", {}).get(key) is not True for key in required_checks):
        raise ValueError("Missing or failed fold leakage checks")
    assignments = pd.read_parquet(remember(paths["folds"] / "disease_fold_assignments.parquet"))
    if assignments.disease_id.duplicated().any():
        raise ValueError("Disease assignment duplicates")
    if set(assignments.disease_id.astype(str)) != set(train | validation | test):
        raise ValueError("Split files do not cover exactly the assigned diseases")
    families = [
        set(assignments.loc[assignments.disease_id.isin(split), "disease_family_id"])
        for split in splits
    ]
    if families[0] & families[1] or families[0] & families[2] or families[1] & families[2]:
        raise ValueError("Disease families cross splits")
    if set(assignments.loc[assignments.fold.eq(fold), "disease_id"]) != set(test):
        raise ValueError("Test split does not match fold assignment")
    candidates = pd.read_parquet(remember(folder / "candidate_gene_universe.parquet"))
    candidate_ids = candidates.gene_id.astype(str)
    if candidate_ids.duplicated().any() or any(not g.isdecimal() or int(g) < 1 for g in candidate_ids):
        raise ValueError("Invalid candidate universe")
    edges = pd.read_parquet(remember(folder / "phenotype_gene_edges.parquet"))
    if edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Duplicate phenotype-gene source edges; rebuild audited fold artifacts")
    if "contributing_disease_ids" not in edges:
        raise ValueError("Missing train-only edge lineage")
    for contributors in edges.contributing_disease_ids:
        if not len(contributors) or not set(map(str, contributors)) <= train:
            raise ValueError("Label leakage: non-training edge contributor")
    tables = {}
    for key, filename in {
        "hpo_nodes": "hpo_nodes.parquet", "hpo_edges": "hpo_edges.parquet",
        "string_edges": "string_gene_edges_700.parquet", "pathways": "reactome_pathways.parquet",
        "reactome_gene_pathway": "reactome_gene_pathway.parquet",
        "pathway_hierarchy": "reactome_pathway_hierarchy.parquet",
    }.items():
        tables[key] = pd.read_parquet(remember(paths["processed"] / filename))
    hpo_ids = set(tables["hpo_nodes"].hpo_id.astype(str))
    genes = set(candidate_ids)
    pathway_ids = set(
        tables["pathways"].loc[tables["pathways"].included_in_primary_graph, "pathway_id"].astype(str)
    )
    audit, transformations = [], []

    def filter_table(
        frame: pd.DataFrame, name: str, keys: list[str], universes: list[set[str]],
    ) -> pd.DataFrame:
        if not np.isfinite(frame.get("weight", pd.Series(1.0, index=frame.index))).all():
            raise ValueError(f"Nonfinite graph weights: {name}")
        if "weight" in frame and (frame.weight < 0).any():
            raise ValueError(f"Negative graph weights: {name}")
        good = np.ones(len(frame), dtype=bool)
        for key, universe in zip(keys, universes, strict=True):
            good &= frame[key].astype(str).isin(universe).to_numpy()
        for row in frame.loc[~good].itertuples(index=False):
            original = "|".join(str(getattr(row, key)) for key in keys)
            audit.append(dict(field=name, original_id=original, resolved_id="", reason="outside_graph_universe"))
        selected = frame.loc[good].copy()
        duplicated = selected.duplicated(keys, keep=False)
        for row in selected.loc[duplicated].itertuples(index=False):
            audit.append(dict(field=name, original_id="|".join(str(getattr(row, key)) for key in keys),
                              resolved_id="", reason="duplicate_edge_max_weight"))
        if "weight" in selected:
            selected = selected.sort_values("weight", ascending=False, kind="stable")
        selected = selected.drop_duplicates(keys).sort_values(keys, kind="stable")
        transformations.append({
            "name": name, "input_count": len(frame), "output_count": len(selected),
            "removed_count": len(frame) - len(selected), "unresolved_identifiers": int((~good).sum()),
        })
        return selected

    clean_edges = filter_table(edges, "hpo_gene", ["hpo_id", "gene_id"], [hpo_ids, genes])
    tables["hpo_edges"] = filter_table(tables["hpo_edges"], "hpo_hpo", ["child_hpo_id", "parent_hpo_id"], [hpo_ids, hpo_ids])
    tables["string_edges"] = filter_table(tables["string_edges"], "gene_gene", ["gene_a", "gene_b"], [genes, genes])
    tables["reactome_gene_pathway"] = filter_table(
        tables["reactome_gene_pathway"], "gene_pathway", ["gene_id", "pathway_id"], [genes, pathway_ids],
    )
    tables["pathway_hierarchy"] = filter_table(
        tables["pathway_hierarchy"], "pathway_pathway", ["parent_pathway_id", "child_pathway_id"],
        [pathway_ids, pathway_ids],
    )
    result = build_heterogeneous_graph(
        **tables, candidates=candidates, hpo_gene_edges=clean_edges, relation_budget=budget,
    )
    node_map, relations, qc = result.node_map, result.relations, result.qc
    size = len(node_map)
    ic = pd.read_parquet(remember(folder / "train_hpo_ic.parquet"))
    manifest = {
        "fold": fold, "input_sha256": hashes, "graph_sources": ["HPO", "STRING", "Reactome"],
        "train_diseases": len(train), "validation_diseases": len(validation), "test_diseases": len(test),
        "node_count": size, "candidate_count": len(candidates), "train_edge_count": len(clean_edges),
        "leakage_checks_passed": True, "external_evidence_used_in_graph": False,
        "graph_mode": "rebuild_from_verified_current_inputs",
        "transformation_counts": transformations,
        "transition_sha256": qc["transition_sha256"],
    }
    return FoldGraph(node_map, relations, ic, train, validation, test, manifest, audit_frame(audit), qc)
