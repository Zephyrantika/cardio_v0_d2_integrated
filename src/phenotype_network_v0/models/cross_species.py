"""Sparse phenotype hierarchy and fold-local, nontrivial Resnik matching."""

from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology


class CrossSpeciesIndex:
    """Condense named equivalence cycles, then cache only requested ancestors."""

    def __init__(self, ontology: PhenotypeOntology) -> None:
        self.nodes = ontology.nodes.term_id.tolist()
        ids = {key: index for index, key in enumerate(self.nodes)}
        pairs: set[tuple[int, int]] = set()
        for row in ontology.edges.itertuples(index=False):
            pairs.add((ids[row.child_id], ids[row.parent_id]))
            if row.relation == "equivalent_to":
                pairs.add((ids[row.parent_id], ids[row.child_id]))
        ordered = sorted(pairs)
        rows = [pair[0] for pair in ordered]
        cols = [pair[1] for pair in ordered]
        matrix = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                            shape=(len(ids), len(ids))).tocsr()
        count, labels = connected_components(matrix, directed=True, connection="strong")
        groups: dict[int, list[str]] = defaultdict(list)
        for key, label in zip(self.nodes, labels, strict=True):
            groups[int(label)].append(key)
        self.representative = {
            label: min(terms, key=lambda term: (not term.startswith("UPHENO:"), term))
            for label, terms in groups.items()
        }
        self.component = {key: int(label) for key, label in zip(self.nodes, labels, strict=True)}
        self.parents: dict[int, set[int]] = {label: set() for label in groups}
        self.witness: dict[tuple[int, int], tuple[str, str, int, str]] = {}
        for row in ontology.edges.itertuples(index=False):
            left, right = self.component[row.child_id], self.component[row.parent_id]
            if left != right:
                self.parents[left].add(right)
                self.witness.setdefault((left, right), (
                    row.child_id, row.parent_id, int(row.source_row), row.relation,
                ))
        self.neutral = {self.component[key] for key in self.nodes if key.startswith("UPHENO:")}
        self._ancestors: dict[int, frozenset[int]] = {}
        self.qc: dict[str, Any] = {
            "nodes": len(ids), "sparse_directed_edges": len(pairs), "components": int(count),
            "multi_node_components": sum(len(terms) > 1 for terms in groups.values()),
            "neutral_components": len(self.neutral), "direction": "child_to_parent_only",
        }

    def ancestors(self, term: str) -> frozenset[int]:
        """Return self plus named ancestors; unknown terms have no invented match."""
        if term not in self.component:
            return frozenset()
        start = self.component[term]
        if start not in self._ancestors:
            seen: set[int] = set()
            stack = [start]
            while stack:
                node = stack.pop()
                if node not in seen:
                    seen.add(node)
                    if node in self._ancestors:
                        seen.update(self._ancestors[node])
                    else:
                        stack.extend(self.parents[node] - seen)
            self._ancestors[start] = frozenset(seen)
        return self._ancestors[start]

    def information_content(
        self, training_profiles: pd.DataFrame, *, minimum_diseases: int = 2,
        maximum_prevalence: float = 1.0,
    ) -> pd.DataFrame:
        """Estimate neutral-ancestor IC from training diseases only, never labels."""
        if (not {"disease_id", "hpo_id"} <= set(training_profiles) or minimum_diseases < 1
                or not 0 < maximum_prevalence <= 1):
            raise ValueError("Invalid training IC input")
        count: dict[int, int] = defaultdict(int)
        total = int(training_profiles.disease_id.nunique())
        for _, group in training_profiles.groupby("disease_id", sort=True):
            seen: set[int] = set()
            for term in set(group.hpo_id):
                seen.update(self.ancestors(term) & self.neutral)
            for component in seen:
                count[component] += 1
        records = [{
            "component": component, "ancestor_id": self.representative[component],
            "training_disease_count": value, "training_diseases": total,
            "ic": -math.log(value / total),
            "eligible": minimum_diseases <= value < total and value / total <= maximum_prevalence,
        } for component, value in sorted(count.items())] if total else []
        return pd.DataFrame(records, columns=[
            "component", "ancestor_id", "training_disease_count", "training_diseases", "ic", "eligible",
        ])

    def match(self, query_hpo: list[str], mouse_mp: list[str], ic: pd.DataFrame) -> pd.DataFrame:
        """Emit all positive-IC HPO/MP pairs, not an arbitrary top-K truncation."""
        eligible = ic.loc[ic.eligible & ic.ic.gt(0)]
        values = eligible.set_index("component").ic.to_dict()
        inverted: dict[int, list[str]] = defaultdict(list)
        for mp in sorted(set(mouse_mp)):
            for component in self.ancestors(mp) & values.keys():
                inverted[component].append(mp)
        rows = []
        for hpo in sorted(set(query_hpo)):
            best: dict[str, tuple[float, str, int]] = {}
            for component in sorted(self.ancestors(hpo) & values.keys()):
                score, ancestor = values[component], self.representative[component]
                for mp in inverted.get(component, []):
                    previous = best.get(mp)
                    if previous is None or score > previous[0] or (score == previous[0] and ancestor < previous[1]):
                        best[mp] = (score, ancestor, component)
            rows.extend({
                "hpo_id": hpo, "mp_id": mp, "resnik_ic": score,
                "common_ancestor_id": ancestor, "component": component,
                "match_type": "cross_species_semantic_not_human_exact",
            } for mp, (score, ancestor, component) in sorted(best.items()))
        return pd.DataFrame(rows, columns=[
            "hpo_id", "mp_id", "resnik_ic", "common_ancestor_id", "component", "match_type",
        ])

    def path(self, term: str, ancestor: str) -> list[str]:
        """Return a deterministic condensed path; full term axioms remain on disk."""
        if term not in self.component or ancestor not in self.component:
            return []
        start, target = self.component[term], self.component[ancestor]
        queue = deque([start])
        predecessor: dict[int, int | None] = {start: None}
        while queue:
            current = queue.popleft()
            if current == target:
                sequence = [current]
                while predecessor[sequence[-1]] is not None:
                    sequence.append(predecessor[sequence[-1]])
                return [self.representative[value] for value in reversed(sequence)]
            for parent in sorted(self.parents[current], key=self.representative.get):
                if parent not in predecessor:
                    predecessor[parent] = current
                    queue.append(parent)
        return []
