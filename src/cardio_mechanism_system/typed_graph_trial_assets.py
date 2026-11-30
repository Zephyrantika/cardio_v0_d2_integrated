"""Read sealed donor scopes and build isolated typed-graph trial assets."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.shared_supervision import evaluation_positive_sets
from phenotype_network_v0.data.fold_builder import (
    _compute_train_ic, build_train_phenotype_gene_edges,
)
from phenotype_network_v0.graph.graph_builder import RELATION_BUDGET_KEYS

LOGGER = logging.getLogger(__name__)
CONTEXTS = ("outer_0", "outer_1", "outer_2", "final")


def projection_matrix(nodes: pd.DataFrame, edges: pd.DataFrame) -> csr_matrix:
    """Require unique canonical endpoints; never silently drop projected edges."""
    if edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Duplicate projection pair")
    hp = nodes.loc[nodes.node_type.eq("phenotype")].set_index("node_id").node_index
    gn = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    rows, cols = edges.hpo_id.astype(str).map(hp), edges.gene_id.astype(str).map(gn)
    values = edges.weight.to_numpy(float)
    if rows.isna().any() or cols.isna().any() or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Unresolved or invalid projection endpoint/weight")
    return csr_matrix((values, (rows.to_numpy(int), cols.to_numpy(int))), shape=(len(nodes), len(nodes)))


def receiving_mass_summary(
    nodes: pd.DataFrame, kernel: csr_matrix, *, background: str, context: str, method: str,
) -> pd.DataFrame:
    """Describe row-wise receiving weights; these are not forward-flow budgets."""
    records = []
    kinds = nodes.node_type.astype(str).to_numpy()
    row_total = np.asarray(kernel.sum(axis=1)).ravel()
    for receiver in ("phenotype", "gene", "pathway"):
        selected = np.flatnonzero(kinds == receiver)
        nonisolated = selected[row_total[selected] > 0]
        for sender in ("phenotype", "gene", "pathway"):
            columns = np.flatnonzero(kinds == sender)
            masses = np.asarray(kernel[selected][:, columns].sum(axis=1)).ravel()
            active = row_total[selected] > 0
            records.append(dict(background=background, context=context, method=method,
                receiver_type=receiver, sender_type=sender, nodes=len(selected),
                nonisolated_nodes=len(nonisolated), mean_mass_all=float(masses.mean()) if len(masses) else 0.,
                mean_mass_nonisolated=float(masses[active].mean()) if active.any() else 0.,
                scope="row_receiving_weights_not_forward_probability_flow"))
    return pd.DataFrame(records)


@dataclass(frozen=True)
class TrialContext:
    """One fold-specific projection plus unchanged molecular layers."""
    name: str
    background: str
    relations: dict[str, csr_matrix]
    projection: pd.DataFrame
    allowed: set[str]
    embargo: set[str]
    input_paths: list[Path]
    paths: list[Path]


class TrialAssets:
    """Assemble only the fixed assets needed for the finite four-arm trial."""

    def __init__(self, root: Path, config: Mapping[str, Any], *, read_only: bool = False) -> None:
        import json

        self.root, self.c, self.read_only = root.resolve(), dict(config), read_only
        self.proc, self.graph_out = [self.root / self.c[k] for k in ("processed", "graph_output")]
        for folder in (self.proc, self.graph_out):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("Trial output must be inside repository and outside raw")
            if not read_only:
                folder.mkdir(parents=True, exist_ok=True)
        self.graph_config = json.loads((self.root / self.c["graph_config"]).read_text(encoding="utf-8"))
        self.budget = self.graph_config["relation_budget"]
        self.nodes = pd.read_parquet(self.root / self.graph_config["assets"]["nodes"])
        if self.nodes.node_index.tolist() != list(range(len(self.nodes))):
            raise ValueError("Noncanonical node order")
        self.candidates = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_id"].astype(str).to_numpy()
        self.gene_indices = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        self.hpo_node_lookup = self.nodes.loc[self.nodes.node_type.eq("phenotype")].set_index("node_id").node_index.to_dict()
        self.hpo_ids = tuple(self.hpo_node_lookup)
        self.base_relations = {r: load_npz(self.root / self.graph_config["assets"][r]).tocsr()
                               for r in RELATION_BUDGET_KEYS if r not in {"hpo_gene", "gene_hpo"}}
        self.d0, self.d1 = [self.root / self.c[k] for k in ("d0_root", "d1_root")]
        self.families_all = pd.read_parquet(self.d0 / "family_assignments.parquet")
        self.families = self.families_all.loc[self.families_all.eligible].copy()
        self.phenotypes = pd.read_parquet(self.root / self.c["shared_phenotypes"])
        self.query_sets = self._sets(self.phenotypes, "hpo_id")
        self.positives = evaluation_positive_sets(pd.read_parquet(self.d0 / "label_qualification.parquet"))
        self.benchmark_assignments = pd.read_parquet(self.root / self.c["benchmark_assignments"])
        self.benchmark_candidates = pd.read_parquet(self.root / self.c["benchmark_candidates"]).gene_id.astype(str).to_numpy()
        benchmark_ids = set(self.benchmark_assignments.disease_id.astype(str))
        self.benchmark_phenotypes = pd.read_parquet(self.root / self.c["benchmark_phenotypes"])
        self.benchmark_genes = pd.read_parquet(self.root / self.c["benchmark_genes"])
        self.benchmark_query_sets = self._sets(self.benchmark_phenotypes.loc[self.benchmark_phenotypes.disease_id.isin(benchmark_ids)], "hpo_id")
        self.benchmark_positives = self._sets(self.benchmark_genes.loc[self.benchmark_genes.disease_id.isin(benchmark_ids)], "gene_id")
        coverage = pd.read_parquet(self.d0 / "coverage_before_after.parquet")
        self.strata = coverage[["disease_id"]].copy()
        self.strata["stratum"] = np.where(coverage.before_any_positive, "previously_supported_288",
            np.where(coverage.after_any_positive, "newly_supported_396", "unsupported_1649"))
        if not read_only:
            self._audit_queries()

    @staticmethod
    def _sets(table: pd.DataFrame, field: str) -> dict[str, set[str]]:
        return {str(d): set(t[field].astype(str)) for d, t in table.groupby("disease_id")}

    def queries(self, context: str) -> list[str]:
        """Use the original registered outer fold or retrospective disease IDs."""
        if context == "final":
            return sorted(self.benchmark_assignments.disease_id.astype(str))
        if context not in CONTEXTS:
            raise ValueError("Unregistered context")
        return sorted(self.families.loc[self.families.outer_fold.eq(int(context[-1])), "disease_id"].astype(str))

    def seeds(self, queries: list[str], context: str) -> np.ndarray:
        """Equal positive HPO input; solver performs per-query normalization."""
        query_sets = self.benchmark_query_sets if context == "final" else self.query_sets
        result = np.zeros((len(self.nodes), len(queries)))
        for column, disease in enumerate(queries):
            indices = [self.hpo_node_lookup[h] for h in sorted(query_sets[disease]) if h in self.hpo_node_lookup]
            if not indices:
                raise ValueError("Query has no canonical graph HPO: " + disease)
            result[indices, column] = 1.
        return result

    def _audit_queries(self) -> None:
        rows = []
        for scope, queries, sets in (("development", sorted(self.families.disease_id), self.query_sets),
                                    ("retrospective", self.queries("final"), self.benchmark_query_sets)):
            for disease in queries:
                for hpo in sorted(sets[disease]):
                    included = hpo in self.hpo_node_lookup
                    rows.append(dict(scope=scope, disease_id=disease, hpo_id=hpo, included=included,
                        reason="accepted" if included else "outside_frozen_graph_hpo_universe"))
        table = pd.DataFrame(rows)
        table.to_parquet(self.proc / "query_input_audit.parquet", index=False)
        write_json(self.proc / "query_input_counts.json", dict(input_count=len(table), output_count=int(table.included.sum()),
            removed_records=int((~table.included).sum()), unresolved_identifiers=int((~table.included).sum()),
            development_queries=len(self.families), retrospective_queries=len(self.benchmark_assignments),
            benchmark_input_phenotypes=len(self.benchmark_phenotypes),
            benchmark_unique_phenotype_pairs=sum(len(v) for v in self.benchmark_query_sets.values()),
            benchmark_unique_positive_pairs=sum(len(v) for v in self.benchmark_positives.values()),
            benchmark_selected_phenotypes=int(self.benchmark_phenotypes.disease_id.isin(set(self.queries("final"))).sum()),
            benchmark_unselected_phenotypes=int((~self.benchmark_phenotypes.disease_id.isin(set(self.queries("final")))).sum()),
            benchmark_input_gene_assertions=len(self.benchmark_genes),
            benchmark_selected_gene_assertions=int(self.benchmark_genes.disease_id.isin(set(self.queries("final"))).sum())))

    def input_paths(self) -> list[Path]:
        """List all original assets; historical score receipts are included."""
        paths = [self.root / self.c[k] for k in ("graph_config", "shared_phenotypes", "benchmark_assignments",
            "benchmark_candidates", "benchmark_phenotypes", "benchmark_genes", "hpo_edges")]
        paths += [self.root / self.graph_config["assets"][k] for k in ("nodes", *self.base_relations)]
        paths += [self.d0 / p for p in ("family_assignments.parquet", "coverage_before_after.parquet",
            "label_qualification.parquet", "qualified_positive_pairs.parquet", "per_disease_metrics.parquet", "retrospective_metrics.parquet")]
        paths += [self.d1 / p for p in ("background_phenotypes.parquet", "qualified_background_genes.parquet",
            "qualified_donor_universe.parquet", "all_source_mondo_closure.parquet",
            "source_evaluation/final_allowed_diseases.parquet", "source_evaluation/per_disease_metrics.parquet")]
        for context in CONTEXTS:
            old = self.d0 / self.reference_context(context)
            paths += [old / p for p in ("allowed_diseases.parquet", "donor_embargo.parquet", "train_hpo_ic.parquet", "phenotype_gene_edges.parquet")]
            if context != "final":
                paths += [self.d1 / context / p for p in ("allowed_diseases.parquet", "embargo.parquet", "train_hpo_ic.parquet", "phenotype_gene_edges.parquet")]
            cache = self.root / self.c["score_reference_root"] / self.reference_context(context)
            paths += [p for p in cache.iterdir() if p.suffix in {".npz", ".json"}]
        paths += [self.root / p for p in self.c.get("original_embargo_paths", [])]
        return sorted(set(paths))

    @staticmethod
    def reference_context(context: str) -> str:
        return "final_shared_background" if context == "final" else context + "/validation_background"

    def build(self, background: str, context: str) -> TrialContext:
        """Validate inherited scope and persist a new, auditable projection."""
        from cardio_mechanism_system.typed_graph_contract import (
            TypedGraphContractError, TypedRelationInputs, validate_typed_relations,
        )

        if self.read_only:
            raise ValueError("Read-only trial assets cannot construct outputs")
        if background not in {"D0", "D1"} or context not in CONTEXTS:
            raise ValueError("Unregistered background/context")
        folder, graph_folder = self.proc / background / context, self.graph_out / background / context
        for target in (folder, graph_folder):
            target.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        if background == "D0":
            parent = self.d0 / self.reference_context(context)
            allowed_path, embargo_path = parent / "allowed_diseases.parquet", parent / "donor_embargo.parquet"
            projection_path, ic_path = parent / "phenotype_gene_edges.parquet", parent / "train_hpo_ic.parquet"
            edges, ic = pd.read_parquet(projection_path), pd.read_parquet(ic_path)
            genes_path = self.d0 / "qualified_positive_pairs.parquet"
            phenotype = self.phenotypes
            source_paths = [self.root / self.c["shared_phenotypes"]]
        else:
            genes_path = self.d1 / "qualified_background_genes.parquet"
            phenotype_path = self.d1 / "background_phenotypes.parquet"
            phenotype = pd.read_parquet(phenotype_path)
            source_paths = [phenotype_path]
            parent = self.d1 / context
            allowed_path = self.d1 / "source_evaluation/final_allowed_diseases.parquet" if context == "final" else parent / "allowed_diseases.parquet"
            embargo_path = None if context == "final" else parent / "embargo.parquet"
            if context != "final":
                projection_path, ic_path = parent / "phenotype_gene_edges.parquet", parent / "train_hpo_ic.parquet"
                edges, ic = pd.read_parquet(projection_path), pd.read_parquet(ic_path)
            else:
                projection_path = ic_path = None
        allowed = set(pd.read_parquet(allowed_path).disease_id.astype(str))
        genes = pd.read_parquet(genes_path)
        if embargo_path is None:
            embargo = set(self.queries("final"))
            for name in self.c["original_embargo_paths"]:
                embargo.update(pd.read_parquet(self.root / name).disease_id.astype(str))
                source_paths.append(self.root / name)
            # The qualified universe is already restricted to the common five-fold background.
            source_paths += [self.d1 / "qualified_donor_universe.parquet"]
            universe = set(pd.read_parquet(source_paths[-1]).disease_id.astype(str))
            if allowed != universe:
                raise ValueError("D1 final donor scope differs from sealed qualified universe")
        else:
            embargo = set(pd.read_parquet(embargo_path).disease_id.astype(str))
            source_paths.append(embargo_path)
        queries = set(self.queries(context))
        if allowed & (embargo | queries):
            raise ValueError("Held-out disease or family entered donor background")
        if background == "D1" and context == "final":
            parents: dict[str, set[str]] = defaultdict(set)
            for row in pd.read_parquet(self.root / self.c["hpo_edges"]).itertuples(index=False):
                parents[str(row.child_hpo_id)].add(str(row.parent_hpo_id))
            ic = _compute_train_ic(allowed, self._sets(phenotype, "hpo_id"), self.hpo_ids, parents)
            edges = build_train_phenotype_gene_edges(allowed, phenotype, genes, ic, .99)
            source_paths.append(self.root / self.c["hpo_edges"])
        else:
            source_paths += [projection_path, ic_path]
        source_paths += [genes_path, allowed_path]
        # Canonical endpoint errors are written before failure, not discarded by matrix assembly.
        rejected = edges.loc[~edges.hpo_id.isin(self.hpo_node_lookup) | ~edges.gene_id.isin(set(self.candidates))].copy()
        rejected.to_parquet(folder / "projection_endpoint_rejections.parquet", index=False)
        if not rejected.empty:
            raise ValueError("Projection contains unresolved graph identifiers; see audit")
        matrix = projection_matrix(self.nodes, edges)
        relations = {**self.base_relations, "hpo_gene": matrix, "gene_hpo": matrix.T.tocsr()}
        try:
            summary, audit = validate_typed_relations(self.nodes,
                TypedRelationInputs(matrices=relations, projection_provenance=edges,
                    allowed_diseases=frozenset(allowed), embargo_diseases=frozenset(embargo | queries)), self.budget)
        except TypedGraphContractError as exc:
            exc.summary.to_parquet(folder / "relation_contract_summary.parquet", index=False)
            exc.audit.to_parquet(folder / "relation_contract_rejections.parquet", index=False)
            raise
        outputs = {"allowed_diseases": pd.DataFrame({"disease_id": sorted(allowed)}),
            "embargo": pd.DataFrame({"disease_id": sorted(embargo)}), "train_hpo_ic": ic,
            "phenotype_gene_edges": edges, "relation_contract_summary": summary,
            "relation_contract_rejections": audit,
            "allowed_source_assertions": genes.loc[genes.disease_id.isin(allowed)].copy()}
        for name, table in outputs.items():
            path = folder / (name + ".parquet")
            table.to_parquet(path, index=False)
            paths.append(path)
        paths.append(folder / "projection_endpoint_rejections.parquet")
        for name in ("hpo_gene", "gene_hpo"):
            path = graph_folder / ("A_" + name + ".npz")
            save_npz(path, relations[name])
            paths.append(path)
        contributors = {str(d) for donors in edges.contributing_disease_ids for d in donors}
        report = dict(background=background, context=context, donor_diseases=len(allowed),
            input_count=len(edges), output_count=int(matrix.nnz), removed_records=len(edges)-int(matrix.nnz),
            unresolved_identifiers=len(rejected), leaked_contributors=len(contributors-allowed),
            query_overlap=len(queries & allowed), embargo_overlap=len(embargo & allowed),
            input_source_assertions=len(genes), allowed_source_assertions=int(genes.disease_id.isin(allowed).sum()),
            excluded_source_assertions=int((~genes.disease_id.isin(allowed)).sum()),
            source_classes_requalified=False, final_projection_rebuilt=background == "D1" and context == "final",
            matrix_nodes=len(self.nodes), node_counts={str(k): int(v) for k, v in self.nodes.node_type.value_counts().items()})
        write_json(folder / "construction_audit.json", report)
        paths.append(folder / "construction_audit.json")
        LOGGER.info("typed_trial_assets background=%s context=%s donors=%d edges=%d", background, context, len(allowed), len(edges))
        return TrialContext(context, background, relations, edges, allowed, embargo, source_paths, paths)
