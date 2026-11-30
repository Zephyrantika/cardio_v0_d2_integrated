"""Trace held-out positive evidence without adding answers to the background."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz
from scipy.sparse.csgraph import connected_components
import yaml

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files
from cardio_mechanism_system.shared_supervision import (
    ancestor_sets, blocked_diseases, evaluation_positive_sets, read_mondo_parents,
)

LOGGER = logging.getLogger(__name__)
MAIN_REASONS = (
    "outside_registered_candidate_universe",
    "no_other_source_disease_gene_assertion",
    "other_assertions_not_qualified_mendelian",
    "other_qualified_donors_without_mapped_phenotypes",
    "other_donors_excluded_original_five_fold_or_query_scope",
    "other_donors_without_reliable_mondo_root_path",
    "other_donors_all_current_query_family_ancestor_embargoed",
    "allowed_donor_projection_zero_weight",
    "positive_projection_without_query_semantic_overlap",
    "positive_projection_and_query_semantic_support",
)


def classify_positive_evidence(row: Mapping[str, Any]) -> str:
    """Assign one accounting reason while keeping all causal flags separately."""
    if not row["in_candidate_universe"]:
        return MAIN_REASONS[0]
    counts = (
        "other_source_donor_diseases", "other_qualified_donor_diseases",
        "other_donors_with_mapped_phenotypes", "other_donors_after_original_scope",
        "other_donors_after_mondo_qualification", "other_allowed_donor_diseases",
    )
    for index, column in enumerate(counts, 1):
        if int(row[column]) == 0:
            return MAIN_REASONS[index]
    if not row["positive_weight_projection"]:
        return MAIN_REASONS[7]
    return MAIN_REASONS[8 if float(row["positive_gene_semantic_score"]) <= 0 else 9]


def weighted_ancestor_profiles(
    diseases: list[str], phenotype_sets: Mapping[str, set[str]],
    hpo_ids: tuple[str, ...], ancestors: Mapping[str, set[str]], ic: np.ndarray,
) -> csr_matrix:
    """Reproduce the frozen IC-weighted unit donor profiles in sparse form."""
    values = np.asarray(ic, float)
    if values.shape != (len(hpo_ids),) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Finite nonnegative IC matching the HPO universe required")
    lookup = {h: i for i, h in enumerate(hpo_ids)}
    rows, columns = [], []
    for index, disease in enumerate(diseases):
        terms = {a for h in phenotype_sets.get(disease, set()) for a in ancestors.get(h, {h}) if a in lookup}
        rows.extend([index] * len(terms))
        columns.extend(lookup[h] for h in sorted(terms))
    matrix = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(diseases), len(hpo_ids)))
    matrix = matrix.multiply(values).tocsr()
    norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    return (diags(np.divide(1., norm, out=np.zeros_like(norm), where=norm > 0)) @ matrix).tocsr()


def undirected_components(matrix: csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Return component IDs and positive-neighbour counts without densifying."""
    graph = csr_matrix(matrix, copy=True)
    if graph.shape[0] != graph.shape[1] or not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("Finite nonnegative square sparse graph required")
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph = (graph + graph.T).tocsr()
    _, labels = connected_components(graph, directed=False)
    return labels, np.diff(graph.indptr)


def summarize_diseases(trace: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """Summarize every disease while preserving mixed missing-evidence causes."""
    rows = []
    for disease, group in trace.groupby("disease_id", sort=True):
        missing = group.loc[~group.positive_weight_projection]
        reasons = sorted(set(missing.main_reason))
        rows.append(dict(disease_id=disease, outer_fold=int(group.outer_fold.iloc[0]),
            positive_pairs=len(group), projected_positive_pairs=int(group.positive_weight_projection.sum()),
            semantic_positive_pairs=int(group.positive_gene_semantic_score.gt(0).sum()),
            full_graph_reachable_positive_pairs=int(group.full_graph_reachable.sum()),
            missing_main_reason=("all_positive_pairs_projected" if missing.empty else
                reasons[0] if len(reasons) == 1 else "mixed_missing_causes"),
            missing_reason_set=reasons,
            query_maximum_allowed_donor_similarity=float(group.query_maximum_allowed_donor_similarity.iloc[0])))
    result = pd.DataFrame(rows).merge(coverage, on=["outer_fold", "disease_id"], validate="one_to_one")
    if not result.projected_positive_pairs.eq(result.after_covered_positive_genes).all():
        raise ValueError("Positive projection trace differs from the frozen actual coverage gate")
    result["coverage_stratum"] = np.select(
        [result.before_any_positive, result.after_any_positive],
        ["previously_supported", "newly_supported"], default="still_unsupported")
    return result


class EvidenceResolutionAudit:
    """Read-only reconstruction of the complete P0 evidence chain."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proc, self.out = [self.root / self.c[k] for k in ("processed", "output")]
        for path in (self.proc, self.out):
            if not path.resolve().is_relative_to(self.root) or path.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("New audit paths must remain inside the workspace outside raw")
        self.baseline = self.root / self.c["baseline_processed"]
        self.baseline_output = self.root / self.c["baseline_output"]
        self.reference = self.root / self.c["reference_processed"]
        self.parent_config = json.loads((self.root / self.c["baseline_config"]).read_text(encoding="utf-8"))
        self.model_config = yaml.safe_load((self.root / self.parent_config["baseline_config"]).read_text(encoding="utf-8"))
        self.graph = self.root / self.model_config["graph_dir"]
        self.shared = self.root / self.parent_config["shared_input"]

    def input_paths(self) -> list[Path]:
        """Register every source actually read, including all per-fold embargoes."""
        paths = [self.config_path, Path(__file__).resolve(),
            self.root / "scripts/run_cardio_evidence_resolution_audit.py",
            self.root / "tests/cardio_system/test_evidence_resolution_audit.py",
            self.root / self.c["plan"], self.root / self.c["protocol"], self.root / self.c["baseline_config"],
            self.root / self.parent_config["baseline_config"],
            self.root / self.parent_config["mondo"], self.root / self.parent_config["hpo_edges"],
            self.baseline_output / "completion_manifest.json",
            self.shared / "shared_genes.parquet", self.shared / "shared_phenotypes.parquet",
            self.root / self.parent_config["benchmark"]["assignments"],
            self.graph / "node_map.parquet",
            self.baseline / "family_assignments.parquet", self.baseline / "label_qualification.parquet",
            self.baseline / "coverage_before_after.parquet", self.baseline / "donor_role_audit.parquet"]
        paths += [self.graph / f"A_{name}.npz" for name in (
            "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway", "hpo_hpo")]
        for outer in range(3):
            folder = self.baseline / f"outer_{outer}/validation_background"
            paths += [folder / name for name in ("allowed_diseases.parquet", "donor_embargo.parquet",
                "donor_query_set.parquet", "train_hpo_ic.parquet", "phenotype_gene_edges.parquet",
                "query_feature_support.parquet")]
            paths.append(self.reference / f"outer_{outer}/validation_background/embargo.parquet")
        for fold in range(5):
            paths += [self.root / f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet",
                self.root / f"data/processed/background_expansion/fold_{fold}/embargo.parquet"]
        paths += [self.root / f"src/cardio_mechanism_system/{name}.py" for name in (
            "shared_supervision", "io", "next_delivery")]
        return sorted(set(paths))

    def freeze(self) -> None:
        """Freeze before source reconstruction; reject changed resumed inputs."""
        self.out.mkdir(parents=True, exist_ok=True)
        self.proc.mkdir(parents=True, exist_ok=True)
        hashes = relative_files(self.root, self.input_paths())
        path = self.out / "input_freeze.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8"))["inputs"] != hashes:
                raise ValueError("Audit prefitting inputs changed")
        else:
            parent = json.loads((self.baseline_output / "completion_manifest.json").read_text(encoding="utf-8"))
            if parent.get("status") != "complete":
                raise ValueError("A completed reference baseline is required")
            for key in ("inputs", "outputs"):
                verify_files(self.root, parent[key])
            write_json(path, dict(inputs=hashes, frozen_before_audit=True, run_id=self.c["run_id"]))

    def save(self, name: str, table: pd.DataFrame) -> Path:
        """Write only the new processed namespace."""
        path = self.proc / (name + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        return path

    def run(self) -> None:
        """Complete the frozen evidence audit and seal its exact artifacts."""
        if (self.out / "completion_manifest.json").exists():
            self.verify()
            return
        started = time.perf_counter()
        self.freeze()
        phenotypes = pd.read_parquet(self.shared / "shared_phenotypes.parquet")
        source = pd.read_parquet(self.shared / "shared_genes.parquet")
        label_audit = pd.read_parquet(self.baseline / "label_qualification.parquet")
        families = pd.read_parquet(self.baseline / "family_assignments.parquet")
        coverage = pd.read_parquet(self.baseline / "coverage_before_after.parquet")
        nodes = pd.read_parquet(self.graph / "node_map.parquet")
        if nodes.node_index.tolist() != list(range(len(nodes))):
            raise ValueError("Canonical contiguous graph node order required")
        gene_global = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index.astype(int).to_dict()
        hpo_global = nodes.loc[nodes.node_type.eq("phenotype")].set_index("node_id").node_index.astype(int).to_dict()
        hpo_ids = tuple(hpo_global)
        hpo_lookup = {h: i for i, h in enumerate(hpo_ids)}
        phenotype_sets = {str(d): set(t.hpo_id.astype(str)) for d, t in phenotypes.groupby("disease_id")}
        source_by_gene = {str(g): t.to_dict("records") for g, t in source.groupby("gene_id")}
        qualified_pairs = set(map(tuple, label_audit.loc[label_audit.included, ["disease_id", "gene_id"]].astype(str).to_numpy()))
        evaluation = evaluation_positive_sets(label_audit)
        parents, obsolete = read_mondo_parents(self.root / self.parent_config["mondo"])
        mondo_ancestors = ancestor_sets(parents, set(source.disease_id) | set(phenotype_sets))
        root_id = self.parent_config["families"]["root"]
        mondo_qualified = {d for d, a in mondo_ancestors.items() if d in parents and d not in obsolete and root_id in a}
        hp_edges = pd.read_parquet(self.root / self.parent_config["hpo_edges"])
        hp_parents: dict[str, set[str]] = defaultdict(set)
        for row in hp_edges.itertuples(index=False):
            hp_parents[str(row.child_hpo_id)].add(str(row.parent_hpo_id))
        hp_ancestors = ancestor_sets(hp_parents, hpo_ids)
        original_allowed = set.intersection(*(set(pd.read_parquet(self.root /
            f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet").disease_id) for fold in range(5)))
        original_forbidden = set.union(*(set(pd.read_parquet(self.root /
            f"data/processed/background_expansion/fold_{fold}/embargo.parquet").disease_id) for fold in range(5)))
        original_forbidden |= set(pd.read_parquet(self.root / self.parent_config["benchmark"]["assignments"]).disease_id)
        reliable_scope = original_allowed - original_forbidden
        relations = {name: load_npz(self.graph / f"A_{name}.npz").tocsr() for name in (
            "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway", "hpo_hpo")}
        shape = (len(nodes), len(nodes))
        if any(a.shape != shape for a in relations.values()):
            raise ValueError("Molecular and HPO graph dimensions differ")
        molecular = sum((relations[name] for name in ("gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")), csr_matrix(shape))
        ppi_labels, ppi_degree = undirected_components(relations["gene_gene"])
        molecule_labels, molecule_degree = undirected_components(molecular)
        self.save("molecular_component_audit", pd.DataFrame(dict(gene_id=list(gene_global),
            node_index=list(gene_global.values()), ppi_component=[int(ppi_labels[i]) for i in gene_global.values()],
            molecular_component=[int(molecule_labels[i]) for i in gene_global.values()],
            ppi_degree=[int(ppi_degree[i]) for i in gene_global.values()],
            molecular_degree=[int(molecule_degree[i]) for i in gene_global.values()])))
        phenotype_audit = phenotypes.copy()
        phenotype_audit["hpo_in_frozen_graph"] = phenotype_audit.hpo_id.isin(hpo_lookup)
        phenotype_audit["duplicate_disease_hpo_record"] = phenotype_audit.duplicated(["disease_id", "hpo_id"], keep=False)
        self.save("phenotype_record_audit", phenotype_audit.loc[~phenotype_audit.hpo_in_frozen_graph | phenotype_audit.duplicate_disease_hpo_record])
        frequency = phenotypes.groupby(["disease_id", "hpo_id"], as_index=False).frequency_weight.max()
        frequency_by_disease = {str(d): t for d, t in frequency.groupby("disease_id")}
        trace_rows, donor_rows, fold_checks = [], [], []
        for outer in range(3):
            folder = self.baseline / f"outer_{outer}/validation_background"
            allowed = set(pd.read_parquet(folder / "allowed_diseases.parquet").disease_id)
            embargo = set(pd.read_parquet(folder / "donor_embargo.parquet").disease_id)
            queries = set(families.loc[families.eligible & families.outer_fold.eq(outer), "disease_id"])
            registered_queries = set(pd.read_parquet(folder / "donor_query_set.parquet").disease_id)
            old_embargo = set(pd.read_parquet(self.reference / f"outer_{outer}/validation_background/embargo.parquet").disease_id)
            recomputed_embargo = old_embargo | blocked_diseases(queries, families, mondo_ancestors)
            if queries != registered_queries or embargo != recomputed_embargo or allowed & embargo or not allowed <= reliable_scope & mondo_qualified:
                raise ValueError("Frozen outer donor scope or full-source closure failed")
            edges = pd.read_parquet(folder / "phenotype_gene_edges.parquet")
            contributors = {str(d) for values in edges.contributing_disease_ids for d in values}
            if not contributors <= allowed:
                raise ValueError("Projection donor outside allowed background")
            projected_genes = set(edges.loc[edges.weight.gt(0), "gene_id"])
            edge_weights = edges.groupby("gene_id").weight.agg(["size", "max", "sum"])
            input_terms = edges.loc[edges.weight.gt(0)].groupby("hpo_id").gene_id.agg(set).to_dict()
            projection = csr_matrix((edges.weight.to_numpy(float), (
                [hpo_global[h] for h in edges.hpo_id], [gene_global[g] for g in edges.gene_id])), shape=shape)
            full_labels, full_degree = undirected_components(molecular + relations["hpo_hpo"] + projection + projection.T)
            ic_table = pd.read_parquet(folder / "train_hpo_ic.parquet").set_index("hpo_id")
            if not ic_table.training_disease_count.eq(len(allowed)).all():
                raise ValueError("IC donor count mismatch")
            ic = ic_table.loc[list(hpo_ids), "ic"].to_numpy(float)
            donor_order = sorted(allowed)
            donor_lookup = {d: i for i, d in enumerate(donor_order)}
            profiles = weighted_ancestor_profiles(donor_order, phenotype_sets, hpo_ids, hp_ancestors, ic)
            support = pd.read_parquet(folder / "query_feature_support.parquet").set_index("disease_id")
            query_checks = []
            for disease in sorted(queries):
                query_profile = weighted_ancestor_profiles([disease], phenotype_sets, hpo_ids, hp_ancestors, ic)
                similarity = np.clip(np.asarray(profiles @ query_profile.toarray().ravel()).ravel(), 0., 1.)
                query_hpo = phenotype_sets[disease]
                direct_seed_genes = set.union(*(input_terms.get(h, set()) for h in query_hpo)) if query_hpo else set()
                ppi_seed_components = {int(ppi_labels[gene_global[g]]) for g in direct_seed_genes}
                molecular_seed_components = {int(molecule_labels[gene_global[g]]) for g in direct_seed_genes}
                full_seed_components = {int(full_labels[hpo_global[h]]) for h in query_hpo if h in hpo_global}
                any_similarity = float(similarity.max()) if len(similarity) else 0.
                disease_positive_rows = []
                for gene in sorted(evaluation[disease], key=int):
                    source_records = source_by_gene.get(gene, [])
                    other = {str(r["disease_id"]) for r in source_records if r["disease_id"] != disease}
                    qualified = {d for d in other if (d, gene) in qualified_pairs}
                    mapped = {d for d in qualified if phenotype_sets.get(d)}
                    scope = mapped & reliable_scope
                    mondo = scope & mondo_qualified
                    permitted = mondo & allowed
                    if mondo - embargo != permitted:
                        raise ValueError("Source donor filtering differs from frozen actual allowed set")
                    positive_donor_scores = {d: float(similarity[donor_lookup[d]]) for d in permitted}
                    best_donor = min(positive_donor_scores, key=lambda d: (-positive_donor_scores[d], d)) if permitted else None
                    semantic = positive_donor_scores[best_donor] if best_donor is not None else 0.
                    index = gene_global.get(gene)
                    base = dict(outer_fold=outer, disease_id=disease, gene_id=gene,
                        in_candidate_universe=index is not None, other_source_donor_diseases=len(other),
                        other_qualified_donor_diseases=len(qualified), other_donors_with_mapped_phenotypes=len(mapped),
                        other_donors_after_original_scope=len(scope), other_donors_after_mondo_qualification=len(mondo),
                        other_allowed_donor_diseases=len(permitted), other_current_embargoed_donors=len(mondo & embargo),
                        positive_weight_projection=gene in projected_genes,
                        positive_gene_semantic_score=semantic, best_allowed_positive_gene_donor=best_donor,
                        query_maximum_allowed_donor_similarity=any_similarity,
                        query_semantically_matching_donors=int((similarity > 0).sum()),
                        ppi_isolated=index is None or int(ppi_degree[index]) == 0,
                        molecular_isolated=index is None or int(molecule_degree[index]) == 0,
                        heterogeneous_isolated=index is None or int(full_degree[index]) == 0,
                        direct_query_projection_seed_genes=len(direct_seed_genes),
                        ppi_reachable_from_direct_query_projection=index is not None and int(ppi_labels[index]) in ppi_seed_components,
                        molecular_reachable_from_direct_query_projection=index is not None and int(molecule_labels[index]) in molecular_seed_components,
                        full_graph_reachable=index is not None and int(full_labels[index]) in full_seed_components,
                        full_graph_reachability_is_topological_upper_bound=True,
                        projection_edge_records=int(edge_weights.loc[gene, "size"]) if gene in edge_weights.index else 0,
                        projection_max_weight=float(edge_weights.loc[gene, "max"]) if gene in edge_weights.index else 0.,
                        projection_total_weight=float(edge_weights.loc[gene, "sum"]) if gene in edge_weights.index else 0.,
                        known_answer_disease_excluded_from_other_donors=True)
                    base["main_reason"] = classify_positive_evidence(base)
                    base["no_other_source_assertion"] = not other
                    base["has_unqualified_other_assertions"] = bool(other - qualified)
                    base["has_other_donors_without_phenotypes"] = bool(qualified - mapped)
                    base["has_other_donors_outside_original_scope"] = bool(mapped - scope)
                    base["has_other_donors_without_reliable_mondo"] = bool(scope - mondo)
                    base["has_current_embargoed_other_donors"] = bool(mondo & embargo)
                    base["allowed_donors_without_positive_projection"] = bool(permitted) and gene not in projected_genes
                    base["semantic_support_without_positive_projection"] = semantic > 0 and gene not in projected_genes
                    if best_donor is not None:
                        product = profiles.getrow(donor_lookup[best_donor]).multiply(query_profile).tocsr()
                        top = sorted(zip(product.indices.tolist(), product.data.tolist(), strict=True), key=lambda x: (-x[1], hpo_ids[x[0]]))
                        base["best_donor_shared_positive_ic_ancestors"] = [hpo_ids[i] for i, v in top if v > 0]
                        base["best_donor_top10_ic_overlap_terms"] = [hpo_ids[i] for i, v in top[:10] if v > 0]
                    else:
                        base["best_donor_shared_positive_ic_ancestors"], base["best_donor_top10_ic_overlap_terms"] = [], []
                    trace_rows.append(base)
                    disease_positive_rows.append(base)
                    for record in source_records:
                        donor = str(record["disease_id"])
                        frequencies = frequency_by_disease.get(donor)
                        frequency_count = int(frequencies.frequency_weight.gt(0).sum()) if frequencies is not None else 0
                        positive_ic_terms = int(sum(h in hpo_lookup and ic[hpo_lookup[h]] > 0 and w > 0
                            for h, w in zip(frequencies.hpo_id, frequencies.frequency_weight, strict=True))) if frequencies is not None else 0
                        donor_rows.append(dict(query_disease_id=disease, positive_gene_id=gene, outer_fold=outer,
                            donor_disease_id=donor, is_query_answer_disease=donor == disease,
                            qualified_pair=(donor, gene) in qualified_pairs, has_mapped_phenotypes=bool(phenotype_sets.get(donor)),
                            original_scope_allowed=donor in reliable_scope, reliable_mondo_root_path=donor in mondo_qualified,
                            current_query_family_ancestor_embargoed=donor in embargo,
                            actually_allowed_background_donor=donor in allowed,
                            positive_frequency_hpo_terms=frequency_count, positive_frequency_and_ic_hpo_terms=positive_ic_terms,
                            actual_allowed_query_similarity=float(similarity[donor_lookup[donor]]) if donor in donor_lookup else None,
                            **{key: record.get(key) for key in ("pretraining_input_row", "original_disease_id", "original_gene_id",
                                "source_database", "source", "source_table", "source_row", "association_type", "mapping_method")}))
                semantic_count = sum(r["positive_gene_semantic_score"] > 0 for r in disease_positive_rows)
                best_score = max(r["positive_gene_semantic_score"] for r in disease_positive_rows)
                if (semantic_count != int(support.loc[disease, "semantic_positive_genes"])
                        or abs(best_score - float(support.loc[disease, "best_positive_semantic_score"])) > 1e-12
                        or sum(r["full_graph_reachable"] for r in disease_positive_rows) < int(support.loc[disease, "c0_positive_genes"])):
                    raise ValueError("Reconstructed positive semantic/reachability support differs from frozen features")
                query_checks.append(dict(disease_id=disease, semantic_positive_genes_exact=True,
                    best_positive_score_within_1e_12=True, topology_contains_numerical_C0_support=True))
            self.save(f"outer_{outer}/query_support_reproduction", pd.DataFrame(query_checks))
            fold_checks.append(dict(outer_fold=outer, queries=len(queries), allowed_donors=len(allowed),
                embargo_diseases=len(embargo), allowed_query_overlap=len(allowed & queries),
                allowed_embargo_overlap=len(allowed & embargo), projection_contributor_outside_allowed=len(contributors - allowed),
                original_scope_or_mondo_violation=len(allowed - (reliable_scope & mondo_qualified)),
                full_source_mondo_closure_verified=True))
            LOGGER.info("positive_evidence_outer_complete fold=%d queries=%d cumulative_positives=%d", outer, len(queries), len(trace_rows))
        trace = pd.DataFrame(trace_rows)
        if trace.duplicated(["disease_id", "gene_id"]).any() or len(trace) != int(coverage.positive_genes.sum()):
            raise ValueError("Full positive denominator or pair uniqueness changed")
        self.save("positive_evidence_trace", trace)
        self.save("donor_evidence_trace", pd.DataFrame(donor_rows))
        disease_summary = summarize_diseases(trace, coverage)
        self.save("disease_evidence_summary", disease_summary)
        gap_summary = trace.groupby(["main_reason", "positive_weight_projection"], dropna=False).agg(
            positive_pairs=("gene_id", "size"), diseases=("disease_id", "nunique"), genes=("gene_id", "nunique")).reset_index()
        self.save("gap_reason_summary", gap_summary)
        disease_reasons = disease_summary.groupby(["coverage_stratum", "missing_main_reason"]).agg(
            diseases=("disease_id", "size"), positive_pairs=("positive_pairs", "sum"),
            full_graph_reachable_positive_pairs=("full_graph_reachable_positive_pairs", "sum")).reset_index()
        self.save("disease_gap_reason_summary", disease_reasons)
        self.save("leakage_reproduction_audit", pd.DataFrame(fold_checks))
        counts = pd.DataFrame([
            dict(transformation="development_positive_accounting", input_records=int(coverage.positive_genes.sum()), output_records=len(trace),
                removed_records=0, unresolved_identifiers=int((~trace.in_candidate_universe).sum())),
            dict(transformation="source_assertion_linkage_expansion", input_records=len(trace), output_records=len(donor_rows), removed_records=0,
                unresolved_identifiers=int(sum(not source_by_gene.get(g) for g in trace.gene_id))),
            dict(transformation="disease_accounting", input_records=len(coverage), output_records=len(disease_summary), removed_records=0, unresolved_identifiers=0),
            dict(transformation="phenotype_profile_pair_deduplication", input_records=len(phenotypes), output_records=len(frequency),
                removed_records=len(phenotypes)-len(frequency), unresolved_identifiers=int((~phenotype_audit.hpo_in_frozen_graph).sum())),
        ])
        self.save("transformation_counts", counts)
        summary = dict(status="complete_diagnostic_audit", positives=len(trace), diseases=len(disease_summary),
            projected_positive_pairs=int(trace.positive_weight_projection.sum()),
            supported_diseases=int(disease_summary.after_any_positive.sum()),
            still_unsupported_diseases=int(disease_summary.coverage_stratum.eq("still_unsupported").sum()),
            outside_candidate_positive_pairs=int((~trace.in_candidate_universe).sum()),
            positive_pairs_without_other_source_donors=int(trace.no_other_source_assertion.sum()),
            semantic_support_without_positive_projection=int(trace.semantic_support_without_positive_projection.sum()),
            full_graph_reachable_positive_pairs=int(trace.full_graph_reachable.sum()),
            default_changed=False, sources_added=0, new_independent_validation=False,
            main_reason_counts={str(k): int(v) for k, v in trace.main_reason.value_counts().items()},
            disease_missing_reason_counts=disease_reasons.to_dict("records"), seconds=time.perf_counter()-started)
        write_json(self.out / "decision.json", summary)
        write_json(self.out / "stage_decisions.json", {"P0": dict(status="complete",
            reason="All held-out positive pairs traced through independent frozen donor scopes without changing training",
            positive_pairs=len(trace), diseases=len(disease_summary),
            still_unsupported_diseases=summary["still_unsupported_diseases"],
            default_changed=False, new_independent_validation=False)})
        lines = ["# P0：逐阳性证据缺口审计", "", "本轮只诊断，不添加测试答案、不改变模型。", "",
            f"完整{len(trace)}对阳性、{len(disease_summary)}疾病；有效投影支持{int(trace.positive_weight_projection.sum())}阳性对，",
            f"对应{int(disease_summary.after_any_positive.sum())}疾病，仍无投影阳性支持{summary['still_unsupported_diseases']}疾病。", "",
            "## 阳性对主因（互斥）", "", "```csv", gap_summary.to_csv(index=False).strip(), "```", "",
            "## 疾病分层主因", "", "```csv", disease_reasons.to_csv(index=False).strip(), "```", "",
            "每条阳性都保留其他源断言、资格、表型、原五折范围、MONDO根路径、当前家族/祖先禁用、正权投影、实际供体语义相似等链条。",
            "donor_evidence_trace保留原始疾病/基因ID、来源表与行号。真实查询自己的答案只作来源诊断，永远不算其他可用供体。", "",
            "“无投影阳性”并非“查询没有相似供体”。query_maximum_allowed_donor_similarity可来自错误基因供体；",
            "这些使用阳性的缺口分层只用于解释和事后分层报告，不能在预测时用作路由条件。", "",
            "PPI/分子可达性指从直接查询投影的起点出发；全异质图可达性另包含自由传播的非输入HPO。",
            "连通可达是拓扑上限，不等于在有限收敛容差下的分数或生物效应。",
            "独立重建的逐查询正例语义支持与旧特征精确复现；完整图可达范围包含所有冻结C0正分阳性。", "",
            "原始家族隔离造成的缺口不能用镜像知识库绕回训练。候选外阳性保留分母与审计；本轮不是新增独立验证。", ""]
        (self.out / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
        self.freeze()
        outputs = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out / "completion_manifest.json", dict(status="complete", run_id=self.c["run_id"],
            created_utc=datetime.now(timezone.utc).isoformat(), inputs=relative_files(self.root, self.input_paths()),
            outputs=relative_files(self.root, outputs), runtime=runtime_versions(), default_changed=False,
            clinical_validation=False, new_independent_validation=False))
        self.verify()

    def verify(self) -> None:
        """Verify all source and result bytes from any working directory."""
        record = json.loads((self.out / "completion_manifest.json").read_text(encoding="utf-8"))
        for group in ("inputs", "outputs"):
            verify_files(self.root, record[group])
        LOGGER.info("evidence_resolution_audit_verified inputs=%d outputs=%d", len(record["inputs"]), len(record["outputs"]))
