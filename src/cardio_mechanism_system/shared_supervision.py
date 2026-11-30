"""Small, family-isolated phenotype-to-gene supervision on shared diseases.

All gene labels are disease knowledge, not cell-function labels. Unlabelled
comparison genes are sampled ranking references, never confirmed negatives.
The constant molecular background is reused; HPO-gene projections and IC are
rebuilt for every outer and cross-fitting background.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz
from scipy.special import expit
import yaml

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from phenotype_network_v0.data.fold_builder import (
    _compute_train_ic, build_train_phenotype_gene_edges,
)

LOGGER = logging.getLogger(__name__)
FEATURES = (
    "semantic_max", "semantic_top5_mean", "semantic_weighted_sum",
    "ancestor_profile_cosine", "direct_query_fraction", "direct_ic_fraction",
    "degree_corrected_support", "C0_normalized",
)


def ancestor_sets(parents: dict[str, set[str]], terms: Iterable[str]) -> dict[str, set[str]]:
    """Return exact transitive closure with cycle-safe traversal."""
    result: dict[str, set[str]] = {}
    for term in sorted(set(terms)):
        found, pending = {term}, [term]
        while pending:
            for parent in parents.get(pending.pop(), ()):
                if parent not in found:
                    found.add(parent)
                    pending.append(parent)
        result[term] = found
    return result


def read_mondo_parents(path: Path) -> tuple[dict[str, set[str]], set[str]]:
    """Read explicit is_a edges and obsolete flags from the frozen OBO.

    Canonical IDs have already been uniquely mapped in the source tables.
    Names/xrefs are not used to invent equivalent disease labels.
    """
    parents: dict[str, set[str]] = {}
    obsolete: set[str] = set()
    current: str | None = None
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if line.startswith("["):
                current = None
            elif line.startswith("id: MONDO:"):
                current = line[4:].strip()
                parents.setdefault(current, set())
            elif current and line.startswith("is_a: "):
                parent = line[6:].split()[0]
                if parent.startswith("MONDO:"):
                    parents[current].add(parent)
            elif current and line == "is_obsolete: true":
                obsolete.add(current)
    return parents, obsolete


def qualify_gene_labels(genes: pd.DataFrame, candidates: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Qualify only explicit MENDELIAN source assertions for main supervision."""
    required = {"disease_id", "gene_id", "association_type"}
    if not required <= set(genes):
        raise ValueError("Gene labels lack required provenance/association fields")
    audit = genes.copy().reset_index(drop=True)
    audit.insert(0, "qualification_input_row", range(len(audit)))
    audit["disease_id"] = audit.disease_id.astype(str)
    audit["gene_id"] = audit.gene_id.astype(str)
    malformed = ~audit.disease_id.str.fullmatch(r"MONDO:\d{7}") | ~audit.gene_id.str.fullmatch(r"[1-9]\d*")
    audit["decision"] = "unsupported_association_type_not_main_supervision"
    audit.loc[audit.association_type.eq("MENDELIAN"), "decision"] = "qualified_mendelian_disease_positive"
    audit.loc[~audit.gene_id.isin(candidates), "decision"] = "outside_registered_candidate_universe"
    audit.loc[malformed, "decision"] = "malformed_canonical_identifier"
    audit["included"] = audit.decision.eq("qualified_mendelian_disease_positive")
    qualified = audit.loc[audit.included].drop_duplicates(["disease_id", "gene_id"]).copy()
    qualified["assertion_rows"] = [int(((audit.disease_id == d) & (audit.gene_id == g) & audit.included).sum())
                                     for d, g in zip(qualified.disease_id, qualified.gene_id, strict=True)]
    return qualified.reset_index(drop=True), audit


def evaluation_positive_sets(audit: pd.DataFrame) -> dict[str, set[str]]:
    """Keep valid candidate-outside MENDELIAN positives in evaluation denominators."""
    valid = audit.association_type.eq("MENDELIAN") & audit.disease_id.str.fullmatch(r"MONDO:\d{7}") & audit.gene_id.str.fullmatch(r"[1-9]\d*")
    return {str(d): set(t.gene_id.astype(str)) for d, t in audit.loc[valid].groupby("disease_id")}


def assign_shared_families(
    diseases: set[str], parents: dict[str, set[str]], *, root: str,
    anchor_depth: int, seed: int, folds: int = 3,
    maximum_anchor_diseases: int | None = None,
    universe_diseases: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, set[str]], dict[str, Any]]:
    """Union every same-depth specific anchor, never arbitrary broad ancestors.

    Multiple inheritance is handled by unioning all eligible anchors, so two
    diseases sharing any registered anchor cannot enter different folds.
    Short/root-level diseases remain audited and ineligible.
    """
    if folds < 3 or anchor_depth < 2 or seed < 0 or root not in parents:
        raise ValueError("Invalid shared family configuration")
    children: dict[str, set[str]] = defaultdict(set)
    for child, values in parents.items():
        for parent in values:
            children[parent].add(child)
    depths = {root: 0}
    pending = deque([root])
    while pending:
        value = pending.popleft()
        for child in sorted(children.get(value, ())):
            if child not in depths:
                depths[child] = depths[value] + 1
                pending.append(child)
    ancestors = ancestor_sets(parents, diseases | (universe_diseases or set()))
    if maximum_anchor_diseases is None:
        registered = {d for d, depth in depths.items() if depth == anchor_depth}
    else:
        if maximum_anchor_diseases < 1:
            raise ValueError("Positive specific-anchor disease limit required")
        counts: dict[str, int] = defaultdict(int)
        for disease in sorted(universe_diseases or diseases):
            for ancestor in ancestors[disease]:
                counts[ancestor] += 1
        specific = {a for a, n in counts.items() if 1 <= n <= maximum_anchor_diseases and a in depths}
        registered = {a for a in specific if not (parents.get(a, set()) & specific)}
    representatives: dict[str, str] = {}

    def find(value: str) -> str:
        representatives.setdefault(value, value)
        while representatives[value] != value:
            representatives[value] = representatives[representatives[value]]
            value = representatives[value]
        return value

    records = []
    for disease in sorted(diseases):
        anchors = sorted(ancestors[disease] & registered)
        for anchor in anchors[1:]:
            a, b = find(anchors[0]), find(anchor)
            representatives[max(a, b)] = min(a, b)
        if anchors:
            find(anchors[0])
        records.append(dict(disease_id=disease, anchor_candidates=anchors,
            shortest_depth=depths.get(disease, -1), eligible=bool(anchors),
            decision="specific_registered_anchors" if anchors else "no_anchor_under_frozen_rule"))
    frame = pd.DataFrame(records)
    frame["family_id"] = [find(a[0]) if len(a) else "" for a in frame.anchor_candidates]
    # Unions may have compressed roots after an earlier record was assigned.
    frame["family_id"] = [find(x) if x else "" for x in frame.family_id]
    sizes = frame.loc[frame.eligible].groupby("family_id").size()
    rng = np.random.default_rng(seed)
    ordering = sorted(((int(n), float(rng.random()), f) for f, n in sizes.items()), reverse=True)
    loads = np.zeros(folds, int)
    allocation = {}
    for size, _, family in ordering:
        target = int(np.argmin(loads))
        allocation[family] = target
        loads[target] += size
    frame["outer_fold"] = frame.family_id.map(allocation).fillna(-1).astype(int)
    frame["family_size"] = frame.family_id.map(sizes).fillna(0).astype(int)
    summary = dict(input_diseases=len(diseases), output_diseases=int(frame.eligible.sum()),
        removed_diseases=int((~frame.eligible).sum()), unresolved_identifiers=int(
            (~frame.disease_id.isin(parents)).sum()), families=len(sizes), anchor_depth=anchor_depth,
        largest_family=int(sizes.max()) if len(sizes) else 0,
        largest_family_fraction=float(sizes.max()/sizes.sum()) if len(sizes) else 1.,
        fold_diseases={str(i): int(n) for i, n in enumerate(loads)},
        maximum_anchor_diseases=maximum_anchor_diseases,
        anchor_scope_diseases=len(universe_diseases or diseases),
        anchor_method="topmost_ancestor_with_shared_descendant_count_limit" if maximum_anchor_diseases else "shortest_root_depth",
        ontology_edge_scope="explicit_is_a_no_name_or_xref_merging")
    return frame, ancestors, summary


def blocked_diseases(
    heldout: set[str], family_assignments: pd.DataFrame,
    ancestors: dict[str, set[str]],
) -> set[str]:
    """Exclude held-out groups, their specific-anchor descendants and ancestors."""
    lookup = family_assignments.set_index("disease_id")
    groups = set(lookup.loc[sorted(heldout), "family_id"])
    family_members = set(family_assignments.loc[family_assignments.family_id.isin(groups), "disease_id"])
    anchors = {a for d in family_members for a in lookup.loc[d, "anchor_candidates"]}
    result = set(heldout) | family_members
    for disease in heldout:
        result.update(ancestors[disease])
    result.update(d for d, values in ancestors.items() if values & anchors)
    return result


def fit_pairwise_linear(differences: np.ndarray, *, l2: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit nonnegative global feature weights on positive-unlabelled differences."""
    x = np.asarray(differences, float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not len(x) or not np.isfinite(x).all() or l2 <= 0:
        raise ValueError("Invalid pairwise training differences")

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        margin = x @ w
        loss = float(np.logaddexp(0., -margin).mean() + .5*l2*np.dot(w, w))
        gradient = -(x.T @ expit(-margin))/len(x) + l2*w
        return loss, gradient

    # Projected accelerated gradient avoids platform-specific Fortran optimizer
    # binaries; the Frobenius Lipschitz bound is deterministic and conservative.
    lipschitz = float(np.square(x).sum()/len(x)/4+l2)
    step = 1/lipschitz
    weights = np.full(len(FEATURES), 1/len(FEATURES))
    accelerated = weights.copy()
    momentum = 1.
    converged = False
    for iteration in range(1, 5001):
        _, gradient = objective(accelerated)
        updated = np.maximum(accelerated-step*gradient, 0.)
        _, check_gradient = objective(updated)
        residual = float(np.max(np.abs(updated-np.maximum(updated-step*check_gradient, 0.)))/step)
        if residual <= 1e-7:
            weights = updated
            converged = True
            break
        next_momentum = .5*(1+np.sqrt(1+4*momentum*momentum))
        accelerated = updated+(momentum-1)/next_momentum*(updated-weights)
        weights, momentum = updated, next_momentum
    if not converged or not np.isfinite(weights).all():
        raise ValueError(f"Pairwise optimizer failed: projected_gradient_residual={residual}")
    loss, _ = objective(weights)
    return weights, dict(converged=True, iterations=iteration, loss=loss, projected_gradient_residual=residual,
        optimizer="nonnegative_projected_accelerated_gradient", pairs=len(x), parameters=len(weights), l2=l2, intercept=False,
        reference_label="sampled_unlabelled_not_confirmed_negative")


def query_metrics(candidate_ids: np.ndarray, scores: np.ndarray, positives: set[str]) -> dict[str, Any]:
    """Full-universe deterministic ranks; recall retains candidate-outside positives."""
    genes, values = np.asarray(candidate_ids, str), np.asarray(scores, float)
    if len(genes) != len(values) or not np.isfinite(values).all() or not positives:
        raise ValueError("Invalid disease ranking")
    order = np.lexsort((genes.astype(np.int64), -values))
    positions = np.flatnonzero(np.isin(genes[order], sorted(positives)))+1
    result = dict(candidate_genes=len(genes), positive_genes=len(positives),
        candidate_positive_genes=len(positions), outside_candidate_positives=len(positives)-len(positions),
        mrr=float(1/positions[0]) if len(positions) else 0.,
        first_positive_rank=int(positions[0]) if len(positions) else None)
    for k in (10, 20, 500):
        hits = int((positions <= k).sum())
        result.update({f"hit_at_{k}": int(hits > 0), f"recall_at_{k}": hits/len(positives),
                       f"top{k}_hits": hits})
    return result


@dataclass
class Background:
    """One strictly training-derived semantic and propagation background."""
    training_diseases: tuple[str, ...]
    disease_ancestor: csr_matrix
    disease_gene: csr_matrix
    gene_ancestor: csr_matrix
    gene_direct: csr_matrix
    gene_degree: np.ndarray
    ic: np.ndarray
    operator: JointOperator
    hpo_lookup: dict[str, int]
    gene_lookup: dict[str, int]
    ancestor_lookup: dict[str, set[str]]
    hpo_node_indices: np.ndarray
    gene_node_indices: np.ndarray
    edges: pd.DataFrame
    ic_table: pd.DataFrame

    def features(self, query_terms: set[str], c0_scores: np.ndarray) -> np.ndarray:
        """Eight fixed query-specific features; no disease/gene ID parameters."""
        count = len(self.gene_lookup)
        ancestors = {a for t in query_terms for a in self.ancestor_lookup.get(t, {t}) if a in self.hpo_lookup}
        hpo = [self.hpo_lookup[h] for h in sorted(query_terms) if h in self.hpo_lookup]
        expanded = [self.hpo_lookup[h] for h in sorted(ancestors)]
        q = np.zeros(len(self.hpo_lookup))
        q[expanded] = self.ic[expanded]
        norm = float(np.linalg.norm(q))
        if norm:
            q /= norm
        similarity = np.asarray(self.disease_ancestor @ q).ravel()
        max_score = np.zeros(count)
        sums, support = np.zeros(count), np.zeros(count)
        top5 = np.zeros((5, count))
        donors = self.disease_gene.tocoo(copy=False)
        donor_scores = similarity[donors.row]
        np.maximum.at(max_score, donors.col, donor_scores)
        sums = np.bincount(donors.col, weights=donor_scores, minlength=count)
        order = np.lexsort((-donor_scores, donors.col))
        ordered_genes = donors.col[order]
        if len(order):
            starts = np.flatnonzero(np.r_[True, ordered_genes[1:] != ordered_genes[:-1]])
            ranks = np.arange(len(order))-np.repeat(starts, np.diff(np.r_[starts, len(order)]))
            selected = order[ranks < 5]
            top5_sum = np.bincount(donors.col[selected], weights=donor_scores[selected], minlength=count)
        else:
            top5_sum = np.zeros(count)
        top5_mean = top5_sum/np.minimum(np.maximum(self.gene_degree, 1), 5)
        semantic_sum = sums/np.maximum(self.gene_degree, 1)
        profile = np.asarray(self.gene_ancestor @ q).ravel()
        direct = np.asarray(self.gene_direct[:, hpo].sum(axis=1)).ravel()/max(len(hpo), 1)
        ic_sum = float(self.ic[hpo].sum()) if hpo else 0.
        direct_ic = (np.asarray(self.gene_direct[:, hpo] @ self.ic[hpo]).ravel()/ic_sum
                     if ic_sum else np.zeros(count))
        corrected = max_score/np.log2(2+self.gene_degree)
        c0 = np.asarray(c0_scores, float)
        c0 = c0/c0.max() if c0.max() > 0 else c0.copy()
        result = np.column_stack([max_score, top5_mean, semantic_sum, profile,
                                  direct, direct_ic, corrected, c0])
        if not np.isfinite(result).all() or (result < -1e-12).any():
            raise ValueError("Nonfinite or negative query feature")
        return np.clip(result, 0., 1.)


class SharedSupervisionCycle:
    """Resumable finite R1/R2 experiment with exact source/family accounting."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proc, self.out = [self.root/self.c[k] for k in ("processed", "output")]
        for p in (self.proc, self.out):
            if not p.resolve().is_relative_to(self.root) or p.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("New experiment paths must stay outside raw within workspace")
            p.mkdir(parents=True, exist_ok=True)
        shared = self.root/self.c["shared_input"]
        self.phenotypes = pd.read_parquet(shared/"shared_phenotypes.parquet")
        self.genes = pd.read_parquet(shared/"shared_genes.parquet")
        self.b = yaml.safe_load((self.root/self.c["baseline_config"]).read_text(encoding="utf-8"))
        graph_dir = self.root/self.b["graph_dir"]
        self.nodes = pd.read_parquet(graph_dir/"node_map.parquet")
        if self.nodes.node_index.tolist() != list(range(len(self.nodes))):
            raise ValueError("Canonical node order required")
        self.base_relations = {r: load_npz(graph_dir/f"A_{r}.npz").tocsr()
                               for r in RELATIONS if r not in {"hpo_gene", "gene_hpo"}}
        self.hpo_edges = pd.read_parquet(self.root/self.c["hpo_edges"])
        self.hpo_ids = tuple(self.nodes.loc[self.nodes.node_type.eq("phenotype"), "node_id"].astype(str))
        self.candidates = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_id"].astype(str).to_numpy()
        self.hpo_lookup = {h: i for i, h in enumerate(self.hpo_ids)}
        self.gene_lookup = {g: i for i, g in enumerate(self.candidates)}
        self.hp_parents: dict[str, set[str]] = defaultdict(set)
        for row in self.hpo_edges.itertuples(index=False):
            self.hp_parents[str(row.child_hpo_id)].add(str(row.parent_hpo_id))
        self.hp_ancestors = ancestor_sets(self.hp_parents, self.hpo_ids)
        self.phenotype_sets = {str(d): set(t.hpo_id.astype(str)) for d, t in self.phenotypes.groupby("disease_id")}
        self.all_label_sets = {str(d): set(t.gene_id.astype(str)) for d, t in self.genes.groupby("disease_id")}
        self.qualified, self.label_audit = qualify_gene_labels(self.genes, set(self.candidates))
        self.positive_sets = {str(d): set(t.gene_id.astype(str)) for d, t in self.qualified.groupby("disease_id")}
        self.evaluation_positive_sets = evaluation_positive_sets(self.label_audit)
        self.families: pd.DataFrame | None = None
        self.mondo_ancestors: dict[str, set[str]] = {}
        self.counts: list[dict[str, Any]] = []
        self.performance: list[dict[str, Any]] = []

    def save(self, name: str, table: pd.DataFrame) -> Path:
        path = self.proc/(name+".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        return path

    def prepare(self) -> dict[str, Any]:
        """Freeze label qualification, specific family groups and training eligibility."""
        self.freeze_inputs()
        if (self.out/"prepare.json").exists():
            self.verify_receipt("prepare")
            self.families = pd.read_parquet(self.proc/"family_assignments.parquet")
            parents, _ = read_mondo_parents(self.root/self.c["mondo"])
            self.mondo_ancestors = ancestor_sets(parents, set(self.families.disease_id))
            return json.loads((self.out/"prepare.json").read_text(encoding="utf-8"))["details"]
        self.save("label_qualification", self.label_audit)
        self.save("qualified_positive_pairs", self.qualified)
        parents, obsolete = read_mondo_parents(self.root/self.c["mondo"])
        disease_ids = set(self.positive_sets) & set(self.phenotype_sets)
        self.families, self.mondo_ancestors, summary = assign_shared_families(disease_ids, parents,
            root=self.c["families"]["root"], anchor_depth=self.c["families"]["anchor_depth"],
            seed=self.c["seed"], folds=self.c["families"]["folds"],
            maximum_anchor_diseases=self.c["families"].get("maximum_anchor_diseases"),
            universe_diseases=set(self.phenotype_sets))
        self.families.loc[self.families.disease_id.isin(obsolete), ["eligible", "decision"]] = [False, "obsolete_mondo_not_training"]
        if self.c["families"].get("exclude_structural_giants", False):
            self.save("family_assignments_before_giant_exclusion", self.families)
            before = self.families.loc[self.families.eligible]
            group_sizes = before.groupby("family_id").size()
            giant_ids = set(group_sizes.index[group_sizes > len(before)*self.c["families"]["maximum_group_fraction"]])
            giant = self.families.eligible & self.families.family_id.isin(giant_ids)
            self.families.loc[giant, ["eligible", "decision", "outer_fold"]] = [False, "excluded_intact_structural_giant_component", -1]
            group_sizes = self.families.loc[self.families.eligible].groupby("family_id").size()
            rng = np.random.default_rng(self.c["seed"])
            ordering = sorted(((int(n), float(rng.random()), f) for f, n in group_sizes.items()), reverse=True)
            loads, allocation = np.zeros(self.c["families"]["folds"], int), {}
            for size, _, family in ordering:
                target = int(np.argmin(loads)); allocation[family] = target; loads[target] += size
            self.families.loc[self.families.eligible, "outer_fold"] = self.families.loc[self.families.eligible, "family_id"].map(allocation)
            summary.update(raw_families=summary["families"], raw_largest_family=summary["largest_family"],
                raw_largest_family_fraction=summary["largest_family_fraction"], giant_components_excluded=len(giant_ids),
                giant_component_diseases_excluded=int(giant.sum()), families=len(group_sizes),
                output_diseases=int(self.families.eligible.sum()), removed_diseases=int((~self.families.eligible).sum()),
                largest_family=int(group_sizes.max()) if len(group_sizes) else 0,
                largest_family_fraction=float(group_sizes.max()/group_sizes.sum()) if len(group_sizes) else 1.,
                fold_diseases={str(i): int(n) for i, n in enumerate(loads)})
        self.save("family_assignments", self.families)
        anchor_counts = pd.DataFrame(dict(disease_id=d, anchor_id=a)
            for d, ancestors in self.mondo_ancestors.items() for a in sorted(ancestors))
        anchor_counts = anchor_counts.groupby("anchor_id").disease_id.nunique().rename("shared_descendant_diseases").reset_index()
        self.save("anchor_coverage", anchor_counts)
        self.save("inner_split_assignments", self.families.loc[self.families.eligible,
            ["disease_id", "family_id", "anchor_candidates", "outer_fold"]])
        eligible = self.families.loc[self.families.eligible]
        checks = dict(
            sufficient_families=eligible.family_id.nunique() >= self.c["families"]["folds"],
            no_giant_family=summary["largest_family_fraction"] <= self.c["families"]["maximum_group_fraction"],
            sufficient_fold_queries=all(int(n) >= self.c["families"]["minimum_queries_per_fold"]
                                        for n in eligible.groupby("outer_fold").size()),
            no_unknown_main_labels=bool(self.qualified.association_type.eq("MENDELIAN").all()),
        )
        summary.update(dict(checks=checks, eligible_for_training=all(checks.values()),
            source_assertions=len(self.genes), qualified_source_assertions=int(self.label_audit.included.sum()),
            qualified_unique_pairs=len(self.qualified), shared_diseases=len(set(self.phenotypes.disease_id)),
            unqualified_source_assertions=int((~self.label_audit.included).sum()),
            source_PMid_temporal_independence="not_established_DG_records_lack_PMID_and_dates"))
        self.save("preparation_counts", pd.DataFrame([
            dict(transformation="gene_label_qualification", input_records=len(self.genes),
                 output_records=int(self.label_audit.included.sum()), removed_records=int((~self.label_audit.included).sum()),
                 unresolved_identifiers=int(self.label_audit.decision.eq("malformed_canonical_identifier").sum())),
            dict(transformation="qualified_pair_deduplication", input_records=int(self.label_audit.included.sum()),
                 output_records=len(self.qualified), removed_records=int(self.label_audit.included.sum())-len(self.qualified), unresolved_identifiers=0),
            dict(transformation="family_assignment", input_records=len(self.families), output_records=len(eligible),
                 removed_records=len(self.families)-len(eligible), unresolved_identifiers=summary["unresolved_identifiers"]),
        ]))
        self.receipt("prepare", summary)
        return summary

    def receipt(self, stage: str, details: dict[str, Any]) -> None:
        """Register exact artifacts existing at this stage; no raw mutation."""
        self.freeze_inputs()
        paths = sorted(p for p in self.proc.rglob("*") if p.is_file())
        write_json(self.out/(stage+".json"), dict(details=details,
            outputs={p.relative_to(self.root).as_posix(): file_hash(p) for p in paths}))

    def verify_receipt(self, stage: str) -> None:
        self.freeze_inputs()
        value = json.loads((self.out/(stage+".json")).read_text(encoding="utf-8"))
        for name, expected in value["outputs"].items():
            if file_hash(self.root/name) != expected:
                raise ValueError(f"Changed stage artifact: {name}")

    def background(self, training: set[str], name: str) -> Background:
        """Rebuild every label-dependent feature, projection and IC from training."""
        if not training or self.families is None:
            raise ValueError("Empty/unprepared training background")
        folder = self.proc/name
        folder.mkdir(parents=True, exist_ok=True)
        expected = sorted(training)
        ic = _compute_train_ic(training, self.phenotype_sets, self.hpo_ids, self.hp_parents)
        edges = build_train_phenotype_gene_edges(training, self.phenotypes, self.qualified, ic, .99)
        contributors = {str(d) for row in edges.contributing_disease_ids for d in row}
        if not contributors <= training:
            raise ValueError("Label leakage: projection contributor outside training")
        self.save(name+"/allowed_diseases", pd.DataFrame({"disease_id": expected}))
        self.save(name+"/train_hpo_ic", ic)
        self.save(name+"/phenotype_gene_edges", edges)
        shape = (len(self.nodes), len(self.nodes))
        hpo_global = self.nodes.loc[self.nodes.node_type.eq("phenotype"), "node_index"].to_numpy(int)
        gene_global = self.nodes.loc[self.nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        rows = np.asarray([hpo_global[self.hpo_lookup[h]] for h in edges.hpo_id], int)
        cols = np.asarray([gene_global[self.gene_lookup[g]] for g in edges.gene_id], int)
        projection = csr_matrix((edges.weight.to_numpy(float), (rows, cols)), shape=shape)
        operator = JointOperator.from_relations({**self.base_relations, "hpo_gene": projection,
            "gene_hpo": projection.T.tocsr()}, self.b["relation_budget"])
        ic_values = ic.set_index("hpo_id").loc[list(self.hpo_ids), "ic"].to_numpy(float)
        dr, dc, direct_r, direct_c, gr, gc = [], [], [], [], [], []
        gene_terms: dict[str, set[str]] = defaultdict(set)
        gene_direct: dict[str, set[str]] = defaultdict(set)
        disease_order = tuple(expected)
        for i, disease in enumerate(disease_order):
            terms = self.phenotype_sets[disease]
            expanded = {a for t in terms for a in self.hp_ancestors.get(t, {t}) if a in self.hpo_lookup}
            dr.extend([i]*len(expanded)); dc.extend(self.hpo_lookup[h] for h in sorted(expanded))
            for gene in self.positive_sets[disease]:
                gr.append(i); gc.append(self.gene_lookup[gene])
                gene_terms[gene].update(expanded)
                gene_direct[gene].update(terms)
        disease_ancestor = csr_matrix((np.ones(len(dr)), (dr, dc)), shape=(len(training), len(self.hpo_ids)))
        disease_ancestor = disease_ancestor.multiply(ic_values).tocsr()
        norms = np.sqrt(np.asarray(disease_ancestor.multiply(disease_ancestor).sum(axis=1)).ravel())
        disease_ancestor = (diags(np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0)) @ disease_ancestor).tocsr()
        disease_gene = csr_matrix((np.ones(len(gr)), (gr, gc)), shape=(len(training), len(self.candidates)))
        ar, ac = [], []
        for gene, terms in gene_terms.items():
            ar.extend([self.gene_lookup[gene]]*len(terms)); ac.extend(self.hpo_lookup[h] for h in sorted(terms))
        gene_ancestor = csr_matrix((np.ones(len(ar)), (ar, ac)), shape=(len(self.candidates), len(self.hpo_ids)))
        gene_ancestor = gene_ancestor.multiply(ic_values).tocsr()
        norms = np.sqrt(np.asarray(gene_ancestor.multiply(gene_ancestor).sum(axis=1)).ravel())
        gene_ancestor = (diags(np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0)) @ gene_ancestor).tocsr()
        for gene, terms in gene_direct.items():
            valid = sorted(t for t in terms if t in self.hpo_lookup)
            direct_r.extend([self.gene_lookup[gene]]*len(valid)); direct_c.extend(self.hpo_lookup[h] for h in valid)
        direct = csr_matrix((np.ones(len(direct_r)), (direct_r, direct_c)), shape=(len(self.candidates), len(self.hpo_ids)))
        audit = dict(background=name, allowed_diseases=len(training), projection_edges=len(edges),
            projection_contributors=len(contributors), leaked_contributors=len(contributors-training),
            ic_training_diseases=int(ic.training_disease_count.iloc[0]),
            input_phenotype_rows=len(self.phenotypes), allowed_phenotype_rows=int(self.phenotypes.disease_id.isin(training).sum()),
            excluded_phenotype_rows=int((~self.phenotypes.disease_id.isin(training)).sum()),
            input_qualified_pairs=len(self.qualified), allowed_positive_pairs=int(self.qualified.disease_id.isin(training).sum()),
            excluded_positive_pairs=int((~self.qualified.disease_id.isin(training)).sum()),
            unresolved_identifiers=0, matrix_nodes=len(self.nodes), kernel_max_row_sum=float(np.asarray(operator.kernel.sum(axis=1)).max()))
        write_json(folder/"background_audit.json", audit)
        return Background(tuple(expected), disease_ancestor, disease_gene, gene_ancestor, direct,
            np.asarray(disease_gene.sum(axis=0)).ravel(), ic_values, operator,
            self.hpo_lookup, self.gene_lookup, self.hp_ancestors, hpo_global, gene_global, edges, ic)

    def feature_batches(
        self, background: Background, queries: list[str], query_sets: dict[str, set[str]], *, batch_size: int,
    ) -> Iterable[tuple[str, np.ndarray]]:
        """Solve a bounded batch and release full graph states before next batch."""
        for start in range(0, len(queries), batch_size):
            batch_started = time.monotonic()
            batch = queries[start:start+batch_size]
            seeds = np.zeros((len(self.nodes), len(batch)))
            for i, disease in enumerate(batch):
                ix = [background.hpo_node_indices[self.hpo_lookup[h]] for h in sorted(query_sets[disease]) if h in self.hpo_lookup]
                if not ix:
                    raise ValueError(f"Query has no mapped HPO: {disease}")
                seeds[ix, i] = 1.
            result = sparse_graph_solve(background.operator, seeds, np.zeros(len(self.nodes)), **self.c["solver"])
            if result.diagnostics["boundary_error"] or not result.diagnostics["converged"]:
                raise ValueError("C0 boundary/convergence failed")
            for column, disease in enumerate(batch):
                yield disease, background.features(query_sets[disease], result.scores[background.gene_node_indices, column])
            seconds = time.monotonic()-batch_started
            self.performance.append(dict(batch_queries=len(batch), training_diseases=len(background.training_diseases),
                iterations=result.diagnostics["iterations"], batch_seconds=seconds, seconds_per_query=seconds/len(batch),
                boundary_error=result.diagnostics["boundary_error"], fixed_point_residual=result.diagnostics["fixed_point_max_residual"]))
            LOGGER.info("feature_batch queries=%d/%d background_diseases=%d iterations=%d seconds=%.3f", min(start+batch_size, len(queries)), len(queries), len(background.training_diseases), result.diagnostics["iterations"], seconds)

    def run(self) -> None:
        """Complete preparation; later stages are implemented below."""
        if (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        summary = self.prepare()
        if not summary["eligible_for_training"]:
            write_json(self.out/"decision.json", dict(status="stopped_no_safe_family_development_split",
                model_trained=False, preparation=summary, default_changed=False))
            LOGGER.warning("shared_supervision_stopped checks=%s", summary["checks"])
            self.finish(summary)
            return
        self.train_and_evaluate()

    def train_and_evaluate(self) -> None:
        """Run finite nested development and retrospective transfer."""
        self.freeze_inputs()
        assert self.families is not None
        eligibility = self.families.loc[self.families.eligible].copy()
        universe = set(eligibility.disease_id)
        family_lookup = eligibility.set_index("disease_id").family_id.to_dict()
        outer_samples: list[Path] = []
        metrics: list[pd.DataFrame] = []
        model_rows, optimizer_rows = [], []
        for outer in range(self.c["families"]["folds"]):
            checkpoint = self.out/f"outer_{outer}_complete.json"
            if checkpoint.exists():
                self.verify_receipt(f"outer_{outer}_complete")
                outer_samples.append(self.proc/f"outer_{outer}/validation_comparisons.parquet")
                metrics.append(pd.read_parquet(self.proc/f"outer_{outer}/validation_metrics.parquet"))
                model_rows.extend(pd.read_parquet(self.proc/f"outer_{outer}/coefficients.parquet").to_dict("records"))
                continue
            heldout = set(eligibility.loc[eligibility.outer_fold.eq(outer), "disease_id"])
            outer_blocked = blocked_diseases(heldout, self.families, self.mondo_ancestors)
            training = universe-outer_blocked
            if len(training) < self.c["families"]["minimum_queries_per_fold"]:
                raise ValueError("Too few training diseases after outer ancestor/family embargo")
            train_families = sorted({family_lookup[d] for d in training})
            rng = np.random.default_rng(self.c["seed"]+outer)
            order = list(rng.permutation(train_families))
            inner_by_family = {str(f): i % self.c["crossfit_folds"] for i, f in enumerate(order)}
            assignment = pd.DataFrame(dict(disease_id=d, family_id=family_lookup[d],
                inner_fold=inner_by_family[family_lookup[d]], outer_fold=outer) for d in sorted(training))
            self.save(f"outer_{outer}/crossfit_assignment", assignment)
            comparison_paths = []
            for inner in range(self.c["crossfit_folds"]):
                name = f"outer_{outer}/inner_{inner}"
                sample_path = self.proc/(name+"/sampled_comparisons.parquet")
                if sample_path.exists() and (self.out/f"outer_{outer}_inner_{inner}_complete.json").exists():
                    self.verify_receipt(f"outer_{outer}_inner_{inner}_complete")
                    comparison_paths.append(sample_path)
                    continue
                queries = set(assignment.loc[assignment.inner_fold.eq(inner), "disease_id"])
                blocked = blocked_diseases(queries, self.families, self.mondo_ancestors) | outer_blocked
                allowed = training-blocked
                background = self.background(allowed, name)
                self.save(name+"/embargo", pd.DataFrame({"disease_id": sorted(blocked)}))
                self.audit_separation(name, allowed, queries | heldout, background)
                samples = self.sample_queries(background, sorted(queries), name,
                    seed=self.c["seed"]+1000*outer+inner)
                comparison_paths.append(self.save(name+"/sampled_comparisons", samples))
                self.receipt(f"outer_{outer}_inner_{inner}_complete", dict(queries=len(queries), training_diseases=len(allowed), pairs=len(samples)))
                del background
            training_samples = pd.concat([pd.read_parquet(p) for p in comparison_paths], ignore_index=True)
            weights, diagnostics = fit_pairwise_linear(training_samples[["delta_"+f for f in FEATURES]].to_numpy(), l2=self.c["model"]["l2"])
            diagnostics.update(outer_fold=outer, training_queries=training_samples.disease_id.nunique())
            optimizer_rows.append(diagnostics)
            coefficients = pd.DataFrame(dict(outer_fold=outer, feature=f, coefficient=float(w)) for f, w in zip(FEATURES, weights, strict=True))
            model_rows.extend(coefficients.to_dict("records")); self.save(f"outer_{outer}/coefficients", coefficients)
            # No held-out label affects the features, IC, projection or fit.
            name = f"outer_{outer}/validation_background"
            background = self.background(training, name)
            self.save(name+"/embargo", pd.DataFrame({"disease_id": sorted(outer_blocked)}))
            self.audit_separation(name, training, heldout, background)
            validation_rows, samples, top_rows = [], [], []
            started = time.monotonic()
            for d, features in self.feature_batches(background, sorted(heldout), self.phenotype_sets, batch_size=self.c["batch_size"]):
                positives = self.evaluation_positive_sets[d]
                for method, values in self.scores(features, weights).items():
                    validation_rows.append(dict(stage="shared_development", outer_fold=outer,
                        disease_id=d, family_id=family_lookup[d], method=method,
                        **query_metrics(self.candidates, values, positives)))
                    order = np.lexsort((self.candidates.astype(np.int64), -values))[:20]
                    top_rows.extend(dict(disease_id=d, method=method, gene_id=self.candidates[i], rank=j,
                        score=float(values[i]), outer_fold=outer) for j, i in enumerate(order, 1))
                samples.extend(self.sample_one(d, features, name, self.c["seed"]+9000+outer))
            table = pd.DataFrame(validation_rows)
            self.save(f"outer_{outer}/validation_metrics", table)
            self.save(f"outer_{outer}/validation_top20", pd.DataFrame(top_rows))
            outer_samples.append(self.save(f"outer_{outer}/validation_comparisons", pd.DataFrame(samples)))
            metrics.append(table)
            self.receipt(f"outer_{outer}_complete", dict(heldout_queries=len(heldout), allowed_diseases=len(training),
                metrics=len(table), seconds=time.monotonic()-started, optimizer=diagnostics))
            del background, training_samples
        self.save("model_coefficients", pd.DataFrame(model_rows))
        self.save("optimizer_diagnostics", pd.DataFrame(optimizer_rows))
        development = pd.concat(metrics, ignore_index=True)
        self.save("per_disease_metrics", development)
        summary = self.summarize(development)
        self.save("development_summary", summary)
        intervals = self.paired_family_intervals(development)
        self.save("paired_family_intervals", intervals)
        # One final fixed model, trained on query-family-out outer features.
        final_samples = pd.concat([pd.read_parquet(p) for p in outer_samples], ignore_index=True)
        final_weights, final_optimizer = fit_pairwise_linear(final_samples[["delta_"+f for f in FEATURES]].to_numpy(), l2=self.c["model"]["l2"])
        self.save("final_model_coefficients", pd.DataFrame(dict(feature=f, coefficient=float(w)) for f, w in zip(FEATURES, final_weights, strict=True)))
        write_json(self.out/"locked_model.json", dict(features=list(FEATURES), coefficients=final_weights.tolist(),
            optimizer=final_optimizer, source="outer_family_out_features", selection_functional_labels=False,
            clinical_HPO_weights=False, parameters=len(final_weights), fixed_before_benchmark=True))
        retrospective = self.retrospective(universe, final_weights)
        self.save("retrospective_metrics", retrospective)
        self.save("retrospective_summary", self.summarize(retrospective))
        by_fold = development.groupby(["outer_fold", "method"]).mrr.mean().unstack()
        improved = int((by_fold.pairwise_linear > by_fold.semantic_max).sum())
        overall = development.groupby("method")[["hit_at_20", "recall_at_500"]].mean()
        delta_ci = intervals.loc[intervals.comparator.eq("semantic_max")].iloc[0]
        qualified = (improved >= 2 and overall.loc["pairwise_linear", "hit_at_20"] >= overall.loc["semantic_max", "hit_at_20"]
            and overall.loc["pairwise_linear", "recall_at_500"] >= overall.loc["semantic_max", "recall_at_500"] and delta_ci.ci_low > 0)
        write_json(self.out/"decision.json", dict(status="development_gain_candidate" if qualified else "no_supported_learning_upgrade",
            model_trained=True, features=len(FEATURES), improved_mrr_folds=improved,
            default_changed=False, independent_validation=False, functional_improvement_established=False,
            final_training_diseases=len(universe), shared_source_diseases=len(self.phenotype_sets),
            retrospective_diseases=retrospective.disease_id.nunique(), model_candidate_only=bool(qualified)))
        self.finish(self.prepare())

    def audit_separation(self, name: str, allowed: set[str], queries: set[str], background: Background) -> None:
        """Fail closed on any query/self/family contribution or IC leak."""
        assert self.families is not None
        blocked = blocked_diseases(queries, self.families, self.mondo_ancestors)
        leaked = allowed & blocked
        contributors = {str(d) for row in background.edges.contributing_disease_ids for d in row}
        checks = dict(background=name, queries=len(queries), training_diseases=len(allowed),
            allowed_query_overlap=len(allowed & queries), allowed_embargo_overlap=len(leaked),
            contributor_embargo_overlap=len(contributors & blocked),
            IC_source_training_count=int(background.ic_table.training_disease_count.iloc[0]),
            IC_source_query_overlap=len(allowed & queries), unresolved_identifiers=0)
        self.save(name+"/leakage_audit", pd.DataFrame([checks]))
        if leaked or contributors & blocked or allowed & queries:
            raise ValueError(f"Self/family/IC leakage in {name}")

    def sample_one(self, disease: str, features: np.ndarray, background_name: str, seed: int) -> list[dict[str, Any]]:
        """Sample fixed uniform/hard unlabelled references, preserving probabilities."""
        digest = hashlib.sha256((str(seed)+"|"+disease).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        known = self.all_label_sets.get(disease, self.positive_sets[disease])
        valid = np.flatnonzero(~np.isin(self.candidates, sorted(known)))
        number = int(self.c["model"]["unlabelled_per_positive"])
        hard_order = np.lexsort((self.candidates[valid].astype(np.int64), -features[valid, 0]))
        hard_pool = valid[hard_order[:min(1000, len(valid))]]
        records = []
        for positive in sorted(self.positive_sets[disease], key=int):
            p = self.gene_lookup[positive]
            hard_n = min(number//2, len(hard_pool))
            hard = rng.choice(hard_pool, size=hard_n, replace=False)
            uniform_pool = np.setdiff1d(valid, hard, assume_unique=False)
            random_n = min(number-hard_n, len(uniform_pool))
            uniform = rng.choice(uniform_pool, size=random_n, replace=False)
            for kind, choices, probability in (("semantic_top1000_unlabelled", hard, hard_n/max(len(hard_pool), 1)),
                                                ("uniform_unlabelled_after_hard", uniform, random_n/max(len(uniform_pool), 1))):
                for negative in choices:
                    records.append(dict(disease_id=disease, positive_gene_id=positive,
                        comparison_gene_id=self.candidates[negative], background=background_name,
                        comparison_role="unlabelled_not_confirmed_negative", sample_kind=kind,
                        sampling_probability=float(probability), seed=seed,
                        **{"delta_"+f: float(features[p, j]-features[negative, j]) for j, f in enumerate(FEATURES)}))
        return records

    def sample_queries(self, background: Background, queries: list[str], name: str, *, seed: int) -> pd.DataFrame:
        """Cross-fitted pair differences only; no full Cartesian feature artifact."""
        records = []
        for d, features in self.feature_batches(background, queries, self.phenotype_sets, batch_size=self.c["batch_size"]):
            records.extend(self.sample_one(d, features, name, seed))
        return pd.DataFrame(records)

    @staticmethod
    def scores(features: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
        """The three preregistered methods share candidate and source universes."""
        return dict(semantic_max=features[:, 0], C0=features[:, 7], pairwise_linear=features @ weights)

    @staticmethod
    def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
        """Macro disease averages with explicitly conditional rank medians."""
        keys = [k for k in ("stage", "candidate_scope", "outer_fold", "method") if k in metrics]
        rows = []
        for values, group in metrics.groupby(keys, dropna=False):
            row = dict(zip(keys, values if isinstance(values, tuple) else (values,), strict=True))
            row.update(diseases=len(group), positive_genes=int(group.positive_genes.sum()),
                candidate_outside_positive_genes=int(group.outside_candidate_positives.sum()),
                diseases_with_candidate_positive=int(group.candidate_positive_genes.gt(0).sum()),
                median_first_positive_rank=float(group.first_positive_rank.median()) if group.first_positive_rank.notna().any() else None)
            for metric in ("mrr", "hit_at_10", "hit_at_20", "recall_at_10", "recall_at_20", "recall_at_500"):
                row[metric] = float(group[metric].mean())
            rows.append(row)
        return pd.DataFrame(rows)

    def paired_family_intervals(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Descriptive family-cluster intervals; not independent-study validation."""
        pivot = frame.pivot(index=["disease_id", "family_id"], columns="method", values="mrr")
        rows = []
        for baseline in ("semantic_max", "C0"):
            delta = (pivot.pairwise_linear-pivot[baseline]).rename("delta").reset_index()
            groups = delta.groupby("family_id").delta.agg(["sum", "count"])
            rng = np.random.default_rng(self.c["seed"])
            differences = []
            for _ in range(1000):
                ix = rng.integers(0, len(groups), size=len(groups))
                differences.append(float(groups["sum"].to_numpy()[ix].sum()/groups["count"].to_numpy()[ix].sum()))
            rows.append(dict(comparator=baseline, metric="mrr", difference=float(delta.delta.mean()),
                ci_low=float(np.quantile(differences, .025)), ci_high=float(np.quantile(differences, .975)),
                bootstrap_draws=1000, seed=self.c["seed"], role="descriptive_development_family_resampling"))
        return pd.DataFrame(rows)

    def retrospective(self, training: set[str], weights: np.ndarray) -> pd.DataFrame:
        """One locked 451-disease transfer; original candidates retain all positives."""
        b = self.c["benchmark"]
        assignments = pd.read_parquet(self.root/b["assignments"])
        p = pd.read_parquet(self.root/b["phenotypes"])
        if "original_queries" in b:
            original_p = pd.read_parquet(self.root/b["original_queries"])
            benchmark_ids = set(assignments.disease_id)
            source_query_pairs = set(map(tuple, p.loc[p.disease_id.isin(benchmark_ids), ["disease_id", "hpo_id"]].drop_duplicates().astype(str).to_numpy()))
            original_query_pairs = set(map(tuple, original_p.loc[original_p.disease_id.isin(benchmark_ids), ["disease_id", "hpo_id"]].drop_duplicates().astype(str).to_numpy()))
            self.save("retrospective_query_identity", pd.DataFrame(dict(disease_id=d, hpo_id=h,
                in_source_expansion=(d, h) in source_query_pairs, in_original_benchmark=(d, h) in original_query_pairs,
                used_as_query=(d, h) in original_query_pairs) for d, h in sorted(source_query_pairs | original_query_pairs)))
            p = original_p
        g = pd.read_parquet(self.root/b["genes"])
        if "original_labels" in b:
            original_g = pd.read_parquet(self.root/b["original_labels"])
            benchmark_ids = set(assignments.disease_id)
            source_pairs = set(map(tuple, g.loc[g.disease_id.isin(benchmark_ids), ["disease_id", "gene_id"]].drop_duplicates().astype(str).to_numpy()))
            original_pairs = set(map(tuple, original_g.loc[original_g.disease_id.isin(benchmark_ids), ["disease_id", "gene_id"]].drop_duplicates().astype(str).to_numpy()))
            self.save("retrospective_label_identity", pd.DataFrame(dict(disease_id=d, gene_id=gene,
                in_source_expansion=(d, gene) in source_pairs, in_original_benchmark=(d, gene) in original_pairs)
                for d, gene in sorted(source_pairs | original_pairs)))
            if source_pairs != original_pairs:
                raise ValueError("Original and source-expanded benchmark labels differ")
            g = original_g
        queries = {str(d): set(t.hpo_id.astype(str)) for d, t in p.groupby("disease_id")}
        positives = {str(d): set(t.gene_id.astype(str)) for d, t in g.groupby("disease_id")}
        if set(assignments.disease_id) & training:
            raise ValueError("Retrospective benchmark entered shared training")
        # Shared allowed-set intersection plus union embargo already excludes
        # each original fold's held-out family. Verify every union here again.
        for fold in range(5):
            allowed = set(pd.read_parquet(self.root/f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet").disease_id)
            embargo = set(pd.read_parquet(self.root/f"data/processed/background_expansion/fold_{fold}/embargo.parquet").disease_id)
            if not training <= allowed or training & embargo:
                raise ValueError("Shared final training violates original-fold source isolation")
        original = pd.read_parquet(self.root/b["candidates"]).gene_id.astype(str).to_numpy()
        ix = np.asarray([self.gene_lookup[x] for x in original], int)
        background = self.background(training, "final_shared_background")
        info = assignments.set_index("disease_id")
        rows = []
        for d, features in self.feature_batches(background, sorted(set(assignments.disease_id)), queries, batch_size=self.c["batch_size"]):
            for method, values in self.scores(features, weights).items():
                for scope, genes, scores in (("original_16606", original, values[ix]),
                                             ("expanded_65692", self.candidates, values)):
                    rows.append(dict(stage="retrospective_exposed_benchmark", outer_fold=int(info.loc[d, "fold"]),
                        disease_id=d, family_id=str(info.loc[d, "disease_family_id"]), method=method,
                        candidate_scope=scope, **query_metrics(genes, scores, positives[d])))
        return pd.DataFrame(rows)

    def finish(self, preparation: dict[str, Any]) -> None:
        """Write honest decision/report and seal both successful and stopped runs."""
        decision = json.loads((self.out/"decision.json").read_text(encoding="utf-8"))
        if self.performance:
            self.save("batch_resource_profile", pd.DataFrame(self.performance))
        text = ["# 全疾病轻量监督：真实执行结果", "", f"运行：`{self.c['run_id']}`。", "",
            f"状态：`{decision['status']}`；模型已训练：{decision['model_trained']}；默认C0未改变。", "",
            f"共享来源疾病{preparation['shared_diseases']}；有合格MENDELIAN正例疾病{preparation['input_diseases']}；",
            f"可开发疾病{preparation['output_diseases']}，未纳入{preparation['removed_diseases']}；",
            f"合格唯一DG对{preparation['qualified_unique_pairs']}。不把共享来源总数说成实际训练样本数。", "",
            "## 分组和隔离", "", f"家族规则：{preparation.get('anchor_method', 'shortest_root_depth')}；",
            f"最大组比例{preparation['largest_family_fraction']:.6f}；开发资格：{preparation['eligible_for_training']}。", "",
            "UNKNOWN和POLYGENIC源断言没有自动进入主监督；未知基因仅作采样排序参照，不称确认阴性。",
            "每个开发/交叉拟合背景重新计算IC和HPO—基因投影，当前查询及禁用家族不贡献特征。",
            "DG缺论文PMID/日期，不声称已建立时间或论文级独立。", ""]
        if decision["model_trained"]:
            for name, title in (("development_summary", "开发折绝对结果"), ("retrospective_summary", "451疾病回顾迁移")):
                table = pd.read_parquet(self.proc/(name+".parquet"))
                # No tabulate dependency is required for machine-readable delivery.
                text.extend(["## "+title, "", "```csv", table.to_csv(index=False).strip(), "```", ""])
            text.extend(["原16,606候选与扩展65,692候选分别评价，候选外阳性保留在召回分母。",
                "本轮三方法共用经过标签资格/具体家族筛选的共享背景；C0是该受限背景下重算的C0，",
                "不能与历史完整all-disease背景C0或RWR的分数当作单纯算法替换差值。",
                "回顾疾病基准已暴露，不叫新独立验证；没有用Emmer/Goedeke功能标签训练或选权。",
                "本轮不把疾病排序变化解释为细胞摄取、机制模块或临床效果变化。", ""])
        else:
            text.extend(["没有形成满足门槛的安全开发分割，因此按停止规则不拟合模型。",
                "不通过随机拆分断言或切开多重归属组件制造训练/验证独立。", ""])
        (self.out/"report_zh.md").write_text("\n".join(text), encoding="utf-8")
        inputs = self.input_paths()
        self.freeze_inputs()
        outputs = [p for folder in (self.proc, self.out) for p in folder.rglob("*")
                   if p.is_file() and p.name not in {"completion_manifest.json", "verification.json"}]
        write_json(self.out/"completion_manifest.json", dict(status="complete", run_id=self.c["run_id"],
            scientific_status=decision["status"], model_trained=decision["model_trained"],
            inputs={p.relative_to(self.root).as_posix(): file_hash(p) for p in sorted(set(inputs))},
            outputs={p.relative_to(self.root).as_posix(): file_hash(p) for p in sorted(set(outputs))},
            runtime=runtime_versions(), default_changed=False, new_independent_validation=False))
        self.verify()

    def input_paths(self) -> list[Path]:
        """Enumerate every source and relevant implementation before fitting."""
        inputs = [self.config_path, Path(__file__).resolve(), self.root/"scripts/run_cardio_shared_supervision.py",
            self.root/"tests/cardio_system/test_shared_supervision.py", self.root/self.c["plan"],
            self.root/self.c["baseline_config"], self.root/self.c["hpo_edges"], self.root/self.c["mondo"],
            self.root/"src/cardio_mechanism_system/joint_model.py", self.root/"src/phenotype_network_v0/data/fold_builder.py"]
        inputs += list((self.root/self.c["shared_input"]).glob("*.parquet"))
        graph_dir = self.root/self.b["graph_dir"]
        inputs += [graph_dir/"node_map.parquet"]+[graph_dir/f"A_{r}.npz" for r in self.base_relations]
        inputs += [self.root/self.c["benchmark"][k] for k in ("assignments", "candidates", "phenotypes", "genes")]
        if "original_labels" in self.c["benchmark"]:
            inputs.append(self.root/self.c["benchmark"]["original_labels"])
        if "original_queries" in self.c["benchmark"]:
            inputs.append(self.root/self.c["benchmark"]["original_queries"])
        for fold in range(5):
            inputs += [self.root/f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet",
                       self.root/f"data/processed/background_expansion/fold_{fold}/embargo.parquet"]
        inputs += [self.root/"src/cardio_mechanism_system/io.py", self.root/"src/cardio_mechanism_system/joint_cycle.py",
                   self.root/"src/phenotype_network_v0/graph/graph_builder.py"]
        return sorted(set(inputs))

    def freeze_inputs(self) -> None:
        """Reject any changed source/config/code on every resumed stage."""
        path = self.out/"input_freeze.json"
        if path.exists():
            frozen = json.loads(path.read_text(encoding="utf-8"))
            for name, expected in frozen["inputs"].items():
                if file_hash(self.root/name) != expected:
                    raise ValueError(f"Changed prefitting input: {name}")
        else:
            write_json(path, dict(frozen_before_model_fitting=True, run_id=self.c["run_id"],
                inputs={p.relative_to(self.root).as_posix(): file_hash(p) for p in self.input_paths()}))

    def verify(self) -> None:
        """Verify all frozen input/output bytes from any working directory."""
        value = json.loads((self.out/"completion_manifest.json").read_text(encoding="utf-8"))
        for role in ("inputs", "outputs"):
            for name, expected in value[role].items():
                if file_hash(self.root/name) != expected:
                    raise ValueError(f"Changed sealed {role} file: {name}")
        write_json(self.out/"verification.json", dict(status="verified", inputs=len(value["inputs"]), outputs=len(value["outputs"]),
            manifest_sha256=file_hash(self.out/"completion_manifest.json")))
        LOGGER.info("shared_supervision_verified run=%s inputs=%d outputs=%d", self.c["run_id"], len(value["inputs"]), len(value["outputs"]))
