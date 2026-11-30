"""Post-hoc coverage and ranking diagnostics; never supplies training labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks


def retain_reference_pairs(
    labels: pd.DataFrame, diseases: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Retain unique evaluation DG pairs, auditing scope and duplicate source rows."""
    if labels[["disease_id", "gene_id"]].isna().any().any():
        raise ValueError("Unresolved reference identifier")
    frame = labels.copy()
    frame["source_row"] = np.arange(len(frame))
    outside = ~frame.disease_id.isin(diseases)
    duplicate = ~outside & frame.loc[~outside].duplicated(["disease_id", "gene_id"]).reindex(
        frame.index, fill_value=False,
    )
    audit = frame.loc[outside | duplicate].copy()
    audit["reason"] = np.where(outside.loc[audit.index], "outside_evaluation_diseases", "duplicate_reference_pair")
    kept = frame.loc[~outside & ~duplicate].reset_index(drop=True)
    if set(kept.disease_id) != diseases:
        raise ValueError("Evaluation disease missing reference labels")
    return kept, audit.reset_index(drop=True), {
        "input_records": len(frame), "output_records": len(kept),
        "removed_records": len(audit), "unresolved_identifiers": 0,
    }


def rank_band(rank: int | None) -> str:
    """Return disjoint rank bands, preserving outside-universe reference positives."""
    if rank is None:
        return "outside_candidates"
    for cutoff, name in ((20, "1-20"), (100, "21-100"), (500, "101-500"), (1000, "501-1000")):
        if rank <= cutoff:
            return name
    return ">1000"


class EvidenceIndex:
    """Index annotations, active-seed edges and directed topological reachability."""

    def __init__(
        self, nodes: pd.DataFrame, transition: csr_matrix, hpo_gene: csr_matrix,
        gene_gene: csr_matrix, gene_pathway: csr_matrix,
    ) -> None:
        size = len(nodes)
        if (nodes.node_index.tolist() != list(range(size))
                or nodes.duplicated(["node_type", "node_id"]).any()
                or any(m.shape != (size, size) for m in (transition, hpo_gene, gene_gene, gene_pathway))):
            raise ValueError("Invalid node identities or matrix dimensions")
        for matrix in (transition, hpo_gene, gene_gene, gene_pathway):
            if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
                raise ValueError("Invalid matrix weights")
        self.transition = transition.tocsr(copy=True)
        self.transition.eliminate_zeros()
        self.hpo_gene = hpo_gene.tocsr(copy=True)
        self.hpo_gene.eliminate_zeros()
        self.genes = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy()
        self.gene_ids = tuple(nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str))
        self.phenotypes = nodes.node_type.eq("phenotype").to_numpy()
        if not np.allclose(np.asarray(transition.sum(axis=1)).ravel(), 1., atol=1e-12, rtol=1e-12):
            raise ValueError("Transition must be row stochastic")
        self.annotation_count = np.asarray(self.hpo_gene[:, self.genes].getnnz(axis=0)).ravel()
        self.annotation_weight = np.asarray(self.hpo_gene[:, self.genes].sum(axis=0)).ravel()
        gene_gene = gene_gene.tocsr(copy=True)
        gene_gene.eliminate_zeros()
        gene_pathway = gene_pathway.tocsr(copy=True)
        gene_pathway.eliminate_zeros()
        self.ppi_degree = np.asarray(gene_gene[self.genes].getnnz(axis=1)).ravel()
        self.pathway_degree = np.asarray(gene_pathway[self.genes].getnnz(axis=1)).ravel()
        # Condense strongly connected components. Unlike an undirected component
        # check, this remains valid if a future frozen graph has directed edges.
        _, self.components = connected_components(self.transition, directed=True, connection="strong")
        coo = self.transition.tocoo()
        src, dst = self.components[coo.row], self.components[coo.col]
        cross = src != dst
        self.successors: dict[int, set[int]] = {}
        for a, b in zip(src[cross], dst[cross], strict=True):
            self.successors.setdefault(int(a), set()).add(int(b))
        self.reach_cache: dict[tuple[int, ...], np.ndarray] = {}

    def query(self, seed: np.ndarray) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Describe one normalized HPO query without using disease-gene labels."""
        seed = np.asarray(seed, dtype=float)
        if (seed.shape != (len(self.components),) or not np.isfinite(seed).all()
                or (seed < 0).any() or not np.isclose(seed.sum(), 1.)
                or np.any((seed > 0) & ~self.phenotypes)):
            raise ValueError("Invalid HPO seed vector")
        active = np.flatnonzero(seed > 0)
        key = tuple(sorted(set(self.components[active].tolist())))
        if key not in self.reach_cache:
            visited = set(key)
            stack = list(key)
            while stack:
                for successor in self.successors.get(stack.pop(), ()):
                    if successor not in visited:
                        visited.add(successor)
                        stack.append(successor)
            self.reach_cache[key] = np.isin(self.components[self.genes], sorted(visited))
        direct = self.hpo_gene[active][:, self.genes]
        mass = np.asarray(self.transition.transpose() @ seed).ravel()[self.genes]
        features = pd.DataFrame({
            "gene_id": self.gene_ids,
            "background_hpo_annotations": self.annotation_count,
            "background_annotation_weight": self.annotation_weight,
            "exact_active_query_edges": np.asarray(direct.getnnz(axis=0)).ravel(),
            "one_step_seed_mass": mass,
            "seed_reachable": self.reach_cache[key],
            "ppi_degree": self.ppi_degree, "pathway_degree": self.pathway_degree,
        })
        return features, {
            "active_seed_hpos": len(active),
            "active_seed_hpos_with_gene_edges": int((np.asarray(direct.getnnz(axis=1)).ravel() > 0).sum()),
            "exact_query_candidate_genes": int((features.exact_active_query_edges > 0).sum()),
            "seed_reachable_candidate_genes": int(features.seed_reachable.sum()),
            "one_step_candidate_mass": float(mass.sum()),
        }


def diagnose_query(
    ranking: pd.DataFrame, positives: set[str], features: pd.DataFrame,
    query_qc: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Partition failure stages using frozen predictions and post-hoc positives."""
    genes = set(features.gene_id)
    if (not positives or len(ranking) != len(genes) or set(ranking.gene_id) != genes
            or ranking.gene_id.duplicated().any() or features.gene_id.duplicated().any()
            or not np.isfinite(ranking.raw_rwr_score).all() or ranking.raw_rwr_score.lt(0).any()
            or ranking["rank"].tolist() != list(range(1, len(genes) + 1))):
        raise ValueError("Incomplete or invalid ranking/features/reference")
    order = ranking.assign(numeric_id=ranking.gene_id.astype("int64")).sort_values(
        ["raw_rwr_score", "numeric_id"], ascending=[False, True], kind="stable",
    )
    if order.gene_id.tolist() != ranking.gene_id.tolist():
        raise ValueError("Ranking score/tie order changed")
    indexed = ranking.set_index("gene_id")
    fi = features.set_index("gene_id")
    values = ranking.raw_rwr_score.to_numpy()
    positive_rows = []
    for gene in sorted(positives, key=int):
        row: dict[str, Any] = {"gene_id": gene, "in_candidates": gene in genes}
        if gene in genes:
            rank = int(indexed.loc[gene, "rank"])
            score = float(indexed.loc[gene, "raw_rwr_score"])
            row.update(fi.loc[gene].to_dict())
            row.update({
                "rank": rank, "raw_rwr_score": score,
                "score_tie_first_rank": int(np.searchsorted(-values, -score, side="left")) + 1,
                "score_tie_last_rank": int(np.searchsorted(-values, -score, side="right")),
            })
            row["evidence_layer"] = (
                "unreachable" if not row["seed_reachable"] else
                "exact_active_query_annotation" if row["exact_active_query_edges"] > 0 else
                "other_hpo_annotation" if row["background_hpo_annotations"] > 0 else "network_only"
            )
        else:
            rank = None
            row.update({"rank": None, "raw_rwr_score": None, "seed_reachable": False,
                        "background_hpo_annotations": 0, "exact_active_query_edges": 0,
                        "one_step_seed_mass": 0., "evidence_layer": "outside_candidates"})
        row["rank_band"] = rank_band(rank)
        positive_rows.append(row)
    details = pd.DataFrame(positive_rows)
    covered = details.loc[details.in_candidates]
    metric = evaluate_positive_ranks(
        covered["rank"], candidate_gene_count=len(genes),
        reference_positive_count=len(positives), recall_ks=(10, 20, 500),
    )
    best = metric["best_positive_rank"]
    annotated = int(covered.background_hpo_annotations.gt(0).sum())
    reachable = int(covered.seed_reachable.sum())
    stage = (
        "outside_candidates" if best is None else
        "top20_hit" if best <= 20 else
        "no_seed_reachable_positive" if not reachable else
        "no_annotated_positive" if not annotated else
        "annotated_outside_top500" if best > 500 else "annotated_rank21_to500"
    )
    return {
        **metric, **query_qc, "candidate_positives": len(covered),
        "reference_positives": len(positives), "annotated_positives": annotated,
        "exact_query_positives": int(covered.exact_active_query_edges.gt(0).sum()),
        "reachable_positives": reachable, "positive_score_positives": int(covered.raw_rwr_score.gt(0).sum()),
        "positive_one_step_mass": float(covered.one_step_seed_mass.sum()),
        "positive_final_score_mass": float(covered.raw_rwr_score.sum()),
        "first_positive_band": rank_band(best), "failure_stage": stage,
    }, details


def paired_diseases(frame: pd.DataFrame) -> pd.DataFrame:
    """Pair both arms without changing cohort membership or hiding regressions."""
    keys = ["disease_id", "fold"]
    if frame.duplicated([*keys, "arm"]).any() or set(frame.arm) != {"cohort_only", "all_disease"}:
        raise ValueError("Invalid arm/query pairs")
    left = frame.loc[frame.arm.eq("cohort_only")].drop(columns="arm")
    right = frame.loc[frame.arm.eq("all_disease")].drop(columns="arm")
    paired = left.merge(right, on=keys, suffixes=("_cohort", "_all"), validate="1:1", how="outer", indicator=True)
    if not paired["_merge"].eq("both").all():
        raise ValueError("Missing paired query")
    paired = paired.drop(columns="_merge")
    paired["mrr_delta"] = paired.mrr_all - paired.mrr_cohort
    paired["direction"] = np.select(
        [paired.mrr_delta.gt(0), paired.mrr_delta.lt(0)], ["higher", "lower"], default="equal",
    )
    paired["annotation_gain"] = paired.annotated_positives_all - paired.annotated_positives_cohort
    paired["exact_query_gain"] = paired.exact_query_positives_all - paired.exact_query_positives_cohort
    paired["positive_one_step_mass_delta"] = paired.positive_one_step_mass_all - paired.positive_one_step_mass_cohort
    paired["positive_final_score_mass_delta"] = paired.positive_final_score_mass_all - paired.positive_final_score_mass_cohort
    return paired.sort_values(["direction", "mrr_delta", "disease_id"], kind="stable").reset_index(drop=True)
