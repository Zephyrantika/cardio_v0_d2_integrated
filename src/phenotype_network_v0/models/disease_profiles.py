"""Disease-preserving Resnik/BMA retrieval on strictly permitted annotations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.models.retrieval_diagnostics import GeneSemanticIndex


class DiseaseProfileIndex:
    """Compare disease profiles, then take maximum permitted disease score per gene.

    This is not HiPhive reimplementation. It reuses the independently tested sparse
    Resnik engine with disease identifiers as profile keys, without merging the
    phenotypes of different diseases that happen to share a gene.
    """

    def __init__(
        self, hpo_edges: pd.DataFrame, ic: pd.DataFrame, phenotypes: pd.DataFrame,
        genes: pd.DataFrame, candidates: tuple[str, ...], *,
        allowed: set[str], blocked: set[str],
    ) -> None:
        if allowed & blocked:
            raise ValueError("Allowed disease set overlaps embargo")
        if not set(phenotypes.disease_id) <= allowed or not set(genes.disease_id) <= allowed:
            raise ValueError("Forbidden disease in profile inputs")
        if (not np.isfinite(phenotypes.frequency_weight).all()
                or phenotypes.frequency_weight.lt(0).any()):
            raise ValueError("Invalid phenotype frequency")
        if (len(set(candidates)) != len(candidates)
                or any(not gene.isdigit() or int(gene) <= 0 for gene in candidates)):
            raise ValueError("Expected unique positive numeric candidate IDs")
        ic_lookup = ic.set_index("hpo_id").ic
        if not set(phenotypes.hpo_id) <= set(ic_lookup.index):
            raise ValueError("Unknown profile HPO")
        # Match the original expanded edges: zero-IC terms do not form positive
        # annotations and must not create a representation-only coverage gain.
        eligible = (
            phenotypes.frequency_weight.gt(0)
            & phenotypes.hpo_id.map(ic_lookup).gt(0)
        )
        selected = phenotypes.loc[eligible].copy()
        links = genes.loc[genes.gene_id.isin(candidates)].copy()
        usable = set(selected.disease_id) & set(links.disease_id)
        self.diseases = tuple(sorted(usable))
        self.candidates = candidates
        profile_rows = selected.loc[selected.disease_id.isin(usable), ["disease_id", "hpo_id"]]
        profile_rows = profile_rows.drop_duplicates().rename(columns={"disease_id": "gene_id"})
        profile_rows["weight"] = 1.
        self.index = GeneSemanticIndex(hpo_edges, ic, profile_rows, self.diseases)
        self.profile_terms = {
            str(disease): set(rows.hpo_id) for disease, rows in
            selected.loc[selected.disease_id.isin(usable)].groupby("disease_id")
        }
        disease_index = {disease: i for i, disease in enumerate(self.diseases)}
        candidate_index = {gene: i for i, gene in enumerate(candidates)}
        retained_links = links.loc[links.disease_id.isin(usable), ["disease_id", "gene_id"]].drop_duplicates()
        self.link_disease = np.array([disease_index[d] for d in retained_links.disease_id], dtype=int)
        self.link_gene = np.array([candidate_index[g] for g in retained_links.gene_id], dtype=int)
        self.gene_profile_indices: dict[int, np.ndarray] = {
            int(gene): self.link_disease[self.link_gene == gene]
            for gene in sorted(set(self.link_gene))
        }
        self.qc: dict[str, Any] = {
            "input_phenotype_records": len(phenotypes),
            "input_gene_records": len(genes),
            "output_unique_disease_hpo": len(profile_rows),
            "output_unique_disease_gene": len(retained_links),
            "positive_ic_disease_models": len(self.diseases),
            "annotated_candidates": len(self.gene_profile_indices),
            "removed_nonpositive_frequency_or_ic": int((~eligible).sum()),
            "unresolved_identifiers": 0, "embargo_overlap": 0,
            "aggregation": "maximum_symmetric_resnik_bma_across_permitted_disease_profiles",
        }
        # Full source-row decisions, not just totals, are retained for callers.
        self.phenotype_decisions = phenotypes.copy()
        self.phenotype_decisions["decision"] = np.select(
            [~eligible, ~phenotypes.disease_id.isin(usable)],
            ["nonpositive_frequency_or_training_ic", "no_candidate_gene_profile"],
            default="retained_profile_annotation",
        )
        duplicates = self.phenotype_decisions.loc[
            self.phenotype_decisions.decision.eq("retained_profile_annotation")
        ].duplicated(["disease_id", "hpo_id"])
        self.phenotype_decisions.loc[duplicates.index[duplicates], "decision"] = "duplicate_profile_pair"
        self.gene_decisions = genes.copy()
        self.gene_decisions["decision"] = np.select(
            [~genes.gene_id.isin(candidates), ~genes.disease_id.isin(usable)],
            ["outside_fixed_candidates", "no_positive_ic_phenotype_profile"],
            default="retained_profile_gene",
        )
        duplicates = self.gene_decisions.loc[
            self.gene_decisions.decision.eq("retained_profile_gene")
        ].duplicated(["disease_id", "gene_id"])
        self.gene_decisions.loc[duplicates.index[duplicates], "decision"] = "duplicate_gene_disease_pair"
        self.qc["phenotype_decision_counts"] = {
            str(key): int(count) for key, count in self.phenotype_decisions.decision.value_counts().items()
        }
        self.qc["gene_decision_counts"] = {
            str(key): int(count) for key, count in self.gene_decisions.decision.value_counts().items()
        }

    def score(self, query: pd.DataFrame) -> tuple[np.ndarray, list[str | None], np.ndarray]:
        """Return gene scores, lexicographically first best model, and all model scores."""
        model_scores = self.index.score(query)["semantic_bma"]
        values = np.zeros(len(self.candidates))
        if len(self.link_gene):
            np.maximum.at(values, self.link_gene, model_scores[self.link_disease])
        best: list[str | None] = [None] * len(self.candidates)
        for gene, indices in self.gene_profile_indices.items():
            if values[gene] > 0:
                tied = indices[model_scores[indices] == values[gene]]
                best[gene] = min(self.diseases[int(i)] for i in tied)
        return values, best, model_scores
