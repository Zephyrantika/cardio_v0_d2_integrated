"""Frozen-model transfer preserving the complete historical candidate universe.

The newer graph omits some IDs present in the old 16,606-candidate registry.
They remain ranked, explicitly unsupported with score zero. No ID is guessed,
remapped or removed, and the model fit/code frozen earlier stays unchanged.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.shared_supervision import (
    FEATURES, SharedSupervisionCycle, query_metrics,
)

LOGGER = logging.getLogger(__name__)


def preserve_historical_scores(
    historical_ids: np.ndarray, current_ids: np.ndarray, current_scores: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Preserve unsupported historical candidates and audit every score mapping."""
    old, new, scores = np.asarray(historical_ids, str), np.asarray(current_ids, str), np.asarray(current_scores, float)
    if (len(set(old)) != len(old) or len(set(new)) != len(new) or scores.shape != new.shape
            or not np.isfinite(scores).all()):
        raise ValueError("Invalid historical/current ranking universe")
    lookup = dict(zip(new, scores, strict=True))
    result = np.asarray([lookup.get(g, 0.) for g in old], float)
    audit = pd.DataFrame(dict(gene_id=old, in_historical_candidates=True,
        in_current_graph=np.isin(old, new), score=result))
    audit["decision"] = np.where(audit.in_current_graph, "exact_canonical_id_score",
        "retained_historical_id_absent_from_current_graph_zero_support")
    return result, audit


class TransferCompatibleSharedCycle(SharedSupervisionCycle):
    """Continue after model lock without rewriting its source/input freeze."""

    def extension_paths(self) -> list[Path]:
        return [Path(__file__).resolve(), self.root/"scripts/run_cardio_shared_supervision_transfer.py",
                self.root/"tests/cardio_system/test_shared_supervision_transfer.py"]

    def input_paths(self) -> list[Path]:
        return sorted(set(super().input_paths()+self.extension_paths()))

    def freeze_transfer(self) -> None:
        """Freeze compatibility rule before transfer, after unchanged model lock."""
        path = self.out/"transfer_input_freeze.json"
        paths = self.extension_paths()+[self.out/"locked_model.json"]
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            for name, expected in value["inputs"].items():
                if file_hash(self.root/name) != expected:
                    raise ValueError(f"Changed pre-transfer input: {name}")
        else:
            write_json(path, dict(frozen_before_transfer=True, model_previously_locked=True,
                reason="204_historical_candidates_not_present_in_current_graph_no_labels_among_them",
                compatibility_rule="retain_original_candidates_missing_exact_id_scores_zero_no_guessed_mapping",
                inputs={p.relative_to(self.root).as_posix(): file_hash(p) for p in paths}))

    def complete_locked_transfer(self) -> None:
        """Use completed nested development and previously locked weights once."""
        if (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        preparation = self.prepare()
        if not preparation["eligible_for_training"]:
            raise ValueError("Transfer requires successful development eligibility")
        for outer in range(self.c["families"]["folds"]):
            self.verify_receipt(f"outer_{outer}_complete")
        locked = json.loads((self.out/"locked_model.json").read_text(encoding="utf-8"))
        if locked["features"] != list(FEATURES) or not locked["fixed_before_benchmark"]:
            raise ValueError("Model was not locked under the registered feature contract")
        weights = np.asarray(locked["coefficients"], float)
        self.freeze_transfer()
        assert self.families is not None
        training = set(self.families.loc[self.families.eligible, "disease_id"])
        retrospective = self.retrospective(training, weights)
        self.save("retrospective_metrics", retrospective)
        self.save("retrospective_summary", self.summarize(retrospective))
        development = pd.read_parquet(self.proc/"per_disease_metrics.parquet")
        by_fold = development.groupby(["outer_fold", "method"]).mrr.mean().unstack()
        improved = int((by_fold.pairwise_linear > by_fold.semantic_max).sum())
        overall = development.groupby("method")[["hit_at_20", "recall_at_500"]].mean()
        intervals = pd.read_parquet(self.proc/"paired_family_intervals.parquet")
        delta_ci = intervals.loc[intervals.comparator.eq("semantic_max")].iloc[0]
        qualified = (improved >= 2 and overall.loc["pairwise_linear", "hit_at_20"] >= overall.loc["semantic_max", "hit_at_20"]
            and overall.loc["pairwise_linear", "recall_at_500"] >= overall.loc["semantic_max", "recall_at_500"] and delta_ci.ci_low > 0)
        write_json(self.out/"decision.json", dict(status="development_gain_candidate" if qualified else "no_supported_learning_upgrade",
            model_trained=True, features=len(FEATURES), improved_mrr_folds=improved,
            default_changed=False, independent_validation=False, functional_improvement_established=False,
            final_training_diseases=len(training), shared_source_diseases=len(self.phenotype_sets),
            retrospective_diseases=retrospective.disease_id.nunique(), model_candidate_only=bool(qualified),
            transfer_compatibility_layer=True, historical_candidates_preserved=True))
        self.freeze_transfer()
        self.finish(preparation)

    def retrospective(self, training: set[str], weights: np.ndarray) -> pd.DataFrame:
        """Complete original queries/labels/candidates including unsupported IDs."""
        b = self.c["benchmark"]
        assignments = pd.read_parquet(self.root/b["assignments"])
        ids = set(assignments.disease_id)
        p = pd.read_parquet(self.root/b["phenotypes"])
        original_p = pd.read_parquet(self.root/b["original_queries"])
        source_pairs = set(map(tuple, p.loc[p.disease_id.isin(ids), ["disease_id", "hpo_id"]].drop_duplicates().astype(str).to_numpy()))
        original_pairs = set(map(tuple, original_p.loc[original_p.disease_id.isin(ids), ["disease_id", "hpo_id"]].drop_duplicates().astype(str).to_numpy()))
        self.save("retrospective_query_identity", pd.DataFrame(dict(disease_id=d, hpo_id=h,
            in_source_expansion=(d, h) in source_pairs, in_original_benchmark=(d, h) in original_pairs,
            used_as_query=(d, h) in original_pairs) for d, h in sorted(source_pairs | original_pairs)))
        queries = {str(d): set(t.hpo_id.astype(str)) for d, t in original_p.groupby("disease_id")}
        source_g = pd.read_parquet(self.root/b["genes"])
        g = pd.read_parquet(self.root/b["original_labels"])
        source_labels = set(map(tuple, source_g.loc[source_g.disease_id.isin(ids), ["disease_id", "gene_id"]].drop_duplicates().astype(str).to_numpy()))
        original_labels = set(map(tuple, g.loc[g.disease_id.isin(ids), ["disease_id", "gene_id"]].drop_duplicates().astype(str).to_numpy()))
        self.save("retrospective_label_identity", pd.DataFrame(dict(disease_id=d, gene_id=gene,
            in_source_expansion=(d, gene) in source_labels, in_original_benchmark=(d, gene) in original_labels)
            for d, gene in sorted(source_labels | original_labels)))
        if source_labels != original_labels or ids & training:
            raise ValueError("Benchmark label identity/shared training isolation failed")
        positives = {str(d): set(t.gene_id.astype(str)) for d, t in g.groupby("disease_id")}
        fold_audits = []
        for fold in range(5):
            allowed = set(pd.read_parquet(self.root/f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet").disease_id)
            embargo = set(pd.read_parquet(self.root/f"data/processed/background_expansion/fold_{fold}/embargo.parquet").disease_id)
            fold_audits.append(dict(fold=fold, shared_training_diseases=len(training),
                outside_fold_allowed=len(training-allowed), embargo_overlap=len(training & embargo),
                test_query_overlap=len(ids & training)))
            if not training <= allowed or training & embargo:
                raise ValueError("Shared final training violates original-fold isolation")
        self.save("retrospective_fold_leakage_audit", pd.DataFrame(fold_audits))
        original = pd.read_parquet(self.root/b["candidates"]).gene_id.astype(str).to_numpy()
        _, audit = preserve_historical_scores(original, self.candidates, np.zeros(len(self.candidates)))
        audit["is_original_benchmark_positive"] = audit.gene_id.isin({gene for _, gene in original_labels})
        self.save("historical_candidate_compatibility_audit", audit)
        write_json(self.out/"historical_candidate_compatibility_counts.json", dict(
            input_historical_candidates=len(original), output_historical_candidates=len(original), removed_records=0,
            exact_current_graph_matches=int(audit.in_current_graph.sum()),
            unresolved_identifiers=int((~audit.in_current_graph).sum()),
            absent_positive_gene_ids=int((~audit.in_current_graph & audit.is_original_benchmark_positive).sum()),
            missing_ids_policy="retained_and_zero_supported_no_guessing"))
        background = self.background(training, "final_shared_background")
        info, rows = assignments.set_index("disease_id"), []
        for disease, features in self.feature_batches(background, sorted(ids), queries, batch_size=self.c["batch_size"]):
            for method, scores in self.scores(features, weights).items():
                historical_scores, _ = preserve_historical_scores(original, self.candidates, scores)
                for scope, genes, values in (("original_16606", original, historical_scores),
                                             ("expanded_65692", self.candidates, scores)):
                    rows.append(dict(stage="retrospective_exposed_benchmark", outer_fold=int(info.loc[disease, "fold"]),
                        disease_id=disease, family_id=str(info.loc[disease, "disease_family_id"]), method=method,
                        candidate_scope=scope, **query_metrics(genes, values, positives[disease])))
        return pd.DataFrame(rows)
