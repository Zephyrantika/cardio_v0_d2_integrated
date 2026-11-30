"""V2 execution adapter: normalize pandas metric mappings before exact checks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from cardio_mechanism_system.evidence_resolution_ranking import CANDIDATES, EvidenceResolutionRanking, fusion_scores
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files
from cardio_mechanism_system.shared_supervision import query_metrics
from cardio_mechanism_system.shared_supervision_transfer import preserve_historical_scores


def assert_metric_identity(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Accept paired missing ranks only when all positives lie outside candidates.

    Every numeric metric remains exactly equal; this is not a tolerance rule.
    The return value records an explicitly accepted missing-rank identity.
    """
    expected = dict(expected)
    missing_rank = False
    for field, value in actual.items():
        if field not in expected:
            raise ValueError("Parent metric field missing: "+field)
        other = expected[field]
        if field == "first_positive_rank" and pd.isna(value) and pd.isna(other):
            for record in (actual, expected):
                if (record["candidate_positive_genes"] != 0 or record["positive_genes"] <= 0
                        or record["outside_candidate_positives"] != record["positive_genes"]
                        or any(record[key] != 0 for key in record if key == "mrr" or key.startswith(("hit_at_", "recall_at_", "top")))):
                    raise ValueError("Missing rank contradicts candidate/zero-metric contract")
            missing_rank = True
        elif pd.isna(value) or pd.isna(other) or value != other:
            raise ValueError("Retrospective parent metric changed: "+field)
    return missing_rank


class V2CompatibleEvidenceResolutionRanking(EvidenceResolutionRanking):
    """Keep sealed science intact and bind a finite execution correction."""

    def freeze(self) -> None:
        super().freeze()
        target = self.out/"execution_compatibility_freeze_v2.json"
        if target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
            verify_files(self.root, record["inputs"])
        else:
            files = [Path(__file__).resolve(), self.root/"scripts/run_cardio_evidence_resolution_compatible_v2.py",
                self.root/"tests/cardio_system/test_evidence_resolution_transfer_compatibility_v2.py",
                self.root/"docs/cardio_evidence_resolution_transfer_compatibility_v2_20261124.md",
                self.root/"src/cardio_mechanism_system/evidence_resolution_transfer_compatibility.py",
                self.root/"scripts/run_cardio_evidence_resolution_compatible.py",
                self.root/"tests/cardio_system/test_evidence_resolution_transfer_compatibility.py",
                self.root/"docs/cardio_evidence_resolution_transfer_compatibility_20261124.md",
                self.out/"execution_compatibility_freeze.json"]
            files += [self.out/name for name in ("input_freeze.json", "final_rule_lock.json", "ranking_complete.json", "counterfactual_complete.json")]
            record = dict(status="frozen", reason="normalize_parent_pandas_Series_to_named_mapping_before_the_v1_exact_metric_check",
                v1_failed_without_completing_transfer=True, v1_failure="Pandas_Series_iteration_yields_values_not_field_names",
                original_failed_disease="MONDO:0008818", original_failed_scope="original_16606",
                original_frozen_scientific_files_changed=False, rules_or_selection_changed=False,
                comparison="all_fields_exact_except_both_missing_first_rank_with_zero_candidate_positive_and_all_metrics_zero",
                inputs=relative_files(self.root, files))
            write_json(target, record)
        self.inputs.update(record["inputs"])
        self.inputs[target.relative_to(self.root).as_posix()] = file_hash(target)

    def retrospective(self) -> None:
        """Repeat the original transfer contract with explicit missing-rank audit."""
        if self.done("retrospective"):
            return
        locked = json.loads((self.out/"final_rule_lock.json").read_text(encoding="utf-8"))
        benchmark = self.source.c["benchmark"]
        assignments = pd.read_parquet(self.root/benchmark["assignments"]).set_index("disease_id")
        phenotype = pd.read_parquet(self.root/benchmark["original_queries"])
        queries = {str(d): set(t.hpo_id.astype(str)) for d, t in phenotype.groupby("disease_id")}
        labels = pd.read_parquet(self.root/benchmark["original_labels"])
        positives = {str(d): set(t.gene_id.astype(str)) for d, t in labels.groupby("disease_id")}
        original = pd.read_parquet(self.root/benchmark["candidates"]).gene_id.astype(str).to_numpy()
        _, candidate_audit = preserve_historical_scores(original, self.source.candidates, np.zeros(len(self.source.candidates)))
        rows, null_rows, paths = [], [], [self.save("historical_candidate_audit", candidate_audit)]
        reference = pd.read_parquet(self.expanded/"retrospective_metrics.parquet").set_index(["disease_id", "candidate_scope", "method"])
        for batch, semantic, c0 in self.score_context("final_shared_background", sorted(assignments.index), queries):
            for column, disease in enumerate(batch):
                old_c0, _ = preserve_historical_scores(original, self.source.candidates, c0[:, column])
                old_semantic, _ = preserve_historical_scores(original, self.source.candidates, semantic[:, column])
                for scope, genes, a, b in (("original_16606", original, old_c0, old_semantic),
                        ("expanded_65692", self.source.candidates, c0[:, column], semantic[:, column])):
                    for method in ("C0", "semantic_max", *CANDIDATES):
                        values = a if method == "C0" else b if method == "semantic_max" else fusion_scores(genes, a, b, method)
                        metric = query_metrics(genes, values, positives[disease])
                        if method in {"C0", "semantic_max"}:
                            accepted = assert_metric_identity(metric, reference.loc[(disease, scope, method)])
                            null_rows.append(dict(disease_id=disease, candidate_scope=scope, method=method,
                                all_fields_exact=True, paired_missing_rank=accepted,
                                candidate_positive_genes=metric["candidate_positive_genes"],
                                outside_candidate_positives=metric["outside_candidate_positives"], positive_genes=metric["positive_genes"]))
                        row = dict(role="retrospective_exposed_benchmark", outer_fold=int(assignments.loc[disease, "fold"]),
                            disease_id=disease, family_id=str(assignments.loc[disease, "disease_family_id"]), candidate_scope=scope, method=method, **metric)
                        rows.append(row)
                        if method == locked["method"]:
                            rows.append(dict(row, method="inner_selected_rule", selected_rule=method))
        table = pd.DataFrame(rows)
        summary = table.groupby(["candidate_scope", "method"]).agg(diseases=("disease_id", "size"), mrr=("mrr", "mean"),
            hit_at_10=("hit_at_10", "mean"), hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"),
            median_first_positive_rank=("first_positive_rank", "median")).reset_index()
        null_audit = pd.DataFrame(null_rows)
        paths += [self.save("retrospective_metrics", table), self.save("retrospective_summary", summary),
            self.save("retrospective_parent_identity_audit", null_audit), self.out/"execution_compatibility_freeze_v2.json"]
        self.complete("retrospective", paths, diseases=len(assignments), original_query_pairs=len(phenotype), positive_pairs=len(labels),
            old_candidates=len(original), missing_candidates=int((~candidate_audit.in_current_graph).sum()),
            selected_method_locked_before_scores=True, all_baseline_fields_exact=True,
            accepted_paired_missing_rank_rows=int(null_audit.paired_missing_rank.sum()), execution_only_compatibility=True)
