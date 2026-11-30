"""Expand safe disease donors while preserving the sealed supervision experiment.

Only the background donor universe changes. Development families, comparison
gene IDs, feature definitions, loss, coefficients' constraints and seeds are
inherited from the frozen reference experiment.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.shared_supervision import (
    Background, FEATURES, ancestor_sets, blocked_diseases, read_mondo_parents,
)
from cardio_mechanism_system.shared_supervision_transfer import TransferCompatibleSharedCycle

LOGGER = logging.getLogger(__name__)


def observed_rss_bytes() -> int:
    """Return optional process RSS; zero is explicitly marked unavailable."""
    try:
        import psutil
    except ImportError:
        return 0
    return int(psutil.Process().memory_info().rss)


def recompute_fixed_comparisons(
    reference: pd.DataFrame, features: np.ndarray, candidates: np.ndarray,
    positives: set[str], known_labels: set[str], *, seed: int,
) -> pd.DataFrame:
    """Keep every reference comparison and metadata value, replacing only deltas."""
    genes = np.asarray(candidates, str)
    lookup = {gene: index for index, gene in enumerate(genes)}
    values = np.asarray(features, float)
    if values.shape != (len(genes), len(FEATURES)) or not np.isfinite(values).all():
        raise ValueError("Invalid fixed-comparison feature matrix")
    if reference.empty or len(set(reference.disease_id)) != 1 or not reference.seed.eq(seed).all():
        raise ValueError("Reference comparison disease/seed contract changed")
    if set(reference.positive_gene_id.astype(str)) != positives:
        raise ValueError("Reference positive labels changed")
    comparisons = set(reference.comparison_gene_id.astype(str))
    if comparisons & known_labels or not (comparisons | positives) <= set(genes):
        raise ValueError("Reference comparison includes known label or unavailable candidate")
    if reference.duplicated(["positive_gene_id", "comparison_gene_id"]).any():
        raise ValueError("Duplicate fixed reference comparisons")
    result = reference.copy()
    positive_ix = np.asarray([lookup[str(g)] for g in reference.positive_gene_id], int)
    comparison_ix = np.asarray([lookup[str(g)] for g in reference.comparison_gene_id], int)
    differences = values[positive_ix]-values[comparison_ix]
    for column, feature in enumerate(FEATURES):
        result["delta_"+feature] = differences[:, column]
    return result


class ExpandedDonorSupervisionCycle(TransferCompatibleSharedCycle):
    """One-factor donor restoration with unchanged reference supervision design."""

    def __init__(self, root: Path, config: Path) -> None:
        super().__init__(root, config)
        self.reference_proc = self.root/self.c["reference_processed"]
        self.reference_out = self.root/self.c["reference_output"]
        self.donor_universe: set[str] = set()
        self.raw_donor_universe: set[str] = set()
        self.original_shared_allowed: set[str] = set()
        self.mapping_qualified_donors: set[str] = set()
        self.original_forbidden: set[str] = set()
        self._reference_samples: dict[str, pd.DataFrame] = {}
        self._background_names: dict[int, str] = {}

    def save(self, name: str, table: pd.DataFrame) -> Path:
        """Fail closed if fold assignment or any sampled comparison ID changes."""
        if re.fullmatch(r"outer_\d+/crossfit_assignment", name):
            expected = pd.read_parquet(self.reference_proc/(name+".parquet"))
            pd.testing.assert_frame_equal(table.reset_index(drop=True), expected.reset_index(drop=True))
        if re.fullmatch(r"outer_\d+/(inner_\d+/sampled_comparisons|validation_comparisons)", name):
            expected = pd.read_parquet(self.reference_proc/(name+".parquet"))
            metadata = [column for column in expected if not column.startswith("delta_")]
            pd.testing.assert_frame_equal(table[metadata].reset_index(drop=True), expected[metadata].reset_index(drop=True))
            audit_path = (self.proc/name).with_suffix(".fixed_comparison_audit.json")
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(audit_path, dict(reference_rows=len(expected), output_rows=len(table),
                changed_comparison_ids=0, changed_positive_ids=0, changed_metadata_values=0,
                reference_design_probability_reused_not_new_sampling_probability=True,
                removed_records=0, unresolved_identifiers=0))
        return super().save(name, table)

    def extension_paths(self) -> list[Path]:
        return super().extension_paths()+[
            Path(__file__).resolve(),
            self.root/"scripts/run_cardio_expanded_donors.py",
            self.root/"tests/cardio_system/test_expanded_donor_supervision.py",
            self.root/"tests/cardio_system/test_graph_alignment_isolation.py",
            self.root/"tests/cardio_system/test_shared_supervision_cycle.py",
            self.root/self.c["protocol_document"],
        ]

    def input_paths(self) -> list[Path]:
        paths = super().input_paths()+[self.root/self.c["reference_config"],
            self.reference_out/"completion_manifest.json"]
        manifest = json.loads((self.reference_out/"completion_manifest.json").read_text(encoding="utf-8"))
        paths.extend(self.root/name for name in manifest["outputs"])
        return sorted(set(paths))

    def prepare(self) -> dict[str, Any]:
        """Reuse the exact reference family registry, never repartition giant groups."""
        self.freeze_inputs()
        reference_config = json.loads((self.root/self.c["reference_config"]).read_text(encoding="utf-8"))
        for key in ("seed", "shared_input", "baseline_config", "hpo_edges", "mondo", "families",
                    "model", "crossfit_folds", "batch_size", "solver", "benchmark"):
            if self.c[key] != reference_config[key]:
                raise ValueError(f"Single-factor reference setting changed: {key}")
        reference_manifest = json.loads((self.reference_out/"completion_manifest.json").read_text(encoding="utf-8"))
        for role in ("inputs", "outputs"):
            for name, expected in reference_manifest[role].items():
                if file_hash(self.root/name) != expected:
                    raise ValueError(f"Reference sealed {role} changed: {name}")
        self.families = pd.read_parquet(self.reference_proc/"family_assignments.parquet")
        parents, obsolete = read_mondo_parents(self.root/self.c["mondo"])
        # Include all source diseases, including excluded groups and unplaced
        # donors, when finding descendants of a held-out specific anchor.
        self.mondo_ancestors = ancestor_sets(parents, set(self.phenotype_sets) | set(self.positive_sets))
        self.raw_donor_universe = set(self.positive_sets) & set(self.phenotype_sets)
        self.mapping_qualified_donors = {d for d in self.raw_donor_universe
            if d in parents and d not in obsolete
            and self.c["families"]["root"] in self.mondo_ancestors.get(d, set())}
        reference_positive = pd.read_parquet(self.reference_proc/"qualified_positive_pairs.parquet")
        if set(map(tuple, reference_positive[["disease_id", "gene_id"]].to_numpy())) != set(map(tuple, self.qualified[["disease_id", "gene_id"]].to_numpy())):
            raise ValueError("Reference label qualification changed")
        original_queries = set(pd.read_parquet(self.root/self.c["benchmark"]["assignments"]).disease_id)
        original_scopes = []
        for fold in range(5):
            allowed = set(pd.read_parquet(self.root/f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet").disease_id)
            embargo = set(pd.read_parquet(self.root/f"data/processed/background_expansion/fold_{fold}/embargo.parquet").disease_id)
            original_scopes.append((fold, allowed, embargo))
        self.original_shared_allowed = set.intersection(*(allowed for _, allowed, _ in original_scopes))
        self.original_forbidden = set.union(*(embargo for _, _, embargo in original_scopes)) | original_queries
        self.donor_universe = (self.raw_donor_universe & self.original_shared_allowed
            & self.mapping_qualified_donors)-self.original_forbidden
        audits = [dict(fold=fold, donor_diseases=len(self.donor_universe),
            outside_original_allowed=len(self.donor_universe-allowed),
            original_embargo_overlap=len(self.donor_universe & embargo),
            original_query_overlap=len(self.donor_universe & original_queries))
            for fold, allowed, embargo in original_scopes]
        summary = json.loads((self.reference_out/"prepare.json").read_text(encoding="utf-8"))["details"]
        summary = dict(summary, reference_run_id=reference_config["run_id"],
            expanded_donor_diseases=len(self.donor_universe),
            development_labels_unchanged=True, frozen_comparison_gene_ids_reused=True)
        if (self.out/"prepare.json").exists():
            self.verify_receipt("prepare")
            return summary
        for name in ("family_assignments", "label_qualification", "qualified_positive_pairs",
                     "family_assignments_before_giant_exclusion", "anchor_coverage", "inner_split_assignments",
                     "preparation_counts"):
            source = self.reference_proc/(name+".parquet")
            if source.exists():
                self.save(name, pd.read_parquet(source))
        self.save("shared_donor_original_fold_audit", pd.DataFrame(audits))
        donor_audit = self.families[["disease_id", "eligible", "decision", "family_id", "outer_fold"]].copy()
        donor_audit["allowed_as_background_donor"] = donor_audit.disease_id.isin(self.donor_universe)
        donor_audit["used_as_development_label"] = donor_audit.eligible
        donor_audit["background_role"] = np.where(donor_audit.eligible, "development_and_safe_background",
            "background_only_when_not_embargoed")
        donor_audit["reliably_located_in_frozen_mondo"] = donor_audit.disease_id.isin(self.mapping_qualified_donors)
        donor_audit["original_five_fold_shared_allowed"] = donor_audit.disease_id.isin(self.original_shared_allowed)
        donor_audit["original_five_fold_or_query_forbidden"] = donor_audit.disease_id.isin(self.original_forbidden)
        donor_audit["background_qualification_decision"] = np.select([
            ~donor_audit.reliably_located_in_frozen_mondo,
            ~donor_audit.original_five_fold_shared_allowed,
            donor_audit.original_five_fold_or_query_forbidden], [
                "excluded_unresolved_obsolete_or_no_root_path",
                "excluded_not_in_all_original_five_fold_allowed_sets",
                "excluded_original_five_fold_or_benchmark_query_embargo"], default="qualified_mondo_background_donor")
        self.save("donor_role_audit", donor_audit)
        self.receipt("prepare", summary)
        return summary

    def _reference_context(self, name: str) -> tuple[set[str], set[str], str]:
        if name == "final_shared_background":
            return set(), set(), name
        gate = re.fullmatch(r"coverage_gate/outer_(\d+)", name)
        reference_name = f"outer_{gate.group(1)}/validation_background" if gate else name
        match = re.fullmatch(r"outer_(\d+)/(inner_(\d+)|validation_background)", reference_name)
        if not match or self.families is None:
            raise ValueError(f"Unregistered expanded background: {name}")
        outer = int(match.group(1))
        queries = set(self.families.loc[self.families.eligible & self.families.outer_fold.eq(outer), "disease_id"])
        if match.group(3) is not None:
            assignment = pd.read_parquet(self.reference_proc/f"outer_{outer}/crossfit_assignment.parquet")
            queries.update(assignment.loc[assignment.inner_fold.eq(int(match.group(3))), "disease_id"])
        registered = set(pd.read_parquet(self.reference_proc/reference_name/"embargo.parquet").disease_id)
        expanded = blocked_diseases(queries, self.families, self.mondo_ancestors)
        return queries, registered | expanded, reference_name

    def background(self, training: set[str], name: str) -> Background:
        """Expand donors, retaining explicit outer and inner family embargoes."""
        if not self.donor_universe:
            raise ValueError("Expanded donors have not been prepared")
        queries, forbidden, reference_name = self._reference_context(name)
        allowed = self.donor_universe-forbidden
        if not training <= allowed:
            raise ValueError("Expanded background removed a reference development donor")
        started = time.monotonic()
        background = super().background(allowed, name)
        self._background_names[id(background)] = name
        self.save(name+"/donor_embargo", pd.DataFrame({"disease_id": sorted(forbidden)}))
        self.save(name+"/donor_query_set", pd.DataFrame({"disease_id": sorted(queries)}))
        candidates_after_query = self.raw_donor_universe-forbidden
        candidates_after_scope = (candidates_after_query & self.original_shared_allowed)-self.original_forbidden
        self.save(name+"/donor_pipeline_counts", pd.DataFrame([
            dict(stage="query_family_ancestor_embargo", input_records=len(self.raw_donor_universe),
                 output_records=len(candidates_after_query), removed_records=len(self.raw_donor_universe)-len(candidates_after_query), unresolved_identifiers=0),
            dict(stage="original_five_fold_common_allowed", input_records=len(candidates_after_query),
                 output_records=len(candidates_after_scope), removed_records=len(candidates_after_query)-len(candidates_after_scope), unresolved_identifiers=0),
            dict(stage="canonical_mondo_qualification", input_records=len(candidates_after_scope),
                 output_records=len(allowed), removed_records=len(candidates_after_scope)-len(allowed),
                 unresolved_identifiers=len(candidates_after_scope-self.mapping_qualified_donors)),
        ]))
        self.save(name+"/donor_decisions", pd.DataFrame(dict(disease_id=d, included=d in allowed,
            decision=("excluded_query_family_or_ancestor" if d in forbidden else
                      "excluded_original_scope_or_query" if d not in candidates_after_scope else
                      "excluded_unresolved_obsolete_or_no_root_path" if d not in self.mapping_qualified_donors else
                      "qualified_safe_background_donor")) for d in sorted(self.raw_donor_universe)))
        original_folds = pd.read_parquet(self.proc/"shared_donor_original_fold_audit.parquet")
        audit = dict(background=name, reference_background=reference_name,
            input_records=len(self.donor_universe), output_records=len(allowed),
            removed_records=len(self.donor_universe)-len(allowed), unresolved_identifiers=0,
            reference_development_donors=len(training), added_background_donors=len(allowed-training),
            explicit_query_diseases=len(queries), embargo_diseases=len(forbidden),
            allowed_query_overlap=len(allowed & queries), allowed_embargo_overlap=len(allowed & forbidden),
            outside_original_allowed=int(original_folds.outside_original_allowed.max()),
            original_embargo_overlap=int(original_folds.original_embargo_overlap.max()),
            original_query_overlap=int(original_folds.original_query_overlap.max()))
        write_json(self.proc/name/"expanded_donor_audit.json", audit)
        rss = observed_rss_bytes()
        self.save(name+"/background_resource_profile", pd.DataFrame([dict(
            background=name, seconds=time.monotonic()-started,
            rss_bytes=rss, memory_observation_available=bool(rss), donor_diseases=len(allowed))]))
        self.audit_separation(name, allowed, queries, background)
        return background

    def audit_separation(self, name: str, allowed: set[str], queries: set[str], background: Background) -> None:
        """Audit actual expanded donors rather than the smaller label-fit universe."""
        actual = set(background.training_diseases)
        explicit_queries, forbidden, _ = self._reference_context(name)
        if not queries <= explicit_queries:
            raise ValueError("Requested cross-fit queries changed from frozen reference")
        contributors = {str(d) for values in background.edges.contributing_disease_ids for d in values}
        row = dict(background=name, queries=len(explicit_queries), training_diseases=len(actual),
            allowed_query_overlap=len(actual & explicit_queries),
            allowed_embargo_overlap=len(actual & forbidden),
            contributor_embargo_overlap=len(contributors & forbidden),
            contributor_outside_allowed=len(contributors-actual),
            IC_source_training_count=int(background.ic_table.training_disease_count.iloc[0]),
            IC_source_query_overlap=len(actual & explicit_queries), unresolved_identifiers=0)
        self.save(name+"/leakage_audit", pd.DataFrame([row]))
        if (row["allowed_query_overlap"] or row["allowed_embargo_overlap"]
                or row["contributor_embargo_overlap"] or row["contributor_outside_allowed"]
                or row["IC_source_training_count"] != len(actual)):
            raise ValueError(f"Expanded donor leakage: {name}")

    def sample_one(self, disease: str, features: np.ndarray, background_name: str, seed: int) -> list[dict[str, Any]]:
        """Reuse reference gene IDs; old hard-pool roles refer to the old background."""
        if background_name not in self._reference_samples:
            validation = re.fullmatch(r"outer_(\d+)/validation_background", background_name)
            path = (self.reference_proc/f"outer_{validation.group(1)}/validation_comparisons.parquet"
                    if validation else self.reference_proc/background_name/"sampled_comparisons.parquet")
            self._reference_samples[background_name] = pd.read_parquet(path)
        source = self._reference_samples[background_name]
        rows = source.loc[source.disease_id.eq(disease)]
        result = recompute_fixed_comparisons(rows, features, self.candidates,
            self.positive_sets[disease], self.all_label_sets[disease], seed=seed)
        expected = self.c["model"]["unlabelled_per_positive"]*len(self.positive_sets[disease])
        if len(result) != expected:
            raise ValueError("Frozen per-positive comparison count changed")
        return result.to_dict("records")

    def feature_batches(self, background: Background, queries: list[str], query_sets: dict[str, set[str]], *, batch_size: int) -> Iterable[tuple[str, np.ndarray]]:
        name = self._background_names[id(background)]
        first = len(self.performance)
        started = time.monotonic()
        support_rows = []
        max_rss = observed_rss_bytes()
        for disease, features in super().feature_batches(background, queries, query_sets, batch_size=batch_size):
            max_rss = max(max_rss, observed_rss_bytes())
            if name.endswith("validation_background"):
                positives = self.positive_sets[disease]
                ix = np.asarray([self.gene_lookup[g] for g in sorted(positives)], int)
                support_rows.append(dict(disease_id=disease,
                    semantic_positive_genes=int((features[ix, 0] > 0).sum()),
                    semantic_scored_candidates=int((features[:, 0] > 0).sum()),
                    c0_positive_genes=int((features[ix, 7] > 0).sum()),
                    c0_scored_candidates=int((features[:, 7] > 0).sum()),
                    best_positive_semantic_score=float(features[ix, 0].max())))
            yield disease, features
        rows = [dict(row, background=name, max_observed_rss_bytes=max_rss,
                     memory_observation_available=bool(max_rss),
                     sampling_interval="per_query_yield_not_OS_peak") for row in self.performance[first:]]
        if rows:
            self.save(name+"/batch_resource_profile", pd.DataFrame(rows))
        if support_rows:
            self.save(name+"/query_feature_support", pd.DataFrame(support_rows))
        LOGGER.info("expanded_background_features_complete background=%s queries=%d seconds=%.3f rss=%d",
                    name, len(queries), time.monotonic()-started, max_rss)

    def coverage_gate(self) -> dict[str, Any]:
        """Require an actual increase in held-out positive projection coverage."""
        if (self.out/"coverage_gate_complete.json").exists():
            self.verify_receipt("coverage_gate_complete")
            return json.loads((self.out/"coverage_gate.json").read_text(encoding="utf-8"))
        assert self.families is not None
        rows = []
        eligible = self.families.loc[self.families.eligible]
        universe = set(eligible.disease_id)
        for outer in range(self.c["families"]["folds"]):
            queries = set(eligible.loc[eligible.outer_fold.eq(outer), "disease_id"])
            banned = blocked_diseases(queries, self.families, self.mondo_ancestors)
            background = self.background(universe-banned, f"coverage_gate/outer_{outer}")
            new_genes = set(background.edges.loc[background.edges.weight.gt(0), "gene_id"])
            old_edges = pd.read_parquet(self.reference_proc/f"outer_{outer}/validation_background/phenotype_gene_edges.parquet")
            old_genes = set(old_edges.loc[old_edges.weight.gt(0), "gene_id"])
            for disease in sorted(queries):
                positives = self.evaluation_positive_sets[disease]
                rows.append(dict(outer_fold=outer, disease_id=disease,
                    positive_genes=len(positives), candidate_positive_genes=len(self.positive_sets[disease]),
                    before_covered_positive_genes=len(positives & old_genes),
                    after_covered_positive_genes=len(positives & new_genes),
                    before_any_positive=bool(positives & old_genes),
                    after_any_positive=bool(positives & new_genes),
                    before_projection_genes=len(old_genes), after_projection_genes=len(new_genes)))
            del background
        table = pd.DataFrame(rows)
        self.save("coverage_before_after", table)
        summary = dict(development_diseases=len(table),
            before_supported_diseases=int(table.before_any_positive.sum()),
            after_supported_diseases=int(table.after_any_positive.sum()),
            before_covered_positive_pairs=int(table.before_covered_positive_genes.sum()),
            after_covered_positive_pairs=int(table.after_covered_positive_genes.sum()),
            newly_supported_diseases=int((~table.before_any_positive & table.after_any_positive).sum()),
            lost_supported_diseases=int((table.before_any_positive & ~table.after_any_positive).sum()),
            coverage_increased=bool(table.after_any_positive.sum() > table.before_any_positive.sum()),
            fitted_model=False, candidate_count=len(self.candidates), default_changed=False,
            input_records=int(table.positive_genes.sum()), output_records=int(table.after_covered_positive_genes.sum()),
            removed_records=int(table.positive_genes.sum()-table.after_covered_positive_genes.sum()), unresolved_identifiers=0)
        write_json(self.out/"coverage_gate.json", summary)
        self.receipt("coverage_gate_complete", summary)
        LOGGER.info("expanded_donor_coverage_gate result=%s", summary)
        return summary

    def retrospective(self, training: set[str], weights: np.ndarray) -> pd.DataFrame:
        self.freeze_transfer()
        return super().retrospective(training, weights)

    def run(self) -> None:
        if (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        preparation = self.prepare()
        gate = self.coverage_gate()
        if not gate["coverage_increased"]:
            write_json(self.out/"decision.json", dict(status="stopped_no_actual_donor_coverage_gain",
                model_trained=False, default_changed=False, independent_validation=False))
            self.finish(preparation)
        elif (self.out/"locked_model.json").exists():
            self.complete_locked_transfer()
        else:
            self.train_and_evaluate()

    def finish(self, preparation: dict[str, Any]) -> None:
        """Compare to reference, report donor strata, and seal all new artifacts."""
        decision = json.loads((self.out/"decision.json").read_text(encoding="utf-8"))
        gate = json.loads((self.out/"coverage_gate.json").read_text(encoding="utf-8"))
        decision.update(background_donors=len(self.donor_universe),
            development_label_diseases=int(self.families.eligible.sum()),
            input_factor_changed="qualified_background_donor_universe_only",
            comparison_gene_ids_reused=True, default_changed=False,
            independent_validation=False, functional_improvement_established=False,
            coverage_gate=gate)
        text = ["# 合格背景供体扩充：单因素真实结果", "", f"运行：`{self.c['run_id']}`。", "",
            "固定原开发疾病、家族三外折/九内折、候选、8特征、成对损失、L2与随机种子；",
            "每个正例20个比较基因ID和采样元数据复用参考封存数据，仅重新计算特征差。",
            "原hard/uniform角色及采样概率只描述参考背景的抽样，不声称是扩充背景重新抽样。", "",
            f"背景可用合格供体{len(self.donor_universe)}疾病；开发标签{int(self.families.eligible.sum())}疾病。",
            "巨组疾病不参与开发训练/验证标签，仅在具体家族/祖先禁用检查通过后贡献背景。",
            "每个背景重新计算IC和HPO投影；查询及同家族、祖先等禁用记录不贡献IC、投影和语义谱。", "",
            f"实际覆盖：有投影阳性的疾病 {gate['before_supported_diseases']} → {gate['after_supported_diseases']}/{gate['development_diseases']}；",
            f"覆盖阳性对 {gate['before_covered_positive_pairs']} → {gate['after_covered_positive_pairs']}。", ""]
        if decision["model_trained"]:
            coverage = pd.read_parquet(self.proc/"coverage_before_after.parquet")
            old = pd.read_parquet(self.reference_proc/"per_disease_metrics.parquet").assign(version="reference_restricted")
            new = pd.read_parquet(self.proc/"per_disease_metrics.parquet").assign(version="expanded_donors")
            coverage_columns = ["outer_fold", "disease_id", "before_any_positive", "after_any_positive",
                "before_covered_positive_genes", "after_covered_positive_genes"]
            combined = pd.concat([old, new], ignore_index=True).merge(coverage[coverage_columns], on=["outer_fold", "disease_id"], validate="many_to_one")
            combined["coverage_stratum"] = np.select(
                [combined.before_any_positive & ~combined.after_any_positive,
                 combined.before_any_positive, combined.after_any_positive],
                ["lost_support", "previously_supported", "newly_supported"], default="still_unsupported")
            self.save("paired_development_metrics", combined)
            strata = combined.groupby(["version", "coverage_stratum", "method"]).agg(
                diseases=("disease_id", "size"), mrr=("mrr", "mean"), hit_at_10=("hit_at_10", "mean"),
                hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"),
                median_first_positive_rank=("first_positive_rank", "median")).reset_index()
            self.save("coverage_stratified_metrics", strata)
            absolute = combined.groupby(["version", "method"]).agg(
                diseases=("disease_id", "size"), mrr=("mrr", "mean"), hit_at_10=("hit_at_10", "mean"),
                hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"),
                median_first_positive_rank=("first_positive_rank", "median")).reset_index()
            self.save("absolute_development_comparison", absolute)
            old_retro = pd.read_parquet(self.reference_proc/"retrospective_metrics.parquet").assign(version="reference_restricted")
            new_retro = pd.read_parquet(self.proc/"retrospective_metrics.parquet").assign(version="expanded_donors")
            retro = pd.concat([old_retro, new_retro], ignore_index=True)
            self.save("paired_retrospective_metrics", retro)
            retro_summary = retro.groupby(["version", "candidate_scope", "method"]).agg(
                diseases=("disease_id", "size"), mrr=("mrr", "mean"), hit_at_10=("hit_at_10", "mean"),
                hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"),
                median_first_positive_rank=("first_positive_rank", "median")).reset_index()
            self.save("absolute_retrospective_comparison", retro_summary)
            coefficients = pd.read_parquet(self.proc/"model_coefficients.parquet")
            final = pd.read_parquet(self.proc/"final_model_coefficients.parquet")
            decision["nonzero_semantic_weights_by_fold"] = {
                str(fold): int(group.loc[group.feature.ne("C0_normalized"), "coefficient"].gt(0).sum())
                for fold, group in coefficients.groupby("outer_fold")}
            decision["final_nonzero_semantic_weights"] = int(final.loc[final.feature.ne("C0_normalized"), "coefficient"].gt(0).sum())
            for title, table in (("开发绝对结果对照", absolute), ("覆盖分层", strata),
                                 ("451疾病回顾绝对结果对照", retro_summary), ("最终模型权重", final)):
                text.extend(["## "+title, "", "```csv", table.to_csv(index=False).strip(), "```", ""])
        runtime_paths = sorted(self.proc.glob("**/batch_resource_profile.parquet"))
        runtime_paths = [p for p in runtime_paths if p.parent != self.proc]
        if runtime_paths:
            resources = pd.concat([pd.read_parquet(p) for p in runtime_paths], ignore_index=True)
            self.save("batch_resource_profile", resources)
            decision["feature_batch_seconds"] = float(resources.batch_seconds.sum())
            decision["max_observed_rss_bytes"] = int(resources.max_observed_rss_bytes.max())
        text.extend(["## 验收结论", "", f"状态：`{decision['status']}`；默认C0不改。",
            "旧开发疾病与451疾病基准已经暴露，本轮是固定协议的回顾比较，不称新增独立验证。",
            "没有用Emmer/Goedeke功能标签训练或选权；疾病排序变化不等价于LDL功能或机制模块提高。",
            "来源DG缺论文日期/PMID，不声称时间或论文级隔离；未标记基因不是确认阴性。", ""])
        write_json(self.out/"decision.json", decision)
        (self.out/"report_zh.md").write_text("\n".join(text), encoding="utf-8")
        self.freeze_inputs()
        outputs = sorted(p for folder in (self.proc, self.out) for p in folder.rglob("*")
            if p.is_file() and p.name not in {"completion_manifest.json", "verification.json"})
        write_json(self.out/"completion_manifest.json", dict(status="complete", run_id=self.c["run_id"],
            scientific_status=decision["status"], model_trained=decision["model_trained"],
            inputs={p.relative_to(self.root).as_posix(): file_hash(p) for p in self.input_paths()},
            outputs={p.relative_to(self.root).as_posix(): file_hash(p) for p in outputs},
            runtime=runtime_versions(), default_changed=False, new_independent_validation=False))
        self.verify()
