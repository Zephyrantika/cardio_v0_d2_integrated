"""Frozen IC/donor counterfactuals and finite, nested rank-fusion comparisons.

The diagnostic labels never select a rule. Exactly two parameter-free fusion
rules compete on the original inner family splits; all candidates stay ranked.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files
from cardio_mechanism_system.shared_supervision import SharedSupervisionCycle, query_metrics
from cardio_mechanism_system.shared_supervision_transfer import preserve_historical_scores

LOGGER = logging.getLogger(__name__)
CANDIDATES = ("C0_top500_semantic", "RRF_60")


def rank_order(genes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Order finite scores with the repository's numeric gene-ID tie rule."""
    genes, values = np.asarray(genes, str), np.asarray(values, float)
    if genes.shape != values.shape or len(set(genes)) != len(genes) or not np.isfinite(values).all():
        raise ValueError("Invalid full candidate ranking")
    return np.lexsort((genes.astype(np.int64), -values))


def fusion_scores(genes: np.ndarray, c0: np.ndarray, semantic: np.ndarray, method: str, *, k: int = 60) -> np.ndarray:
    """Return full ordinal ranking values, without using any positive labels.

    Top-500 reordering values are ordinal positions, not biological support.
    RRF gives no contribution to a zero-score candidate from either channel.
    """
    c0, semantic = np.asarray(c0, float), np.asarray(semantic, float)
    primary, secondary = rank_order(genes, c0), rank_order(genes, semantic)
    if c0.shape != semantic.shape or (c0 < 0).any() or (semantic < 0).any() or k <= 0:
        raise ValueError("Invalid fusion scores")
    if method == "C0_top500_semantic":
        top = primary[:min(500, len(primary))]
        # Stable sorting retains the C0 order for equal semantic scores.
        chosen = top[np.argsort(-semantic[top], kind="stable")]
        complete = np.concatenate([chosen, primary[len(top):]])
        values = np.empty(len(primary), float)
        values[complete] = np.arange(len(primary), 0, -1, dtype=float)
        return values
    if method == "RRF_60":
        if k != 60:
            raise ValueError("The registered RRF constant is 60")
        positions_a, positions_b = np.empty(len(c0), int), np.empty(len(c0), int)
        positions_a[primary], positions_b[secondary] = np.arange(1, len(c0)+1), np.arange(1, len(c0)+1)
        return np.where(c0 > 0, 1./(k+positions_a), 0.) + np.where(semantic > 0, 1./(k+positions_b), 0.)
    raise ValueError("Unregistered fusion method: " + method)


def choose_inner_method(metrics: pd.DataFrame) -> str:
    """Select only from explicitly labelled inner-fold measurements."""
    required = {"role", "method", "mrr", "hit_at_20", "recall_at_500"}
    if not required <= set(metrics) or metrics.empty or not metrics.role.eq("inner_selection").all():
        raise ValueError("Method selection requires inner-only measurements")
    relevant = metrics.loc[metrics.method.isin(CANDIDATES)]
    means = relevant.groupby("method")[["mrr", "hit_at_20", "recall_at_500"]].mean()
    if set(means.index) != set(CANDIDATES):
        raise ValueError("Both frozen fusion candidates must be evaluated")
    return max(CANDIDATES, key=lambda method: tuple(means.loc[method]) + (method == CANDIDATES[0],))


def complementarity(genes: np.ndarray, c0: np.ndarray, semantic: np.ndarray, positives: set[str]) -> dict[str, Any]:
    """Describe top-500 sets and label-based oracle bounds only as diagnostics."""
    genes = np.asarray(genes, str)
    first, second = set(genes[rank_order(genes, c0)[:500]]), set(genes[rank_order(genes, semantic)[:500]])
    union, common = first | second, first & second
    covered = len(first & positives)
    return dict(c0_set_size=len(first), semantic_set_size=len(second), union_set_size=len(union),
        intersection_set_size=len(common), positive_genes=len(positives), c0_top500_hits=covered,
        semantic_top500_hits=len(second & positives), union_hits=len(union & positives),
        intersection_hits=len(common & positives), only_c0_hits=len((first-second) & positives),
        only_semantic_hits=len((second-first) & positives), union_candidate_recall=len(union & positives)/len(positives),
        c0_top500_oracle_mrr_bound=float(covered > 0), oracle_uses_labels=True,
        union_is_not_a_fixed_top500=False if len(union) <= 500 else True,
        usable_for_prediction_or_rule_selection=False)


@dataclass
class SemanticView:
    """Normalized donor profiles for one donor-set / IC counterfactual."""
    diseases: tuple[str, ...]
    profiles: csr_matrix
    disease_gene: csr_matrix
    ic: np.ndarray
    source: SharedSupervisionCycle

    @classmethod
    def build(cls, source: SharedSupervisionCycle, allowed: set[str], ic_table: pd.DataFrame) -> "SemanticView":
        """Exactly reproduce the frozen IC-weighted donor-cosine operations."""
        diseases = tuple(sorted(allowed))
        ic = ic_table.set_index("hpo_id").loc[list(source.hpo_ids), "ic"].to_numpy(float)
        rows, cols, gene_rows, gene_cols = [], [], [], []
        for index, disease in enumerate(diseases):
            terms = {a for h in source.phenotype_sets[disease] for a in source.hp_ancestors.get(h, {h}) if a in source.hpo_lookup}
            rows.extend([index]*len(terms)); cols.extend(source.hpo_lookup[h] for h in sorted(terms))
            for gene in source.positive_sets[disease]:
                gene_rows.append(index); gene_cols.append(source.gene_lookup[gene])
        profiles = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(diseases), len(ic)))
        profiles = profiles.multiply(ic).tocsr()
        norms = np.sqrt(np.asarray(profiles.multiply(profiles).sum(axis=1)).ravel())
        profiles = (diags(np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0)) @ profiles).tocsr()
        dg = csr_matrix((np.ones(len(gene_rows)), (gene_rows, gene_cols)), shape=(len(diseases), len(source.candidates)))
        return cls(diseases, profiles, dg, ic, source)

    def score(self, query: set[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return gene maxima and donor similarities without labels."""
        ancestors = {a for h in query for a in self.source.hp_ancestors.get(h, {h}) if a in self.source.hpo_lookup}
        indices = [self.source.hpo_lookup[h] for h in sorted(ancestors)]
        vector = np.zeros(len(self.ic)); vector[indices] = self.ic[indices]
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        similarity = np.asarray(self.profiles @ vector).ravel()
        scores = np.zeros(len(self.source.candidates))
        donors = self.disease_gene.tocoo(copy=False)
        np.maximum.at(scores, donors.col, similarity[donors.row])
        return np.clip(scores, 0., 1.), similarity

    def best_donor(self, gene_index: int, similarity: np.ndarray) -> str | None:
        """Explain a selected diagnostic gene using a real maximal donor."""
        positions = self.disease_gene[:, gene_index].tocoo().row
        if not len(positions):
            return None
        best = positions[np.argmax(similarity[positions])]
        return self.diseases[int(best)]


def rss_bytes() -> int:
    """Read optional per-batch RSS, explicitly zero if unavailable."""
    try:
        import psutil
    except ImportError:
        return 0
    return int(psutil.Process().memory_info().rss)


class EvidenceResolutionRanking:
    """Resumable factor diagnosis followed by frozen nested rank rules."""

    def __init__(self, root: Path, config_path: Path) -> None:
        self.root, self.config_path = root.resolve(), config_path.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        if tuple(self.c["formal_candidates"]) != CANDIDATES or self.c["rrf_k"] != 60:
            raise ValueError("Frozen two-rule protocol changed")
        self.proc, self.out = [self.root/self.c[key] for key in ("processed", "output")]
        for path in (self.proc, self.out):
            if not path.resolve().is_relative_to(self.root) or path.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe output path")
            path.mkdir(parents=True, exist_ok=True)
        self.expanded, self.restricted = [self.root/self.c[key] for key in ("expanded_processed", "restricted_processed")]
        self.source = SharedSupervisionCycle(self.root, self.root/self.c["reference_config"])
        # The legacy algorithms write only into this NEW run's scratch tables.
        self.source.proc, self.source.out = self.proc/"rebuilt_backgrounds", self.out/"scratch"
        self.families = pd.read_parquet(self.expanded/"family_assignments.parquet")
        self.source.families = self.families
        self.family_lookup = self.families.set_index("disease_id").family_id.to_dict()
        self.coverage = pd.read_parquet(self.expanded/"coverage_before_after.parquet").set_index("disease_id")
        self.inputs: dict[str, str] = {}

    def save(self, name: str, table: pd.DataFrame) -> Path:
        """Save a new processed table and readable result mirror where useful."""
        target = self.proc/(name+".parquet"); target.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(target, index=False)
        if "/" not in name:
            table.to_csv(self.out/(name+".csv"), index=False)
        return target

    def freeze(self) -> None:
        """Verify parents and bind every used source before score inspection."""
        path = self.out/"input_freeze.json"
        if path.exists():
            self.inputs = json.loads(path.read_text(encoding="utf-8"))["inputs"]
            verify_files(self.root, self.inputs)
            return
        files = [self.config_path, Path(__file__).resolve(), self.root/"scripts/run_cardio_evidence_resolution_ranking.py",
            self.root/"tests/cardio_system/test_evidence_resolution_ranking.py", self.root/self.c["plan"],
            self.root/"docs/cardio_evidence_resolution_protocol_20261124.md"]
        for key in ("expanded_manifest", "restricted_manifest"):
            manifest_path = self.root/self.c[key]
            value = json.loads(manifest_path.read_text(encoding="utf-8"))
            if value.get("status") != "complete":
                raise ValueError("Parent incomplete")
            for role in ("inputs", "outputs"):
                verify_files(self.root, value[role]); files += [self.root/name for name in value[role]]
            files.append(manifest_path)
        self.inputs = relative_files(self.root, files)
        write_json(path, dict(run_id=self.c["run_id"], frozen_before_new_scoring=True, inputs=self.inputs,
            fixed_candidates=list(CANDIDATES), selection="inner_only_lexicographic_MRR_Hit20_Recall500_then_top500_tie",
            no_gate_fit=True, no_functional_labels=True, all_existing_benchmarks_retrospective=True))

    def done(self, stage: str) -> bool:
        path = self.out/(stage+"_complete.json")
        if not path.exists():
            return False
        self.freeze(); record = json.loads(path.read_text(encoding="utf-8"))
        verify_files(self.root, record["outputs"])
        return True

    def complete(self, stage: str, paths: list[Path], **details: Any) -> None:
        self.freeze()
        write_json(self.out/(stage+"_complete.json"), dict(status="complete", details=details,
            freeze_sha256=file_hash(self.out/"input_freeze.json"), outputs=relative_files(self.root, paths)))

    def context_queries(self, name: str) -> list[str]:
        if name == "final_shared_background":
            return sorted(pd.read_parquet(self.root/self.source.c["benchmark"]["assignments"]).disease_id)
        outer = int(name.split("/")[0].split("_")[1])
        if name.endswith("validation_background"):
            return sorted(self.families.loc[self.families.eligible & self.families.outer_fold.eq(outer), "disease_id"])
        inner = int(name.split("/")[1].split("_")[1])
        assignment = pd.read_parquet(self.expanded/f"outer_{outer}/crossfit_assignment.parquet")
        return sorted(assignment.loc[assignment.inner_fold.eq(inner), "disease_id"])

    def check_context(self, name: str, queries: list[str]) -> set[str]:
        """Use the exact parent donor/IC embargo, including full-source closure."""
        folder = self.expanded/name
        allowed = set(pd.read_parquet(folder/"allowed_diseases.parquet").disease_id)
        forbidden = set(pd.read_parquet(folder/"donor_embargo.parquet").disease_id)
        recorded_queries = set(pd.read_parquet(folder/"donor_query_set.parquet").disease_id)
        if name == "final_shared_background":
            forbidden |= set(queries)
        elif not set(queries) <= recorded_queries:
            raise ValueError("Queries differ from registered split")
        if allowed & (forbidden | set(queries)):
            raise ValueError("Query/family donor leakage")
        self.save(name+"/source_separation_audit", pd.DataFrame([dict(context=name, queries=len(queries),
            allowed_donors=len(allowed), donor_query_overlap=len(allowed & set(queries)), donor_embargo_overlap=len(allowed & forbidden),
            input_records=len(allowed), output_records=len(allowed), removed_records=0, unresolved_identifiers=0)]))
        return allowed

    def counterfactual(self) -> None:
        if self.done("counterfactual"):
            return
        metric_rows, effects, competitors, audits, paths = [], [], [], [], []
        for outer in range(3):
            context = f"outer_{outer}/validation_background"
            queries = self.context_queries(context); d1 = self.check_context(context, queries)
            d0 = set(pd.read_parquet(self.restricted/context/"allowed_diseases.parquet").disease_id)
            if not d0 <= d1:
                raise ValueError("Restricted donors not a subset of expanded donors")
            ic0 = pd.read_parquet(self.restricted/context/"train_hpo_ic.parquet")
            ic1 = pd.read_parquet(self.expanded/context/"train_hpo_ic.parquet")
            views = {key: SemanticView.build(self.source, donors, ic) for key, donors, ic in (
                ("D0I0", d0, ic0), ("D1I0", d1, ic0), ("D0I1", d0, ic1), ("D1I1", d1, ic1))}
            old = pd.read_parquet(self.restricted/f"outer_{outer}/validation_metrics.parquet")
            new = pd.read_parquet(self.expanded/f"outer_{outer}/validation_metrics.parquet")
            old = old.loc[old.method.eq("semantic_max")].set_index("disease_id")
            new = new.loc[new.method.eq("semantic_max")].set_index("disease_id")
            frozen_top = {key: pd.read_parquet(folder/f"outer_{outer}/validation_top20.parquet")
                for key, folder in (("D0I0", self.restricted), ("D1I1", self.expanded))}
            monotonic_errors = 0; began = time.perf_counter()
            for disease in queries:
                scores, sims = {}, {}
                for key, view in views.items():
                    scores[key], sims[key] = view.score(self.source.phenotype_sets[disease])
                    metric = query_metrics(self.source.candidates, scores[key], self.source.evaluation_positive_sets[disease])
                    metric_rows.append(dict(disease_id=disease, outer_fold=outer, family_id=self.family_lookup[disease], arm=key, **metric))
                    if key in ("D0I0", "D1I1"):
                        expected = (old if key == "D0I0" else new).loc[disease]
                        for field in ("mrr", "hit_at_10", "hit_at_20", "recall_at_500", "first_positive_rank"):
                            if not np.isclose(metric[field], expected[field], rtol=0, atol=1e-14):
                                raise ValueError(f"Counterfactual reference differs: {disease} {key} {field}")
                        top = frozen_top[key].loc[frozen_top[key].disease_id.eq(disease) & frozen_top[key].method.eq("semantic_max")].sort_values("rank")
                        indices = rank_order(self.source.candidates, scores[key])[:20]
                        if top.gene_id.astype(str).tolist() != self.source.candidates[indices].tolist() or not np.array_equal(top.score.to_numpy(float), scores[key][indices]):
                            raise ValueError("Exact semantic top-20 reproduction failed")
                monotonic_errors += int((scores["D1I0"] < scores["D0I0"]-1e-14).any())
                monotonic_errors += int((scores["D1I1"] < scores["D0I1"]-1e-14).any())
                for gene in sorted(self.source.evaluation_positive_sets[disease], key=int):
                    if gene not in self.source.gene_lookup:
                        effects.append(dict(disease_id=disease, gene_id=gene, outer_fold=outer, in_candidates=False))
                        continue
                    index = self.source.gene_lookup[gene]
                    row = dict(disease_id=disease, gene_id=gene, outer_fold=outer, in_candidates=True)
                    for key in views:
                        row[key+"_score"] = float(scores[key][index])
                        row[key+"_rank"] = int(np.flatnonzero(rank_order(self.source.candidates, scores[key]) == index)[0]+1)
                    row.update(ic_effect_restricted=row["D0I1_score"]-row["D0I0_score"],
                        donor_effect_fixed_old_ic=row["D1I0_score"]-row["D0I0_score"],
                        ic_effect_expanded=row["D1I1_score"]-row["D1I0_score"],
                        donor_effect_fixed_new_ic=row["D1I1_score"]-row["D0I1_score"])
                    old_ahead = (scores["D0I0"] > scores["D0I0"][index]) | ((scores["D0I0"] == scores["D0I0"][index]) & (self.source.candidates.astype(np.int64) < int(gene)))
                    new_ahead = (scores["D1I0"] > scores["D1I0"][index]) | ((scores["D1I0"] == scores["D1I0"][index]) & (self.source.candidates.astype(np.int64) < int(gene)))
                    crossing = np.flatnonzero(new_ahead & ~old_ahead)
                    row["new_competitors_fixed_old_ic"] = len(crossing)
                    effects.append(row)
                    chosen = sorted(crossing, key=lambda ix: (-scores["D1I0"][ix], int(self.source.candidates[ix])))[:5]
                    for competitor in chosen:
                        donor = views["D1I0"].best_donor(int(competitor), sims["D1I0"])
                        common = self.source.phenotype_sets[disease] & self.source.phenotype_sets.get(donor, set())
                        competitors.append(dict(disease_id=disease, positive_gene_id=gene, competitor_gene_id=str(self.source.candidates[competitor]),
                            donor_disease_id=donor, donor_newly_added=donor not in d0,
                            competitor_score_before=float(scores["D0I0"][competitor]), competitor_score_after=float(scores["D1I0"][competitor]),
                            positive_score_before=float(scores["D0I0"][index]), positive_score_after=float(scores["D1I0"][index]),
                            shared_direct_hpo_ids=sorted(common), gold_used_for_diagnosis_only=True))
            audits.append(dict(outer_fold=outer, queries=len(queries), restricted_donors=len(d0), expanded_donors=len(d1),
                restricted_subset_of_expanded=True, monotonicity_failures=monotonic_errors,
                old_and_new_metrics_exact=True, old_and_new_top20_scores_exact=True, seconds=time.perf_counter()-began))
            if monotonic_errors:
                raise ValueError("Fixed-IC donor maximum monotonicity failed")
            LOGGER.info("counterfactual_complete outer=%d queries=%d seconds=%.3f", outer, len(queries), time.perf_counter()-began)
        metrics = pd.DataFrame(metric_rows)
        coverage = self.coverage.reset_index()[["disease_id", "before_any_positive", "after_any_positive"]]
        metrics = metrics.merge(coverage, on="disease_id", validate="many_to_one")
        metrics["coverage_stratum"] = np.select([metrics.before_any_positive, metrics.after_any_positive], ["previously_supported", "newly_supported"], default="still_unsupported")
        summary = metrics.groupby(["arm", "coverage_stratum"]).agg(diseases=("disease_id", "size"), mrr=("mrr", "mean"),
            hit_at_10=("hit_at_10", "mean"), hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"), median_first_positive_rank=("first_positive_rank", "median")).reset_index()
        for name, table in (("counterfactual_metrics", metrics), ("counterfactual_summary", summary),
            ("counterfactual_positive_effects", pd.DataFrame(effects)), ("counterfactual_competitors", pd.DataFrame(competitors)), ("counterfactual_audit", pd.DataFrame(audits))):
            paths.append(self.save(name, table))
        self.complete("counterfactual", paths, baseline_reproduction=True, donor_maximum_monotonicity=True,
            labels_used_only_for_diagnosis=True, query_specific_fix_not_fitted=True)

    def score_context(self, name: str, queries: list[str], query_sets: dict[str, set[str]]) -> Iterator[tuple[list[str], np.ndarray, np.ndarray]]:
        """Build parent-identical background and persist bounded exact score batches."""
        allowed = self.check_context(name, queries)
        folder = self.proc/"score_batches"/name
        folder.mkdir(parents=True, exist_ok=True)
        batches = list(range(0, len(queries), self.c["batch_size"]))
        need = [start for start in batches if not (folder/(str(start)+".json")).exists()]
        background = None
        if need:
            background = self.source.background(allowed, name)
            expected_ic = pd.read_parquet(self.expanded/name/"train_hpo_ic.parquet")
            pd.testing.assert_frame_equal(background.ic_table, expected_ic)
            pd.testing.assert_frame_equal(background.edges, pd.read_parquet(self.expanded/name/"phenotype_gene_edges.parquet"))
        for start in batches:
            data, receipt = folder/(str(start)+".npz"), folder/(str(start)+".json")
            batch = queries[start:start+self.c["batch_size"]]
            if receipt.exists():
                record = json.loads(receipt.read_text(encoding="utf-8")); verify_files(self.root, record["outputs"])
                if record["input_freeze_sha256"] != file_hash(self.out/"input_freeze.json") or record["diseases"] != batch:
                    raise ValueError("Resumed score batch contract changed")
                with np.load(data, allow_pickle=False) as saved:
                    semantic, c0 = saved["semantic"], saved["c0"]
            else:
                assert background is not None
                began = time.perf_counter(); features = list(self.source.feature_batches(background, batch, query_sets, batch_size=len(batch)))
                if [d for d, _ in features] != batch:
                    raise ValueError("Feature batch order changed")
                semantic = np.column_stack([values[:, 0] for _, values in features])
                c0 = np.column_stack([values[:, 7] for _, values in features])
                np.savez_compressed(data, semantic=semantic, c0=c0)
                write_json(receipt, dict(diseases=batch, context=name, input_freeze_sha256=file_hash(self.out/"input_freeze.json"),
                    outputs=relative_files(self.root, [data]), seconds=time.perf_counter()-began, rss_bytes=rss_bytes(),
                    genes=len(self.source.candidates), candidate_records=len(batch)*len(self.source.candidates),
                    removed_records=0, unresolved_identifiers=0))
                LOGGER.info("ranking_score_batch context=%s completed=%d/%d seconds=%.3f", name, min(start+len(batch), len(queries)), len(queries), time.perf_counter()-began)
            yield batch, semantic, c0

    def context_metrics(self, name: str, role: str, outer: int, query_sets: dict[str, set[str]]) -> pd.DataFrame:
        """Compute fixed rules on a registered query split, using complete rankings."""
        target = self.proc/name/"ranking_metrics.parquet"
        receipt = self.out/(name.replace("/", "_")+"_metrics_complete.json")
        if receipt.exists():
            verify_files(self.root, json.loads(receipt.read_text(encoding="utf-8"))["outputs"])
            return pd.read_parquet(target)
        queries = self.context_queries(name); rows, complement_rows = [], []
        reference = None
        if role == "outer_evaluation":
            reference = pd.read_parquet(self.expanded/f"outer_{outer}/validation_metrics.parquet").set_index(["disease_id", "method"])
        for diseases, semantic, c0 in self.score_context(name, queries, query_sets):
            for column, disease in enumerate(diseases):
                a, b = c0[:, column], semantic[:, column]
                positives = self.source.evaluation_positive_sets[disease]
                for method in ("C0", "semantic_max", *CANDIDATES):
                    values = a if method == "C0" else b if method == "semantic_max" else fusion_scores(self.source.candidates, a, b, method)
                    metric = query_metrics(self.source.candidates, values, positives)
                    if reference is not None and method in {"C0", "semantic_max"}:
                        expected = reference.loc[(disease, method)]
                        for field in ("mrr", "hit_at_10", "hit_at_20", "recall_at_500", "first_positive_rank"):
                            if metric[field] != expected[field]:
                                raise ValueError("C0/semantic full-ranking reference changed")
                    rows.append(dict(role=role, outer_fold=outer, context=name, disease_id=disease,
                        family_id=self.family_lookup[disease], method=method, **metric))
                if role == "outer_evaluation":
                    complement_rows.append(dict(disease_id=disease, outer_fold=outer,
                        **complementarity(self.source.candidates, a, b, positives)))
        table = pd.DataFrame(rows); target.parent.mkdir(parents=True, exist_ok=True); table.to_parquet(target, index=False)
        outputs = [target]
        if complement_rows:
            outputs.append(self.save(name+"/candidate_complementarity", pd.DataFrame(complement_rows)))
        write_json(receipt, dict(status="complete", outputs=relative_files(self.root, outputs), role=role,
            input_freeze_sha256=file_hash(self.out/"input_freeze.json")))
        return table

    def ranking(self) -> None:
        if self.done("ranking"):
            return
        inner_frames, outer_frames, selections = [], [], []
        for outer in range(3):
            frames = [self.context_metrics(f"outer_{outer}/inner_{inner}", "inner_selection", outer, self.source.phenotype_sets) for inner in range(3)]
            inner = pd.concat(frames, ignore_index=True); selected = choose_inner_method(inner); inner_frames.append(inner)
            lock = self.out/f"outer_{outer}_rule_lock.json"
            value = dict(outer_fold=outer, method=selected, selection_role="inner_selection", outer_labels_used=False,
                candidates=list(CANDIDATES), inner_queries=inner.disease_id.nunique(),
                selected_before_outer_evaluation=True, inputs=relative_files(self.root, [self.proc/f"outer_{outer}/inner_{i}/ranking_metrics.parquet" for i in range(3)]))
            if lock.exists():
                previous = json.loads(lock.read_text(encoding="utf-8")); verify_files(self.root, previous["inputs"])
                if previous != value:
                    raise ValueError("Previously locked outer rule changed")
            else:
                write_json(lock, value)
            actual = self.context_metrics(f"outer_{outer}/validation_background", "outer_evaluation", outer, self.source.phenotype_sets)
            copied = actual.loc[actual.method.eq(selected)].copy(); copied["method"] = "inner_selected_rule"
            copied["selected_rule"] = selected; outer_frames.extend([actual, copied]); selections.append(value)
            LOGGER.info("ranking_outer_complete fold=%d selected=%s", outer, selected)
        inner, outer = pd.concat(inner_frames, ignore_index=True), pd.concat(outer_frames, ignore_index=True)
        final_method = choose_inner_method(inner)
        lock = self.out/"final_rule_lock.json"
        final = dict(method=final_method, selection_role="inner_selection", source="all_original_inner_crossfits",
            selected_before_451=True, outer_metrics_not_used=True, functional_labels_used=False)
        if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != final:
            raise ValueError("Final locked method changed")
        write_json(lock, final)
        complement = pd.concat([pd.read_parquet(self.proc/f"outer_{fold}/validation_background/candidate_complementarity.parquet") for fold in range(3)], ignore_index=True)
        paths = [self.save("inner_metrics", inner), self.save("outer_metrics", outer),
            self.save("candidate_complementarity", complement), lock]
        paths += [self.out/f"outer_{i}_rule_lock.json" for i in range(3)]
        summary = outer.groupby("method").agg(diseases=("disease_id", "size"), mrr=("mrr", "mean"),
            hit_at_10=("hit_at_10", "mean"), hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"),
            median_first_positive_rank=("first_positive_rank", "median")).reset_index()
        paths.append(self.save("ranking_summary", summary))
        self.complete("ranking", paths, outer_queries=outer.disease_id.nunique(), inner_queries=inner.disease_id.nunique(),
            final_method=final_method, formal_candidates=2, fitted_parameters=0, oracle_routing=False)

    def retrospective(self) -> None:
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
        rows, paths = [], [self.save("historical_candidate_audit", candidate_audit)]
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
                            expected = reference.loc[(disease, scope, method)]
                            for field in ("mrr", "hit_at_10", "hit_at_20", "recall_at_500", "first_positive_rank"):
                                if metric[field] != expected[field]:
                                    raise ValueError("Retrospective parent reference changed")
                        row = dict(role="retrospective_exposed_benchmark", outer_fold=int(assignments.loc[disease, "fold"]),
                            disease_id=disease, family_id=str(assignments.loc[disease, "disease_family_id"]), candidate_scope=scope, method=method, **metric)
                        rows.append(row)
                        if method == locked["method"]:
                            rows.append(dict(row, method="inner_selected_rule", selected_rule=method))
        table = pd.DataFrame(rows)
        summary = table.groupby(["candidate_scope", "method"]).agg(diseases=("disease_id", "size"), mrr=("mrr", "mean"),
            hit_at_10=("hit_at_10", "mean"), hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"),
            median_first_positive_rank=("first_positive_rank", "median")).reset_index()
        paths += [self.save("retrospective_metrics", table), self.save("retrospective_summary", summary)]
        self.complete("retrospective", paths, diseases=len(assignments), original_query_pairs=len(phenotype),
            positive_pairs=len(labels), old_candidates=len(original), missing_candidates=int((~candidate_audit.in_current_graph).sum()),
            selected_method_locked_before_scores=True)

    def report(self) -> None:
        if self.done("report"):
            return
        outer = pd.read_parquet(self.proc/"outer_metrics.parquet")
        intervals = []
        selected = outer.loc[outer.method.eq("inner_selected_rule")].set_index("disease_id")
        for comparator in ("semantic_max", "C0"):
            other = outer.loc[outer.method.eq(comparator)].set_index("disease_id").loc[selected.index]
            delta = selected.mrr-other.mrr
            groups = selected.family_id.astype(str)
            ids = sorted(set(groups)); grouped = [delta.loc[groups.eq(g)].to_numpy(float) for g in ids]
            rng = np.random.default_rng(self.c["seed"])
            values = []
            for _ in range(self.c["bootstrap_draws"]):
                sampled = rng.integers(0, len(ids), len(ids))
                values.append(float(np.concatenate([grouped[i] for i in sampled]).mean()))
            low, high = np.quantile(values, [.025, .975])
            intervals.append(dict(comparator=comparator, metric="mrr", difference=float(delta.mean()), ci_low=float(low), ci_high=float(high),
                bootstrap_draws=self.c["bootstrap_draws"], family_groups=len(ids), seed=self.c["seed"], retrospective_development_only=True))
        intervals_table = pd.DataFrame(intervals)
        means = outer.groupby("method")[["mrr", "hit_at_20", "recall_at_500"]].mean()
        fold = outer.groupby(["outer_fold", "method"]).mrr.mean().unstack()
        improved = int((fold.inner_selected_rule > fold.semantic_max).sum())
        qualifies = bool(improved >= 2 and intervals_table.loc[intervals_table.comparator.eq("semantic_max"), "ci_low"].iloc[0] > 0
            and means.loc["inner_selected_rule", "hit_at_20"] >= means.loc["semantic_max", "hit_at_20"]
            and means.loc["inner_selected_rule", "recall_at_500"] >= means.loc["C0", "recall_at_500"])
        decision = dict(status="development_upgrade_candidate" if qualifies else "no_supported_default_upgrade", default_changed=False,
            selected_rule=json.loads((self.out/"final_rule_lock.json").read_text(encoding="utf-8"))["method"], improved_mrr_folds=improved,
            fitted_parameters=0, formal_candidates=2, clinical_validation=False, new_independent_validation=False,
            top500_reorder_is_optional_coverage_mode_only=not qualifies,
            extra_gate_stopped="no_prespecified_independent_confidence_rule; avoid third candidate",
            additional_ic_fix="counterfactual_diagnostic_only; new_reference_IC_would_need_qualification_not_result_picking")
        paths = [self.save("paired_family_intervals", intervals_table)]
        summary = pd.read_parquet(self.proc/"ranking_summary.parquet")
        retro = pd.read_parquet(self.proc/"retrospective_summary.parquet")
        counterfactual = pd.read_parquet(self.proc/"counterfactual_summary.parquet")
        complement = pd.read_parquet(self.proc/"candidate_complementarity.parquet")
        resources = [json.loads(path.read_text(encoding="utf-8")) for path in (self.proc/"score_batches").glob("**/*.json")]
        decision.update(score_batches=len(resources), score_queries=sum(len(row["diseases"]) for row in resources),
            score_batch_seconds=sum(row.get("seconds", 0.) for row in resources), max_sampled_rss_bytes=max((row.get("rss_bytes", 0) for row in resources), default=0),
            c0_top500_hits=int(complement.c0_top500_hits.sum()), semantic_top500_hits=int(complement.semantic_top500_hits.sum()),
            union_hits=int(complement.union_hits.sum()), union_recall_macro=float(complement.union_candidate_recall.mean()),
            union_set_size_mean=float(complement.union_set_size.mean()), oracle_bound_not_a_model_metric=True)
        write_json(self.out/"decision.json", decision); paths.append(self.out/"decision.json")
        stage_decisions = self.out/"stage_decisions.json"
        write_json(stage_decisions, dict(P1=dict(status="complete", reason="four donor/IC arms reproduced old/new scores and audited monotonicity; further fix requires separately frozen evidence-based definition"),
            P3=dict(status="complete", reason="two frozen ranking rules selected only on original inner family folds; final rule locked before451", default_changed=False)))
        paths.append(stage_decisions)
        lines = ["# IC/供体反事实与有限排序修复", "", "运行：`"+self.c["run_id"]+"`。", "",
            "两候选在重算前冻结：C0Top500内部语义重排、固定等权RRF(k=60)。零参数，原3外折/9内折与供体/IC/图不变；每外折只由其内层选择，最后全部内层锁定后再跑451回顾。没有用真实阳性覆盖路由，没有训练门控，没有增加第三候选。", "",
            "Top500内部重排为完整候选的序位值，不是生物支持强度；RRF对语义或C0零分不给该通道贡献。两候选均完整保留候选，历史缺图基因的基础通道为零，两个候选口径各自融合，不把全候选融合序位误映射到旧候选。", ""]
        for title, table in (("2×2供体与IC诊断", counterfactual), ("真实三折开发", summary), ("锁定后451疾病两候选口径", retro), ("家族描述重采样", intervals_table)):
            lines.extend(["## "+title, "", "```csv", table.to_csv(index=False).strip(), "```", ""])
        lines.extend(["## 决策与范围", "", "状态：`"+decision["status"]+"`。默认C0保持。",
            "原有288、新增396、仍缺1649分层只用于诊断；1,649不等于没有所有背景知识。2×2实验比较供体最大语义，不能以此直接解释C0投影归一化或其他特征分母。",
            "候选并集使用实际大小，oracle上限使用标签仅作诊断，不称Recall@500或可部署模型。旧开发和451均已暴露，本轮是回顾开发，不能视为新增独立验证。",
            "没有读取Emmer/Goedeke功能标签，没有由疾病指标推导功能、模块或临床改善。IC四臂不因已见外折结果直接成为新默认，进一步IC修复需要独立冻结训练参考定义。", ""])
        target = self.out/"report_zh.md"; target.write_text("\n".join(lines), encoding="utf-8"); paths.append(target)
        self.complete("report", paths, default_changed=False, model_qualification=qualifies)

    def seal(self) -> None:
        for stage in ("counterfactual", "ranking", "retrospective", "report"):
            if not self.done(stage):
                raise ValueError("Stage incomplete: "+stage)
        files = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name not in {"completion_manifest.json", "verification.json"}]
        self.freeze()
        write_json(self.out/"completion_manifest.json", dict(status="complete", run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_files(self.root, files), runtime=runtime_versions(), default_changed=False, new_independent_validation=False))
        self.verify()

    def verify(self) -> None:
        """Verify the exact child run from any working directory."""
        record = json.loads((self.out/"completion_manifest.json").read_text(encoding="utf-8"))
        verify_files(self.root, record["inputs"]); verify_files(self.root, record["outputs"])
        LOGGER.info("evidence_resolution_ranking_verified inputs=%d outputs=%d", len(record["inputs"]), len(record["outputs"]))

    def run(self, stage: str = "all") -> None:
        """Advance through a finite cycle or only verify an existing seal."""
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify(); return
        self.freeze()
        stages = ("counterfactual", "ranking", "retrospective", "report")
        if stage not in (*stages, "all"):
            raise ValueError("Unknown stage")
        for name in stages:
            getattr(self, name)()
            if name == stage:
                return
        self.seal()
