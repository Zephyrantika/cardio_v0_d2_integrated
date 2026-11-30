"""Resumable, finite retrospective experiment for the frozen public cell contexts."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from cardio_mechanism_system.context_effect import (
    METHODS, bounded_rerank, centered_percentile, complete_metrics, conditioned_percentile,
    context_diagnostic, degree_strata, frozen_scores, hepatocyte_reference, matched_expression_null,
)
from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)


class ContextEffectCycle:
    """Keep input-only prediction construction separate from endpoint evaluation."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        if self.c["methods"] != list(METHODS):
            raise ValueError("Frozen method list differs")
        self.proc, self.out = (self.root / self.c[k] for k in ("processed", "output"))
        for p in (self.proc, self.out):
            if not p.resolve().is_relative_to(self.root) or p.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("Unsafe output path")
            p.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def input(self, name: str | Path) -> Path:
        """Register repository-relative input bytes and reject path escape."""
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("Input escapes repository")
        self.inputs[p.relative_to(self.root).as_posix()] = file_hash(p)
        return p

    def read(self, name: str | Path) -> pd.DataFrame:
        """Read an audited Parquet table."""
        return pd.read_parquet(self.input(name))

    def save(self, name: str, frame: pd.DataFrame, *, readable: bool = False) -> Path:
        """Write processed Parquet and optionally a readable report mirror."""
        p = self.proc / (name + ".parquet")
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)
        if readable:
            frame.to_csv(self.out / (name.replace("/", "_") + ".csv"), index=False, encoding="utf-8-sig")
        return p

    def count(self, operation: str, before: int, after: int, unresolved: int = 0) -> None:
        """Record retention, expansion and identifier gaps."""
        self.counts.append(dict(operation=operation, input_count=before, output_count=after,
            removed_count=max(0, before - after), added_count=max(0, after - before), unresolved_identifiers=unresolved))

    def done(self, stage: str) -> bool:
        """Reuse a stage only if its frozen inputs and outputs still verify."""
        path = self.out / (stage + "_complete.json")
        if not path.exists():
            return False
        receipt = json.loads(path.read_text(encoding="utf-8"))
        verify_hashes(self.root, receipt["inputs"])
        verify_hashes(self.root, receipt["outputs"])
        self.inputs.update(receipt["inputs"])
        return True

    def complete(self, stage: str, paths: list[Path], **details: Any) -> None:
        """Freeze stage assets and transformation counts for resumability."""
        paths.append(self.save("audit/" + stage + "_counts", pd.DataFrame(self.counts)))
        self.counts = []
        write_json(self.out / (stage + "_complete.json"), dict(inputs=self.inputs.copy(),
            outputs=relative_hashes(self.root, paths), status="complete", **details))
        LOGGER.info("context_effect_stage_complete stage=%s details=%s", stage, details)

    def freeze(self) -> None:
        """Freeze the protocol before reading any new endpoint rows."""
        if self.done("freeze"):
            return
        for p in [self.config_path, self.c["plan"], "AGENTS.md",
                "src/cardio_mechanism_system/context_effect.py", "src/cardio_mechanism_system/context_effect_cycle.py",
                "scripts/run_cardio_context_effect.py"]:
            self.input(p)
        parent = json.loads(self.input(self.c["data_parent"]).read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"])
        verify_hashes(self.root, parent["outputs"])
        self.inputs.update(parent["inputs"])
        self.inputs.update(parent["outputs"])
        registry = self.read(self.c["data_processed"] + "/functional_assay_registry.parquet")
        if set(registry.cell_context) - set(self.c["evaluation_contexts"]):
            raise ValueError("Unexpected endpoint cell identity")
        path = self.out / "protocol_frozen.json"
        write_json(path, dict(created_utc=datetime.now(timezone.utc).isoformat(), config=self.c,
            protocol_sha256=file_hash(self.root / self.c["plan"]),
            prior_results_previously_exposed=True, new_functional_rows_read_before_prediction=False,
            metadata_only_assays=registry.assay_id.tolist(), no_endpoint_fitting=True))
        self.count("freeze_assay_design_only", len(registry), len(registry))
        self.complete("freeze", [path])

    def predictions(self) -> None:
        """Construct all gene scores from frozen C0, degree and expression references."""
        if self.done("predictions"):
            return
        catalog = self.read(self.c["catalog"])
        if catalog.gene_id.duplicated().any():
            raise ValueError("Duplicate canonical catalog")
        catalog = catalog.sort_values("gene_id", key=lambda x: x.astype(np.int64)).reset_index(drop=True)
        nodes = self.read(self.c["graph"] + "/node_map.parquet")
        graph = load_npz(self.input(self.c["graph"] + "/A_gene_gene.npz")).tocsr()
        graph.eliminate_zeros()
        if graph.shape != (len(nodes), len(nodes)) or graph.diagonal().any():
            raise ValueError("PPI dimensions/self-loop contract differs")
        degrees = pd.Series(np.diff(graph.indptr), index=nodes.node_id.where(nodes.node_type.eq("gene")))
        degrees = degrees.loc[degrees.index.notna()]
        if degrees.index.duplicated().any():
            raise ValueError("Duplicate graph gene mapping")
        features = catalog[["gene_id", "gene_symbol", "type_of_gene"]].copy()
        features["PPI_degree"] = features.gene_id.map(degrees).fillna(0).astype(int)
        features["graph_gene_present"] = features.gene_id.isin(degrees.index)
        features["degree_percentile"] = centered_percentile(features.PPI_degree)
        features["degree_stratum"] = degree_strata(features.PPI_degree, features.type_of_gene, bins=self.c["context"]["degree_bins"])
        contexts = self.read(self.c["data_processed"] + "/gene_context.parquet")
        registry = self.read(self.c["data_processed"] + "/context_registry.parquet")
        reference_audit, identity_audits = [], []
        for cell, key in [("HuH7", "CCLE:HuH-7"), ("HepG2", "CCLE:HepG2")]:
            selected = contexts.loc[contexts.context_id.eq(key) & contexts.usable & contexts.gene_id.notna()]
            if selected.gene_id.duplicated().any() or selected.role.ne("context_reference").any():
                raise ValueError("Nonunique or ineligible expression reference")
            values = selected.set_index("gene_id").mean_expression
            features["expression_value_" + cell] = features.gene_id.map(values)
            features["expression_percentile_" + cell] = features.gene_id.map(centered_percentile(values))
            features["conditioned_percentile_" + cell] = conditioned_percentile(features["expression_value_" + cell], features.degree_stratum)
            audit = contexts.loc[contexts.context_id.eq(key), ["source_record", "original_id", "gene_id", "mapping_status", "usable", "context_id"]].copy()
            audit["catalog_present"] = audit.gene_id.isin(features.gene_id)
            audit["used_for_prediction"] = audit.usable & audit.catalog_present
            audit["reason"] = np.select([~audit.usable, ~audit.catalog_present], ["source_mapping_or_quality_exclusion", "outside_frozen_catalog"], default="used")
            identity_audits.append(audit)
            reference_audit.append(dict(reference=key, input_rows=len(contexts.loc[contexts.context_id.eq(key)]),
                usable_genes=len(selected), mapped_catalog_genes=int(features["expression_value_" + cell].notna().sum()),
                unknown_catalog_genes=int(features["expression_value_" + cell].isna().sum()),
                input_source_family="CCLE2012", matching_current_experiment_condition=False))
            self.count("reference_" + cell, len(audit), int(audit.used_for_prediction.sum()), int((~audit.usable).sum()))
        hepatic, donors = hepatocyte_reference(contexts, registry,
            minimum_cells=self.c["context"]["minimum_hepatocytes_per_donor"], minimum_donors=self.c["context"]["minimum_donors"])
        features["primary_hepatocyte_percentile"] = features.gene_id.map(hepatic.set_index("gene_id").primary_hepatocyte_percentile)
        features["primary_hepatocyte_donors"] = features.gene_id.map(hepatic.set_index("gene_id").donors).fillna(0).astype(int)
        features["conditioned_percentile_primary_hepatocyte"] = conditioned_percentile(features.primary_hepatocyte_percentile, features.degree_stratum)
        features["missing_reference_means_negative"] = False
        paths = [self.save("context_features", features), self.save("reference_mapping_audit", pd.DataFrame(reference_audit)),
            self.save("reference_identifier_audit", pd.concat(identity_audits, ignore_index=True)),
            self.save("missing_catalog_reference_audit", features.loc[
                features.conditioned_percentile_HuH7.isna() | features.conditioned_percentile_HepG2.isna() | features.conditioned_percentile_primary_hepatocyte.isna()]),
            self.save("hepatocyte_donor_audit", donors), self.save("hepatocyte_gene_reference", hepatic)]
        self.count("primary_hepatocyte_contexts", len(registry), len(donors))
        self.count("primary_hepatocyte_genes", len(hepatic), int(hepatic.reference_eligible.sum()), int((~hepatic.reference_eligible).sum()))
        ranks = self.read(self.c["rankings"])
        for query in self.c["queries"]:
            old = ranks.loc[ranks["query"].eq(query) & ranks.method.eq("C0_original_data")]
            if old.gene_id.duplicated().any() or set(old.gene_id) != set(features.gene_id):
                raise ValueError("Historical baseline does not cover frozen catalog")
            query_features = features.copy()
            query_features["C0_score"] = features.gene_id.map(old.set_index("gene_id").score)
            paths.append(self.save("features/" + query, query_features))
            for cell in self.c["evaluation_contexts"]:
                values, available = frozen_scores(query_features, cell=cell, weight=self.c["context"]["weight"])
                records = []
                for method, score in values.items():
                    records.append(pd.DataFrame(dict(gene_id=features.gene_id, query=query, evaluation_context=cell,
                        method=method, score=score, matching_reference_available=available,
                        reference_applicable=cell != "endothelial", outcomes_used_to_fit=False)))
                result = pd.concat(records, ignore_index=True)
                if not np.array_equal(values["C0_original"], query_features.C0_score.to_numpy()):
                    raise ValueError("Baseline changed during context preparation")
                paths.append(self.save("predictions/" + query + "_" + cell, result))
                self.count("predictions_" + query + "_" + cell, len(query_features), len(result), int((~available).sum()))
        frozen = self.out / "predictions_frozen.json"
        write_json(frozen, dict(outputs=relative_hashes(self.root, paths), inputs=self.inputs.copy(),
            created_utc=datetime.now(timezone.utc).isoformat(), outcomes_used_to_fit=False, same_study_controls_used=False))
        self.complete("predictions", [*paths, frozen], methods=len(METHODS), queries=len(self.c["queries"]),
            parent_graph_unchanged=True, predictions_before_new_outcome_read=True)

    def evaluate(self) -> None:
        """Evaluate full assay universes only after all candidate scores are frozen."""
        if self.done("evaluate"):
            return
        frozen = json.loads(self.input(self.out / "predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, frozen["outputs"])
        verify_hashes(self.root, frozen["inputs"])
        facts = self.read(self.c["data_processed"] + "/functional_endpoint_facts.parquet")
        registry = self.read(self.c["data_processed"] + "/functional_assay_registry.parquet")
        if facts.duplicated(["assay_id", "gene_id"]).any() or registry.assay_id.duplicated().any():
            raise ValueError("Duplicate endpoint identity")
        metrics, continuous, diagnostics, correlations, coverage, bootstrap = [], [], [], [], [], []
        primary_part: dict[str, Any] = {}
        for query in self.c["queries"]:
            features = self.read(self.proc / "features" / (query + ".parquet")).set_index("gene_id")
            frames = {cell: self.read(self.proc / "predictions" / (query + "_" + cell + ".parquet")) for cell in self.c["evaluation_contexts"]}
            for assay in registry.itertuples(index=False):
                target = facts.loc[facts.assay_id.eq(assay.assay_id)].copy().reset_index(drop=True)
                aligned = features.reindex(target.gene_id).reset_index()
                if aligned.C0_score.isna().any() or target.empty:
                    raise ValueError("Endpoint outside complete frozen catalog")
                scores = {method: group.set_index("gene_id").score.reindex(target.gene_id).to_numpy(float)
                    for method, group in frames[assay.cell_context].groupby("method")}
                if any(not np.isfinite(v).all() for v in scores.values()):
                    raise ValueError("Missing scores in full measured universe")
                available = aligned["conditioned_percentile_" + assay.cell_context].notna() if assay.cell_context != "endothelial" else pd.Series(False, index=aligned.index)
                meta = dict(query=query, assay=assay.assay_id, study_id=assay.study_id, cell_context=assay.cell_context,
                    condition=assay.condition, endpoint=assay.endpoint, scope="all_measured", measured_genes=len(target),
                    matched_reference_genes=int(available.sum()), reference_applicable=assay.cell_context != "endothelial",
                    independent_validation=False, previously_exposed=True, same_study_CTRL_used=False)
                coverage.append(meta)
                if assay.binary_kind != "none":
                    any_hit = (target.detected_increase.fillna(False) | target.detected_decrease.fillna(False)).to_numpy(bool)
                    for direction in ["any", "increase", "decrease"]:
                        labels = any_hit if direction == "any" else target["detected_" + direction].fillna(False).to_numpy(bool)
                        for method, score in scores.items():
                            metrics.append({**meta, "method":method, "direction":direction,
                                **complete_metrics(target.gene_id.to_numpy(), labels, score, top_k=self.c["evaluation"]["top_k"])})
                    diag, corr = context_diagnostic(aligned, any_hit, cell=assay.cell_context)
                    diagnostics.append(diag.assign(query=query, assay=assay.assay_id, study_id=assay.study_id))
                    correlations.append({**meta, **corr})
                    if assay.assay_id == self.c["primary"]["assay"]:
                        if len(target) != 19314 or any_hit.sum() != 75:
                            raise ValueError("Primary denominator or author hit rule changed")
                        paired = paired_ap_bootstrap(any_hit.astype(int), scores, seed=self.c["seed"],
                            draws=self.c["evaluation"]["bootstrap_draws"], baseline="C0_original")
                        bootstrap.append(paired.assign(query=query, assay=assay.assay_id))
                        if query == self.c["primary"]["query"]:
                            primary_part = dict(labels=any_hit, features=aligned, scores=scores)
                else:
                    effects = pd.to_numeric(target.effect, errors="coerce")
                    for method, score in scores.items():
                        order = np.lexsort((target.gene_id.to_numpy().astype(np.int64), -score))
                        continuous.append({**meta, "method":method, "binary_hit_rule_created":False,
                            "score_vs_signed_effect_spearman":rank_correlation(pd.Series(score), effects),
                            "score_vs_absolute_effect_spearman":rank_correlation(pd.Series(score), effects.abs()),
                            "background_median_effect":effects.median(),
                            **{f"top{k}_median_effect":effects.iloc[order[:min(k, len(order))]].median() for k in self.c["evaluation"]["top_k"]}})
                LOGGER.info("context_effect_assay_evaluated query=%s assay=%s genes=%d", query, assay.assay_id, len(target))
        result = pd.DataFrame(metrics)
        comparisons = result.merge(result.loc[result.method.eq("C0_original"), ["query", "assay", "direction", "AP"]].rename(columns={"AP":"baseline_AP"}),
            on=["query", "assay", "direction"], validate="many_to_one")
        comparisons["AP_difference"] = comparisons.AP - comparisons.baseline_AP
        study = comparisons.loc[comparisons.direction.eq("any")].groupby(["query", "study_id", "method"], sort=True).agg(
            conditions=("assay", "size"), median_AP_difference=("AP_difference", "median"),
            minimum_AP_difference=("AP_difference", "min"), maximum_AP_difference=("AP_difference", "max"),
            positive_conditions=("AP_difference", lambda x: int((x > 0).sum()))).reset_index()
        # Check every original C0 binary metric, not just the displayed primary condition.
        historical = self.read(self.c["historical_metrics"])
        expected = historical.loc[historical.method.eq("C0_original_data") & historical.scope.eq("all_measured")]
        reproduced = result.loc[result.method.eq("C0_original")].merge(expected,
            on=["query", "assay", "direction"], suffixes=("", "_historical"), validate="one_to_one")
        if len(reproduced) != len(result.loc[result.method.eq("C0_original")]):
            raise ValueError("Historical baseline rows are missing")
        checks = []
        for column in ["measured_genes", "assay_hits", "AP", "first_hit_rank", "top10_hits", "top20_hits", "top100_hits", "top500_hits", "recall_at_500"]:
            left, right = reproduced[column].to_numpy(float), reproduced[column + "_historical"].to_numpy(float)
            checks.append(dict(metric=column, rows=len(reproduced), exact=np.array_equal(left, right, equal_nan=True)))
        if not checks or not all(r["exact"] for r in checks):
            raise ValueError("Historical baseline not exactly reproduced")
        null, null_summary = matched_expression_null(primary_part["labels"], primary_part["features"].C0_score.to_numpy(float),
            primary_part["features"].conditioned_percentile_HuH7.to_numpy(float), primary_part["features"].degree_stratum.to_numpy(),
            weight=self.c["context"]["weight"], draws=self.c["evaluation"]["permutation_draws"], seed=self.c["seed"])
        paths = [self.save("functional_metrics", result, readable=True), self.save("functional_comparisons", comparisons),
            self.save("continuous_metrics", pd.DataFrame(continuous), readable=True), self.save("study_summary", study, readable=True),
            self.save("context_bin_diagnostics", pd.concat(diagnostics, ignore_index=True)), self.save("context_correlations", pd.DataFrame(correlations), readable=True),
            self.save("assay_coverage", pd.DataFrame(coverage), readable=True), self.save("paired_bootstrap", pd.concat(bootstrap, ignore_index=True), readable=True),
            self.save("matched_expression_null", null), self.save("baseline_reproduction", pd.DataFrame(checks), readable=True)]
        p = self.out / "matched_null_summary.json"
        write_json(p, null_summary)
        paths.append(p)
        # Gene-level primary changes are retained for diagnosis, never used to refit the multiplier.
        aligned = primary_part["features"].copy()
        aligned["author_hit"] = primary_part["labels"]
        for method in ["C0_original", "C0_expression_fixed", "C0_mismatched_cell_control"]:
            values = primary_part["scores"][method]
            order = np.lexsort((aligned.gene_id.to_numpy().astype(np.int64), -values))
            ranks = np.empty(len(order), int)
            ranks[order] = np.arange(1, len(order) + 1)
            aligned[method + "_rank"] = ranks
            aligned[method + "_score"] = values
        aligned["rank_improvement"] = aligned.C0_original_rank - aligned.C0_expression_fixed_rank
        paths.append(self.save("primary_gene_changes", aligned, readable=True))
        self.count("binary_metric_rows", len(result), len(result))
        self.count("all_assay_coverage", len(registry) * len(self.c["queries"]), len(coverage))
        self.complete("evaluate", paths, historical_metrics_exact=True, empirical_primary_null_p=null_summary["empirical_upper_p"])

    def decide(self) -> None:
        """Apply the frozen advancement gate without searching alternative parameters."""
        if self.done("decision"):
            return
        metrics = self.read(self.proc / "functional_metrics.parquet")
        main = metrics.loc[metrics["query"].eq(self.c["primary"]["query"]) & metrics.assay.eq(self.c["primary"]["assay"]) & metrics.direction.eq("any")].set_index("method")
        bootstrap = self.read(self.proc / "paired_bootstrap.parquet")
        interval = bootstrap.loc[bootstrap["query"].eq(self.c["primary"]["query"]) & bootstrap.arm.eq(self.c["primary"]["method"])].iloc[0]
        study = self.read(self.proc / "study_summary.parquet")
        selected = study.loc[study["query"].eq(self.c["primary"]["query"]) & study.method.eq(self.c["primary"]["method"]) & study.study_id.isin(["Emmer2021", "Goedeke2021", "Hamilton2023"])]
        null = json.loads(self.input(self.out / "matched_null_summary.json").read_text(encoding="utf-8"))
        base, candidate = main.loc["C0_original"], main.loc["C0_expression_fixed"]
        rules = [dict(rule="primary_relative_AP_gain_at_least_5pct", passed=bool(candidate.AP >= base.AP * (1 + self.c["evaluation"]["minimum_relative_AP_gain"]))),
            dict(rule="primary_bootstrap_difference_lower_above_zero", passed=bool(interval.difference_ci_low > self.c["evaluation"]["primary_interval_lower"])),
            dict(rule="primary_top500_hits_not_lower", passed=bool(candidate.top500_hits >= base.top500_hits)),
            dict(rule="degree_matched_permutation_p_at_most_005", passed=bool(null["empirical_upper_p"] <= self.c["evaluation"]["primary_null_p"])),
            dict(rule="primary_AP_above_mismatched_cell", passed=bool(candidate.AP > main.loc["C0_mismatched_cell_control", "AP"])),
            dict(rule="three_hepatic_studies_positive_median", passed=bool((selected.median_AP_difference > 0).sum() >= self.c["evaluation"]["minimum_development_studies_with_positive_median_delta"]))]
        advance = all(r["passed"] for r in rules)
        decision = dict(advancement_gate_passed=advance, default_changed=False, new_blind_validation=False,
            parameter_search_performed=False, module_retest_started=False,
            next_action="separate_module_retest_required_no_significance_inherited" if advance else "stop_expression_reranking_keep_context_for_explanation",
            primary_AP=float(candidate.AP), baseline_AP=float(base.AP), positive_hepatic_studies=int((selected.median_AP_difference > 0).sum()),
            bootstrap_difference_low=float(interval.difference_ci_low), bootstrap_difference_high=float(interval.difference_ci_high),
            null=null, rules=rules)
        p = self.out / "decision.json"
        write_json(p, decision)
        self.count("frozen_advancement_rules", len(rules), len(rules))
        self.complete("decision", [p, self.save("decision_rules", pd.DataFrame(rules), readable=True)], advance_to_module_retest=advance)

    def supplement(self) -> None:
        """Qualify cached transport receipts without retrying a security challenge."""
        if self.done("supplement"):
            return
        receipt_path = self.out / "U2_repository_dataset_request.json"
        discovery_path = self.out / "supplement_discovery.json"
        status: dict[str, Any] = dict(paper_pmid="34809444", paper_doi="10.1161/CIRCRESAHA.120.318141",
            valid_dataset=False, functional_studies_added=0, automatic_retry_allowed=False,
            skill="nature-downloader", status="not_acquired", effect_experiment_inclusion=False)
        if discovery_path.exists():
            discovery = json.loads(self.input(discovery_path).read_text(encoding="utf-8"))
            for resource in discovery["resources"]:
                p = self.input(resource["path"])
                if file_hash(p) != resource["sha256"]:
                    raise ValueError("Supplement discovery metadata changed")
        if receipt_path.exists():
            receipt = json.loads(self.input(receipt_path).read_text(encoding="utf-8"))
            p = self.input(receipt["path"])
            if file_hash(p) != receipt["sha256"]:
                raise ValueError("Supplement transport bytes changed")
            content = p.read_bytes()
            is_html = b"<html" in content[:4096].lower() or b"<!doctype html" in content[:4096].lower()
            status.update(transport_acquired=receipt["acquired"], bytes=len(content), sha256=receipt["sha256"],
                source_url=receipt["requested_url"], content_is_HTML=is_html,
                status="publisher_verification_waiting_user" if is_html else "requires_separate_dataset_qualification",
                next_action="do_not_auto_retry", reason="HTML_security_challenge_is_not_CSV" if is_html else "not_yet_schema_and_universe_validated")
        path = self.out / "supplement_qualification.json"
        write_json(path, status)
        audit = pd.DataFrame([status])
        verification = self.out / "publisher_verification.tsv"
        pd.DataFrame([dict(id="PMID34809444", project=self.c["run_id"],
            title="Posttranscriptional Regulation of the Human LDL Receptor by the U2-Spliceosome",
            doi=status["paper_doi"], year=2021, venue="Circulation Research", publisher="AHA / ZORA repository",
            status=status["status"], source_url=status.get("source_url", ""), current_url=status.get("source_url", ""),
            next_action="mark_do_not_auto_retry", notes=status.get("reason", "not_acquired"))]).to_csv(verification, sep="\t", index=False, encoding="utf-8")
        self.count("supplement_content_qualification", int(receipt_path.exists()), 0)
        self.complete("supplement", [path, verification, self.save("supplement_qualification_audit", audit)], valid_functional_dataset=False)

    def tests(self) -> None:
        """Run the required full synthetic test suite once and preserve its receipt."""
        if self.done("test"):
            return
        log = self.out / "pytest_full.log"
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        LOGGER.info("context_effect_full_pytest_started log=%s", log)
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=self.root,
                stdout=stream, stderr=subprocess.STDOUT, env=env, check=False)
        lines = log.read_text(encoding="utf-8").splitlines()
        summary = next((line for line in reversed(lines) if re.search(r"\d+ passed", line)), "test_summary_not_found")
        receipt = self.out / "pytest_receipt.json"
        write_json(receipt, dict(exit_code=result.returncode, summary=summary,
            command="python -m pytest -q", independent_large_download_required=False))
        if result.returncode:
            raise RuntimeError("Full test suite failed; inspect " + str(log))
        self.count("full_test_run", 1, 1)
        self.complete("test", [log, receipt], summary=summary)

    def report(self) -> None:
        """Explain every fixed arm and endpoint without selecting a winning subset."""
        if self.done("report"):
            return
        decision = json.loads(self.input(self.out / "decision.json").read_text(encoding="utf-8"))
        supplement = json.loads(self.input(self.out / "supplement_qualification.json").read_text(encoding="utf-8"))
        tests = json.loads(self.input(self.out / "pytest_receipt.json").read_text(encoding="utf-8"))
        metrics = self.read(self.proc / "functional_metrics.parquet")
        primary = metrics.loc[metrics["query"].eq(self.c["primary"]["query"]) & metrics.assay.eq(self.c["primary"]["assay"]) & metrics.direction.eq("any")].set_index("method").reindex(METHODS)
        paired = self.read(self.proc / "paired_bootstrap.parquet")
        study = self.read(self.proc / "study_summary.parquet")
        coverage = self.read(self.proc / "assay_coverage.parquet")
        corr = self.read(self.proc / "context_correlations.parquet")
        diagnostics = self.read(self.proc / "context_bin_diagnostics.parquet")
        continuous = self.read(self.proc / "continuous_metrics.parquet")
        paths: list[Path] = []
        result_line = "通过预设排序门槛，需另行重算机制模块；本结果不继承旧模块显著性。" if decision["advancement_gate_passed"] else "未通过预设效果门槛，停止这条固定表达重排支线；新增背景保留作覆盖审计和解释。"
        names = {"C0_original":"原C0", "degree_only":"仅PPI连接度", "expression_only":"仅匹配细胞表达",
            "expression_degree_conditioned_only":"仅分层表达", "C0_expression_fixed":"C0＋匹配表达（主方案）",
            "C0_degree_control":"C0＋连接度对照", "C0_mismatched_cell_control":"C0＋错配细胞对照",
            "C0_primary_hepatocyte_reference":"C0＋原代肝细胞参照"}
        lines = ["# 新增细胞背景效果验证", "", f"运行：`{self.c['run_id']}`。{result_line}", "",
            "## 做了什么", "", "冻结原图、原C0分数、0.2固定倍率权重和8组方法，先保存全部预测及哈希，再解析功能终点。使用全部实测基因，未知表达保持中性；没有挑选背景已覆盖子集，也没有训练或搜索权重。",
            "", "现有5项研究、13个条件、2种表型输入均完成；11个二元条件按任一/升高/降低方向分别计算，2个连续终点保留连续评价。Hamilton的8个条件按同一研究汇总。", "",
            "## 主终点绝对结果", "", "脂质输入、HuH7 LDL-rich：19,314个实测基因、75个作者功能命中。AP表示功能筛选排序，与疾病基因MRR不可互换。原C0为现行表型夹持传播＋Leiden系统的排序，不能将其当作最早V0 RWR。", "",
            "| 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 阳性排名中位数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for method, row in primary.iterrows():
            lines.append(f"| {names[method]} | {row.AP:.8f} | {int(row.top10_hits)} | {int(row.top20_hits)} | {int(row.top100_hits)} | {int(row.top500_hits)} | {row.recall_at_500:.4f} | {int(row.first_hit_rank)} | {row.positive_rank_median:.1f} |")
        lines += ["", "精确并列使用数值NCBI Gene ID打破；并列边界的期望命中数另存于完整指标表。表达未知在仅表达对照中为0.5，在组合中为倍率1；它不是阴性。", "",
            "## 主方案的不确定性与停止规则", "", f"主AP成对差值95%描述区间：[{decision['bootstrap_difference_low']:.8f}, {decision['bootstrap_difference_high']:.8f}]（500次基因bootstrap）。",
            f"连接度/基因类型分层置换：p={decision['null']['empirical_upper_p']:.4f}（199次）。这两个统计量均没有消除基因相关性或历史开发选择偏差。", "",
            "| 冻结规则 | 通过 |", "| --- | --- |"]
        for rule in decision["rules"]:
            lines.append(f"| {rule['rule']} | {'是' if rule['passed'] else '否'} |")
        lines += ["", "## 跨研究一致性", "", "以下为主组合相对C0的AP差；不同论文的筛选库不同，AP不直接池化，也不把Hamilton的多个条件当成多项独立研究。", "",
            "| 输入 | 研究 | 条件数 | AP差中位数 | 最小差 | 最大差 | 改善条件数 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in study.loc[study.method.eq("C0_expression_fixed")].itertuples(index=False):
            lines.append(f"| {row.query} | {row.study_id} | {row.conditions} | {row.median_AP_difference:.8f} | {row.minimum_AP_difference:.8f} | {row.maximum_AP_difference:.8f} | {row.positive_conditions} |")
        primary_coverage = coverage.loc[coverage["query"].eq("lipid") & coverage.assay.eq("LDL_rich")].iloc[0]
        primary_corr = corr.loc[corr["query"].eq("lipid") & corr.assay.eq("LDL_rich")].iloc[0]
        bins = diagnostics.loc[diagnostics["query"].eq("lipid") & diagnostics.assay.eq("LDL_rich")].groupby("expression_bin", sort=True)[["measured_genes", "author_hits"]].sum().reset_index()
        paths.append(self.save("primary_expression_bin_summary", bins, readable=True))
        lines += ["", "## 数据是否发挥作用", "", f"主条件匹配表达覆盖{int(primary_coverage.matched_reference_genes):,}/19,314基因。表达与PPI连接度秩相关为{primary_corr.expression_degree_spearman:.4f}。", "",
            "| 表达百分位箱（1低、5高） | 实测基因 | 作者命中 | 命中比例 |", "| --- | ---: | ---: | ---: |"]
        for row in bins.itertuples(index=False):
            lines.append(f"| {row.expression_bin} | {row.measured_genes} | {row.author_hits} | {row.author_hits/row.measured_genes:.5f} |")
        lines += ["", "完整的连接度分层×表达箱诊断另存Parquet。仅表达/仅连接度/错配细胞可检验一般表达量和网络枢纽效应；它们的表现不能单独证明细胞特异机制。原代肝参照按5供者等权汇总，未将细胞当独立供者。内皮缺匹配新背景，相关表达组合精确保留C0。", "",
            "## 连续终点", "", "没有为连续RNAi/CRISPR读数额外发明阳性阈值。下表是脂质输入下原C0与主组合的秩相关；所有8组和两个输入的Top-K效应中位数见continuous_metrics.csv。", "",
            "| 研究 | 方法 | 有符号效应秩相关 | 绝对效应秩相关 |", "| --- | --- | ---: | ---: |"]
        for row in continuous.loc[continuous["query"].eq("lipid") & continuous.method.isin(["C0_original", "C0_expression_fixed"])].itertuples(index=False):
            lines.append(f"| {row.study_id} | {names[row.method]} | {row.score_vs_signed_effect_spearman:.6f} | {row.score_vs_absolute_effect_spearman:.6f} |")
        lines += ["", "## 公开补充资料", "", f"已定位PMID34809444的ZORA全筛选CSV链接；本地HTTP回执虽成功，实际内容为人机验证HTML（{supplement.get('bytes', 0)}字节），不是有效CSV，新增功能研究0。本轮没有使用它或摘要命中名单参与评价。",
            "依nature-downloader规则停止自动访问验证页，保留原始响应、元数据、传输回执及单独内容审核。状态：`publisher_verification_waiting_user` / `do_not_auto_retry`。", "",
            "## 验收与下一步", "", f"全套测试：{tests['summary']}。所有原C0二元指标精确复现；默认图、模块和排序入口均未更改。",
            "这是已暴露功能筛选的回顾性诊断，没有新增独立验证、患者数据或因果证明。", "",
            ("按冻结规则开展独立的模块重验，排名结果不替代模块稳定性和表型特异性评价。" if decision["advancement_gate_passed"] else "当前不继续调表达倍率或盲目扩表达表。数据工作下一优先级是取得并审核完整基因干预筛选总体（含未命中记录），增加真正匹配的功能终点；当前新表达仅用作组织/细胞背景解释。正常肝表达和遗传坐标匹配不等同于新增干预证据。"),
            "", "完整结果：functional_metrics.csv、study_summary.csv、paired_bootstrap.csv、continuous_metrics.csv、decision.json；处理表/全排序位于配置processed目录。", "",
            "复现：`python scripts/run_cardio_context_effect.py`；只读核验：`python scripts/run_cardio_context_effect.py --stage verify`。迁移需复制completion_manifest.json中所有相对路径输入/输出，运行时无需GPU和重新下载。", ""]
        p = self.out / "report_zh.md"
        p.write_text("\n".join(lines), encoding="utf-8")
        paths.append(p)
        self.count("reported_fixed_arms", len(METHODS), len(primary))
        self.complete("report", paths, frozen_gate_passed=decision["advancement_gate_passed"], default_changed=False)

    def seal(self) -> None:
        """Seal sources, dependencies, raw receipts and every generated comparison."""
        for stage in ["freeze", "predictions", "evaluate", "decision", "supplement", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Cannot seal incomplete stage " + stage)
        for name in ["tests/cardio_system/test_context_effect.py", "CARDIO_CONTEXT_EFFECT_ENTRY.md",
                "src/cardio_mechanism_system/trait_cells.py", "src/cardio_mechanism_system/joint_cycle.py"]:
            self.input(name)
        for p in (self.root / self.c["raw"]).rglob("*"):
            if p.is_file():
                self.input(p)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*")
            if p.is_file() and p.name != "completion_manifest.json"]
        decision = json.loads((self.out / "decision.json").read_text(encoding="utf-8"))
        write_json(self.out / "completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), software=runtime_versions(),
            default_changed=False, functional_studies_added=0, new_blind_validation=False,
            advancement_gate_passed=decision["advancement_gate_passed"],
            module_retest_required=decision["advancement_gate_passed"],
            relative_paths_only=True, parameter_search=False))
        self.verify()

    def verify(self) -> None:
        """Read-only verification works after moving the whole registered package."""
        receipt = json.loads((self.out / "completion_manifest.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, receipt["inputs"])
        verify_hashes(self.root, receipt["outputs"])
        LOGGER.info("context_effect_verified inputs=%d outputs=%d", len(receipt["inputs"]), len(receipt["outputs"]))

    def run(self, stage: str = "all") -> None:
        """Resume a bounded stage sequence; sealed runs are always read-only."""
        if stage == "verify" or (self.out / "completion_manifest.json").exists():
            self.verify()
            return
        stages = {"freeze":self.freeze, "predictions":self.predictions, "evaluate":self.evaluate,
            "decision":self.decide, "supplement":self.supplement, "test":self.tests, "report":self.report}
        if stage != "all" and stage not in stages:
            raise ValueError("Unknown experiment stage")
        for name, action in stages.items():
            action()
            if stage == name:
                return
        self.seal()
