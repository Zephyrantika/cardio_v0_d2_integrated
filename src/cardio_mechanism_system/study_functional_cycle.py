"""A bounded, resumable study-separated functional evidence experiment."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from cardio_mechanism_system.context_effect import complete_metrics, frozen_scores
from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle
from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.functional_transfer_data import discover
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.study_functional_prior import (
    METHODS, diffuse_positive_prior, evaluation_scopes, fuse_percentiles,
    ppi_transition, shuffled_prior, study_prior,
)
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)


class StudyFunctionalCycle(ContextEffectCycle):
    """Separate all-paper training labels from heldout-paper endpoint evaluation."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        if self.c["methods"] != list(METHODS):
            raise ValueError("Frozen functional method list differs")
        self.proc, self.out = (self.root / self.c[k] for k in ("processed", "output"))
        for folder in (self.proc, self.out):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("Unsafe functional experiment output path")
            folder.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def freeze(self) -> None:
        """Freeze protocol, code and parent artifacts before new predictions."""
        if self.done("freeze"):
            return
        for name in [self.config_path, self.c["plan"], "AGENTS.md",
                "src/cardio_mechanism_system/study_functional_prior.py",
                "src/cardio_mechanism_system/study_functional_cycle.py",
                "src/cardio_mechanism_system/functional_transfer_data.py",
                "scripts/run_cardio_functional_transfer.py"]:
            self.input(name)
        parent = json.loads(self.input(self.c["context_parent"]).read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"])
        verify_hashes(self.root, parent["outputs"])
        self.inputs.update(parent["inputs"])
        self.inputs.update(parent["outputs"])
        registry = self.read(self.c["data_processed"] + "/functional_assay_registry.parquet")
        binary = registry.loc[registry.binary_kind.ne("none")]
        if set(binary.study_id) != set(self.c["binary_studies"]) or binary.doi.groupby(binary.study_id).nunique().ne(1).any():
            raise ValueError("Unexpected study/DOI family definition")
        families = binary[["study_id", "doi"]].drop_duplicates()
        if families.doi.duplicated().any():
            raise ValueError("Duplicate paper split over functional folds")
        p = self.out / "protocol_frozen.json"
        write_json(p, dict(created_utc=datetime.now(timezone.utc).isoformat(), config=self.c,
            retrospective_previously_exposed=True, independently_blind=False, parameter_search=False,
            split_unit="complete_publication_all_conditions", graph_background_source_disjointness="not_established",
            training_reads="Parquet study_id predicate; heldout rows not supplied to prior builder"))
        self.count("binary_study_design", len(binary), len(families))
        self.complete("freeze", [p, self.save("study_family_registry", families)])

    def search(self) -> None:
        """Qualify at most three new candidates without turning metadata into labels."""
        if self.done("search"):
            return
        summary = discover(self.root, self.c)
        discovery = pd.read_parquet(self.input(self.out / "literature_discovery.parquet"))
        self.input(self.out / "discovery_complete.json")
        registry = self.read(self.c["data_processed"] + "/functional_assay_registry.parquet")
        discovery["already_used_study"] = discovery.doi.isin(registry.doi.str.lower())
        discovery["source_family"] = discovery.doi.replace({
            "10.1101/2023.01.09.500804":"Hamilton2023", "10.1016/j.xgen.2023.100304":"Hamilton2023",
            "10.1101/2023.09.08.23295253":"BEAN2024", "10.1038/s41588-024-01726-6":"BEAN2024",
            "10.1101/2023.12.21.572875":"hSIDT1_2024", "10.26508/lsa.202402624":"hSIDT1_2024"})
        discovery["duplicate_family_record"] = discovery.source_family.duplicated(keep=False)
        discovery["screen_scope_confirmed"] = False
        qualifications = pd.DataFrame([
            dict(doi="10.1161/circresaha.120.318141", candidate="U2-Spliceosome", endpoint="LDL_uptake",
                status="full_screen_attachment_blocked_by_previously_recorded_repository_verification",
                complete_universe_acquired=False, new_functional_dataset=False,
                next_action="manual_authorized_repository_retrieval_then_independent_schema_audit"),
            dict(doi="10.1161/atvb.42.suppl_1.117", candidate="ATVB2022_Abstract117", endpoint="LDL_uptake",
                status="meeting_abstract_not_complete_primary_screen_data",
                complete_universe_acquired=False, new_functional_dataset=False,
                next_action="require_full_publication_and_complete_gene_level_results"),
            dict(doi="10.1161/atvb.44.suppl_1.1024", candidate="ATVB2024_Abstract1024", endpoint="Lp_a_uptake",
                status="different_lipoprotein_endpoint_and_meeting_abstract_only",
                complete_universe_acquired=False, new_functional_dataset=False,
                next_action="keep_Lp_a_separate_require_full_primary_results"),
        ])
        qualifications["found_in_current_search"] = qualifications.doi.isin(discovery.doi)
        for receipt in summary["resources"]:
            if receipt.get("acquired"):
                self.input(receipt["path"])
                self.input(receipt["path"] + ".receipt.json")
        status = self.out / "data_increment.json"
        write_json(status, dict(metadata_records=len(discovery), candidate_reviews=len(qualifications),
            qualified_new_functional_studies=0, functional_training_sources="existing_qualified_sources_only",
            training_augmentation_not_new_independent_data=True, known_blocked_repository_retried=False,
            search_is_exhaustive=False, sources=["PubMed", "Crossref"], MCP_available=False))
        self.count("discovery_records", len(discovery), len(discovery))
        self.count("new_candidate_qualification", len(qualifications), 0)
        self.complete("search", [self.save("literature_source_audit", discovery),
            self.save("new_candidate_qualification", qualifications, readable=True), status])

    def _graph(self) -> tuple[pd.DataFrame, Any, np.ndarray]:
        nodes = self.read(self.c["graph"] + "/node_map.parquet")
        matrix = load_npz(self.input(self.c["graph"] + "/A_gene_gene.npz")).tocsr()
        features = self.read(self.c["context_processed"] + "/context_features.parquet")
        if matrix.shape != (len(nodes), len(nodes)) or not nodes.node_index.eq(np.arange(len(nodes))).all():
            raise ValueError("Frozen PPI/node matrix dimensions differ")
        indices = features.gene_id.map(nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index)
        if indices.isna().any():
            raise ValueError("Frozen catalog gene missing from graph")
        return features, ppi_transition(matrix), indices.to_numpy(int)

    def predict(self) -> None:
        """Use only the other papers' labels for each fold; freeze scores to disk."""
        if self.done("predict"):
            return
        features, transition, gene_ix = self._graph()
        registry = self.read(self.c["data_processed"] + "/functional_assay_registry.parquet")
        facts_path = self.input(self.c["data_processed"] + "/functional_endpoint_facts.parquet")
        paths, diagnostics, splits = [], [], []
        folds = self.c["binary_studies"] + ["continuous_auxiliary"]
        for fold_number, heldout in enumerate(folds):
            train_ids = [s for s in self.c["binary_studies"] if s != heldout]
            # Predicate read prevents heldout rows from entering the prior builder.
            training = pd.read_parquet(facts_path, filters=[("study_id", "in", train_ids)])
            prior, ledger = study_prior(training, features.gene_id, heldout_study=heldout, allowed_studies=train_ids)
            paths.extend([self.save("folds/" + heldout + "/training_prior", prior),
                self.save("folds/" + heldout + "/training_ledger", ledger)])
            source = np.zeros(transition.shape[0])
            source[gene_ix] = prior.source_value.to_numpy(float)
            propagated, diag = diffuse_positive_prior(transition, source, **self.c["solver"])
            shuffled = shuffled_prior(prior.source_value.to_numpy(float), features.degree_stratum.to_numpy(), seed=self.c["seed"] + fold_number)
            shuffled_source = np.zeros_like(source)
            shuffled_source[gene_ix] = shuffled
            control, control_diag = diffuse_positive_prior(transition, shuffled_source, **self.c["solver"])
            diagnostics.extend([dict(fold=heldout, method="functional_PPI", **diag), dict(fold=heldout, method="shuffled_PPI", **control_diag)])
            assays = registry.loc[registry.study_id.eq(heldout)] if heldout != "continuous_auxiliary" else registry.loc[registry.binary_kind.eq("none")]
            splits.append(dict(fold=heldout, training_studies=train_ids, test_studies=sorted(set(assays.study_id)),
                test_assays=assays.assay_id.tolist(), training_conditions=training.assay_id.nunique(),
                training_rows=len(training), seed_genes=int(prior.positive_seed.sum()),
                test_label_rows_used=0, split_unit="complete_publication", graph_source_disjointness_established=False))
            for query in self.c["queries"]:
                qf = self.read(self.c["context_processed"] + "/features/" + query + ".parquet")
                if not qf.gene_id.equals(features.gene_id):
                    raise ValueError("Feature catalog order differs")
                for cell in sorted(set(assays.cell_context)):
                    old, _ = frozen_scores(qf, cell=cell, weight=.2)
                    result = pd.DataFrame(dict(gene_id=features.gene_id, C0_original=old["C0_original"],
                        C0_expression_fixed=old["C0_expression_fixed"], functional_lookup=prior.source_value.to_numpy(float),
                        functional_PPI=propagated[gene_ix]))
                    for arm, values in [("C0_lookup_fusion", prior.source_value.to_numpy(float)),
                            ("C0_functional_fusion", propagated[gene_ix]), ("C0_shuffled_functional_control", control[gene_ix])]:
                        result[arm] = fuse_percentiles(old["C0_original"], values, **self.c["fusion"])
                    result["fold"], result["query"], result["cell_context"] = heldout, query, cell
                    result["test_labels_used_for_prediction"] = False
                    paths.append(self.save("predictions/" + heldout + "_" + query + "_" + cell, result))
            self.count("training_" + heldout, len(training), len(prior), int((~prior.training_measured).sum()))
            LOGGER.info("functional_transfer_predicted fold=%s training=%s seed_genes=%d", heldout, train_ids, prior.positive_seed.sum())
        paths.extend([self.save("fold_ledger", pd.DataFrame(splits), readable=True),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics), readable=True)])
        freeze = self.out / "predictions_frozen.json"
        write_json(freeze, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths),
            created_utc=datetime.now(timezone.utc).isoformat(), test_outcomes_supplied_to_training=False,
            training_labels_used=True, split_unit="complete_publication", retrospective=True))
        self.complete("predict", [*paths, freeze], folds=len(folds), no_test_label_training=True)

    def evaluate(self) -> None:
        """Read heldout outcomes after freezing; report full and diagnostic scopes."""
        if self.done("evaluate"):
            return
        freeze = json.loads(self.input(self.out / "predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, freeze["inputs"])
        verify_hashes(self.root, freeze["outputs"])
        facts = self.read(self.c["data_processed"] + "/functional_endpoint_facts.parquet")
        registry = self.read(self.c["data_processed"] + "/functional_assay_registry.parquet")
        metrics, continuous, coverage, intervals = [], [], [], []
        for assay in registry.itertuples(index=False):
            heldout = assay.study_id if assay.binary_kind != "none" else "continuous_auxiliary"
            prior = self.read(self.proc / "folds" / heldout / "training_prior.parquet")
            target = facts.loc[facts.assay_id.eq(assay.assay_id)].reset_index(drop=True)
            scopes = evaluation_scopes(prior, target.gene_id)
            for query in self.c["queries"]:
                predictions = self.read(self.proc / "predictions" / (heldout + "_" + query + "_" + assay.cell_context + ".parquet")).set_index("gene_id").reindex(target.gene_id)
                if predictions[list(METHODS)].isna().any().any():
                    raise ValueError("Heldout measured genes missing frozen predictions")
                scores = {arm:predictions[arm].to_numpy(float) for arm in METHODS}
                meta = dict(query=query, assay=assay.assay_id, study_id=assay.study_id,
                    cell_context=assay.cell_context, condition=assay.condition, fold=heldout,
                    previously_exposed=True, new_blind_validation=False, target_study_used_for_training=False)
                for scope, mask in scopes.items():
                    coverage.append({**meta, "scope":scope, "measured_genes":int(mask.sum()),
                        "excluded_training_positives":int((~scopes["no_borrowed_positive"]).sum())})
                    if not mask.any():
                        continue
                    if assay.binary_kind != "none":
                        for direction in ["any", "increase", "decrease"]:
                            labels = ((target.detected_increase | target.detected_decrease) if direction == "any" else target["detected_" + direction]).to_numpy(bool)
                            for arm, score in scores.items():
                                metrics.append({**meta, "scope":scope, "direction":direction, "method":arm,
                                    **complete_metrics(target.gene_id.to_numpy()[mask], labels[mask], score[mask], top_k=self.c["evaluation"]["top_k"])})
                        if assay.assay_id == "LDL_rich" and scope in {"all_measured", "no_borrowed_positive"}:
                            labels = (target.detected_increase | target.detected_decrease).to_numpy(bool)
                            if 0 < labels[mask].sum() < mask.sum():
                                paired = paired_ap_bootstrap(labels[mask].astype(int), {k:v[mask] for k,v in scores.items()},
                                    seed=self.c["seed"], draws=self.c["evaluation"]["bootstrap_draws"], baseline="C0_original")
                                intervals.append(paired.assign(query=query, assay=assay.assay_id, scope=scope))
                    else:
                        effects = pd.to_numeric(target.effect, errors="coerce").to_numpy(float)[mask]
                        for arm, score in scores.items():
                            values = score[mask]
                            order = np.lexsort((target.gene_id.to_numpy()[mask].astype(np.int64), -values))
                            continuous.append({**meta, "scope":scope, "method":arm, "measured_genes":int(mask.sum()),
                                "signed_effect_spearman":rank_correlation(pd.Series(values), pd.Series(effects)),
                                "absolute_effect_spearman":rank_correlation(pd.Series(values), pd.Series(np.abs(effects))),
                                "binary_rule_invented":False,
                                **{f"top{k}_median_effect":float(np.median(effects[order[:min(k,len(order))]])) for k in self.c["evaluation"]["top_k"]}})
                LOGGER.info("functional_transfer_evaluated assay=%s query=%s genes=%d", assay.assay_id, query, len(target))
        result = pd.DataFrame(metrics)
        keys = ["query", "assay", "direction", "scope"]
        comparisons = result.merge(result.loc[result.method.eq("C0_original"), keys + ["AP"]].rename(columns={"AP":"baseline_AP"}), on=keys, validate="many_to_one")
        comparisons["AP_difference"] = comparisons.AP - comparisons.baseline_AP
        study = comparisons.loc[comparisons.direction.eq("any")].groupby(["query", "scope", "study_id", "method"], sort=True).agg(
            conditions=("assay", "size"), median_AP=("AP", "median"), median_AP_difference=("AP_difference", "median"),
            minimum_AP_difference=("AP_difference", "min"), maximum_AP_difference=("AP_difference", "max"),
            positive_conditions=("AP_difference", lambda x:int((x>0).sum()))).reset_index()
        historical = self.read(self.c["historical_metrics"])
        check = result.loc[result.method.eq("C0_original") & result.scope.eq("all_measured")].merge(
            historical.loc[historical.method.eq("C0_original_data") & historical.scope.eq("all_measured")],
            on=["query", "assay", "direction"], suffixes=("", "_old"), validate="one_to_one")
        checks = [dict(metric=key, rows=len(check), exact=np.array_equal(check[key].to_numpy(float), check[key+"_old"].to_numpy(float), equal_nan=True))
            for key in ["AP", "assay_hits", "measured_genes", "top10_hits", "top20_hits", "top100_hits", "top500_hits", "recall_at_500"]]
        if len(check)!=66 or not all(r["exact"] for r in checks):
            raise ValueError("Frozen baseline metrics failed exact reproduction")
        self.count("full_scope_binary_metrics", len(result), len(result))
        self.complete("evaluate", [self.save("functional_metrics", result, readable=True),
            self.save("functional_comparisons", comparisons), self.save("study_summary", study, readable=True),
            self.save("continuous_metrics", pd.DataFrame(continuous), readable=True),
            self.save("scope_coverage", pd.DataFrame(coverage), readable=True),
            self.save("paired_bootstrap", pd.concat(intervals, ignore_index=True), readable=True),
            self.save("baseline_reproduction", pd.DataFrame(checks), readable=True)], baseline_reproduced=True)

    def decide(self) -> None:
        """Use the frozen gate and matched null without trying alternative weights."""
        if self.done("decision"):
            return
        metrics = self.read(self.proc / "functional_metrics.parquet")
        main = metrics.loc[metrics["query"].eq("lipid") & metrics.assay.eq("LDL_rich") & metrics.direction.eq("any")]
        full = main.loc[main.scope.eq("all_measured")].set_index("method")
        novel = main.loc[main.scope.eq("no_borrowed_positive")].set_index("method")
        bootstrap = self.read(self.proc / "paired_bootstrap.parquet")
        interval = bootstrap.loc[bootstrap["query"].eq("lipid") & bootstrap.scope.eq("all_measured") & bootstrap.arm.eq("C0_functional_fusion")].iloc[0]
        studies = self.read(self.proc / "study_summary.parquet")
        selected = studies.loc[studies["query"].eq("lipid") & studies.scope.eq("all_measured") & studies.method.eq("C0_functional_fusion")]
        rules = [dict(rule="primary_relative_AP_gain_at_least_10pct", passed=bool(full.loc["C0_functional_fusion", "AP"] >= full.loc["C0_original", "AP"] * 1.1)),
            dict(rule="primary_top500_not_lower", passed=bool(full.loc["C0_functional_fusion", "top500_hits"] >= full.loc["C0_original", "top500_hits"])),
            dict(rule="no_borrowed_positive_AP_above_C0", passed=bool(novel.loc["C0_functional_fusion", "AP"] > novel.loc["C0_original", "AP"])),
            dict(rule="no_borrowed_positive_AP_above_lookup_fusion", passed=bool(novel.loc["C0_functional_fusion", "AP"] > novel.loc["C0_lookup_fusion", "AP"])),
            dict(rule="primary_bootstrap_difference_lower_positive", passed=bool(interval.difference_ci_low > 0)),
            dict(rule="three_study_median_AP_differences_positive", passed=bool(len(selected)==3 and (selected.median_AP_difference > 0).all())),
            dict(rule="primary_AP_above_fixed_shuffled_source_control", passed=bool(full.loc["C0_functional_fusion", "AP"] > full.loc["C0_shuffled_functional_control", "AP"]))]
        null_rows: list[dict[str, Any]] = []
        null_status: dict[str, Any] = dict(performed=False, reason="no_positive_primary_AP_signal", draws=0)
        if full.loc["C0_functional_fusion", "AP"] > full.loc["C0_original", "AP"]:
            from sklearn.metrics import average_precision_score
            features, transition, ix = self._graph()
            prior = self.read(self.proc / "folds/Emmer2021/training_prior.parquet")
            prediction = self.read(self.proc / "predictions/Emmer2021_lipid_HuH7.parquet")
            facts = self.read(self.c["data_processed"] + "/functional_endpoint_facts.parquet")
            target = facts.loc[facts.assay_id.eq("LDL_rich")].copy()
            labels = (target.detected_increase | target.detected_decrease).to_numpy(bool)
            index = pd.Series(np.arange(len(features)), index=features.gene_id).reindex(target.gene_id).to_numpy(int)
            masks = evaluation_scopes(prior, target.gene_id)
            for draw in range(self.c["evaluation"]["permutation_draws"]):
                source = np.zeros(transition.shape[0])
                source[ix] = shuffled_prior(prior.source_value.to_numpy(float), features.degree_stratum.to_numpy(), seed=self.c["seed"] + 1000 + draw)
                propagated, _ = diffuse_positive_prior(transition, source, **self.c["solver"])
                score = fuse_percentiles(prediction.C0_original.to_numpy(float), propagated[ix], **self.c["fusion"])[index]
                for scope in ["all_measured", "no_borrowed_positive"]:
                    mask = masks[scope]
                    null_rows.append(dict(draw=draw, scope=scope, AP=float(average_precision_score(labels[mask], score[mask]))))
                if (draw+1) % 10 == 0:
                    LOGGER.info("functional_matched_null draw=%d/%d", draw+1, self.c["evaluation"]["permutation_draws"])
            null_frame = pd.DataFrame(null_rows)
            null_status = dict(performed=True, draws=self.c["evaluation"]["permutation_draws"],
                empirical_upper_p={scope:float((1+(null_frame.loc[null_frame.scope.eq(scope), "AP"] >= table.loc["C0_functional_fusion", "AP"]).sum())/(self.c["evaluation"]["permutation_draws"]+1))
                    for scope,table in [("all_measured",full),("no_borrowed_positive",novel)]},
                scope="descriptive_degree_type_matched_training_source_not_blind_validation")
        decision = dict(advancement_gate_passed=all(r["passed"] for r in rules), rules=rules, default_changed=False,
            independently_blind=False, test_study_labels_used_for_training=False, new_functional_studies=0,
            primary_AP=float(full.loc["C0_functional_fusion", "AP"]), baseline_AP=float(full.loc["C0_original", "AP"]),
            no_borrowed_positive_AP=float(novel.loc["C0_functional_fusion", "AP"]),
            no_borrowed_positive_baseline_AP=float(novel.loc["C0_original", "AP"]),
            primary_bootstrap_difference_low=float(interval.difference_ci_low), primary_bootstrap_difference_high=float(interval.difference_ci_high),
            matched_source_null=null_status, parameter_search=False, modules_retested=False)
        decision["next_action"] = "separate_mechanism_module_retest_required" if decision["advancement_gate_passed"] else "retain_C0_use_transfer_as_diagnostic_only"
        p = self.out / "decision.json"
        write_json(p, decision)
        self.count("fixed_gate_rules", len(rules), len(rules))
        self.complete("decision", [p, self.save("decision_rules", pd.DataFrame(rules), readable=True),
            self.save("matched_source_null", pd.DataFrame(null_rows, columns=["draw","scope","AP"]), readable=True)],
            advancement_gate_passed=decision["advancement_gate_passed"])

    def report(self) -> None:
        """Produce absolute results, direct-lookup diagnostics and honest data status."""
        if self.done("report"):
            return
        d = json.loads(self.input(self.out / "decision.json").read_text(encoding="utf-8"))
        tests = json.loads(self.input(self.out / "pytest_receipt.json").read_text(encoding="utf-8"))
        increment = json.loads(self.input(self.out / "data_increment.json").read_text(encoding="utf-8"))
        metrics = self.read(self.proc / "functional_metrics.parquet")
        primary = metrics.loc[metrics["query"].eq("lipid") & metrics.assay.eq("LDL_rich") & metrics.direction.eq("any")]
        study = self.read(self.proc / "study_summary.parquet")
        folds = self.read(self.proc / "fold_ledger.parquet")
        lines = ["# 功能证据跨研究迁移：方案与实际效果", "", f"运行：`{self.c['run_id']}`。预设排序门槛：{'通过，需另行重验模块' if d['advancement_gate_passed'] else '未通过，保留原C0默认'}。", "",
            "## 本轮改变", "", "没有继续增加表达权重。使用其他论文的实际功能命中构建正向先验，PPI稀疏传播后与原C0按完整目录百分位各0.5融合。三篇二元研究整篇留出，所有条件一起隔离；没有把同论文SER/SS拆成训练和测试。",
            "", "原C0和上轮固定表达方法同时保留；增加直接查表、查表融合、纯功能传播和打乱来源对照。原图、默认机制模块与旧结果不改动。", "",
            "## 公开数据增量", "", f"PubMed/Crossref取得{increment['metadata_records']}条检索记录，限定审核3个候选，新增合格完整功能研究0。训练资料来自已有合格筛选，不能将其重用宣称新数据或独立验证。",
            "U2论文全筛选附件仍被已记录的仓储人机验证阻断，没有重试；2022会议摘要缺完整总体，2024摘要为Lp(a)终点，不混作LDL摄取。预印本/正式论文和多数据库记录按来源族去重。检索非穷尽；所有原始回执、重复与资格记录保留。", "",
            "## 逐折隔离", "", "| 留出研究 | 训练论文 | 训练记录 | 正向先验基因 |", "| --- | --- | ---: | ---: |"]
        for row in folds.itertuples(index=False):
            lines.append(f"| {row.fold} | {', '.join(row.training_studies)} | {row.training_rows} | {row.seed_genes} |")
        lines += ["", "## LDL-rich绝对结果", "", "完整总体为19,314个实测基因、75个作者功能命中。AP是该筛选的排序指标，不是疾病MRR或临床准确率。", ""]
        for scope,label in [("all_measured","完整实测总体"),("no_borrowed_positive","排除训练已命中基因"),("never_measured_in_training","训练论文完全未测基因")]:
            table = primary.loc[primary.scope.eq(scope)].set_index("method").reindex(METHODS)
            if table.empty or table.measured_genes.isna().all():
                continue
            lines += [f"### {label}", "", f"评价分母{int(table.measured_genes.iloc[0]):,}，作者命中{int(table.assay_hits.iloc[0])}。与完整总体分开解释。", "",
                "| 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 阳性排名中位数 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for arm,row in table.iterrows():
                lines.append(f"| {arm} | {row.AP:.8f} | {int(row.top10_hits)} | {int(row.top20_hits)} | {int(row.top100_hits)} | {int(row.top500_hits)} | {row.recall_at_500:.4f} | {row.first_hit_rank} | {row.positive_rank_median} |")
            if table.assay_hits.iloc[0] < 10:
                lines += ["", "该范围阳性不足10个，只能作覆盖诊断，不能据此声称稳健泛化。"]
            lines += [""]
        lines += ["## 跨研究一致性", "", "主融合任一方向AP差按论文汇总，完整结果包括不利条件；定向筛选库与全基因组库不池化AP。", "",
            "| 输入 | 范围 | 研究 | 条件数 | AP差中位数 | 最小差 | 最大差 | 改善条件 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in study.loc[study.method.eq("C0_functional_fusion") & study.scope.isin(["all_measured","no_borrowed_positive"])].itertuples(index=False):
            lines.append(f"| {row.query} | {row.scope} | {row.study_id} | {row.conditions} | {row.median_AP_difference:.8f} | {row.minimum_AP_difference:.8f} | {row.maximum_AP_difference:.8f} | {row.positive_conditions} |")
        lines += ["", "## 不确定性与决策", "", f"主条件融合相对C0 AP差的500次成对基因bootstrap区间：[{d['primary_bootstrap_difference_low']:.8f}, {d['primary_bootstrap_difference_high']:.8f}]。它不处理基因依赖，不是独立患者或独立论文置信区间。", "",
            "| 预设规则 | 通过 |", "| --- | --- |"]
        for rule in d["rules"]:
            lines.append(f"| {rule['rule']} | {'是' if rule['passed'] else '否'} |")
        lines += ["", f"分层随机先验诊断：`{json.dumps(d['matched_source_null'], ensure_ascii=False)}`。该检验不用于调权重或挽救失败门槛。", "",
            "## 对draft的意义与下一步", "", "本轮检验的是功能知识能否帮助表型系统寻找候选节点。直接查表的改善不等于推理；无借用阳性范围用于区分二者。原C0仍提供持续表型约束，融合仅为可选排序适配器，不代表模块形成已被改善。",
            "历史筛选已暴露，且原背景知识的完整论文来源隔离尚未建立；本轮只保证新增功能先验的整篇论文隔离，不声称全系统来源独立或新盲测。Lucero/Kraehling保留连续终点评价，未创造阳性阈值。",
            "即使排序门槛通过，也必须新算模块稳定性、匹配表型零模型、来源删除和关键节点贡献，不能继承旧模块显著性。" if d["advancement_gate_passed"] else "这轮未满足全部门槛，不升级默认，也不在当前结果上反复调权重。优先取得新完整同终点筛选、核对跨研究方向和特定细胞/培养条件；高分但只来自借用阳性的基因保留证据卡身份。",
            "", "## 验收和迁移", "", f"全套测试：{tests['summary']}。66组原C0二元指标精确复现，完整预测先于评价写盘封存。没有GPU、私有患者数据或新训练框架依赖。",
            "命令：`python scripts/run_cardio_functional_transfer.py`；只读核验：`python scripts/run_cardio_functional_transfer.py --stage verify`。封存后入口只读。复制completion_manifest.json全部相对路径输入/输出即可迁移。",
            "", "全部指标见functional_metrics.csv，按论文见study_summary.csv，连续终点见continuous_metrics.csv，范围分母见scope_coverage.csv，决策见decision.json。", ""]
        p = self.out / "report_zh.md"
        p.write_text("\n".join(lines), encoding="utf-8")
        self.count("reported_methods", len(METHODS), len(METHODS))
        self.complete("report", [p], gate_passed=d["advancement_gate_passed"])

    def seal(self) -> None:
        """Capture complete relative-path inputs and results without touching old seals."""
        for stage in ["freeze","search","predict","evaluate","decision","test","report"]:
            if not self.done(stage):
                raise ValueError("Incomplete experiment stage " + stage)
        for name in ["tests/cardio_system/test_study_functional_prior.py", "CARDIO_FUNCTIONAL_TRANSFER_ENTRY.md"]:
            self.input(name)
        paths = [p for folder in (self.proc,self.out) for p in folder.rglob("*") if p.is_file() and p.name!="completion_manifest.json"]
        d = json.loads((self.out/"decision.json").read_text(encoding="utf-8"))
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"],inputs=self.inputs,
            outputs=relative_hashes(self.root,paths), runtime=runtime_versions(), default_changed=False,
            new_functional_studies=0, new_blind_validation=False, advancement_gate_passed=d["advancement_gate_passed"]))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Complete the finite workflow without routine continuation prompts."""
        if stage=="verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        stages = dict(freeze=self.freeze, search=self.search, predict=self.predict,
            evaluate=self.evaluate, decision=self.decide, test=self.tests, report=self.report)
        if stage!="all" and stage not in stages:
            raise ValueError("Unknown functional transfer stage")
        for name,action in stages.items():
            action()
            if stage==name:
                return
        self.seal()
