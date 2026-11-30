"""Finite background-by-operator comparison using frozen disease partitions."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cardio_mechanism_system.evidence_resolution_transfer_compatibility_v2 import assert_metric_identity
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.next_delivery import relative_files, sealed_dependency_files, verify_files
from cardio_mechanism_system.shared_supervision import query_metrics
from cardio_mechanism_system.shared_supervision_transfer import preserve_historical_scores
from cardio_mechanism_system.typed_graph import typed_operator, typed_solve

LOGGER = logging.getLogger(__name__)
ARMS = ("D0A", "D0B", "D1A", "D1B")
CONTEXTS = ("outer_0", "outer_1", "outer_2", "final")


def matrix_identity(matrix: csr_matrix) -> str:
    """Hash canonical sparse entries independently of file compression metadata."""
    value = csr_matrix(matrix, dtype=np.float64, copy=True)
    value.sum_duplicates(); value.sort_indices(); value.eliminate_zeros()
    digest = hashlib.sha256(np.asarray(value.shape, dtype=np.int64).tobytes())
    for data in (value.indptr.astype(np.int64), value.indices.astype(np.int64), value.data):
        digest.update(data.tobytes())
    return digest.hexdigest()


def candidate_identity(genes: np.ndarray) -> str:
    """Bind exact canonical candidate order without platform-specific array bytes."""
    return hashlib.sha256("\n".join(np.asarray(genes, str)).encode("utf-8")).hexdigest()


def normalized_gene_scores(values: np.ndarray) -> np.ndarray:
    """Match the original C0 feature's per-query maximum normalization."""
    values = np.asarray(values, float)
    if values.ndim != 2 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid candidate score batch")
    maxima = values.max(axis=0)
    return np.clip(np.divide(values, maxima, out=np.zeros_like(values), where=maxima > 0), 0., 1.)


def paired_family_interval(
    effects: pd.DataFrame, *, seed: int, draws: int,
) -> dict[str, Any]:
    """Resample whole disease families for a descriptive paired MRR interval."""
    if effects.empty or effects.disease_id.duplicated().any() or not np.isfinite(effects.delta).all() or draws < 1:
        raise ValueError("Invalid paired family comparison")
    grouped = effects.groupby("family_id", sort=True).delta.agg(["sum", "size"])
    rng = np.random.default_rng(seed); values = np.empty(draws)
    sums, sizes = grouped["sum"].to_numpy(float), grouped["size"].to_numpy(int)
    for index in range(draws):
        sampled = rng.integers(0, len(grouped), len(grouped))
        values[index] = sums[sampled].sum()/sizes[sampled].sum()
    low, high = np.quantile(values, [.025, .975])
    return dict(difference=float(effects.delta.mean()), ci_low=float(low), ci_high=float(high),
        family_groups=len(grouped), diseases=len(effects), bootstrap_draws=draws, seed=seed,
        descriptive_only=True, multiplicity_corrected=False, independent_validation=False)


def _rss() -> int:
    try:
        import psutil
    except ImportError:
        return 0
    return int(psutil.Process().memory_info().rss)


class TypedGraphTrial:
    """Freeze, score four registered arms, report all effects, and seal evidence."""

    def __init__(self, root: Path, config: Path) -> None:
        from cardio_mechanism_system.typed_graph_trial_assets import TrialAssets
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proc, self.out = [self.root/self.c[key] for key in ("processed", "output")]
        self.inputs: dict[str, str] = {}
        if (self.out/"completion_manifest.json").exists():
            return
        for folder in (self.proc, self.out):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe experiment output")
            folder.mkdir(parents=True, exist_ok=True)
        if self.c["batch_size"] != 8:
            raise ValueError("The frozen parent score contract requires batches of eight")
        self.assets = TrialAssets(self.root, self.c)
        self.budget = json.loads((self.root/self.c["graph_config"]).read_text(encoding="utf-8"))["relation_budget"]
        self.gene_hash = candidate_identity(self.assets.candidates)

    def input_paths(self) -> list[Path]:
        """Enumerate exact transitive source assets plus this finite evaluator."""
        names = ["src/cardio_mechanism_system/typed_graph_trial.py", "src/cardio_mechanism_system/typed_graph_trial_assets.py",
            "scripts/run_cardio_typed_graph_trial.py", "tests/cardio_system/test_typed_graph_trial.py",
            "src/cardio_mechanism_system/joint_model.py", "src/cardio_mechanism_system/typed_graph.py",
            "src/phenotype_network_v0/graph/graph_builder.py", "src/phenotype_network_v0/data/fold_builder.py",
            "src/cardio_mechanism_system/shared_supervision.py", "src/cardio_mechanism_system/shared_supervision_transfer.py",
            "src/cardio_mechanism_system/evidence_resolution_transfer_compatibility_v2.py",
            "src/cardio_mechanism_system/typed_graph_contract.py",
            "tests/cardio_system/test_typed_graph_contract.py", "tests/cardio_system/test_typed_graph_trial_assets.py",
            "src/cardio_mechanism_system/io.py", "src/cardio_mechanism_system/next_delivery.py"]
        if (self.root/"CARDIO_TYPED_GRAPH_TRIAL.md").is_file():
            names.append("CARDIO_TYPED_GRAPH_TRIAL.md")
        files = [self.root/name for name in names]+[self.config_path, self.root/self.c["protocol"], self.root/self.c["graph_config"]]
        files.extend(self.assets.input_paths())
        manifests = [self.root/self.c[key] for key in ("d0_manifest", "d1_manifest", "score_manifest") if key in self.c]
        files += [self.root/name for name in sealed_dependency_files(self.root, manifests)]
        return sorted(set(files))

    def freeze(self) -> None:
        """Bind complete inputs before graph/score computation or outcome viewing."""
        path = self.out/"input_freeze.json"
        if path.exists():
            self.inputs = json.loads(path.read_text(encoding="utf-8"))["inputs"]
            verify_files(self.root, self.inputs)
            return
        self.inputs = relative_files(self.root, self.input_paths())
        write_json(path, dict(run_id=self.c["run_id"], inputs=self.inputs, arms=list(ARMS),
            frozen_before_new_scoring=True, candidate_sha256=self.gene_hash,
            fitted_parameters=0, outer_labels_select_methods=False, default_changed=False,
            typed_direction="receiving_kernel_times_state_not_outgoing_Markov_walk",
            independent_validation=False))

    def done(self, stage: str) -> bool:
        path = self.out/(stage+"_complete.json")
        if not path.exists():
            return False
        self.freeze(); record = json.loads(path.read_text(encoding="utf-8"))
        if record["input_freeze_sha256"] != file_hash(self.out/"input_freeze.json"):
            raise ValueError("Completed stage input contract changed")
        verify_files(self.root, record["outputs"])
        return True

    def complete(self, stage: str, paths: list[Path], **details: Any) -> None:
        self.freeze()
        write_json(self.out/(stage+"_complete.json"), dict(status="complete", details=details,
            input_freeze_sha256=file_hash(self.out/"input_freeze.json"), outputs=relative_files(self.root, paths)))

    def save(self, name: str, table: pd.DataFrame, *, readable: bool = True) -> Path:
        path = self.proc/(name+".parquet"); path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        if readable and "/" not in name:
            table.to_csv(self.out/(name+".csv"), index=False)
        return path

    def _parent_scores(self, context: str, start: int, queries: list[str]) -> tuple[np.ndarray, Path, Path]:
        name = "final_shared_background" if context == "final" else context+"/validation_background"
        folder = self.root/self.c["score_reference_root"]/name
        receipt, data = folder/(str(start)+".json"), folder/(str(start)+".npz")
        record = json.loads(receipt.read_text(encoding="utf-8")); verify_files(self.root, record["outputs"])
        if record["diseases"] != queries or record["genes"] != len(self.assets.candidates):
            raise ValueError("Parent score batch query/candidate contract changed")
        with np.load(data, allow_pickle=False) as values:
            scores = values["c0"]
        if scores.shape != (len(self.assets.candidates), len(queries)) or not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("Parent score batch invalid")
        return scores, receipt, data

    def score_batches(self, background: str, context: str) -> Iterable[tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]]:
        """Reuse D0A exactly; solve each other arm with bounded sparse batches."""
        from cardio_mechanism_system.typed_graph_trial_assets import receiving_mass_summary
        graph_receipt = self.out/(background+"_"+context+"_graph.json")
        if graph_receipt.exists():
            previous = json.loads(graph_receipt.read_text(encoding="utf-8"))
            verify_files(self.root, previous["inputs"]); verify_files(self.root, previous["outputs"])
            if previous["input_freeze_sha256"] != file_hash(self.out/"input_freeze.json"):
                raise ValueError("Prior graph freeze changed")
        self.freeze(); asset = self.assets.build(background, context)
        verify_files(self.root, relative_files(self.root, list(asset.input_paths)))
        operator = JointOperator.from_relations(asset.relations, self.budget)
        kernel, _ = typed_operator(asset.relations, self.budget, block_feedback=False)
        hashes = {"A": matrix_identity(operator.kernel), "B": matrix_identity(kernel)}
        masses = pd.concat([receiving_mass_summary(self.assets.nodes, value, background=background, context=context, method=method)
            for method, value in (("A", operator.kernel), ("B", kernel))], ignore_index=True)
        mass_path = self.save("operator_audits/"+background+"/"+context+"/receiving_mass", masses, readable=False)
        graph_paths = list(asset.paths.values()) if isinstance(asset.paths, dict) else list(asset.paths)
        graph_paths.append(mass_path)
        record = dict(background=background, context=context, operators=hashes,
            inputs=relative_files(self.root, list(asset.input_paths)), outputs=relative_files(self.root, graph_paths),
            input_freeze_sha256=file_hash(self.out/"input_freeze.json"), candidate_sha256=self.gene_hash,
            max_row_sums={method:float(np.asarray(value.sum(axis=1)).max()) for method,value in (("A",operator.kernel),("B",kernel))})
        if graph_receipt.exists():
            old = json.loads(graph_receipt.read_text(encoding="utf-8")); verify_files(self.root, old["outputs"])
            if old != record:
                raise ValueError("Resumed graph differs from frozen graph")
        else:
            write_json(graph_receipt, record)
        queries = self.assets.queries(context)
        folder = self.proc/"scores"/background/context; folder.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(queries), 8):
            batch = queries[start:start+8]
            data, receipt = folder/(str(start)+".npz"), folder/(str(start)+".json")
            contract = dict(background=background, context=context, queries=batch, candidate_sha256=self.gene_hash,
                operator_sha256=hashes, input_freeze_sha256=file_hash(self.out/"input_freeze.json"),
                graph_receipt_sha256=file_hash(graph_receipt))
            if receipt.exists():
                saved = json.loads(receipt.read_text(encoding="utf-8")); verify_files(self.root, saved["outputs"])
                if saved["contract"] != contract:
                    raise ValueError("Resumed score contract changed")
                with np.load(data, allow_pickle=False) as value:
                    a, b = value["A"], value["B"]
                diagnostics = saved["diagnostics"]
            else:
                started = time.perf_counter(); seeds = self.assets.seeds(batch, context)
                penalty = np.zeros(len(self.assets.nodes))
                b_result = typed_solve(kernel, seeds, penalty, **self.c["solver"])
                b = normalized_gene_scores(b_result.scores[self.assets.gene_indices])
                paths = [data]; diagnostics = dict(B=b_result.diagnostics)
                if background == "D0":
                    a, parent_receipt, parent_data = self._parent_scores(context, start, batch)
                    diagnostics["A"] = dict(reused_frozen_parent_scores=True, scores_changed=False)
                    if start == 0:
                        pilot = sparse_graph_solve(operator, seeds, penalty, **self.c["solver"])
                        observed = normalized_gene_scores(pilot.scores[self.assets.gene_indices])
                        error = float(np.max(np.abs(observed-a)))
                        if error > 1e-12:
                            raise ValueError("Rebuilt C0 pilot differs from sealed continuous scores")
                        gene_ids = self.assets.candidates.astype(np.int64)
                        changes = [int(np.sum(np.lexsort((gene_ids,-observed[:,column])) != np.lexsort((gene_ids,-a[:,column])))) for column in range(len(batch))]
                        diagnostics["A"]["independent_first_batch_pilot"] = dict(max_absolute_error=error,
                            exact_score_identity=bool(np.array_equal(observed,a)), rank_position_changes=changes,
                            sealed_scores_retained=True, diagnostics=pilot.diagnostics)
                    paths += [parent_receipt, parent_data]
                else:
                    a_result = sparse_graph_solve(operator, seeds, penalty, **self.c["solver"])
                    a = normalized_gene_scores(a_result.scores[self.assets.gene_indices])
                    diagnostics["A"] = a_result.diagnostics
                for info in diagnostics.values():
                    if "converged" in info and (not info["converged"] or info["boundary_error"] != 0
                            or info["fixed_point_max_residual"] > self.c["solver"]["tolerance"]):
                        raise ValueError("Propagation boundary/residual contract failed")
                np.savez_compressed(data, A=a, B=b)
                write_json(receipt, dict(contract=contract, diagnostics=diagnostics,
                    seconds=time.perf_counter()-started, rss_bytes=_rss(), candidate_records=len(batch)*len(a),
                    input_records=len(batch), output_records=len(batch), removed_records=0, unresolved_identifiers=0,
                    outputs=relative_files(self.root, paths)))
                LOGGER.info("typed_trial_batch background=%s context=%s queries=%d/%d seconds=%.3f", background, context,
                    min(start+len(batch), len(queries)), len(queries), time.perf_counter()-started)
            if a.shape != b.shape or a.shape != (len(self.assets.candidates), len(batch)):
                raise ValueError("Candidate batch dimensions changed")
            yield batch, a, b, diagnostics

    def score(self) -> None:
        """Evaluate the four fixed arms without any outer-label selection."""
        if self.done("score"):
            return
        pieces, baseline_checks, paths = [], [], []
        for context in CONTEXTS:
            for background in ("D0", "D1"):
                target = self.proc/"contexts"/context/(background+"_metrics.parquet")
                stage = background+"_"+context+"_metrics"
                if self.done(stage):
                    pieces.append(pd.read_parquet(target)); continue
                rows, checks = [], []
                if context == "final":
                    reference = pd.read_parquet(self.root/self.c["d0_root"]/"retrospective_metrics.parquet")
                    reference = reference.loc[reference.method.eq("C0")].set_index(["disease_id", "candidate_scope"])
                else:
                    reference = pd.read_parquet(self.root/self.c["d0_root"]/(context+"/validation_metrics.parquet"))
                    reference = reference.loc[reference.method.eq("C0")].set_index("disease_id")
                for batch, a, b, _ in self.score_batches(background, context):
                    for column, disease in enumerate(batch):
                        positives = self.assets.benchmark_positives[disease] if context == "final" else self.assets.positives[disease]
                        family = (self.assets.families.set_index("disease_id").loc[disease, "family_id"] if context != "final"
                            else self._benchmark_family(disease))
                        for operator, values in (("A", a[:, column]), ("B", b[:, column])):
                            scopes = [("expanded_65692", self.assets.candidates, values)]
                            if context == "final":
                                old, _ = preserve_historical_scores(self.assets.benchmark_candidates, self.assets.candidates, values)
                                scopes.insert(0, ("original_16606", self.assets.benchmark_candidates, old))
                            for scope, genes, scores in scopes:
                                metric = query_metrics(genes, scores, positives)
                                if background == "D0" and operator == "A":
                                    expected = reference.loc[(disease, scope)] if context == "final" else reference.loc[disease]
                                    missing = assert_metric_identity(metric, expected)
                                    checks.append(dict(disease_id=disease, context=context, candidate_scope=scope,
                                        parent_metrics_exact=True, paired_missing_rank=missing))
                                rows.append(dict(disease_id=disease, family_id=str(family), context=context,
                                    outer_fold=int(context[-1]) if context != "final" else -1,
                                    stage="development" if context != "final" else "retrospective_exposed_benchmark",
                                    candidate_scope=scope, background=background, operator=operator, arm=background+operator,
                                    **metric))
                table = pd.DataFrame(rows); target.parent.mkdir(parents=True, exist_ok=True); table.to_parquet(target, index=False)
                graph_receipt = self.out/(background+"_"+context+"_graph.json")
                graph_record = json.loads(graph_receipt.read_text(encoding="utf-8"))
                receipt_paths = [target, graph_receipt]+[self.root/name for name in graph_record["outputs"]]
                receipt_paths += [path for path in (self.proc/"scores"/background/context).rglob("*") if path.is_file()]
                if checks:
                    check = self.save("contexts/"+context+"/baseline_identity", pd.DataFrame(checks), readable=False)
                    receipt_paths.append(check); baseline_checks.append(check)
                self.complete(stage, receipt_paths, queries=table.disease_id.nunique(), frozen_arms=True)
                paths += receipt_paths; pieces.append(table)
        result = pd.concat(pieces, ignore_index=True)
        paths.append(self.save("per_disease_metrics", result))
        paths.extend(self._semantic_controls())
        self.complete("score", paths, diseases=result.loc[result.stage.eq("development"), "disease_id"].nunique(),
            retrospective_diseases=result.loc[result.stage.ne("development"), "disease_id"].nunique(),
            registered_arms=list(ARMS), fitted_parameters=0, outer_selection=False)

    def _benchmark_family(self, disease: str) -> str:
        if not hasattr(self, "_benchmark_lookup"):
            table = pd.read_parquet(self.root/self.c["benchmark_assignments"]).set_index("disease_id")
            self._benchmark_lookup = table.disease_family_id.to_dict()
        return str(self._benchmark_lookup[disease])

    def _semantic_controls(self) -> list[Path]:
        controls = pd.read_parquet(self.root/self.c["d1_root"]/"source_evaluation/per_disease_metrics.parquet")
        controls = controls.loc[controls.version.isin(["frozen_expanded", "qualified_source_increment"])].copy()
        controls["control_background"] = controls.version.map({"frozen_expanded": "D0", "qualified_source_increment": "D1"})
        controls["role"] = "sealed_semantic_reference_only_not_fused_or_selected"
        return [self.save("semantic_reference_metrics", controls)]

    @staticmethod
    def summarize(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        """Report complete absolute disease averages and retained denominators."""
        return table.groupby(keys).agg(diseases=("disease_id", "size"), positive_genes=("positive_genes", "sum"),
            outside_candidate_positives=("outside_candidate_positives", "sum"), mrr=("mrr", "mean"),
            hit_at_10=("hit_at_10", "mean"), hit_at_20=("hit_at_20", "mean"), recall_at_500=("recall_at_500", "mean"),
            median_first_positive_rank=("first_positive_rank", "median")).reset_index()

    def report(self) -> None:
        """Describe both main effects and interaction; never choose a new default."""
        if self.done("report"):
            return
        table = pd.read_parquet(self.proc/"per_disease_metrics.parquet")
        development = table.loc[table.stage.eq("development")]
        keys = ["stage", "candidate_scope", "arm"]
        summary = self.summarize(table, keys)
        folds = self.summarize(development, ["outer_fold", "arm"])
        strata = development.merge(self.assets.strata, on="disease_id", validate="many_to_one")
        if strata.stratum.isna().any():
            raise ValueError("Missing frozen diagnostic stratum")
        subgroup = self.summarize(strata, ["stratum", "arm"])
        pivot = development.pivot(index=["disease_id", "family_id"], columns="arm", values="mrr")
        effects = {"D0_operator_B_minus_A": pivot.D0B-pivot.D0A, "D1_operator_B_minus_A": pivot.D1B-pivot.D1A,
            "A_data_D1_minus_D0": pivot.D1A-pivot.D0A, "B_data_D1_minus_D0": pivot.D1B-pivot.D0B,
            "interaction": (pivot.D1B-pivot.D1A)-(pivot.D0B-pivot.D0A)}
        intervals = []
        for name, delta in effects.items():
            frame = delta.rename("delta").reset_index()
            intervals.append(dict(comparison=name, metric="mrr", **paired_family_interval(frame,
                seed=self.c["seed"], draws=self.c.get("bootstrap_replicates", self.c.get("bootstrap_draws", 2000)))))
        paired = pd.DataFrame(intervals); gates = []
        for background in ("D0", "D1"):
            a, b = background+"A", background+"B"
            means = development.groupby("arm")[["mrr", "hit_at_20", "recall_at_500"]].mean()
            by_fold = development.groupby(["outer_fold", "arm"]).mrr.mean().unstack()
            interval = paired.loc[paired.comparison.eq(background+"_operator_B_minus_A")].iloc[0]
            checks = dict(mrr_improved_at_least_two_folds=int((by_fold[b] > by_fold[a]).sum()) >= 2,
                family_mrr_ci_lower_positive=bool(interval.ci_low > 0),
                hit20_noninferior=bool(means.loc[b, "hit_at_20"] >= means.loc[a, "hit_at_20"]),
                recall500_noninferior=bool(means.loc[b, "recall_at_500"] >= means.loc[a, "recall_at_500"]))
            submeans = subgroup.set_index(["stratum", "arm"])
            for group in ("previously_supported", "newly_supported"):
                matches = [str(name) for name in subgroup.stratum.unique() if str(name).startswith(group)]
                if len(matches) != 1:
                    raise ValueError("Missing or ambiguous frozen support stratum: "+group)
                label = matches[0]
                checks[group+"_mrr_noninferior"] = bool(submeans.loc[(label, b), "mrr"] >= submeans.loc[(label, a), "mrr"])
            gates.append(dict(background=background, **checks, all_gates_passed=all(checks.values()), default_changed=False))
        gate_table = pd.DataFrame(gates)
        data_gates = []
        for operator in ("A", "B"):
            left, right = "D0"+operator, "D1"+operator
            group_means = subgroup.set_index(["stratum", "arm"])
            checks = {stratum+"_mrr_noninferior": bool(group_means.loc[(stratum, right), "mrr"] >= group_means.loc[(stratum, left), "mrr"])
                for stratum in sorted(subgroup.stratum.unique())}
            data_gates.append(dict(operator=operator, **checks, all_strata_noninferior=all(checks.values()), default_changed=False))
        data_gate_table = pd.DataFrame(data_gates)
        paths = [self.save("absolute_summary", summary), self.save("fold_summary", folds),
            self.save("stratum_summary", subgroup), self.save("paired_family_intervals", paired), self.save("acceptance_gates", gate_table),
            self.save("data_effect_stratum_gates", data_gate_table)]
        resources = []
        for path in sorted((self.proc/"scores").rglob("*.json")):
            value = json.loads(path.read_text(encoding="utf-8"))
            contract = value["contract"]
            resources.append(dict(background=contract["background"], context=contract["context"], queries=len(contract["queries"]),
                seconds=value["seconds"], rss_bytes=value["rss_bytes"], input_records=value["input_records"],
                output_records=value["output_records"], removed_records=0, unresolved_identifiers=0))
        resource_table = pd.DataFrame(resources)
        paths.append(self.save("batch_resources", resource_table))
        decisions = dict(status="complete_finite_two_by_two_trial", default_changed=False, fitted_parameters=0,
            all_existing_benchmarks_exposed=True, independent_validation=False, clinical_validation=False,
            operator_comparisons_descriptive=True, multiplicity_corrected=False,
            qualifying_backgrounds=gate_table.loc[gate_table.all_gates_passed, "background"].tolist(),
            semantic_controls_not_fused=True, method_selection_from_outer_labels=False)
        decisions.update(score_batches=len(resource_table), summed_batch_seconds=float(resource_table.seconds.sum()),
            max_sampled_rss_bytes=int(resource_table.rss_bytes.max()), scored_query_background_pairs=int(resource_table.queries.sum()))
        write_json(self.out/"decision.json", decisions); paths.append(self.out/"decision.json")
        semantic = pd.read_parquet(self.proc/"semantic_reference_metrics.parquet")
        semantic_summary = self.summarize(semantic, ["stage", "candidate_scope", "control_background"])
        paths.append(self.save("semantic_reference_summary", semantic_summary))
        lines = ["# 背景×类型算子：固定2×2真实比较", "", "运行：`"+self.c["run_id"]+"`。", "",
            "D0为原合格供体，D1为来源重资格背景。A复现原对称C0；B保留关系内归一化和类型预算，采用现有T0接收算子，移除孤立自环。每轮固定正HPO边界，零惩罚，不学习参数、不增加融合、不从外折挑选赢家。", "",
            "B更新为K@state，其方向指计算接收关系；这不是官方MultiXrank复现，也不声明原C0的对称凸能量目标。", ""]
        for title, frame in (("绝对指标", summary), ("封存语义参考", semantic_summary), ("三折", folds),
                ("原冻结分层", subgroup), ("描述性家族配对区间", paired), ("预冻结门槛", gate_table),
                ("数据效应分层非劣", data_gate_table)):
            lines += ["## "+title, "", "```csv", frame.to_csv(index=False).strip(), "```", ""]
        lines += ["默认方法保持。451疾病两候选口径仅作已暴露回顾；缺图历史候选保持零支持、阳性分母不变。",
            "各主效应和交互的区间是描述性结果，不作多重检验校正后的显著性结论。本轮不读取功能筛选标签、不评价模块或宣称因果机制。", ""]
        report = self.out/"report_zh.md"; report.write_text("\n".join(lines), encoding="utf-8"); paths.append(report)
        self.complete("report", paths, default_changed=False, comparisons=len(paired))

    def seal(self) -> None:
        """Seal all new graph, score, audit, and report files with relative paths."""
        if not self.done("score") or not self.done("report"):
            raise ValueError("Cannot seal incomplete trial")
        self.freeze()
        folders = (self.proc, self.out, self.root/self.c["graph_output"])
        files = [path for folder in folders for path in folder.rglob("*") if path.is_file()
            and path.name not in {"completion_manifest.json", "verification.json"}]
        write_json(self.out/"completion_manifest.json", dict(status="complete", run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_files(self.root, files), runtime=runtime_versions(), default_changed=False, independent_validation=False))
        self.verify()

    def verify(self) -> None:
        """Read-only verification works independently of the shell directory."""
        self.verify_run(self.root, self.config_path)

    @staticmethod
    def verify_run(root: Path, config: Path) -> None:
        """Verify a sealed run without constructing data assets or creating files."""
        root, config = root.resolve(), config.resolve()
        settings = json.loads(config.read_text(encoding="utf-8"))
        record = json.loads((root/settings["output"]/"completion_manifest.json").read_text(encoding="utf-8"))
        verify_files(root, record["inputs"]); verify_files(root, record["outputs"])
        LOGGER.info("typed_graph_trial_verified inputs=%d outputs=%d", len(record["inputs"]), len(record["outputs"]))

    def run(self, stage: str = "all") -> None:
        """Run the registered finite stages, or only verify an existing seal."""
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify(); return
        self.freeze()
        if stage == "freeze":
            return
        if stage not in {"score", "report", "all"}:
            raise ValueError("Unknown trial stage")
        self.score()
        if stage == "score":
            return
        self.report(); self.seal()
