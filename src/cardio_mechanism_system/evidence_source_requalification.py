"""Repair raw-versus-qualified deduplication without changing frozen studies."""
from __future__ import annotations

from collections import defaultdict
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.evidence_resolution_qualification import (
    QualificationCycle, canonical_source_decisions,
)
from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.next_delivery import verify_files
from cardio_mechanism_system.shared_supervision import ancestor_sets, blocked_diseases, read_mondo_parents
from phenotype_network_v0.data.fold_builder import _compute_train_ic, build_train_phenotype_gene_edges

LOGGER = logging.getLogger(__name__)


def requalify_source_assertions(
    table: pd.DataFrame, *, source: str, candidates: set[str], hpo_ids: set[str],
    common_allowed: set[str], forbidden: set[str], rooted_diseases: set[str],
    qualified_pairs: set[tuple[str, str]], raw_shared_pairs: set[tuple[str, str]],
) -> pd.DataFrame:
    """Deduplicate trusted source evidence against actual qualified background."""
    result = canonical_source_decisions(table, source=source, kind="gene",
        candidates=candidates, hpo_ids=hpo_ids, common_allowed=common_allowed,
        forbidden=forbidden, rooted_diseases=rooted_diseases, existing_pairs=qualified_pairs)
    result["already_in_qualified_background"] = result.existing_shared_pair
    result["already_in_raw_shared"] = [(d, g) in raw_shared_pairs
        for d, g in zip(result.disease_id, result.gene_id, strict=True)]
    result["requalification_category"] = np.select([
        result.already_in_qualified_background,
        result.qualified_shared_increment & result.already_in_raw_shared,
        result.qualified_shared_increment,
    ], ["already_qualified_duplicate", "raw_shared_but_not_qualified_restored",
        "not_raw_shared_and_not_qualified"], default="rejected_by_source_or_scope")
    return result


def source_allowed_context(
    donors: set[str], queries: set[str], families: pd.DataFrame,
    all_source_ancestors: dict[str, set[str]], prior_allowed: set[str],
) -> tuple[set[str], set[str]]:
    """Recompute current embargo using the complete source disease closure."""
    banned = blocked_diseases(queries, families, all_source_ancestors)
    allowed = donors - banned
    if allowed & queries or allowed & banned or not prior_allowed <= allowed:
        raise ValueError("Source requalification changed or leaked the frozen context")
    return allowed, banned


class RequalificationCycle(QualificationCycle):
    """Reuse the sealed fixed semantic evaluator in one independent repair arm."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        supplement = json.loads(config.read_text(encoding="utf-8"))
        self.c = json.loads((self.root / supplement["base_config"]).read_text(encoding="utf-8")) | supplement
        self.proc, self.out = [self.root / self.c[k] for k in ("processed", "output")]
        for folder in (self.proc, self.out):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("New outputs must be inside project and outside raw")
            folder.mkdir(parents=True, exist_ok=True)
        self.counts: list[dict[str, Any]] = []

    def input_paths(self) -> list[Path]:
        paths = super().input_paths()
        paths += [Path(__file__).resolve(), self.root / self.c["base_config"],
            self.root / "scripts/run_cardio_evidence_source_requalification.py",
            self.root / "tests/cardio_system/test_evidence_source_requalification.py",
            self.root / "src/cardio_mechanism_system/shared_supervision_transfer.py",
            self.root / "src/cardio_mechanism_system/next_delivery.py",
            self.root / self.c["reference"] / "coverage_before_after.parquet"]
        manifest = self.root / self.c["prior_manifest"]
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        if prior.get("status") != "complete":
            raise ValueError("Prior source qualification is not sealed")
        for group in ("inputs", "outputs"):
            verify_files(self.root, prior[group])
            paths += [self.root / name for name in prior[group]]
        return sorted(set(paths + [manifest]))

    def sources(self) -> None:
        if self.done("sources"):
            return
        prior, reference = self.root / self.c["prior_processed"], self.root / self.c["reference"]
        base_genes = pd.read_parquet(prior / "qualified_background_genes.parquet")
        phenotypes = pd.read_parquet(prior / "background_phenotypes.parquet")
        raw_genes = pd.read_parquet(self.root / self.c["shared"] / "shared_genes.parquet")
        nodes = pd.read_parquet(self.root / self.c["graph"] / "node_map.parquet")
        candidates = set(nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str))
        hpo_ids = set(nodes.loc[nodes.node_type.eq("phenotype"), "node_id"].astype(str))
        common = set.intersection(*[set(pd.read_parquet(self.root / f"data/processed/background_scope/scope_20261022_final/fold_{i}/all_disease/allowed_diseases.parquet").disease_id) for i in range(5)])
        forbidden = set.union(*[set(pd.read_parquet(self.root / f"data/processed/background_expansion/fold_{i}/embargo.parquet").disease_id) for i in range(5)])
        forbidden |= set(pd.read_parquet(self.root / "data/folds/disease_fold_assignments.parquet").disease_id)
        tables = [(s, pd.read_parquet(self.root / s["path"])) for s in self.c["sources"]]
        all_diseases = set(raw_genes.disease_id) | set(phenotypes.disease_id)
        for _, table in tables:
            all_diseases.update(table.disease_id.dropna().astype(str))
        parents, obsolete = read_mondo_parents(self.root / self.c["mondo"])
        closure = ancestor_sets(parents, all_diseases)
        rooted = {d for d in all_diseases if d in parents and d not in obsolete and "MONDO:0000001" in closure[d]}
        qualified_pairs = set(map(tuple, base_genes[["disease_id", "gene_id"]].astype(str).to_numpy()))
        raw_pairs = set(map(tuple, raw_genes[["disease_id", "gene_id"]].astype(str).to_numpy()))
        assertions, summary = [], []
        for spec, table in tables:
            if spec["kind"] != "gene":
                continue
            audit = requalify_source_assertions(table, source=spec["name"], candidates=candidates,
                hpo_ids=hpo_ids, common_allowed=common, forbidden=forbidden, rooted_diseases=rooted,
                qualified_pairs=qualified_pairs, raw_shared_pairs=raw_pairs)
            self.save("sources/" + spec["name"], audit)
            selected = audit.loc[audit.qualified_shared_increment].copy()
            selected["background_qualification_contract"] = spec["qualification"]
            assertions.append(selected)
            summary.append(dict(source=spec["name"], input_records=len(audit), output_records=len(selected),
                output_unique_pairs=len(selected[["disease_id", "gene_id"]].drop_duplicates()),
                restored_raw_shared_rows=int(selected.already_in_raw_shared.sum()),
                removed_records=len(audit)-len(selected),
                unresolved_identifiers=int((~audit.canonical_valid | ~audit.reliable_mondo_root_path).sum())))
        admitted = pd.concat(assertions, ignore_index=True, sort=False).sort_values(["resolution_source", "resolution_source_row"], kind="stable")
        unique = admitted.drop_duplicates(["disease_id", "gene_id"])
        background = pd.concat([base_genes, unique], ignore_index=True, sort=False).drop_duplicates(["disease_id", "gene_id"])
        self.save("requalified_source_assertions", admitted)
        self.save("qualified_background_genes", background)
        self.save("background_phenotypes", phenotypes)
        self.save("source_increment_summary", pd.DataFrame(summary))
        phenotype_sets = {str(d): set(t.hpo_id.astype(str)) for d, t in phenotypes.groupby("disease_id")}
        donors = (set(background.disease_id) & set(phenotype_sets) & common & rooted) - forbidden
        self.save("qualified_donor_universe", pd.DataFrame({"disease_id": sorted(donors)}))
        self.save("all_source_mondo_closure", pd.DataFrame([dict(disease_id=d, ancestors=sorted(a), reliable_root_path=d in rooted) for d, a in sorted(closure.items())]))
        families = pd.read_parquet(reference / "family_assignments.parquet")
        qualified = pd.read_parquet(reference / "qualified_positive_pairs.parquet")
        positives = {str(d): set(t.gene_id.astype(str)) for d, t in qualified.groupby("disease_id")}
        hpo_parents: dict[str, set[str]] = defaultdict(set)
        for row in pd.read_parquet(self.root / self.c["hpo_edges"]).itertuples(index=False):
            hpo_parents[str(row.child_hpo_id)].add(str(row.parent_hpo_id))
        scopes, support_rows = [], []
        for outer in range(3):
            queries = set(families.loc[families.eligible & families.outer_fold.eq(outer), "disease_id"])
            previous = set(pd.read_parquet(prior / f"outer_{outer}/allowed_diseases.parquet").disease_id)
            allowed, banned = source_allowed_context(donors, queries, families, closure, previous)
            ic = _compute_train_ic(allowed, phenotype_sets, tuple(sorted(hpo_ids)), hpo_parents)
            edges = build_train_phenotype_gene_edges(allowed, phenotypes, background, ic, .99)
            supported = set(edges.loc[edges.weight.gt(0), "gene_id"])
            old_edges = pd.read_parquet(reference / f"outer_{outer}/validation_background/phenotype_gene_edges.parquet")
            prior_edges = pd.read_parquet(prior / f"outer_{outer}/phenotype_gene_edges.parquet")
            old_supported = set(old_edges.loc[old_edges.weight.gt(0), "gene_id"])
            prior_supported = set(prior_edges.loc[prior_edges.weight.gt(0), "gene_id"])
            self.save(f"outer_{outer}/allowed_diseases", pd.DataFrame({"disease_id": sorted(allowed)}))
            self.save(f"outer_{outer}/embargo", pd.DataFrame({"disease_id": sorted(banned)}))
            self.save(f"outer_{outer}/train_hpo_ic", ic)
            self.save(f"outer_{outer}/phenotype_gene_edges", edges)
            contributing = {str(d) for values in edges.contributing_disease_ids for d in values}
            if contributing - allowed:
                raise ValueError("Requalified projection has out-of-scope contributors")
            scopes.append(dict(outer_fold=outer, donor_diseases=len(allowed), added_to_sealed_increment=len(allowed-previous),
                query_overlap=len(allowed & queries), embargo_overlap=len(allowed & banned),
                contributor_outside_allowed=len(contributing-allowed), all_source_closure_diseases=len(closure)))
            for disease in sorted(queries):
                labels = positives[disease]
                support_rows.append(dict(outer_fold=outer, disease_id=disease,
                    frozen_supported_positive_genes=len(labels & old_supported),
                    increment_supported_positive_genes=len(labels & prior_supported),
                    requalified_supported_positive_genes=len(labels & supported)))
            LOGGER.info("source_requalification_projection outer=%d donors=%d added=%d edges=%d", outer, len(allowed), len(allowed-previous), len(edges))
        support = pd.DataFrame(support_rows)
        self.save("new_source_positive_support", support)
        self.save("new_source_scope_audit", pd.DataFrame(scopes))
        details = dict(source_unique_gene_increments=len(unique), source_assertion_rows=len(admitted),
            total_qualified_background_pairs=len(background), qualified_donor_universe=len(donors),
            before_supported_diseases=int(support.frozen_supported_positive_genes.gt(0).sum()),
            sealed_increment_supported_diseases=int(support.increment_supported_positive_genes.gt(0).sum()),
            after_supported_diseases=int(support.requalified_supported_positive_genes.gt(0).sum()),
            positive_support_gate=bool(support.requalified_supported_positive_genes.gt(0).sum() > support.frozen_supported_positive_genes.gt(0).sum()),
            development_labels_changed=False, source_specific_background_not_mendelian_relabelling=True,
            phenotype_background_unchanged_from_sealed_increment=True)
        write_json(self.out / "sources_decision.json", details)
        self.complete("sources", details)

    def comparison(self) -> None:
        if self.done("comparison"):
            return
        metrics = pd.read_parquet(self.proc / "source_evaluation/per_disease_metrics.parquet")
        metrics["version"] = metrics.version.replace({"qualified_source_increment": "source_requalification"})
        prior = pd.read_parquet(self.root / self.c["prior_processed"] / "source_evaluation/per_disease_metrics.parquet")
        prior = prior.loc[prior.version.eq("qualified_source_increment")].copy()
        prior["version"] = "sealed_raw_pair_increment"
        metrics = pd.concat([metrics, prior], ignore_index=True, sort=False)
        keys = ["version", "stage", "candidate_scope", "method"]
        aggregations = dict(diseases=("disease_id", "size"), positive_genes=("positive_genes", "sum"),
            outside_candidate_positives=("outside_candidate_positives", "sum"), mrr=("mrr", "mean"),
            hit_at_10=("hit_at_10", "mean"), hit_at_20=("hit_at_20", "mean"),
            recall_at_500=("recall_at_500", "mean"), median_first_positive_rank=("first_positive_rank", "median"))
        summary = metrics.groupby(keys).agg(**aggregations).reset_index()
        coverage = pd.read_parquet(self.root / self.c["reference"] / "coverage_before_after.parquet")
        coverage["coverage_stratum"] = np.select([coverage.before_any_positive, coverage.after_any_positive],
            ["previously_supported", "newly_supported"], default="still_unsupported")
        development = metrics.loc[metrics.stage.eq("development")].merge(coverage[["disease_id", "coverage_stratum"]], on="disease_id", validate="many_to_one")
        strata = development.groupby(["version", "coverage_stratum"]).agg(**aggregations).reset_index()
        self.save("comparison/per_disease_metrics", metrics)
        self.save("comparison/absolute_summary", summary)
        self.save("comparison/coverage_stratum_summary", strata)
        self.save("comparison/fold_summary", development.groupby(["version", "outer_fold"]).agg(**aggregations).reset_index())
        overall = summary.loc[summary.stage.eq("development")].set_index("version")
        subgroup = strata.set_index(["version", "coverage_stratum"])
        gates = []
        for metric in ("mrr", "hit_at_20", "recall_at_500"):
            before, after = float(overall.loc["frozen_expanded", metric]), float(overall.loc["source_requalification", metric])
            gates.append(dict(gate="overall_"+metric, reference=before, observed=after, passed=after >= before-1e-12))
        for group in ("previously_supported", "newly_supported"):
            before = float(subgroup.loc[("frozen_expanded", group), "mrr"])
            after = float(subgroup.loc[("source_requalification", group), "mrr"])
            gates.append(dict(gate=group+"_mrr_noninferiority", reference=before, observed=after, passed=after >= before-1e-12))
        gate_table = pd.DataFrame(gates)
        self.save("comparison/acceptance_gates", gate_table)
        details = dict(status="complete_fixed_semantic_requalification_comparison", baseline_reproduction_exact=True,
            default_background_eligible=bool(gate_table.passed.all()), default_changed=False,
            source_scope_complete=True, development_labels_changed=False, independent_validation_added=0,
            reason="all_preregistered_data_gates_pass" if gate_table.passed.all() else "preregistered_data_noninferiority_gate_failed",
            additional_method_or_source_search=False,
            absolute_comparison=summary.to_dict(orient="records"),
            stratum_comparison=strata.to_dict(orient="records"),
            acceptance_gates=gate_table.to_dict(orient="records"))
        write_json(self.out / "decision.json", details)
        self.complete("comparison", details)

    def report(self) -> None:
        sources = json.loads((self.out / "sources_decision.json").read_text(encoding="utf-8"))
        decision = json.loads((self.out / "decision.json").read_text(encoding="utf-8"))
        lines = ["# 可靠来源重新资格：固定语义补充结果", "", "## 修复内容", "",
            "代码审阅发现原净增量分支按raw共享DG扣重，但真实背景只有qualified DG；本补充按实际qualified背景扣重，恢复有可靠来源合同支持的关系。原运行保持封存；此项不是根据451结果选择的模型或来源。表型沿用已封存背景，方法仍为原IC加权祖先余弦加最大供体，不训练新权重。来源等级不改写为MENDELIAN，开发标签不变。", "", "## 来源资格与范围", "",
            "```json", json.dumps(sources, ensure_ascii=False, indent=2), "```", "",
            "```csv", pd.read_parquet(self.proc / "source_increment_summary.parquet").to_csv(index=False).strip(), "```", "",
            "全部来源疾病重建MONDO祖先闭包，并执行原五折共同范围、原embargo、451禁入及每外折当前查询/家族/祖先/锚点后代禁入。原始和拒绝断言保留逐行审计。", "", "## 完整绝对指标（三版本）", "",
            "frozen_expanded为原扩充基线；sealed_raw_pair_increment为已封存153对净增量分支；source_requalification为本补充。回顾451仍为已暴露数据，不能称独立验证。", "",
            "```csv", pd.read_parquet(self.proc / "comparison/absolute_summary.parquet").to_csv(index=False).strip(), "```", "",
            "## 原288/396/1649分层", "", "仅依据原冻结分层描述和验收，不作部署路由。", "",
            "```csv", pd.read_parquet(self.proc / "comparison/coverage_stratum_summary.parquet").to_csv(index=False).strip(), "```", "",
            "## 预登记验收与决定", "", "```csv", pd.read_parquet(self.proc / "comparison/acceptance_gates.parquet").to_csv(index=False).strip(), "```", "",
            "```json", json.dumps(decision, ensure_ascii=False, indent=2), "```", "",
            "新增来源仅为进入合格背景的证据，不是新增生物学发现；本补充独立验证新增0，不证明因果，也不完成机制研究部分。不追加其他数据或模型搜索。", ""]
        (self.out / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")

    def run(self, stage: str = "all") -> None:
        if stage == "verify" or (self.out / "completion_manifest.json").exists():
            self.verify()
            return
        self.freeze()
        start = time.perf_counter()
        self.sources()
        if stage == "all":
            self.source_evaluation()
            self.comparison()
            self.report()
            self.seal()
        LOGGER.info("source_requalification_complete stage=%s seconds=%.3f", stage, time.perf_counter()-start)
