"""Evaluate the new primary interface with four live official phenotype queries.

Existing disease results are independently replayed, never represented as a
new blind benchmark. Functional labels are opened after prediction freezing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.inference_assets import InferenceAssets
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.joint_cycle import ranking_metrics
from cardio_mechanism_system.primary_ranking import load_primary_config, managed_hiphive, write_primary_query

LOGGER = logging.getLogger(__name__)


def hashes(root: Path, paths: list[Path]) -> dict[str, str]:
    """Use portable paths for project evidence."""
    return {p.resolve().relative_to(root).as_posix(): file_hash(p) for p in paths}


def verify_query(output: Path) -> dict:
    """Bind resumable queries to their exact official and C0 artifacts."""
    m = json.loads((output / "query_manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "complete" or m["primary_ranker"] != "official_HiPhive_all":
        raise ValueError("Incomplete primary query")
    for name, expected in m["outputs"].items():
        p = (output / name).resolve()
        if not p.is_relative_to(output.resolve()) or file_hash(p) != expected:
            raise ValueError("Primary query output changed: " + name)
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_primary_ranking.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cardio_primary/primary_20261125_v1/acceptance"))
    parser.add_argument("--resource-root", type=Path)
    parser.add_argument("--java", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    out = (root / args.output).resolve()
    if not out.is_relative_to(root) or out.is_relative_to(root / "data/raw"):
        parser.error("Acceptance output must be inside the project, outside raw")
    seal = out / "completion_manifest.json"
    if seal.exists():
        m = json.loads(seal.read_text(encoding="utf-8"))
        for group in ("inputs", "outputs"):
            for name, sha in m[group].items():
                path = (root / name).resolve()
                if not path.is_relative_to(root) or file_hash(path) != sha:
                    raise ValueError("Acceptance manifest mismatch: " + name)
        LOGGER.info("primary_acceptance_verified inputs=%d outputs=%d", len(m["inputs"]), len(m["outputs"]))
        return
    if args.verify:
        parser.error("Acceptance has not completed")
    if args.resource_root is None:
        parser.error("--resource-root required for live queries")
    out.mkdir(parents=True, exist_ok=True)
    config = load_primary_config(root, args.config)
    query_config = root / "configs/cardio_integrated.json"
    profiles = json.loads(query_config.read_text(encoding="utf-8"))["queries"]
    facts_path = root / "data/processed/cardio_condition_recovery/condition_recovery_20261117_v2/repaired_facts.parquet"
    old_metrics = root / "outputs/cardio_system/cardio_hiphive_sources_v1/source_ablation/disease_metrics.parquet"
    plan = dict(protocol="knowledge_assisted_plus_separate_mechanism", ranking_mode="official_all",
        profiles=profiles, top_k=[10, 20, 100, 500], parameter_selection=False,
        disease_results="read_only_independent_replay_of_451_exposed_queries", functional_results="new_live_all_source_scores_existing_exposed_outcomes",
        functional_labels_used_to_fit=False, new_blind_validation=False, created_utc=datetime.now(timezone.utc).isoformat())
    input_paths = [Path(__file__), root / args.config, query_config, facts_path, old_metrics,
        *[root / "src/cardio_mechanism_system" / name for name in (
            "primary_ranking.py", "ranking.py", "inference_assets.py", "integrated.py", "joint_model.py", "joint_cycle.py")]]
    # Existing outcome files are hashed but not parsed before predictions freeze.
    freeze = dict(inputs=hashes(root, input_paths), protocol=plan)
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        if previous["inputs"] != freeze["inputs"]:
            raise ValueError("Acceptance input identity changed; use a new output directory")
    else:
        write_json(protocol_path, freeze)
    with threadpool_limits(limits=1):
        assets = InferenceAssets.load(root, Path(config["c0_config"]))
        unfinished = [q for q in profiles if not (out / q["name"] / "query_manifest.json").is_file()]
        if unfinished:
            with managed_hiphive(config, args.resource_root, out / "service", java=args.java) as service:
                for q in unfinished:
                    records = [dict(hpo_id=h, weight=w, source="fixed_existing_research_profile")
                        for h, w in zip(q["hpo_ids"], q["weights"], strict=True)]
                    source = out / (q["name"] + "_input.json")
                    write_json(source, records)
                    write_primary_query(assets, records, source, out / q["name"], service)
        query_receipts = {q["name"]: verify_query(out / q["name"]) for q in profiles}
        write_json(out / "predictions_frozen.json", dict(labels_used=False,
            queries={name: file_hash(out / name / "query_manifest.json") for name in query_receipts},
            resource_hashes=next(iter(query_receipts.values()))["resources"]))
        # Functional outcomes enter only the evaluator, never either inference arm.
        facts = pd.read_parquet(facts_path)
        results, continuous, coverage, equality = [], [], [], []
        for q in profiles:
            folder = out / q["name"]
            primary = pd.read_parquet(folder / "gene_rankings.parquet").set_index("gene_id")
            network = pd.read_parquet(folder / "mechanism/gene_rankings.parquet").set_index("gene_id")
            records = json.loads((out / (q["name"] + "_input.json")).read_text(encoding="utf-8"))
            value, _, _ = assets.infer(records)
            ix = assets.nodes.loc[assets.nodes.node_type.eq("gene"), ["node_index", "node_id"]]
            expected = value.result.scores[ix.node_index.to_numpy(int)]
            exact = np.array_equal(network.reindex(ix.node_id).score.to_numpy(float), expected)
            pd.testing.assert_frame_equal(pd.read_parquet(folder / "mechanism/modules.parquet"), value.modules)
            if not exact:
                raise ValueError("C0 changed when adding primary ranking")
            equality.append(dict(query=q["name"], full_gene_scores_exact=True, modules_exact=True,
                genes=len(primary), modules=len(value.modules)))
            coverage.append(dict(query=q["name"], candidates=len(primary), mapped_genes=int(primary.scored.sum()),
                unmapped_genes=int((~primary.scored).sum()), positive_genes=int(primary.score.gt(0).sum()),
                full_top_score_ties=int(primary.score.eq(primary.score.max()).sum())))
            if q["name"] not in ("lipid", "lipid_inflammation"):
                continue
            for assay, part in facts.groupby("assay_id", sort=True):
                if part.gene_id.duplicated().any() or not set(part.gene_id) <= set(primary.index):
                    raise ValueError("Functional measured universe duplicated or not fully retained")
                common = set(part.gene_id) & set(primary.loc[primary.scored].index)
                for scope in ("all_measured", "common_official_mapped_measured"):
                    target = part if scope == "all_measured" else part.loc[part.gene_id.isin(common)]
                    if target.empty:
                        continue
                    for method, ranks in (("HiPhive_all_primary", primary), ("C0_mechanism_reference", network)):
                        r = ranks.reindex(target.gene_id)
                        scores = r.score.to_numpy(float)
                        meta = dict(query=q["name"], assay=assay, study_id=str(part.study_id.iloc[0]), method=method,
                            scope=scope, official_mapped_measured_genes=len(common), measured_records=len(target),
                            new_blind_validation=False, labels_used_to_fit=False)
                        if str(part.binary_kind.iloc[0]) == "none":
                            ordered = r.sort_values("rank").index
                            effect = target.set_index("gene_id").effect
                            continuous.append({**meta, "background_median_effect": float(effect.median()),
                                **{f"top{k}_median_effect": float(effect.reindex(ordered[:k]).median()) for k in (10, 20, 100, 500)}})
                            continue
                        for direction in ("any", "increase", "decrease"):
                            y = target.detected_increase.fillna(False).to_numpy(bool) if direction == "increase" else target.detected_decrease.fillna(False).to_numpy(bool)
                            if direction == "any":
                                y = target.detected_increase.fillna(False).to_numpy(bool) | target.detected_decrease.fillna(False).to_numpy(bool)
                            metric = ranking_metrics(target.gene_id.to_numpy(), y, scores, [10, 20, 100, 500])
                            # Top-k follows the published ranking, preserving mapped/unmapped bands.
                            order = np.argsort(r["rank"].to_numpy(), kind="stable")
                            positions = np.flatnonzero(y[order]) + 1
                            metric["first_hit_rank"] = int(positions[0]) if len(positions) else None
                            for k in (10, 20, 100, 500):
                                hit = int(y[order[:k]].sum())
                                metric[f"top{k}_hits"] = hit
                                metric[f"recall_at_{k}"] = hit / int(y.sum()) if y.any() else None
                            results.append({**meta, "direction": direction, **metric})
        functional = pd.DataFrame(results)
        functional.to_parquet(out / "functional_metrics.parquet", index=False)
        functional.to_csv(out / "functional_metrics.csv", index=False)
        pd.DataFrame(continuous).to_parquet(out / "continuous_metrics.parquet", index=False)
        pd.DataFrame(continuous).to_csv(out / "continuous_metrics.csv", index=False)
        pd.DataFrame(coverage).to_parquet(out / "coverage.parquet", index=False)
        pd.DataFrame(equality).to_parquet(out / "C0_identity.parquet", index=False)
        # Independent full historical replay reads and verifies every rank/label.
        from verify_hiphive_source_ablation import verify
        replay, _ = verify(root / "outputs/cardio_system/cardio_hiphive_sources_v1/source_ablation",
            root / "outputs/cardio_system/cardio_system_v0_2_full/benchmark")
        write_json(out / "historical_replay_verification.json", replay)
        disease = pd.read_parquet(old_metrics)
        table = []
        for method in ("rwr", "hiphive_source_all"):
            part = disease.loc[disease.method.eq(method)]
            table.append(dict(method=method, queries=len(part), candidates=int(part.candidate_gene_count.iloc[0]),
                positive_pairs=int(part.reference_positive_count.sum()), MRR=float(part.mrr.mean()),
                Hit10=float(part.hit_at_10.mean()), Hit20=float(part.hit_at_20.mean()),
                Recall500=float(part.recall_at_500.mean()), median_first=float(part.best_positive_rank.median()),
                protocol="historical_knowledge_recovery_replayed_not_new_live_451"))
        pd.DataFrame(table).to_csv(out / "disease_summary.csv", index=False)
        main = functional.loc[functional["query"].eq("lipid") & functional.scope.eq("all_measured") & (
            (functional.assay.eq("LDL_rich") & functional.direction.eq("any")) |
            (functional.assay.eq("goedeke2021") & functional.direction.eq("decrease")))].copy()
        main.to_csv(out / "main_functional_comparison.csv", index=False)
        columns = ["study_id", "method", "measured_genes", "assay_hits", "AP", "top10_hits", "top20_hits", "top100_hits", "top500_hits", "recall_at_500"]
        lines = ["# HiPhive主排序实际验收结果", "", "四个当前画像均独立调用官方完整模式；未复用human-only或其他HPO缓存。",
            "C0各65,692基因连续分数及候选模块精确保持。功能标签在四查询冻结后才读取，未拟合或选择参数。", "",
            "## 当前脂质画像功能评价", "", main[columns].to_csv(index=False),
            "## 451疾病历史独立重放", "", pd.DataFrame(table).to_csv(index=False),
            "451为已有知识恢复口径的缓存独立复核，本轮没有重新调用451次官方服务，没有新增盲测。",
            "官方库与参考疾病知识重叠未排除，不能把高疾病MRR解释为严格未知基因预测。", "",
            "## 结果范围", "", "主排序已切到HiPhive，C0仍负责独立机制研究。功能筛选、机制显著性和人体效果不由疾病恢复成绩代替。",
            "AP按原分数合并同分组；TopK遵循发布排名的已映射优先和数值ID同分规则，另保留共同已映射范围。",
            "完整13条件、两画像、三方向、两范围的二元结果及连续终点单列保存；不挑选最好的研究作为总成绩。"]
        (out / "report_zh.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
        write_json(seal, dict(status="complete", default_primary="official_HiPhive_all", mechanism="C0_clamped_Leiden",
            live_queries=4, historical_queries_independently_replayed=451, inputs=freeze["inputs"],
            outputs=hashes(root, [p for p in out.rglob("*") if p.is_file() and p != seal]),
            primary_scores_blended=False, new_blind_validation=False, clinical_validation=False, linux_execution_verified=False))
        LOGGER.info("primary_acceptance_complete output=%s", out)


if __name__ == "__main__":
    main()
