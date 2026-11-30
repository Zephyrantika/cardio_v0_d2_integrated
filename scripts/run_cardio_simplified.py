"""Separate HiPhive ranking from optional mechanism and RWR comparison work."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.query import normalize_query, seed_vector
from cardio_mechanism_system.ranking import live_hiphive, load_frozen_hiphive, rank_scores
from cardio_mechanism_system.simplified import (
    assess_stability, clamped_diffusion, clamped_node_contributions,
    current_paths, partition_potentials,
    describe_pathways,
)
from phenotype_network_v0.data.background_expansion import source_fingerprint

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported simplified configuration")
    root = (path.parent / config["project_root"]).resolve()
    config["root"] = root
    config["config_path"] = path.resolve()
    for key in ("query_file", "candidate_file", "hiphive_store", "hpo_nodes", "graph_dir", "ic_file",
                "case_embargo", "allowed_sources", "lineage_edges", "output_root", "legacy_store", "draft_file",
                "reactome_dir"):
        config[key] = (root / config[key]).resolve()
    config["ledgers"] = [(root / p).resolve() for p in config["ledgers"]]
    if not isinstance(config["seed"], int) or config["seed"] < 0:
        raise ValueError("Invalid seed")
    s, m = config["stability"], config["modules"]
    if (s["runs_per_mode"] < 2 or s["leiden_seed_runs"] < 2 or
            not 0 < s["drop_fraction"] < 1 or s["edge_noise_sigma"] <= 0 or
            not 0 < s["core_frequency"] <= 1 or not 0 < s["minimum_mode_jaccard"] <= 1 or
            m["minimum_genes"] < 2 or m["maximum_genes"] < m["minimum_genes"]):
        raise ValueError("Invalid module/stability settings")
    return config


def verify_inputs(config: dict[str, Any], paths: list[Path]) -> dict[str, Any]:
    """Use historical fingerprints as expectations rather than bless current bytes."""
    expected = {}
    for ledger in config["ledgers"]:
        document = read_json(ledger)
        if "status" in document and document["status"] != "complete":
            raise ValueError(f"Incomplete parent: {ledger}")
        for field in ("inputs", "artifacts"):
            expected.update(document.get(field, {}))
    observed = {}
    for path in paths:
        relative = path.relative_to(config["root"]).as_posix()
        if relative not in expected or source_fingerprint(path) != expected[relative]:
            raise ValueError(f"Missing or changed historical input identity: {relative}")
        observed[relative] = expected[relative]
    return observed


def ranking_inputs(config: dict[str, Any]) -> tuple[Any, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    verified = verify_inputs(config, [config[k] for k in ("query_file", "candidate_file", "hpo_nodes")])
    candidates = pd.read_parquet(config["candidate_file"])
    if (not candidates.tax_id.astype(str).eq("9606").all() or candidates.gene_id.duplicated().any()
            or not candidates.gene_id.astype(str).str.fullmatch(r"[1-9][0-9]*").all()):
        raise ValueError("Candidates must be unique canonical human NCBI genes")
    candidates = candidates.assign(gene_id=candidates.gene_id.astype(str))
    candidates = candidates.iloc[np.argsort(candidates.gene_id.astype("int64"), kind="stable")].reset_index(drop=True)
    hpo = pd.read_parquet(config["hpo_nodes"])
    query, audit, qc = normalize_query(yaml.safe_load(config["query_file"].read_text("utf-8")), hpo,
                                     pd.DataFrame({"node_type": "phenotype", "node_id": hpo.hpo_id}))
    return query, candidates, audit, {"verified_inputs": verified, "query": qc,
        "human_candidate_normalization": {"input_count": len(candidates), "output_count": len(candidates),
            "removed_count": 0, "unresolved_identifiers": 0, "taxon": "9606"}}


def freeze_hiphive(config: dict[str, Any]) -> None:
    """Run the official local program for the current human candidate contract."""
    query, candidates, query_audit, qc = ranking_inputs(config)
    folder = config["hiphive_store"]
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "status.json", {"status": "running"})
    previous = read_json(config["legacy_store"] / "manifest.json")
    jar = Path(config["official_jar"])
    if file_hash(jar) != previous["provenance"]["jar"]["sha256"]:
        raise ValueError("Official local jar differs from verified historical resource")

    def capture(request: Any, timeout: float) -> BytesIO:
        with urlopen(request, timeout=timeout) as response:
            data = response.read()
        (folder / "official_response.json").write_bytes(data)
        return BytesIO(data)

    start = time.perf_counter()
    ranked, audit, metadata = live_hiphive(query, candidates.gene_id.tolist(), config["ranking"], opener=capture)
    aligned = ranked.set_index("gene_id").loc[candidates.gene_id]
    pd.DataFrame([{"disease_id": query.disease_id, "hpo_ids": list(query.hpo_ids),
                   "hiphive_scores": aligned.score.tolist(), "scored": aligned.scored.tolist()}]).to_parquet(folder / "scores.parquet", index=False)
    audit.to_parquet(folder / "ranking_audit.parquet", index=False)
    query_audit.to_parquet(folder / "query_audit.parquet", index=False)
    write_json(folder / "manifest.json", {
        "schema_version": 1, "protocol": "knowledge_assisted", "labels_used": False,
        "strict_discovery_allowed": False, "gene_ids": candidates.gene_id.tolist(),
        "candidate_count": len(candidates), "disease_count": 1,
        "scores_sha256": file_hash(folder / "scores.parquet"),
        "official_response_sha256": file_hash(folder / "official_response.json"),
        "provenance": {**previous["provenance"], "prioritiserParams": config["ranking"]["prioritiser_params"]},
        "resource_identity": "verified_jar_existing_local_2512_database_operator_declared",
        "database_current_binary_attestation": False, "live_metadata": metadata,
        "input_qc": qc, "elapsed_seconds": time.perf_counter() - start,
    })
    write_json(folder / "status.json", {"status": "complete", "labels_used": False})


def load_graph(config: dict[str, Any], query: Any, candidates: pd.DataFrame) -> tuple[Any, Any, Any, Any]:
    paths = [config["graph_dir"] / "node_map.parquet", config["graph_dir"] / "graph_qc.json"]
    paths += [config["graph_dir"] / f"A_{name}.npz" for name in RELATIONS]
    paths += [config[k] for k in ("ic_file", "case_embargo", "allowed_sources", "lineage_edges")]
    verified = verify_inputs(config, paths)
    nodes = pd.read_parquet(paths[0])
    if (not np.array_equal(nodes.node_index.to_numpy(), np.arange(len(nodes))) or
            nodes.duplicated(["node_type", "node_id"]).any() or
            nodes.loc[nodes.node_type.eq("gene"), "node_id"].tolist() != candidates.gene_id.tolist()):
        raise ValueError("Invalid node identifiers or mismatched human candidate graph")
    blocked = set(pd.read_parquet(config["case_embargo"]).disease_id)
    allowed = set(pd.read_parquet(config["allowed_sources"]).disease_id)
    if query.disease_id not in blocked or blocked & allowed:
        raise ValueError("Case/family embargo failed")
    edges = pd.read_parquet(config["lineage_edges"])
    if not all(len(values) and set(map(str, values)) <= allowed for values in edges.contributing_disease_ids):
        raise ValueError("Non-allowed disease contributor in phenotype graph")
    relations = {name: load_npz(config["graph_dir"] / f"A_{name}.npz").tocsr() for name in RELATIONS}
    qc = read_json(paths[1])
    if any(matrix_hash(matrix) != qc["relation_sha256"][name] for name, matrix in relations.items()):
        raise ValueError("Graph matrix identity mismatch")
    seeds = seed_vector(query, nodes, pd.read_parquet(config["ic_file"]))
    return nodes, relations, seeds, {"verified_inputs": verified, "embargo_count": len(blocked),
        "embargo_overlap": len(blocked & allowed), "lineage_rows_checked": len(edges),
        "leakage_checks_passed": True, "patient_data_used": False}


def run(config: dict[str, Any], run_id: str, *, mode: str, compare_rwr: bool) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Unsafe run identifier")
    if mode == "rank" and compare_rwr:
        raise ValueError("RWR comparator requires explicit full mode")
    output = config["output_root"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "running"})
    logger = configure_logger()
    start = time.perf_counter()
    query, candidates, query_audit, input_qc = ranking_inputs(config)
    ranking, ranking_audit, rank_metadata = load_frozen_hiphive(
        config["hiphive_store"], query, candidates.gene_id.tolist(),
        expected_params=config["ranking"]["prioritiser_params"],
    )
    query.phenotypes.to_parquet(output / "phenotypes.parquet", index=False)
    query.measurements.to_parquet(output / "clinical_measurements.parquet", index=False)
    query_audit.to_parquet(output / "query_audit.parquet", index=False)
    ranking_audit.to_parquet(output / "ranking_audit.parquet", index=False)
    ranking.to_parquet(output / "primary_ranking.parquet", index=False)
    write_json(output / "prediction_freeze.json", {"primary_ranking_sha256": file_hash(output / "primary_ranking.parquet"),
        "labels_read": False, "primary_engine": "official_hiphive", "mechanism_affects_primary_ranking": False})
    summary: dict[str, Any] = {
        "run_id": run_id, "mode": mode, "primary_engine": "official_hiphive",
        "primary_candidates": len(ranking), "primary_scored_candidates": int(ranking.scored.sum()),
        "rwr_enabled": compare_rwr, "rwr_called_by_default": False,
        "primary_ranking_changed_by_mechanism": False, "accuracy_improvement_established": False,
        "patient_data_used": False, "clinical_measurements_used_by_model": False,
        "approved_independent_validation_records": 0, "protocol": "knowledge_assisted",
        "strict_novel_gene_discovery_claim_allowed": False,
        "active_hpo_count": len(query.hpo_ids), "clinical_draft_acceptance_complete": False,
        "mechanism_status": "not_run" if mode == "rank" else "experimental_alternative_not_accuracy_validated",
        "stability_gate": {"minimum_mode_jaccard": config["stability"]["minimum_mode_jaccard"],
            "core_frequency": config["stability"]["core_frequency"], "minimum_core_genes": config["modules"]["minimum_genes"]},
    }
    timings = {"ranking_from_verified_frozen_store_seconds": time.perf_counter() - start}
    graph_qc = None
    if mode == "full":
        checkpoint = time.perf_counter()
        nodes, relations, seeds, graph_qc = load_graph(config, query, candidates)
        timings["verified_graph_loading_seconds"] = time.perf_counter() - checkpoint
        solver = lambda graph, vector: clamped_diffusion(graph, vector, config["relation_budget"], **config["diffusion"])
        checkpoint = time.perf_counter()
        base = solver(relations, seeds)
        modules = partition_potentials(base.scores, relations, nodes, config["modules"], seed=config["seed"])
        timings["clamped_single_fit_and_partition_seconds"] = time.perf_counter() - checkpoint
        logger.info("stage=clamped_fit modules=%s iterations=%s", len(modules), base.diagnostics["iterations"])
        checkpoint = time.perf_counter()
        modules, trials, consensus, attempts = assess_stability(
            modules, relations, nodes, seeds, config["modules"], config["stability"],
            lambda graph, vector: solver(graph, vector).scores, seed=config["seed"],
        )
        timings["clamped_stability_seconds"] = time.perf_counter() - checkpoint
        accepted = modules.loc[modules.passes_stability_gate].copy()
        modules.to_parquet(output / "all_candidate_modules.parquet", index=False)
        accepted.to_parquet(output / "accepted_modules.parquet", index=False)
        trials.to_parquet(output / "stability_matches.parquet", index=False)
        attempts.to_parquet(output / "stability_attempts.parquet", index=False)
        consensus.to_parquet(output / "membership_consensus.parquet", index=False)
        gene_nodes = nodes.loc[nodes.node_type.eq("gene")]
        mechanism_rank = rank_scores(gene_nodes.node_id.tolist(), base.scores[gene_nodes.node_index.to_numpy()])
        mechanism_rank.to_parquet(output / "mechanism_support_ranking.parquet", index=False)
        pd.DataFrame({"node_index": nodes.node_index, "potential": base.scores,
                      "finite_iteration_incoming_support": base.accumulated_incoming}).to_parquet(output / "node_potentials.parquet", index=False)
        target_genes = list(dict.fromkeys(ranking.head(10).gene_id.tolist() + mechanism_rank.head(10).gene_id.tolist()))
        paths, path_audit = current_paths(base, nodes, seeds, target_genes)
        paths.to_parquet(output / "mechanism_support_paths.parquet", index=False)
        path_audit.to_parquet(output / "path_audit.parquet", index=False)
        contributions = clamped_node_contributions(base, relations, nodes, seeds, accepted,
            config["relation_budget"], config["diffusion"], maximum_nodes=config["explanations"]["top_nodes"])
        contributions.to_parquet(output / "node_sensitivity.parquet", index=False)
        write_json(output / "diffusion_diagnostics.json", base.diagnostics)
        summary["clamped"] = module_summary(modules, attempts)
        summary["clamped"].update({"primary_top10_with_model_path": len(set(ranking.head(10).gene_id) & set(paths.gene_id)),
                                    "model_path_target_count": len(target_genes), "model_path_found_count": len(paths)})
        if config.get("annotations_enabled", True):
            annotation_paths = [config["reactome_dir"] / f"{name}.parquet" for name in
                                ("gene_pathway", "pathways", "immunometabolic_registry")]
            annotation_checks = verify_inputs(config, annotation_paths)
            enrichment, annotation_audit, annotation_qc = describe_pathways(
                modules, candidates.gene_id.tolist(), *(pd.read_parquet(p) for p in annotation_paths))
            enrichment.to_parquet(output / "descriptive_pathway_enrichment.parquet", index=False)
            annotation_audit.to_parquet(output / "annotation_audit.parquet", index=False)
            write_json(output / "annotation_qc.json", {**annotation_qc, "verified_inputs": annotation_checks})
            from cardio_mechanism_system.statistics import degree_controls
            controls, nulls, degree_qc = degree_controls(modules, nodes, relations["gene_gene"], base.scores,
                runs=int(config["degree_control_runs"]), seed=config["seed"])
            controls.to_parquet(output / "degree_controls.parquet", index=False)
            nulls.to_parquet(output / "degree_control_samples.parquet", index=False)
            write_json(output / "degree_control_qc.json", degree_qc)
            interesting = enrichment.loc[enrichment.q_value.le(.05) & enrichment.categories.map(len).gt(0)]
            summary["clamped"]["accepted_modules_with_descriptive_immunometabolic_overlap"] = int(
                interesting.loc[interesting.passes_module_stability_gate].module_id.nunique())
        if compare_rwr:
            from cardio_mechanism_system.mechanism import learn_mechanism
            baseline_config = {"relation_budget": config["relation_budget"],
                "propagation": {"alpha": .3, "tolerance": 1e-10, "max_iterations": 500},
                "modules": {**config["modules"], "rounds": 3, "feedback_strength": 0.}}
            comparator = lambda graph, vector: learn_mechanism(graph, nodes, vector, baseline_config, seed=config["seed"], trace=False)
            checkpoint = time.perf_counter()
            old = comparator(relations, seeds)
            timings["rwr_single_fit_and_partition_seconds"] = time.perf_counter() - checkpoint
            checkpoint = time.perf_counter()
            old_modules, old_trials, old_consensus, old_attempts = assess_stability(
                old.modules, relations, nodes, seeds, config["modules"], config["stability"],
                lambda graph, vector: comparator(graph, vector).scores, seed=config["seed"],
            )
            timings["rwr_stability_seconds"] = time.perf_counter() - checkpoint
            old_modules.to_parquet(output / "rwr_candidate_modules.parquet", index=False)
            old_trials.to_parquet(output / "rwr_stability_matches.parquet", index=False)
            old_consensus.to_parquet(output / "rwr_membership_consensus.parquet", index=False)
            rank_scores(gene_nodes.node_id.tolist(), old.scores[gene_nodes.node_index.to_numpy()]).to_parquet(output / "optional_rwr_ranking.parquet", index=False)
            summary["optional_rwr"] = module_summary(old_modules, old_attempts)
            summary["comparison_scope"] = "same_graph_candidates_seeds_module_parameters_and_seeded_disturbances_no_labels"
        logger.info("stage=stability_complete candidates=%s accepted=%s", len(modules), len(accepted))
    if file_hash(output / "primary_ranking.parquet") != read_json(output / "prediction_freeze.json")["primary_ranking_sha256"]:
        raise ValueError("Primary ranking changed during mechanism work")
    summary["timings"] = {**timings, "total_seconds": time.perf_counter() - start}
    write_json(output / "summary.json", summary)
    code = [ROOT / "scripts/run_cardio_simplified.py", ROOT / "src/cardio_mechanism_system/simplified.py"]
    code += [ROOT / "src/cardio_mechanism_system" / name for name in ("ranking.py", "query.py", "mechanism.py", "io.py", "graph.py")]
    write_json(output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "configuration": yaml.safe_load(config["config_path"].read_text("utf-8")),
        "config_sha256": file_hash(config["config_path"]), "code": {str(p): file_hash(p) for p in code},
        "draft_sha256": file_hash(config["draft_file"]), "input_qc": input_qc, "graph_qc": graph_qc,
        "ranking": rank_metadata, "runtime": runtime_versions(),
        "stability_thresholds_selected_using_this_case": False,
        "test_labels_or_external_evidence_read": False,
    })
    write_report(output, summary)
    write_json(output / "manifest.json", {"status": "complete", "artifacts": {
        p.name: source_fingerprint(p) for p in output.iterdir() if p.is_file() and p.name not in {"manifest.json", "status.json"}}})
    write_json(output / "status.json", {"status": "complete"})
    return output


def module_summary(modules: pd.DataFrame, attempts: pd.DataFrame) -> dict[str, Any]:
    accepted = modules.loc[modules.passes_stability_gate]
    return {"candidate_modules": len(modules), "accepted_modules": len(accepted),
            "candidate_gene_count": len({str(g) for values in modules.gene_ids for g in values}),
            "accepted_gene_count": len({str(g) for values in accepted.gene_ids for g in values}),
            "accepted_stable_core_gene_count": len({str(g) for values in accepted.stable_core_gene_ids for g in values}),
            "all_candidate_mean_jaccard": float(modules.stability_mean_jaccard.mean()) if len(modules) else None,
            "accepted_mean_jaccard": float(accepted.stability_mean_jaccard.mean()) if len(accepted) else None,
            "effective_perturbations": int(attempts.effective_perturbation.sum()),
            "hpo_dropout_evaluable": bool(attempts.loc[attempts["mode"].eq("hpo_dropout"), "effective_perturbation"].any())}


def write_report(output: Path, summary: dict[str, Any]) -> None:
    text = ["# HiPhive 简化入口实际运行", "", "主排序使用官方 HiPhive，机制结果不混入主排序。默认不调用项目自建 RWR。",
        "HiPhive 官方内部可能使用随机游走；这里去除的是项目额外的 RWR 依赖。", "",
        f"当前范围：{summary['primary_candidates']:,} 个人类候选，HiPhive 可评分 {summary['primary_scored_candidates']:,} 个。",
        "未评分候选被保留并审计，不能当作已证实无关基因。", "",
        "机制采用固定 HPO 边界的正则化调和扩散，复用加权 Leiden；逐模式稳定性门槛见下方 stability_gate。",
        "这种筛选可能减少覆盖，不能解释为精度提高。所有未过门槛模块仍保存在候选表。", "",
        "当前只有1个疾病定义 HPO，无法测试 HPO 删减；没有患者 LDL-C、尿酸、hs-CRP、IVUS，也没有已审核独立验证。",
        "因此只完成 draft 的公开数据算法原型，不能宣称临床目标或完整外部验证已经达成。", "",
        "模型路径遵循同一扩散算子的电流方向，节点删减重新求解；均为网络支持和敏感性，不是 HiPhive 内部解释或因果证据。", "",
        "Reactome 富集与按度数匹配的对照用于描述与偏差诊断；Reactome 已进入训练图，不能再称为独立验证。", "",
        "本次未读取基因答案标签，不能给出冠脉准确率提升；既往不同候选集/队列的 MRR 不能直接作比较。", "",
        "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    (output / "运行说明.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_simplified.yaml")
    parser.add_argument("--run-id")
    parser.add_argument("--mode", choices=["rank", "full"], default="rank", help="full runs the experimental clamped mechanism")
    parser.add_argument("--compare-rwr", action="store_true")
    parser.add_argument("--freeze-hiphive", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    if args.freeze_hiphive:
        freeze_hiphive(config)
    else:
        if not args.run_id:
            parser.error("--run-id is required for a new immutable run")
        result = run(config, args.run_id, mode=args.mode, compare_rwr=args.compare_rwr)
        configure_logger().info("stage=complete output=%s", result)


if __name__ == "__main__":
    main()
