"""Same-input, unlabelled case comparison; no tuning or efficacy claims."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
from typing import Any, Sequence
from urllib.request import urlopen

import pandas as pd
import yaml

from cardio_mechanism_system.graph import load_fold_graph
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.pipeline import _safe_destination, run_system
from cardio_mechanism_system.query import PhenotypeQuery, normalize_query
from cardio_mechanism_system.ranking import live_hiphive, rank_scores
from cardio_mechanism_system.report import _markdown_table
from cardio_mechanism_system.statistics import module_enrichment


def ordinary_pathway_analysis(
    ranking: pd.DataFrame, candidates: Sequence[str], processed: Path, *,
    top_k: int, minimum_genes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Describe a fixed top-K list using the same annotated candidate backgrounds.

    Only mapped, positive-score genes are eligible. Numeric-ID tie breaking is
    inherited from the frozen ranking; cutoff ties are explicitly disclosed.
    """
    universe = set(map(str, candidates))
    if (
        top_k < 1 or minimum_genes < 1 or ranking.gene_id.duplicated().any()
        or set(ranking.gene_id.astype(str)) != universe
        or ranking["rank"].tolist() != list(range(1, len(ranking) + 1))
    ):
        raise ValueError("Baseline requires a full, unique, ordered candidate ranking")
    canonical = rank_scores(ranking.gene_id.tolist(), ranking.score.to_numpy(), ranking.scored.to_numpy())
    if canonical.gene_id.tolist() != ranking.gene_id.tolist():
        raise ValueError("Baseline ranking differs from deterministic score/tie order")
    eligible = ranking.loc[ranking.scored & ranking.score.gt(0)].copy()
    selected = eligible.head(top_k).copy()
    gene_set = pd.DataFrame([{
        "module_id": f"HiPhive_top_{top_k}", "gene_ids": selected.gene_id.astype(str).tolist(),
    }])
    enrichment, audit, metadata = module_enrichment(
        gene_set, candidates, processed, minimum_genes=minimum_genes,
    )
    cutoff = float(selected.iloc[-1].score) if len(selected) else None
    metadata.update({
        "selection_policy": "first_K_mapped_positive_scores_numeric_gene_id_ties",
        "requested_top_k": top_k, "selected_gene_count": len(selected),
        "candidate_input_count": len(ranking), "eligible_gene_count": len(eligible),
        "removed_from_selected_count": len(ranking) - len(selected),
        "unmapped_candidate_count": int((~ranking.scored).sum()),
        "cutoff_score": cutoff,
        "cutoff_tied_gene_count": int(eligible.score.eq(cutoff).sum()) if cutoff is not None else 0,
        "cutoff_ties_selected": int(selected.score.eq(cutoff).sum()) if cutoff is not None else 0,
        "zero_score_genes_selected": False, "independent_validation": False,
    })
    exclusions = ranking.loc[~ranking.gene_id.isin(selected.gene_id)].copy()
    exclusions["selection_reason"] = "below_fixed_top_k"
    exclusions.loc[exclusions.score.le(0), "selection_reason"] = "nonpositive_score"
    exclusions.loc[~exclusions.scored, "selection_reason"] = "unmapped_by_exomiser"
    return enrichment, audit, metadata, exclusions


def _verify_outputs(folder: Path, manifest: dict[str, Any]) -> None:
    for name, expected in manifest["output_sha256"].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_hash(path) != expected:
            raise ValueError(f"Frozen output checksum mismatch: {name}")


def _freeze_live_query(
    folder: Path, query: PhenotypeQuery, candidates: Sequence[str], ranking_config: dict[str, Any],
    service_provenance: Path, resource_verification: Path,
) -> None:
    provenance = json.loads(service_provenance.read_text(encoding="utf-8"))
    verification = json.loads(resource_verification.read_text(encoding="utf-8"))
    if (
        provenance.get("version") != str(ranking_config["resource_versions"]["exomiser"])
        or provenance.get("prioritiser") != "hiphive"
        or provenance.get("phenotype_only") is not True
        or str(provenance.get("prioritiserParams", "")) != str(ranking_config.get("prioritiser_params", ""))
        or not verification.get("extracted_resources")
        or not str(provenance.get("knowledge_base", {}).get("url", "")).endswith(
            f"/{ranking_config['resource_versions']['phenotype_database']}_phenotype.zip"
        )
    ):
        raise ValueError("HiPhive service provenance does not match the declared case protocol")
    for name in ("jar", "knowledge_base"):
        for field in ("bytes", "sha256"):
            if verification["assets"][name][field] != provenance[name][field]:
                raise ValueError("Resource verification and declared official assets differ")
    folder.mkdir(parents=True, exist_ok=False)

    def capture_response(request: Any, *, timeout: float) -> io.BytesIO:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
        (folder / "official_response.json").write_bytes(raw)
        return io.BytesIO(raw)

    ranking, audit, metadata = live_hiphive(
        query, candidates, ranking_config, opener=capture_response,
    )
    if set(metadata["returned_hpo_ids"]) != set(query.hpo_ids):
        raise ValueError("Official HiPhive did not confirm the exact HPO input")
    aligned = ranking.set_index("gene_id").loc[list(candidates)]
    pd.DataFrame([{
        "disease_id": query.disease_id, "hpo_ids": list(query.hpo_ids),
        "hiphive_scores": aligned.score.tolist(), "scored": aligned.scored.tolist(),
    }]).to_parquet(folder / "scores.parquet", index=False)
    audit.to_parquet(folder / "ranking_audit.parquet", index=False)
    write_json(folder / "manifest.json", {
        "schema_version": 1, "protocol": "knowledge_assisted", "labels_used": False,
        "strict_discovery_allowed": False, "gene_ids": list(candidates),
        "candidate_count": len(candidates), "disease_count": 1,
        "provenance": provenance, "live_metadata": metadata,
        "scores_sha256": file_hash(folder / "scores.parquet"),
        "official_response_sha256": file_hash(folder / "official_response.json"),
        "service_provenance_sha256": file_hash(service_provenance),
        "asset_verification_sha256": file_hash(resource_verification),
        "resource_identity": "locally_verified_assets_operator_managed_service_not_remote_attestation",
    })


def run_case_comparison(
    config: dict[str, Any], packet_folder: Path, *, run_id: str, top_k: int = 300,
    live_service: bool = False, service_provenance: Path | None = None,
    resource_verification: Path | None = None,
) -> Path:
    """Freeze a predeclared minimal case, run existing engines, and compare outputs.

    The network is an independent explanation arm, not a HiPhive reranker.
    Previously inspected/quarantined GWAS and disease-gene labels are never read.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id) or run_id in {".", ".."}:
        raise ValueError("Unsafe case comparison run identifier")
    if (
        config["ranking"]["engine"] != "hiphive"
        or float(config["modules"]["feedback_strength"]) != 0
        or not config.get("statistics", {}).get("enabled")
        or config["evidence"].get("gwas_disease_map")
        or config["evidence"].get("independent_table")
        or top_k < 1
    ):
        raise ValueError("Case comparison requires HiPhive, zero feedback, statistics and quarantined evidence")
    if live_service and (service_provenance is None or resource_verification is None):
        raise ValueError("Live scoring requires explicit service provenance and asset verification")
    packet_folder = Path(packet_folder).resolve()
    packet_manifest_path = packet_folder / "manifest.json"
    packet = json.loads(packet_manifest_path.read_text(encoding="utf-8"))
    query_path = packet_folder / "minimal_query.yaml"
    expected = [
        value for key, value in packet["output_sha256"].items()
        if Path(key).name == "minimal_query.yaml"
    ]
    if expected != [file_hash(query_path)] or packet.get("status") != "prepared_pending_expert_review":
        raise ValueError("Case packet or minimal query checksum/status is invalid")
    payload = yaml.safe_load(query_path.read_text(encoding="utf-8"))
    if (
        payload["disease_id"] != packet["disease_id"] or payload["fold"] != packet["fold"]
        or payload.get("clinical_measurements")
        or packet.get("patient_data_used") is not False
        or packet.get("gene_recovery_evaluation_enabled") is not False
        or packet.get("independent_validation_approved_count") != 0
        or packet.get("phenotype_curation", {}).get("active_query_count") != len(payload["phenotypes"])
    ):
        raise ValueError("Case comparison accepts only the frozen unlabelled research query")
    paths = config["resolved_paths"]
    if not live_service:
        stored = json.loads((paths["hiphive_store"] / "manifest.json").read_text(encoding="utf-8"))
        provenance = stored.get("provenance", {})
        if (
            provenance.get("version") != str(config["ranking"]["resource_versions"]["exomiser"])
            or not str(provenance.get("knowledge_base", {}).get("url", "")).endswith(
                f"/{config['ranking']['resource_versions']['phenotype_database']}_phenotype.zip"
            )
        ):
            raise ValueError("Frozen HiPhive resources differ from the declared case protocol")
    root = paths["output_root"] / run_id
    _safe_destination(root, paths)
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite case comparison: {root}")
    folder = root / "comparison"
    folder.mkdir(parents=True)
    status = {"schema_version": 1, "status": "running", "run_id": run_id}
    write_json(folder / "manifest.json", status)
    try:
        graph = load_fold_graph(paths, payload["fold"], config["relation_budget"], payload["disease_id"])
        hpo_path = paths["processed"] / "hpo_nodes.parquet"
        query, _, _ = normalize_query(payload, pd.read_parquet(hpo_path), graph.node_map)
        if len(query.hpo_ids) != len(payload["phenotypes"]):
            raise ValueError("Minimal frozen case must normalize without losing HPO records")
        candidates = graph.node_map.loc[graph.node_map.node_type.eq("gene"), "node_id"].astype(str).tolist()
        code_hashes = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        contract = {
            "declared_at_utc": datetime.now(timezone.utc).isoformat(),
            "packet_manifest_sha256": file_hash(packet_manifest_path), "query_sha256": file_hash(query_path),
            "config_sha256": file_hash(config["config_path"]), "code_sha256": code_hashes,
            "graph": graph.manifest, "disease_id": query.disease_id, "hpo_ids": list(query.hpo_ids),
            "ordinary_top_k": top_k, "seed": config["seed"],
            "effective_parameters": {k: config[k] for k in (
                "ranking", "relation_budget", "propagation", "modules", "stability", "statistics", "explanations",
            )},
            "labels_used": False, "gwas_used": False, "independent_validation": False,
            "predeclared_for_this_run_not_prospective_study": True,
            "primary_ranking_shared_by_all_arms": True, "network_is_independent_explanation_arm": True,
            "score_input": {
                "mode": "live_service" if live_service else "frozen_store",
                "service_provenance_sha256": file_hash(service_provenance) if live_service else None,
                "asset_verification_sha256": file_hash(resource_verification) if live_service else None,
                "frozen_manifest_sha256": (
                    file_hash(paths["hiphive_store"] / "manifest.json") if not live_service else None
                ),
                "frozen_scores_sha256": (
                    file_hash(paths["hiphive_store"] / "scores.parquet") if not live_service else None
                ),
            },
        }
        # Written before official scores, enrichment, modules or case output are examined.
        write_json(folder / "contract.json", contract)
        effective = deepcopy(config)
        effective["ranking"]["store"] = str(paths["hiphive_store"])
        if live_service:
            store = root / "hiphive_store"
            _freeze_live_query(
                store, query, candidates, config["ranking"], service_provenance, resource_verification,
            )
            effective["resolved_paths"]["hiphive_store"] = store
            effective["ranking"]["store"] = str(store)
        report_folder = run_system(effective, payload, run_id=run_id, prepared_graph=graph)
        report_manifest = json.loads((report_folder / "manifest.json").read_text(encoding="utf-8"))
        _verify_outputs(report_folder, report_manifest)
        primary = pd.read_parquet(report_folder / "primary_ranking.parquet")
        network = pd.read_parquet(report_folder / "mechanism_ranking.parquet")
        rwr = pd.read_parquet(report_folder / "rwr_ranking.parquet")
        if not network.equals(rwr):
            raise ValueError("Zero-feedback mechanism ranking must exactly reproduce RWR")
        modules = pd.read_parquet(report_folder / "modules.parquet")
        enrichment, audit, metadata, exclusions = ordinary_pathway_analysis(
            primary, candidates, paths["processed"], top_k=top_k,
            minimum_genes=int(config["statistics"]["annotation_minimum_genes"]),
        )
        for resource, resource_metadata in metadata["resources"].items():
            old = report_manifest["module_statistics"]["enrichment"]["resources"][resource]
            for key in ("status", "annotation_sha256", "names_sha256", "annotated_candidate_background", "eligible_terms"):
                if old.get(key) != resource_metadata.get(key):
                    raise ValueError("Ordinary and network pathway backgrounds/resources differ")
        enrichment.to_parquet(folder / "ordinary_enrichment.parquet", index=False)
        audit.to_parquet(folder / "ordinary_annotation_audit.parquet", index=False)
        exclusions.to_parquet(folder / "ordinary_selection_audit.parquet", index=False)
        write_json(folder / "ordinary_enrichment_metadata.json", metadata)
        selected = primary.loc[primary.scored & primary.score.gt(0)].head(top_k)
        selected.to_parquet(folder / "ordinary_selected_genes.parquet", index=False)
        concordance = primary.rename(columns={"rank": "hiphive_rank", "score": "hiphive_score"}).merge(
            network[["gene_id", "rank", "score"]].rename(columns={"rank": "network_rank", "score": "network_score"}),
            on="gene_id", validate="one_to_one",
        )
        memberships = {
            gene: [row.module_id for row in modules.itertuples() if gene in row.gene_ids]
            for gene in {str(g) for genes in modules.gene_ids for g in genes}
        }
        labels = pd.read_parquet(report_folder / "node_labels.parquet")
        names = labels.loc[labels.node_type.eq("gene")].set_index("node_id").node_name.to_dict()
        concordance.insert(1, "gene_symbol", concordance.gene_id.map(names).fillna(""))
        concordance["module_ids"] = concordance.gene_id.map(lambda g: memberships.get(g, []))
        concordance["ordinary_selected"] = concordance.gene_id.isin(selected.gene_id)
        concordance["network_top_k"] = concordance.network_rank.le(top_k) & concordance.network_score.gt(0)
        concordance.to_parquet(folder / "gene_concordance.parquet", index=False)
        threshold = float(config["statistics"]["fdr_threshold"])
        method_rows = [
            {"method": "HiPhive", "candidate_count": len(candidates), "ordinary_gene_count": 0,
             "pathway_tests": 0, "descriptive_q_below_threshold": 0, "network_modules": 0},
            {"method": "HiPhive + ordinary pathway", "candidate_count": len(candidates),
             "ordinary_gene_count": len(selected), "pathway_tests": len(enrichment),
             "descriptive_q_below_threshold": int(enrichment.q_value.le(threshold).sum()), "network_modules": 0},
            {"method": "HiPhive + phenotype network", "candidate_count": len(candidates),
             "ordinary_gene_count": 0, "pathway_tests": int(sum(
                 v.get("tested_module_term_pairs", 0)
                 for v in report_manifest["module_statistics"]["enrichment"]["resources"].values()
             )), "descriptive_q_below_threshold": report_manifest["module_statistics"]["fdr_below_threshold_count"],
             "network_modules": len(modules)},
        ]
        summary = pd.DataFrame(method_rows)
        summary["same_hiphive_primary_ranking"] = True
        summary.to_parquet(folder / "method_summary.parquet", index=False)
        stability = pd.read_parquet(report_folder / "stability_runs.parquet")
        overlap = int((concordance.ordinary_selected & concordance.network_top_k).sum())
        seed_edges = pd.read_parquet(paths["folds"] / f"fold_{query.fold}" / "phenotype_gene_edges.parquet")
        direct = seed_edges.loc[seed_edges.hpo_id.isin(query.hpo_ids)].copy()
        direct.to_parquet(folder / "direct_train_seed_evidence.parquet", index=False)
        diagnostics = {
            "candidate_count": len(candidates), "hpo_count": len(query.hpo_ids),
            "ordinary_selected_gene_count": len(selected),
            "network_positive_top_k_count": int(concordance.network_top_k.sum()),
            "top_k_gene_overlap": overlap, "network_module_count": len(modules),
            "module_unique_gene_count": len(memberships),
            "direct_train_seed_edge_count": len(direct),
            "direct_seed_edge_selection": {
                "input_count": len(seed_edges), "output_count": len(direct),
                "removed_count": len(seed_edges) - len(direct), "unresolved_count": 0,
                "removed_reason": "different_hpo_not_part_of_frozen_case",
            },
            "effective_stability_runs_by_mode": {
                str(mode): int(rows.loc[rows.effective_perturbation, "run"].nunique())
                for mode, rows in stability.groupby("mode")
            },
            "primary_ranking_changed": False, "network_ranking_equals_zero_feedback_rwr": True,
            "rank_recovery_metrics": "not_evaluable_no_approved_labels",
            "independent_validation": "not_available",
            "hiphive_scored_candidate_count": int(primary.scored.sum()),
            "hiphive_unmapped_candidate_count": int((~primary.scored).sum()),
            "hiphive_top_10_network_path_coverage": report_manifest["path_search"]["primary_top_k_coverage"],
        }
        write_json(folder / "diagnostics.json", diagnostics)
        module_view = modules[[
            "module_id", "gene_count", "signal_mass", "stability_mean_jaccard",
            "effective_stability_runs", "stability_jaccard_q05", "stability_jaccard_q95",
        ]]
        pathway_view = enrichment.loc[enrichment.resource.eq("Reactome")].sort_values(
            ["q_value", "p_value", "term_id"], kind="stable",
        ).head(15)[["term_id", "term_name", "overlap_gene_count", "p_value", "q_value"]]
        top_columns = ["gene_id", "gene_symbol", "hiphive_rank", "hiphive_score", "network_rank", "network_score"]
        text = (
            "# 冠状动脉粥样硬化：同输入最小对照\n\n"
            f"疾病 `{query.disease_id}`；HPO `{', '.join(query.hpo_ids)}`；候选 {len(candidates):,}。\n\n"
            "这是单 HPO 的疾病定义性研究演示，不是完整表型谱或患者验证。"
            "三组共享同一份官方 HiPhive 主排名，普通通路和网络只增加不同分析层。"
            "网络模块由独立的 HPO→训练图传播产生，不解释 HiPhive 内部评分，"
            "也没有用 HiPhive 分数重新训练或提升其排名。\n\n"
            "## 三组实际产物\n\n" + _markdown_table(summary) + "\n\n"
            f"普通分析固定取前 {top_k} 个已映射正分基因，实际 {len(selected)} 个；"
            f"截止分数 {metadata['cutoff_score']}，同分共 {metadata['cutoff_tied_gene_count']} 个，"
            f"其中纳入 {metadata['cutoff_ties_selected']} 个，同分按数值基因 ID 排序。"
            f"与网络正分 Top-{top_k} 重叠 {overlap} 个。重叠不是准确率。\n\n"
            "q 值为每资源完整检验族的 BH 描述性调整；模块×条目的检验数更多，"
            "不能用“显著条目更多”判断网络更优。两组使用同一注释版本与候选背景。\n\n"
            "## HiPhive 前20\n\n" + _markdown_table(concordance.head(20)[top_columns]) + "\n\n"
            "## 网络传播前20（独立于 HiPhive）\n\n"
            + _markdown_table(concordance.sort_values("network_rank").head(20)[top_columns]) + "\n\n"
            "## 普通 Reactome 富集前15（无显著性保证）\n\n" + _markdown_table(pathway_view) + "\n\n"
            "## 网络模块及稳定性\n\n" + _markdown_table(module_view) + "\n\n"
            f"有效扰动次数：{diagnostics['effective_stability_runs_by_mode']}。"
            "单 HPO 无法做有效 dropout，不把未改变输入的重复计作稳定性证据；"
            "Jaccard 分位数也不是生物真实性置信区间。\n\n"
            f"当前训练图在输入 HPO 上直接提供 {len(direct)} 条 HPO–基因边，"
            "来源清单见 direct_train_seed_evidence.parquet；这是既有训练证据，"
            "不代表目标疾病已知基因或完整疾病机制。\n\n"
            "## 能与不能得出的结论\n\n"
            "完成了相同输入下的功能对照，并输出通路、稳定模块、删除贡献及可追溯路径。"
            "零反馈使网络排名与 RWR 一致，主排名仍为 HiPhive，不能宣称网络提升排序。"
            "缺少批准的标签和独立证据，因此不计算 MRR/Recall，也不声称机制发现得到验证。"
            "官方人类/动物知识可能包含等价疾病信息，本次始终是知识辅助演示，非严格未知发现。"
            "GWAS 候选、13 个待审表型及3个扩展场景继续隔离。"
            "GTEx 仅是组织背景，Reactome/GO 复用注释不属于独立验证。\n\n"
            "完整排名、节点/边删除贡献及路径位于同级查询目录的 report.html 和 Parquet。"
            "本目录的 contract.json 在评分前冻结参数；manifest.json 登记校验和。\n"
        )
        (folder / "README.md").write_text(text, encoding="utf-8")
        for key, value in contract["graph"]["input_sha256"].items():
            if file_hash(paths["data_root"] / key) != value:
                raise ValueError("Graph input changed during case comparison")
        if code_hashes != {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}:
            raise ValueError("System code changed during case comparison")
        write_json(folder / "manifest.json", {
            **status, "status": "complete", "protocol": "knowledge_assisted",
            "labels_used": False, "gwas_used": False, "strict_discovery_allowed": False,
            "independent_validation": False, "report_directory": str(report_folder),
            "report_manifest_sha256": file_hash(report_folder / "manifest.json"),
            "contract_sha256": file_hash(folder / "contract.json"),
            "diagnostics": diagnostics, "output_sha256": {
                p.name: file_hash(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "manifest.json"
            },
        })
        configure_logger().info("stage=case_comparison_complete folder=%s", folder)
        return folder
    except Exception as error:
        write_json(folder / "manifest.json", {**status, "status": "failed", "error": str(error)})
        raise
