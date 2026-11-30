"""Reversible post-freeze evidence preparation; does not run or modify a model."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.evaluation.mechanism_validation_audit import (
    audit_gwas_candidates, diagnose_stability, exploratory_module_overlap, read_target_gwas,
)

ROOT = Path(__file__).resolve().parents[1]
CODE = (
    "scripts/audit_mechanism_validation.py",
    "src/phenotype_network_v0/evaluation/mechanism_validation_audit.py",
    "src/cardio_mechanism_system/io.py",
)


def read_json(path: Path) -> dict[str, Any]:
    """Read immutable provenance."""
    return json.loads(path.read_text(encoding="utf-8"))


def safe_id(value: str) -> str:
    """Require one safe directory component on Windows and POSIX."""
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,79}", value) or value.endswith("."):
        raise ValueError("Unsafe run or query ID")
    return value


def safe_path(root: Path, relative: str) -> Path:
    """Keep configured inputs and outputs inside the migrated data root."""
    path = Path(relative)
    if path.is_absolute() or re.match(r"^[A-Za-z]:", relative) or "\\" in relative:
        raise ValueError("Expected a portable relative path")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Path escapes data root")
    return resolved


def fingerprint(path: Path) -> dict[str, Any]:
    """Record bytes and content hashes, not machine-specific absolute paths."""
    return {"bytes": path.stat().st_size, "sha256": file_hash(path)}


def check_hash(path: Path, expected: dict[str, Any] | str) -> None:
    """Accept both historical manifest schemas without refreshing their hashes."""
    digest = expected["sha256"] if isinstance(expected, dict) else expected
    if file_hash(path) != digest or (
        isinstance(expected, dict) and path.stat().st_size != expected.get("bytes", path.stat().st_size)
    ):
        raise ValueError(f"Frozen artifact changed: {path}")


def folders(root: Path, run_id: str) -> tuple[Path, Path]:
    """Reserve new output trees only; never overwrite a historical run."""
    safe_id(run_id)
    return tuple(safe_path(root, f"{prefix}/mechanism_validation_audit/{run_id}") for prefix in (
        "data/processed", "outputs",
    ))


def source_paths(root: Path, settings: dict[str, Any]) -> dict[str, Path]:
    """Load only already-frozen predictions and quarantined, post-freeze evidence."""
    for field in ("mechanism_run", "case_run", "candidate_run", "arm", "query_id"):
        safe_id(settings[field])
    mechanism = f"outputs/mechanism_background/{settings['mechanism_run']}"
    case = f"outputs/cases/coronary_case_packets/{settings['case_run']}"
    catalogue = f"outputs/candidate_scope/{settings['candidate_run']}"
    paths = {
        "mechanism_manifest": safe_path(root, f"{mechanism}/manifest.json"),
        "mechanism_contract": safe_path(root, f"{mechanism}/contract.json"),
        "mechanism_verification": safe_path(root, f"{mechanism}/verification.json"),
        "case_manifest": safe_path(root, f"{case}/manifest.json"),
        "candidate_manifest": safe_path(root, f"{catalogue}/manifest.json"),
        "raw_gwas": safe_path(root, settings["raw_gwas"]),
    }
    parent = read_json(paths["mechanism_manifest"])
    candidate = read_json(paths["candidate_manifest"])
    packet = read_json(paths["case_manifest"])
    verified = read_json(paths["mechanism_verification"])
    if (
        parent.get("status") != "complete" or candidate.get("status") != "complete"
        or verified.get("status") != "verified"
        or verified.get("primary_ranking_exactly_unchanged") is not True
        or packet.get("independent_validation_approved_count") != 0
    ):
        raise ValueError("Requires verified predictions and an unapproved evidence packet")
    model_contract = read_json(paths["mechanism_contract"])
    if model_contract["policy"]["case_run"] != settings["case_run"]:
        raise ValueError("Case packet differs from frozen prediction lineage")
    for name, expected in model_contract["code"].items():
        check_hash(safe_path(ROOT, name), expected)
    stem = f"{mechanism}/system/{settings['arm']}/{settings['query_id']}"
    relative = f"{stem}/manifest.json"
    paths["prediction_manifest"] = safe_path(root, relative)
    check_hash(paths["prediction_manifest"], parent["artifacts"][relative])
    prediction = read_json(paths["prediction_manifest"])
    if (
        prediction["disease_id"] != packet["disease_id"]
        or prediction["query_id"] != settings["query_id"]
        or prediction["known_labels_read_after_prediction_freeze"]
        or prediction["evaluation_labels_sha256"]
    ):
        raise ValueError("Prediction disease/query differs or answer labels were read")
    for name in ("modules", "stability_runs", "primary_ranking", "node_labels"):
        relative = f"{stem}/{name}.parquet"
        path = safe_path(root, relative)
        check_hash(path, parent["artifacts"][relative])
        paths[name] = path
    for name in ("quarantined_gwas_records", "gwas_mapping_proposals", "source_registry"):
        relative = f"data/processed/coronary_case_packets/{settings['case_run']}/{name}.parquet"
        path = safe_path(root, relative)
        check_hash(path, packet["output_sha256"][relative])
        paths[name] = path
    relative = f"data/processed/candidate_scope/{settings['candidate_run']}/candidates.parquet"
    paths["candidates"] = safe_path(root, relative)
    check_hash(paths["candidates"], candidate["artifacts"][relative])
    relative = "data/processed/external_gene_symbol_mapping.parquet"
    paths["legacy_symbols"] = safe_path(root, relative)
    check_hash(paths["legacy_symbols"], model_contract["inputs"][relative])
    return paths


def compute(
    paths: dict[str, Path], settings: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Rebuild all audit tables without changing scores, edges or module members."""
    modules, runs, ranking = (pd.read_parquet(paths[name]) for name in (
        "modules", "stability_runs", "primary_ranking",
    ))
    proposals = pd.read_parquet(paths["gwas_mapping_proposals"])
    raw, exclusions, raw_qc = read_target_gwas(paths["raw_gwas"], set(proposals.trait))
    tables, evidence_qc = audit_gwas_candidates(
        raw, pd.read_parquet(paths["quarantined_gwas_records"]),
        pd.read_parquet(paths["candidates"]), ranking, proposals,
        pd.read_parquet(paths["source_registry"]), p_threshold=float(settings["p_threshold"]),
        legacy_symbols=pd.read_parquet(paths["legacy_symbols"]),
    )
    stability, stability_qc = diagnose_stability(
        modules, runs, core_frequency=float(settings["core_frequency"]),
    )
    tables.update(stability)
    tables["raw_target_gwas"] = raw
    tables["raw_gwas_exclusions"] = exclusions
    tables["ignored_stability_runs"] = runs.loc[~runs.effective_perturbation].assign(
        exclusion_reason="no_effective_perturbation",
    ).reset_index(drop=True)
    tables["exploratory_module_overlap"] = exploratory_module_overlap(
        modules, ranking, tables["gwas_gene_candidates"],
    )
    # Human-readable names are optional display context, never new evidence.
    labels = pd.read_parquet(paths["node_labels"])
    labels = labels.loc[labels.node_type.eq("gene"), ["node_id", "node_name"]]
    if labels.node_id.duplicated().any():
        raise ValueError("Duplicate gene display labels")
    name_map = labels.set_index("node_id").node_name.to_dict()
    for table_name in ("module_gene_retention", "module_core_review"):
        tables[table_name]["display_name"] = tables[table_name].gene_id.map(name_map).fillna("")
    traits = {}
    legacy = pd.read_parquet(paths["quarantined_gwas_records"])
    for trait in sorted(set(proposals.trait)):
        selected = tables["gwas_gene_candidates"].loc[tables["gwas_gene_candidates"].trait.eq(trait)]
        old = legacy.loc[legacy.trait.eq(trait)]
        matching_raw = raw.loc[raw.trait.eq(trait)]
        traits[trait] = {
            "raw_association_rows": len(matching_raw),
            "raw_publications": int(matching_raw.pubmed_id.nunique()),
            "legacy_gene_rows": len(old), "legacy_unique_genes": int(old.gene_id.nunique()),
            "legacy_retraced_raw_rows": int(tables["legacy_record_links"].record_id.isin(
                set(matching_raw.record_id),
            ).groupby(tables["legacy_record_links"].record_id).any().sum()),
            "current_resolved_gene_rows": int(selected.gene_id.notna().sum()),
            "current_resolved_unique_genes": int(selected.gene_id.nunique()),
            "significant_current_unique_genes": int(selected.loc[selected.significant].gene_id.nunique()),
            "significant_current_genes_in_frozen_ranking": int(selected.loc[
                selected.significant & selected.in_frozen_ranking,
            ].gene_id.nunique()),
            "unresolved_symbol_rows": int(selected.gene_id.isna().sum()),
            "raw_records_without_current_gene": int(len(set(matching_raw.record_id) - set(
                selected.loc[selected.gene_id.notna(), "record_id"],
            ))),
            "legacy_raw_coverage_reasons": {
                str(key): int(value) for key, value in tables["raw_record_coverage"].loc[
                    tables["raw_record_coverage"].trait.eq(trait), "legacy_loss_reason"
                ].value_counts().items()
            },
            "additional_current_genes_in_frozen_ranking": len(
                set(selected.loc[selected.in_frozen_ranking, "gene_id"]) - set(old.gene_id)
            ),
        }
    return tables, {
        "status": "prepared_pending_review_not_independent_validation",
        "raw_gwas": raw_qc, "evidence": evidence_qc, "stability": stability_qc,
        "traits": traits, "module_count": len(modules),
        "exploratory_overlap": {
            "input_count": len(tables["gwas_gene_candidates"]),
            "output_count": int((
                tables["gwas_gene_candidates"].significant & tables["gwas_gene_candidates"].gene_id.notna()
            ).sum()),
            "removed_count": int((
                ~tables["gwas_gene_candidates"].significant | tables["gwas_gene_candidates"].gene_id.isna()
            ).sum()),
            "unresolved_identifiers": int(tables["gwas_gene_candidates"].gene_id.isna().sum()),
            "summary_group_rows": len(tables["exploratory_module_overlap"]),
            "all_excluded_records_retained_in_candidate_table": True,
        },
        "core_frequency_descriptive_only": float(settings["core_frequency"]),
        "primary_ranking_modified": False, "graph_modified": False,
        "module_membership_modified": False, "disease_gene_answer_labels_read": False,
        "quarantined_external_evidence_read_after_prediction_freeze": True,
        "approved_independent_evidence_count": 0, "biological_validation_claimed": False,
        "clinical_profile_approved": False,
    }


def render_report(tables: dict[str, pd.DataFrame], summary: dict[str, Any]) -> str:
    """Explain absolute counts and remaining review decisions without p-values."""
    lines = [
        "# 机制验证准备与模块边界诊断", "",
        "本次是冻结预测之后的来源审计，不是新的盲态验证。未修改 HiPhive 排名、图、"
        "模块成员或参数。GWAS 记录全部保持隔离，批准的独立证据仍为 0。", "",
        "## 原始记录与当前符号覆盖", "",
        "原始关联行、拆分后的基因行、不同基因是不同计数单位；不能直接相减。", "",
        "| trait | 原始关联行 | 论文数 | 旧基因行 | 旧不同基因 | 当前不同基因 | 显著且在旧排名池的基因 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for trait, counts in summary["traits"].items():
        lines.append(
            f"| {trait} | {counts['raw_association_rows']} | {counts['raw_publications']} | "
            f"{counts['legacy_gene_rows']} | {counts['legacy_unique_genes']} | "
            f"{counts['current_resolved_unique_genes']} | {counts['significant_current_genes_in_frozen_ranking']} |"
        )
    lines += [
        "", "当前符号仅按冻结 NCBI 人类目录的唯一现名解析；不猜别名，不把位置注释或 "
        "missense/intron 等 CONTEXT 字段升级成疾病基因功能证明。未解析符号和候选外基因"
        "均留表。旧记录逐条对应原始源行，原始所有字段保存于 raw_fields_json。", "",
        "raw_record_coverage.parquet 用冻结原 BioGRID 符号表和原候选池重放旧清洗，"
        "逐原始行区分无符号、旧符号表不能唯一解析和候选池外。p 值字符串使用原 "
        "pandas 解析规则，不靠近似匹配合并位点；此前失败/中间审计运行保留。", "",
        "## 按扰动类型分解模块稳定性", "",
        "| 模块 | 基因数 | 边噪声 Jaccard | 子采样 Jaccard | 聚类种子 Jaccard | 全有效运行核心数 | 各已运行模式均达阈值的原成员数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    modes = tables["stability_by_mode"]
    retained = tables["module_gene_retention"]
    for module_id in sorted(set(modes.module_id)):
        group = modes.loc[modes.module_id.eq(module_id)].set_index("mode")
        all_modes = retained.loc[retained.module_id.eq(module_id) & retained["mode"].ne("all_effective")]
        robust = int(all_modes.loc[all_modes.base_member].groupby("gene_id").descriptive_core.all().sum())
        pooled = group.loc["all_effective"]
        values = []
        for name in ("edge_noise", "network_subsample", "leiden_seed"):
            value = group.loc[name, "mean_jaccard"] if name in group.index else None
            values.append(f"{value:.6f}" if value is not None else "未运行")
        lines.append(
            f"| {module_id} | {int(pooled.base_gene_count)} | {' | '.join(values)} | "
            f"{int(pooled.base_core_gene_count)} | {robust} |"
        )
    lines += [
        "", f"核心阈值 {summary['core_frequency_descriptive_only']:.2f} 仅用于描述"
        "最佳匹配模块中的成员复现频率，不是生物学正确率，不用于删改模块。"
        "无效 HPO dropout 单列保存，不进入分母。模块发生拆分/合并或最佳匹配切换时，"
        "单一 Jaccard 会降低；这里同时保存原成员保留率、匹配精确度和新进入成员数量，"
        "但不据此认定具体生物机制。", "",
        "## 全模块探索性关联", "",
        "exploratory_module_overlap.parquet 固定列出全部模块和 HiPhive Top-10，"
        "精确 PheCode 与广义 CAD 分开统计；仅关联显著、唯一解析的基因。"
        "未计算富集显著性、MRR、Recall 或独立验证通过率。重复基因/位点行和同论文"
        "不能当作多个独立实验，SNPS 字符串不同也不保证 LD 独立。", "",
        "## 开始正式验证前的具体工作", "",
        "1. 按 study_inventory.parquet 的每篇研究核对病例定义；PheCode 字符串不能自动"
        "批准 MONDO 等价，广义 CAD 继续单独隔离。",
        "2. 结合原文/补充材料核对 variant-to-gene 功能指派；同一位点附近多个"
        "MAPPED_GENE 不能全部当作真阳性。",
        "3. 核对 HiPhive 知识、构图来源、调参记录及样本/队列重叠；当前所有 unknown "
        "保持 unknown。文献不在病例书目中不等于独立。",
        "4. 这些记录现在已暴露，只能做探索支持；若做确认性验证，应另行冻结协议并"
        "获取未用于选择方法/病例/模块的证据，或预注册独立功能/队列验证。",
        "5. M002 可先核对低复现边界成员与稳定核心，但不得按本表 GWAS 命中情况"
        "回头挑选核心阈值或重调模型。", "",
        "所有审批仍需真实审核依据；本工具不导出伪造批准的 independent_table，"
        "不自动扩充病例表型，不产生患者级或因果结论。", "",
    ]
    return "\n".join(lines)


def build(root: Path, settings: dict[str, Any], config: Path, run_id: str) -> dict[str, Any]:
    """Freeze new audit inputs, retaining incomplete runs if computation fails."""
    data, output = folders(root, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("Run exists; choose a new run ID")
    paths = source_paths(root, settings)
    inputs = {path.relative_to(root).as_posix(): fingerprint(path) for path in paths.values()}
    code = {name: fingerprint(ROOT / name) for name in CODE}
    contract = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": settings,
        "inputs": inputs, "code": code, "config_sha256": file_hash(config),
        "purpose": "postfreeze_diagnostics_no_independence_approval",
    }
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", contract)
    write_json(output / "manifest.json", {"status": "running"})
    tables, summary = compute(paths, settings)
    for name, table in tables.items():
        table.to_parquet(data / f"{name}.parquet", index=False)
    write_json(output / "summary.json", summary)
    (output / "REPORT.md").write_text(render_report(tables, summary), encoding="utf-8")
    # Ensure sources did not drift while the raw archive was being scanned.
    for relative, expected in inputs.items():
        check_hash(safe_path(root, relative), expected)
    artifacts = {path.relative_to(root).as_posix(): fingerprint(path) for path in [
        *sorted(data.glob("*.parquet")), output / "summary.json", output / "REPORT.md",
    ]}
    write_json(output / "manifest.json", {
        "status": "complete", "artifacts": artifacts,
        "contract_sha256": file_hash(output / "contract.json"),
    })
    return summary


def verify(root: Path, run_id: str) -> dict[str, Any]:
    """Rescan raw evidence and replay all tables; never rerun or mutate the model."""
    data, output = folders(root, run_id)
    manifest = read_json(output / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError("Audit is incomplete")
    check_hash(output / "contract.json", manifest["contract_sha256"])
    contract = read_json(output / "contract.json")
    for relative, expected in contract["code"].items():
        check_hash(ROOT / relative, expected)
    for relative, expected in contract["inputs"].items():
        check_hash(safe_path(root, relative), expected)
    for relative, expected in manifest["artifacts"].items():
        check_hash(safe_path(root, relative), expected)
    tables, summary = compute(source_paths(root, contract["policy"]), contract["policy"])
    for name, expected in tables.items():
        if not pq.read_table(data / f"{name}.parquet").equals(
            pa.Table.from_pandas(expected, preserve_index=False),
        ):
            raise ValueError(f"Full recomputation differs: {name}")
    if read_json(output / "summary.json") != summary or (
        (output / "REPORT.md").read_text(encoding="utf-8") != render_report(tables, summary)
    ):
        raise ValueError("Report differs from full recomputation")
    result = {
        "status": "verified", "artifacts_checked": len(manifest["artifacts"]),
        "raw_archive_rescanned": True, "all_tables_recomputed": True,
        "prediction_artifacts_unchanged": True, "independent_validation_approved": False,
    }
    write_json(output / "verification.json", result)
    return result


def main() -> None:
    """Run without installation, networking or a HiPhive service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mechanism_validation_audit.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("all", "verify"), default="all")
    args = parser.parse_args()
    config = args.config.resolve()
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or settings.get("schema_version") != 1:
        raise ValueError("Expected audit schema_version 1")
    root = (args.data_root or (config.parent / settings.get("project_root", ".."))).resolve()
    logger = configure_logger()
    logger.info("mechanism_validation_audit_started run_id=%s stage=%s", args.run_id, args.stage)
    if args.stage == "all":
        build(root, settings, config, args.run_id)
    result = verify(root, args.run_id)
    logger.info("mechanism_validation_audit_finished result=%s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
