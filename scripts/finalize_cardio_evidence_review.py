"""Add method-specific source audits and a Chinese delivery report to the frozen screen."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.evidence_review import table_csv
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from fetch_cardio_review_sources import acquire_one

ROOT = Path(__file__).resolve().parents[1]
COHORT_PATTERNS = {
    "UKB": r"UK Biobank|UKB\b", "CARDIoGRAMplusC4D": r"CARDIoGRAMplusC4D",
    "BBJ": r"Biobank Japan|BioBank Japan|BBJ\b", "deCODE": r"deCODE",
    "HUNT": r"\bHUNT\b", "EPIC_CAD": r"EPIC.?CAD", "GerMIFS": r"GerMIFS",
    "MGBB": r"Mass General Brigham|MGBB", "MVP": r"Million Veteran|\bMVP\b",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cohort_mentions(text: str) -> list[str]:
    """Find named cohort mentions as review hints, never proof of disjoint samples."""
    return sorted(name for name, pattern in COHORT_PATTERNS.items() if re.search(pattern, text, re.I))


def prepare(raw: Path, data: Path, out: Path) -> None:
    """Fetch metadata for all nineteen proposed validation papers, independent of candidate scores."""
    papers = pd.read_parquet(data / "validation_publication_audit.parquet").pubmed_id.tolist()
    destination = raw / "legacy_validation_metadata.json"
    if destination.exists():
        raise FileExistsError(destination)
    query = "EXT_ID:(" + " OR ".join(papers) + ") AND SRC:MED"
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urlencode({
        "query": query, "format": "json", "resultType": "core", "pageSize": "100"})
    write_json(out / "method_audit_protocol.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "screening_freeze_sha256": file_hash(out / "screening_freeze.json"),
        "papers": papers, "selection": "all_preexisting_19_validation_papers_no_candidate_filter",
        "purpose": "distinguish_PoPS_only_from_PoPS_and_L2G_source_reuse",
        "cohort_mentions_establish_disjointness": False})
    receipt = acquire_one((destination, url))
    write_json(raw / "method_audit_acquisition_receipt.json", receipt)
    if receipt["status"] != "downloaded":
        raise RuntimeError("Publication metadata unavailable; screening remains preserved")


def finalize(settings: dict) -> None:
    """Write additional tables and report without editing frozen screening artifacts."""
    out, data, raw = (ROOT / settings[x] for x in ("output", "processed", "raw"))
    if (out / "REPORT_zh.md").exists():
        raise FileExistsError("Report already generated")
    publication = pd.read_parquet(data / "validation_publication_audit.parquet")
    metadata = read(raw / "legacy_validation_metadata.json")["resultList"]["result"]
    md = {x["id"]: x for x in metadata if x.get("source") == "MED"}
    requested = set(publication.pubmed_id)
    if set(md) != requested:
        raise ValueError("Publication metadata did not resolve exactly the requested papers")
    studies = pd.read_parquet(ROOT / settings["fusion_data"] / "l2g_study_inventory.parquet")
    source_cohorts = set()
    for row in studies[studies.pubmedId.eq("36474045")].itertuples(index=False):
        source_cohorts.update(str(x) for x in row.cohorts)
    # All 61 retained studies remain consumed only in methods that include L2G.
    result = []
    for row in publication.itertuples(index=False):
        item = md[row.pubmed_id]
        text = html.unescape(re.sub("<[^>]+>", " ", item.get("abstractText", "")))
        mentions = cohort_mentions(item.get("title", "") + " " + text)
        for method in settings["candidate_methods"]:
            uses_l2g = method.endswith("_l2g")
            same_pops = row.pubmed_id == "36474045"
            same_l2g = bool(uses_l2g and row.prediction_lineage_rows_same_pmid > 0)
            decision = "blocked_same_used_publication" if same_pops or same_l2g else "pending_cohort_and_pretrained_source_overlap"
            result.append({"method": method, "pubmed_id": row.pubmed_id,
                "verified_title": item["title"], "doi": item.get("doi", ""),
                "publication_date": item.get("firstPublicationDate", ""),
                "uses_l2g_channel": uses_l2g, "same_pops_publication": same_pops,
                "same_used_l2g_publication": same_l2g,
                "cohort_mentions_in_metadata": mentions,
                "cohort_mentions_also_named_in_PoPS_source_inventory": sorted(set(mentions) & source_cohorts),
                "mention_scope": "abstract_or_title_mention_only_not_confirmed_sample_overlap",
                "sample_disjointness_established": False, "independent_validation_approved": False,
                "decision": decision, "source_file": "legacy_validation_metadata.json",
                "source_record_id": item["id"], "disease_gene_truth_established": False})
    audit = pd.DataFrame(result)
    audit.to_parquet(data / "publication_audit_by_method.parquet", index=False)
    table_csv(audit).to_csv(out / "publication_audit_by_method.csv", index=False, encoding="utf-8-sig")
    screening = pd.read_parquet(data / "candidate_screening_union.parquet")
    long = pd.read_parquet(data / "candidate_screening_long.parquet")
    summary = read(out / "summary.json")
    # Per-gene genetic provenance: all retained rows and the actual maximum score.
    genetic = pd.read_parquet(ROOT / settings["fusion_data"] / "l2g_record_lineage.parquet")
    genetic = genetic[genetic.gene_id.isin(screening.gene_id)].copy()
    genetic["is_maximum_l2g_support_for_gene"] = genetic.evidence_score.eq(genetic.groupby("gene_id").evidence_score.transform("max"))
    genetic["used_in_two_channel_ranking"] = False
    genetic["used_in_three_channel_ranking"] = True
    genetic.to_parquet(data / "candidate_l2g_source_lineage.parquet", index=False)
    # Stable modules retain their complete gene universe, even outside the top 100.
    modules = []
    baseline = ROOT / settings["baseline_run"]
    candidates = pd.read_parquet(ROOT / settings["candidates"]).set_index("gene_id").gene_symbol
    for solver, name in [("clamped", "all_candidate_modules.parquet"), ("rwr", "rwr_candidate_modules.parquet")]:
        frame = pd.read_parquet(baseline / name)
        for row in frame[frame.passes_stability_gate].itertuples(index=False):
            genes = list(map(str, row.gene_ids))
            modules.append({"solver": solver, "module_id": row.module_id,
                "gene_count": len(genes), "stable_core_count": len(row.stable_core_gene_ids),
                "minimum_mode_jaccard": row.minimum_mode_jaccard,
                "candidate_union_gene_ids": sorted(set(genes) & set(screening.gene_id)),
                "candidate_union_symbols": [candidates[g] for g in genes if g in set(screening.gene_id)],
                "scope": "existing_graph_stability_not_independent_biological_validation"})
    module_table = pd.DataFrame(modules)
    module_table.to_parquet(data / "stable_module_candidate_summary.parquet", index=False)
    table_csv(module_table).to_csv(out / "stable_module_candidate_summary.csv", index=False, encoding="utf-8-sig")
    # A compact reader-facing table, retaining both original ranking orders.
    titles = {"A_stable_core_path_positive_excess": "A 稳定核心+路径+正背景差值",
        "B_stable_module_path_positive_excess": "B 稳定模块+路径+正背景差值",
        "C_path_and_positive_excess": "C 路径+正背景差值", "evidence_gap": "尚未满足机制筛选条件"}
    visible = screening[["gene_id", "gene_symbol", "rrf_hiphive_cad2022_rank",
        "rrf_hiphive_cad2022_l2g_rank", "clamped_module", "clamped_minimum_mode_jaccard",
        "clamped_signal_excess", "clamped_empirical_tail_fraction", "hiphive_existing_human_exact_match",
        "node_sensitivity_measured"]].copy()
    visible["筛选组"] = screening.screen_group.map(titles)
    visible["模型路径"] = screening.model_path.map(lambda x: " → ".join(x) if isinstance(x, (list, np.ndarray)) else "无已存路径")
    visible["内皮程序实验"] = screening.apply(lambda x: "未收录已测记录" if pd.isna(x.endothelial_assayed)
        else ("单靶点显著程序：" + ",".join(x.significant_single_target_programs)
              if isinstance(x.significant_single_target_programs, (list, np.ndarray)) else "已测，未收录单靶点显著程序"), axis=1)
    for col, title in [("ppi_EC_interactor", "内皮细胞互作"), ("ppi_SMC_interactor", "冠脉平滑肌细胞互作")]:
        visible[title] = screening[col].map(lambda x: "未收录已测记录" if pd.isna(x) else ("检出互作" if x else "已检测，未判为互作"))
    visible["独立疾病靶点验证"] = "未通过来源独立性审核"
    visible = visible.rename(columns={"gene_id": "NCBI基因ID", "gene_symbol": "基因",
        "rrf_hiphive_cad2022_rank": "两通道原排名", "rrf_hiphive_cad2022_l2g_rank": "三通道原排名",
        "clamped_module": "受约束传播模块", "clamped_minimum_mode_jaccard": "模块最弱扰动一致性",
        "clamped_signal_excess": "相对匹配背景的信号差值", "clamped_empirical_tail_fraction": "经验尾比例_非P值",
        "hiphive_existing_human_exact_match": "HiPhive已有精确人类表型匹配",
        "node_sensitivity_measured": "已有节点敏感性测量"})
    visible.sort_values(["两通道原排名", "三通道原排名"]).to_csv(out / "候选筛选总表.csv", index=False, encoding="utf-8-sig")
    shortlist = screening[screening.screen_group.str.startswith(("A", "B"))].sort_values("rrf_hiphive_cad2022_rank")
    table_csv(shortlist).to_csv(out / "机制优先复核候选.csv", index=False, encoding="utf-8-sig")
    method_counts = {method: {"blocked_same_publication": int(sub.decision.str.startswith("blocked").sum()),
        "pending": int(sub.decision.str.startswith("pending").sum()), "approved": 0}
        for method, sub in audit.groupby("method")}
    write_json(out / "method_audit_summary.json", {"by_method": method_counts,
        "publication_metadata_input_records": len(metadata), "output_method_paper_records": len(audit),
        "removed_publication_records": 0, "unresolved_publication_ids": 0,
        "candidate_genetic_lineage_rows": len(genetic), "candidate_genes_with_l2g_lineage": int(genetic.gene_id.nunique()),
        "all_134_candidates_preserved": len(visible) == 134,
        "independent_validation_records": 0})
    rows = []
    for row in shortlist.itertuples(index=False):
        rows.append(f"| {row.gene_symbol} | {int(row.rrf_hiphive_cad2022_rank)} | {int(row.rrf_hiphive_cad2022_l2g_rank)} | {row.clamped_module} | {'稳定核心' if row.screen_group.startswith('A') else '稳定模块成员'} |")
    readout = long[(long.method == settings["candidate_methods"][0]) & long.significant_single_target_programs.map(lambda x: isinstance(x, (list, np.ndarray)) and len(x) > 0)].gene_symbol.tolist()
    report = f"""# 心血管项目证据审计与候选筛选

本轮已完成两种融合方案各自前 100 名的机制筛选，共 {summary['candidate_union']} 个不同候选。原始排名和模型参数未重新拟合。本轮没有新增通过来源独立性审核的疾病基因验证记录，因此没有可报告的新独立 Recall、AUPRC 或患者精度提升。

## 主要发现

1. 主用 HiPhive+PoPS 前 100 名中，8 个满足稳定核心、模型路径和正背景差值，另 1 个满足稳定模块成员、路径和正背景差值。42 个只有路径与正背景差值，49 个尚未满足该组机制条件。后者不是疾病阴性。
2. 三通道前 100 名中，对应数量为 8、1、33、58。两种方案的 9 个机制优先复核候选相同，排序不同。
3. 主用前 100 名全部有已存模型路径，三通道为 97/100。路径来自受约束传播网络，不是 HiPhive 内部解释或因果证据。
4. 主用前 100 名有 23 个带 HiPhive 已有人类疾病模型的精确查询表型匹配。该字段反映知识来源，不能代表新发现或解释全部得分。
5. 134 个候选中只有 {summary['candidate_union_node_sensitivity_measured']} 个有历史节点敏感性测量。其余未测，不能将模块成员身份当作关键调控贡献。

## 来源独立性按实际通道判断

| 方案 | 已使用同篇论文，阻止再作独立测试 | 队列或预训练来源仍待核对 | 已批准 |
|---|---:|---:|---:|
| HiPhive+PoPS | {method_counts['rrf_hiphive_cad2022']['blocked_same_publication']} | {method_counts['rrf_hiphive_cad2022']['pending']} | 0 |
| HiPhive+PoPS+L2G | {method_counts['rrf_hiphive_cad2022_l2g']['blocked_same_publication']} | {method_counts['rrf_hiphive_cad2022_l2g']['pending']} | 0 |

审计范围为已有的 19 篇待验证 GWAS。三通道的 15 篇同源判断不能直接套到主用两通道。其余论文缺少已证实的队列、训练来源分离，不自动批准。标题或摘要中的队列名称只作重叠线索，未提及不等于样本独立。遗传关联、邻近基因映射也不等于功能因果基因标签。

L2G 的全部 212 项研究均已标注来源角色，其中 61 项存在保留预测记录。134 个候选的 L2G 逐条研究、论文、队列与最高分支持记录另存为 candidate_l2g_source_lineage.parquet。两通道未使用这些 L2G 支持。HiPhive 和 L2G 预训练知识的原始论文来源仍未全部追溯。

## 机制优先复核清单

此清单按已冻结的机制门槛筛出，保持两通道原排名顺序，没有以已暴露的 30 个对照调参。A/B 组表示计算机制支持程度，不是靶点可信度等级。

| 基因 | 两通道原排名 | 三通道原排名 | 模块 | 依据 |
|---|---:|---:|---|---|
{chr(10).join(rows)}

M005 的最弱扰动一致性约 0.608，M008 约 0.668，均仅对应已测试扰动。单 HPO 输入无法评估表型删减。图内通路注释可用于描述模块，不能再次作为独立验证。

## 公开细胞证据

从[内皮细胞 Perturb-seq 原始研究](https://doi.org/10.1038/s41586-024-07022-x)附表 8 与 12 提取了 2,285 个设计靶点和 302 条程序结果。2,162 个靶点唯一映射到当前基因，123 条保留为未解决标识符。18 条多靶点或不明确程序记录不归因于单个基因。原表的 70 个 #N/A 错误单元格保留在来源列，未转成阴性或零。

主用前 100 名中 50 个有该实验的已测记录，5 个有单靶点显著程序读出：{', '.join(readout)}。这表示敲低影响内皮细胞转录程序，不能直接视为 CAD 阳性标签。程序结果按实验范围 FDR<0.05 读取，未重新检验；没有显著读出也不等于没有疾病作用。

从[血管细胞蛋白互作研究](https://doi.org/10.1038/s42003-023-05705-1)附表 8b/8c 保留了 67,107 条检测记录和 3,177 条互作对。可映射的 3,138 对中，36 对已在本项目预测图中，39 对未能完成当前图匹配。图中边相同不证明同篇来源，图中没有边也不证明训练来源独立。主用前 100 名有 9 个内皮细胞互作成员、14 个平滑肌细胞互作成员，两者可重叠。

[2026 年平滑肌细胞轨迹研究](https://doi.org/10.1038/s41467-026-70530-z)全文和附表已保存。附表 16 的 265 条记录是 MVP 衍生 SPrediXcan 遗传背景，不能作为新队列或新 GTEx 验证。本文的鼠实验、体外结果与计算模拟需要逐项区分，本轮未将鼠基因大小写直接转换成人类基因或声称完成跨物种映射。

这两套细胞筛选偏重血管壁及非脂质机制。当前 9 个机制优先复核候选多集中在已有脂质模块，不能因未被上述细胞实验覆盖而淘汰。下一轮应为该模块补充肝细胞或脂质处理的独立测量。

## 与 draft 的对应与缺口

| draft 要求 | 当前状态 | 本轮结论 |
|---|---|---|
| LDL-C、尿酸、hs-CRP 连续表型约束 | 只有疾病定义 HPO，无患者值和已批准校准 | 尚未完成真实临床输入验证 |
| 异质图传播与稳定模块 | 保留受约束传播及 Leiden，RWR 作对照 | 已有稳定模块及背景对照，不代表生物准确率 |
| 关键节点贡献和解释路径 | 本轮补齐候选证据，复用已有路径及 4 个候选的敏感性值 | 需要补测优先候选的节点删除/贡献效应 |
| GWAS、GTEx、跨队列独立验证 | 本轮明确同篇重用和未解决来源 | 独立验证仍为 0，细胞实验仅作补充机制支持 |

## 下一步可直接执行的实验

1. 优先补算这 9 个候选的节点删除或贡献分析，使用完整稳定模块内部的其他节点作为比较，避免单纯按最终融合分数宣布关键节点。现有敏感性只是网络效应，仍须用实验检验。
2. 为主用两通道单独建立可审核的来源隔离测试。先明确训练资源及 CAD2022 的研究构成，再选择可证明分离的功能实验或队列。三通道 L2G 覆盖的论文更多，需要更严格的来源隔离。
3. 如需更换算法，先在被冻结且来源清楚的数据上对照现有受约束传播、RWR 和组织限制传播。只有独立指标与模块稳定性共同改善才考虑替换；当前数据不支持宣称换成复杂模型就会提高精度。

## 交付和复现

候选筛选总表.csv 面向阅读，两个 *_top100_screening.csv 保留原方法的分数、通道贡献和全部筛选字段。Parquet 保存原始来源字段、未解决映射、多靶点标记、全部检测背景和研究级来源审计。未通过独立性审核的证据没有加入预测图或评价真值。

获取过程使用 nature-academic-search 的检索与引文核验流程、nature-downloader 的公开资源获取流程和电子表格读取规则。学术 MCP 与依赖加载工具未提供，使用出版方附件及 Europe PMC；内皮论文 XML 接口失败，已记录失败并使用原出版方附表。没有使用机构登录。检索为限定三项原始研究的补充筛选，不能称为穷尽文献综述。
"""
    (out / "REPORT_zh.md").write_text(report, encoding="utf-8")
    configure_logger().info("stage=review_report_completed candidates=%s method_paper_rows=%s", len(visible), len(audit))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / "configs/cardio_evidence_review.yaml").read_text(encoding="utf-8"))
    if args.prepare:
        prepare(ROOT / settings["raw"], ROOT / settings["processed"], ROOT / settings["output"])
    else:
        finalize(settings)


if __name__ == "__main__":
    main()
