"""Self-contained Chinese HTML/Markdown reports with interpretation boundaries."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import pandas as pd


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "无符合条件的记录。"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(map(str, columns)) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            text = f"{value:.6g}" if isinstance(value, float) else str(value)
            values.append(text.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    folder: Path, manifest: dict[str, Any], ranking: pd.DataFrame, modules: pd.DataFrame,
    contributions: pd.DataFrame, paths: pd.DataFrame, evidence: pd.DataFrame,
    annotations: pd.DataFrame, metrics: dict[str, Any] | None,
    phenotypes: pd.DataFrame, labels: pd.DataFrame, edge_contributions: pd.DataFrame,
) -> None:
    """Render frozen results without claiming ranker fidelity or clinical validity."""
    top = ranking.head(20)[["rank", "gene_id", "gene_symbol", "score", "scored", "mechanism_score",
                            "mechanism_rank", "path_searched", "has_mechanism_path"]]
    module_view = modules[
        ["module_id", "gene_count", "signal_mass", "stability_mean_jaccard", "effective_stability_runs"]
    ].copy()
    contribution_view = contributions[
        ["node_id", "node_type", "trajectory_incoming_flow_sum", "signed_mass_delta", "relative_mass_delta"]
    ].copy()
    names = labels.set_index("node_id").node_name.to_dict()
    contribution_view.insert(1, "node_name", contribution_view.node_id.map(names).fillna(""))
    path_view = paths[["gene_id", "path_rank", "node_ids", "relations", "path_score"]].copy()
    path_view.insert(3, "node_names", path_view.node_ids.map(
        lambda ids: [names.get(identifier) or identifier for identifier in ids],
    ))
    sections = [
        ("查询与运行状态", (
            f"查询：{manifest['query_id']}；疾病：{manifest['disease_id'] or '未指定'}；分折：{manifest['fold']}。\n\n"
            f"疾病名称：{manifest.get('disease_name') or '未提供'}。\n\n"
            f"排序引擎：{manifest['ranking']['engine']}；协议：{manifest['ranking']['protocol']}。\n\n"
            f"HPO 种子持续约束传播；共发现 {len(modules)} 个查询条件化模块。"
            "稳定性为扰动后最佳匹配基因集合的 Jaccard，不是生物学真实性概率。"
        )),
        ("规范化表型输入", phenotypes[["hpo_id", "hpo_name", "weight", "sources"]]),
        ("传播与模块诊断", (
            f"RWR 数值收敛：{manifest['mechanism']['propagation_converged']}；"
            f"最终传播迭代：{manifest['mechanism']['propagation_iterations']}；"
            f"L1 差异：{manifest['mechanism']['final_l1_difference']:.6g}。\n\n"
            f"模块划分固定点已确认：{manifest['mechanism']['partition_fixed_point']}。"
            "若为 False，表示限定轮数内没有确认模块固定点，不能据此声称模块已完全收敛。"
            "模块最多按配置交替迭代；报告的最终模块由最终传播状态再识别。"
        )),
        ("必须保留的解释边界", (
            "HiPhive 使用外部知识库，其高分不能当作严格无泄漏新基因发现结果。"
            "机制分数、节点/边删除贡献及路径来自独立机制引擎，不是 HiPhive 内部解释。"
            "删除贡献衡量其他模块基因信号的变化，不等于生物学因果。"
            "未知基因不是确认阴性，已知标签 AUPRC 只用于不完整标注下的探索性比较。"
            "临床指标仅按单位校验和保存，本版不使用它们打分，没有患者或跨队列临床验收。"
        )),
        ("完整候选排序（展示前20，完整数据见 ranking.parquet）", top),
        ("内生候选模块与扰动稳定性", module_view),
        ("节点贡献（仅对计算过的节点，不是全图全量删除）", contribution_view),
        ("边删除贡献（重新计算机制，不是 HiPhive 分数变化）", edge_contributions),
        ("表型—基因—通路证据路径", path_view),
        ("免疫代谢注释（复用图注释，不是独立验证）", annotations.head(30)),
        ("外部证据", (
            f"独立证据表：{manifest['external_evidence']['independent_table_status']}。\n\n"
            f"GWAS：{manifest['external_evidence']['gwas_status']}。\n\n"
            f"GTEx：{manifest['external_evidence']['gtex_status']}；仅为组织表达背景。"
            "缺少疾病映射时不作 GWAS 验证结论；未证实外部知识库与排序器资源相互独立。"
        )),
        ("外部证据明细（前30）", evidence.head(30)),
    ]
    if metrics is not None:
        rows = []
        for method, values in metrics.items():
            rows.append({
                "method": method, "MRR": values["mrr"], "Recall@10": values["recall_at_10"],
                "Recall@20": values["recall_at_20"], "Hit@10": values["hit_at_10"],
                "Hit@20": values["hit_at_20"], "first_rank": values["best_positive_rank"],
                "known_label_AUPRC": values["auprc"], "candidate_coverage": values["candidate_coverage"],
            })
        sections.append(("冻结后单查询评价（不能代替五折总体成绩）", pd.DataFrame(rows)))
    if manifest.get("module_statistics", {}).get("status") == "descriptive_only":
        enrichment = pd.read_parquet(folder / "module_enrichment.parquet")
        threshold = manifest["module_statistics"]["fdr_threshold"]
        view = enrichment.loc[
            enrichment.q_value.le(threshold) & enrichment.overlap_gene_count.gt(0),
            ["module_id", "resource", "term_id", "term_name", "overlap_gene_count", "p_value", "q_value"],
        ].sort_values(["q_value", "module_id", "term_id"], kind="stable").head(30)
        sections.extend([
            ("机制统计的解释边界", (
                "富集使用候选基因中有对应资源注释的基因作为背景；BH 覆盖每个资源的全部模块×合格条目。"
                "模块本身经网络选择，Reactome 还参与建图，因此富集只作描述，不是选择后校准显著性或独立疾病验证。"
                "度数匹配对照的尾部比例用于诊断 hub/密度偏差，不是因果证据。"
                "成员保留频率见 membership_consensus.parquet，不是生物学真实性概率。"
            )),
            ("描述性功能富集（展示前30，完整检验族保留在 Parquet）", view),
            ("模块度数匹配随机对照", pd.read_parquet(folder / "degree_controls.parquet")),
        ])
    sections.append(("审计与复现", (
        "manifest.json 记录输入校验和、图来源、协议、参数、随机种子和输出校验和。"
        "query_audit.parquet、graph_audit.parquet、ranking_audit.parquet 和 evidence_audit.parquet "
        "保留替换、重复、图外与未映射记录；不静默切换排序算法。"
    )))
    markdown = [f"# Cardio Mechanism System — {manifest['query_id']}"]
    html = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>Cardio Mechanism System</title>",
        "<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;"
        "color:#233247;background:#fafbfc}h1,h2{color:#153a56}table{border-collapse:collapse;font-size:13px;"
        "display:block;overflow:auto}th,td{border:1px solid #cbd5df;padding:6px 10px;text-align:left}"
        "th{background:#e6eef6}p{white-space:pre-wrap}.boundary{background:#fff4d6;padding:16px}</style>",
        f"<h1>Cardio Mechanism System — {escape(manifest['query_id'])}</h1>",
    ]
    for title, content in sections:
        markdown.extend(["", f"## {title}", "", _markdown_table(content) if isinstance(content, pd.DataFrame) else content])
        html.append(f"<h2>{escape(title)}</h2>")
        if isinstance(content, pd.DataFrame):
            html.append(content.to_html(index=False, escape=True, border=0) if not content.empty else "<p>无符合条件的记录。</p>")
        else:
            cls = ' class="boundary"' if title == "必须保留的解释边界" else ""
            html.append(f"<p{cls}>{escape(content)}</p>")
    html.append("</html>")
    (folder / "REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    (folder / "report.html").write_text("\n".join(html), encoding="utf-8")
