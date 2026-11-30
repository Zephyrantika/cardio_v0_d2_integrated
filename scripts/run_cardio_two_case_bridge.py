"""Reconcile two previously exposed candidates without changing the model."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from cardio_mechanism_system.io import file_hash, write_json

LOGGER = logging.getLogger(__name__)
CONFIG = ROOT / "configs/cardio_two_case_bridge.json"


def unique(frame: pd.DataFrame, column: str, value: str) -> pd.Series:
    """Require one frozen candidate, never infer a missing entry."""
    selected = frame.loc[frame[column].eq(value)]
    if len(selected) != 1:
        raise ValueError(f"Expected one {value} in {column}: {len(selected)}")
    return selected.iloc[0]


def checked_sources(root: Path, settings: dict[str, Any]) -> dict[str, str]:
    """Compare selected inputs with sealed parents using portable relative paths."""
    sealed: dict[str, str] = {}
    for relative in settings["parents"]:
        path = root / relative
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["status"] != "complete":
            raise ValueError(f"Parent not complete: {relative}")
        sealed[relative] = file_hash(path)
        for original, digest in manifest["outputs"].items():
            normalized = original.replace("\\", "/")
            offset = normalized.find("/data/processed/")
            if offset >= 0:
                key = normalized[offset + 1:]
                if key in sealed and sealed[key] != digest:
                    raise ValueError(f"Conflicting parent hashes: {key}")
                sealed[key] = digest
    result: dict[str, str] = {}
    for relative in settings["inputs"].values():
        if relative not in sealed or file_hash(root / relative) != sealed[relative]:
            raise ValueError(f"Frozen source missing or changed: {relative}")
        result[relative] = sealed[relative]
    for relative in settings["parents"]:
        result[relative] = sealed[relative]
    return result


def reconcile(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Separate original gates, genetics, RNA, and measured uptake by source."""
    dhcr = unique(frames["dhcr24_card"], "target", "DHCR24")
    hmg = unique(frames["hmgcr_card"], "target", "HMGCR")
    if (str(dhcr.gene_id), str(hmg.gene_id)) != ("1718", "3156"):
        raise ValueError("Candidate identities changed")
    guards = {
        "DHCR24": (dhcr.original_module_phenotype_gate, dhcr.selection_guard_pass,
                    dhcr.independent_validation, dhcr.complete_mechanism_evidence),
        "HMGCR": (hmg.original_phenotype_gate_any_pass, hmg.selection_guard_any_pass,
                   hmg.specificity_independent_validation, hmg.new_complete_mechanism),
    }
    if any(pd.isna(flag) or bool(flag) for flags in guards.values() for flag in flags):
        raise ValueError("Frozen approval/gate missing or unexpectedly passed")
    programs = frames["dhcr24_programs"].loc[
        frames["dhcr24_programs"].target.eq("DHCR24")
    ].copy().sort_values("pathway_id").reset_index(drop=True)
    if len(programs) != 4 or programs.pathway_id.nunique() != 4 or not programs.evaluable.all():
        raise ValueError("Four evaluable frozen programs required")
    if programs.independent_replication.fillna(True).any() or programs.statistically_significant.notna().any():
        raise ValueError("Unexpected program significance/replication")
    effect = frames["dhcr24_effects"]
    own = effect.loc[effect.gene_id.astype(str).eq("1718") & effect.perturbed_target.eq("DHCR24")]
    wells = frames["dhcr24_samples"]
    wells = wells.loc[wells.target.eq("DHCR24") & wells.primary_analysis]
    if len(own) != 1 or len(wells) != 3 or not wells.cell_line.eq("HepG2").all():
        raise ValueError("Direct-perturbation design differs")
    uptake_rows = []
    for target, name, gene_id in (("DHCR24", "dhcr24_uptake", "1718"),
                                  ("HMGCR", "hmgcr_uptake", "3156")):
        source = frames[name]
        selected = source.loc[source.gene_id.astype(str).eq(gene_id)]
        if name == "hmgcr_uptake":
            selected = selected.loc[selected.symbol.eq("HMGCR") & selected["query"].eq("lipid")]
        independence = (selected.independence_established if name == "dhcr24_uptake"
                        else selected.independent_validation)
        if selected.empty or independence.isna().any() or independence.any():
            raise ValueError(f"Missing or approved uptake evidence: {target}")
        for row in selected.itertuples(index=False):
            uptake_rows.append({"target": target, "gene_id": gene_id,
                                "study_id": row.study_id, "pmid": str(row.pmid),
                                "source_row": row.source_row, "cell_context": row.cell_context,
                                "perturbation": row.perturbation, "condition": row.condition,
                                "effect": row.effect, "effect_scale": row.effect_scale,
                                "binary_defined": row.binary_defined,
                                "detection_status": row.detection_status,
                                "independent_validation": False})
    uptake = pd.DataFrame(uptake_rows).sort_values(
        ["target", "study_id", "condition"], kind="stable",
    ).reset_index(drop=True)
    dhcr_uptake = uptake.loc[uptake.target.eq("DHCR24")]
    hmg_uptake = uptake.loc[uptake.target.eq("HMGCR")]
    if dhcr_uptake.binary_defined.eq(True).sum() == 0 or dhcr_uptake.detection_status.isin(
        ["increase", "decrease"]
    ).any():
        raise ValueError("DHCR24 measured outcomes changed")
    hmg_hits = set(hmg_uptake.loc[hmg_uptake.detection_status.eq("increase"), "study_id"])
    if hmg_hits != {"Goedeke2021"} or int(hmg.core_uptake_binary_hit_study_count) != 1:
        raise ValueError("HMGCR detected study differs")
    if pd.isna(hmg.LDL_L2G_if_record_available):
        raise ValueError("HMGCR lipid genetics absent")
    steps = pd.DataFrame([
        ("DHCR24", "lipid_phenotype", "original_gate_failed", "dhcr24_card"),
        ("DHCR24", "genetics", "no_matching_record_not_a_negative", "dhcr24_card"),
        ("DHCR24", "direct_RNA", "four_descriptive_programs_three_culture_wells", "dhcr24_programs"),
        ("DHCR24", "LDL_uptake", "measured_not_detected_or_continuous_only", "dhcr24_uptake"),
        ("HMGCR", "lipid_phenotype", "original_gate_failed", "hmgcr_card"),
        ("HMGCR", "genetics", "lipid_L2G_no_effect_direction", "hmgcr_card"),
        ("HMGCR", "direct_RNA", "no_matching_complete_direct_matrix_in_this_review", "hmgcr_card"),
        ("HMGCR", "LDL_uptake", "one_RNAi_study_detected_other_conditions_retained", "hmgcr_uptake"),
    ], columns=["target", "stage", "status", "source"])
    steps["independent_validation"] = False
    steps["complete_mechanism"] = False
    summary = {
        "status": "postfreeze_exploratory_bridge_not_validation",
        "counts": {
            name: {"input_count": len(frame),
                   "output_count": {"dhcr24_card": 1, "dhcr24_programs": len(programs),
                                    "dhcr24_effects": 1, "dhcr24_samples": len(wells),
                                    "dhcr24_uptake": len(dhcr_uptake), "hmgcr_card": 1,
                                    "hmgcr_uptake": len(hmg_uptake)}[name],
                   "removed_count": len(frame) - {"dhcr24_card": 1, "dhcr24_programs": len(programs),
                                                   "dhcr24_effects": 1, "dhcr24_samples": len(wells),
                                                   "dhcr24_uptake": len(dhcr_uptake), "hmgcr_card": 1,
                                                   "hmgcr_uptake": len(hmg_uptake)}[name],
                   "unresolved_identifiers": 0} for name, frame in frames.items()
        },
        "dhcr24": {"direct_wells": len(wells), "own_gene_delta_log2": float(own.iloc[0].delta_log2),
                     "programs": len(programs), "uptake_conditions": len(dhcr_uptake),
                     "uptake_studies": int(dhcr_uptake.study_id.nunique())},
        "hmgcr": {"lipid_l2g": float(hmg.LDL_L2G_if_record_available),
                    "uptake_conditions": len(hmg_uptake), "uptake_studies": int(hmg_uptake.study_id.nunique()),
                    "detected_studies": sorted(hmg_hits)},
        "new_independent_validations": 0, "new_complete_mechanisms": 0,
        "ranking_or_graph_modified": False,
    }
    return {"case_steps": steps, "program_rows": programs, "uptake_rows": uptake}, summary


def report(tables: dict[str, pd.DataFrame], summary: dict[str, Any]) -> str:
    lines = ["# 双案例分段证据链（事后对照）", "",
             "DHCR24展示直接敲除后的完整表达程序；HMGCR用于脂质遗传和摄取校准。",
             "它们不是同一个实验，不能拼成已验证的完整机制。原排名、图和表型门槛未变。", "",
             "| 候选 | 原表型门槛 | 匹配遗传 | 直接完整表达 | LDL摄取 |", "|---|---|---|---|---|"]
    lines.extend([
        f"| DHCR24 | 未通过 | 冻结事实中无匹配记录，非阴性 | HepG2 3孔，4程序；"
        f"自身log2变化 {summary['dhcr24']['own_gene_delta_log2']:+.4f} | "
        f"{summary['dhcr24']['uptake_conditions']}条件/"
        f"{summary['dhcr24']['uptake_studies']}研究，未检出或仅连续分数 |",
        f"| HMGCR | 未通过 | 脂质L2G {summary['hmgcr']['lipid_l2g']:.4f}，无效应方向 | "
        f"本对照无同条件完整直接矩阵 | {summary['hmgcr']['uptake_conditions']}条件/"
        f"{summary['hmgcr']['uptake_studies']}研究，仅Goedeke2021 HuH7 RNAi检出增加 |",
        "", "## DHCR24：四个预定程序", "",
        "| Reactome程序 | 测到/请求 | 平均log2变化 | 逐组去1孔范围 | 方向一致 |",
        "|---|---:|---:|---:|---|",
    ])
    for row in tables["program_rows"].itertuples(index=False):
        lines.append(f"| {row.pathway_id} {row.pathway_name} | {row.measured_genes}/{row.requested_genes} | "
                     f"{row.delta_log2:+.4f} | {row.drop_one_each_min:+.4f} 至 "
                     f"{row.drop_one_each_max:+.4f} | {'是' if row.same_direction_all_9 else '否'} |")
    lines.extend(["", "程序平均表达不是通路活性或摄取效应；去孔范围不是置信区间，培养孔不是独立克隆。",
                  "", "## HMGCR：逐研究的摄取记录", "",
                  "| 研究 | 条件数 | 检出 | 未检出 | 连续/未测 |", "|---|---:|---:|---:|---:|"])
    for study, group in tables["uptake_rows"].loc[
        tables["uptake_rows"].target.eq("HMGCR")
    ].groupby("study_id", sort=True):
        hits = group.detection_status.isin(["increase", "decrease"]).sum()
        no_hits = group.detection_status.eq("measured_not_detected").sum()
        lines.append(f"| {study} | {len(group)} | {hits} | {no_hits} | {len(group)-hits-no_hits} |")
    lines.extend(["", "同研究不同条件不算独立验证；全部条件和原始行号保存在uptake_rows.parquet。",
                  "L2G仅是优先级，不提供方向；RNA和摄取跨细胞系或条件，不能推断因果中介。",
                  "两者的原表型和选择门槛均未通过；新增独立验证0，完整机制0。",
                  "", "下一步需同目标、同细胞背景且同条件的直接表达与功能终点，以及未暴露的独立研究。", ""])
    return "\n".join(lines)


def execute(root: Path, settings: dict[str, Any], *, verify: bool) -> dict[str, Any]:
    run_id = str(settings["run_id"])
    if settings.get("schema_version") != 1 or not re.fullmatch(r"[A-Za-z0-9_]+", run_id):
        raise ValueError("Invalid run configuration")
    output = root / "outputs/cardio_two_case_bridge" / run_id
    processed = root / "data/processed/cardio_two_case_bridge" / run_id
    inputs = checked_sources(root, settings)
    for relative in ("configs/cardio_two_case_bridge.json", "scripts/run_cardio_two_case_bridge.py"):
        inputs[relative] = file_hash(root / relative)
    inputs = dict(sorted(inputs.items()))
    frames = {name: pd.read_parquet(root / path) for name, path in settings["inputs"].items()}
    tables, summary = reconcile(frames)
    text = report(tables, summary)
    if verify:
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["inputs"] != inputs or manifest["status"] != "exploratory_not_validation":
            raise ValueError("Frozen sources, code or protocol drifted")
        for name, table in tables.items():
            path = processed / f"{name}.parquet"
            relative = path.relative_to(root).as_posix()
            if file_hash(path) != manifest["artifacts"][relative]:
                raise ValueError(f"Saved artifact modified: {relative}")
            pd.testing.assert_frame_equal(table, pd.read_parquet(path))
        for name, expected in (("summary.json", summary), ("report_zh.md", text)):
            path = output / name
            if file_hash(path) != manifest["artifacts"][path.relative_to(root).as_posix()]:
                raise ValueError(f"Saved artifact modified: {name}")
            actual = (json.loads(path.read_text(encoding="utf-8")) if name.endswith("json")
                      else path.read_text(encoding="utf-8"))
            if actual != expected:
                raise ValueError(f"Recomputed artifact differs: {name}")
        return {"status": "verified", "artifacts_checked": len(manifest["artifacts"]), **summary}
    if output.exists() or processed.exists():
        raise FileExistsError("Run exists; use --verify or a different run ID")
    output.mkdir(parents=True)
    processed.mkdir(parents=True)
    artifacts = {}
    for name, table in tables.items():
        path = processed / f"{name}.parquet"
        table.to_parquet(path, index=False)
        artifacts[path.relative_to(root).as_posix()] = file_hash(path)
    write_json(output / "summary.json", summary)
    (output / "report_zh.md").write_text(text, encoding="utf-8")
    for name in ("summary.json", "report_zh.md"):
        path = output / name
        artifacts[path.relative_to(root).as_posix()] = file_hash(path)
    write_json(output / "manifest.json", {"status": "exploratory_not_validation",
                                          "inputs": inputs, "artifacts": artifacts})
    return execute(root, settings, verify=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    LOGGER.info("%s", json.dumps(execute(args.data_root.resolve(), settings, verify=args.verify),
                                sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
