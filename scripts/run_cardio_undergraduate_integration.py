"""Evaluate the D2 module interface and a fixed core heuristic on frozen V0 folds."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.undergraduate_integration import (
    AUDIT_COLUMNS, background_diseases, import_modules, paired_family_bootstrap,
    ppi_adjacency, refine_module, specificity, topology,
    validate_fold_receipt,
)

LOGGER = logging.getLogger(__name__)


def run(root: Path, config_path: Path) -> None:
    """Import safely, freeze predictions before labels, and report all comparisons."""
    root, config_path = root.resolve(), config_path.resolve()
    c = json.loads(config_path.read_text(encoding="utf-8"))
    out, proc = root/c["output"], root/c["processed"]
    if (out/"completion_manifest.json").exists():
        verify(root,config_path)
        return
    out.mkdir(parents=True,exist_ok=True); proc.mkdir(parents=True,exist_ok=True)
    inputs = {}

    def pin(path: str | Path) -> Path:
        p = root/path
        inputs[p.relative_to(root).as_posix()] = file_hash(p)
        return p

    def read(path: str | Path) -> pd.DataFrame:
        return pd.read_parquet(pin(path))

    def save(name: str, frame: pd.DataFrame) -> None:
        frame.to_parquet(proc/(name+".parquet"),index=False)

    for item in [config_path,c["plan"],"AGENTS.md", "scripts/run_cardio_undergraduate_integration.py",
            "src/cardio_mechanism_system/undergraduate_integration.py",
            "tests/cardio_system/test_undergraduate_integration.py",*c["protected_defaults"]]:
        pin(item)
    for item in ["code/60_lam_refine.py","code/73_refined_grading.py","code/85_pareto_r1.py",
            "code/101_g3_ks_test.py","docs/INTEGRATION_SPEC.md"]:
        pin(c["source_root"]+"/"+item)
    protected = {p:inputs[p] for p in c["protected_defaults"]}
    folds, modules, members = read(c["folds"]),read(c["modules"]),read(c["members"])
    modules.disease_id = modules.disease_id.astype(str)
    members.gene_id = members.gene_id.astype(str)
    phenotypes = read(c["phenotypes"])
    terms = phenotypes.groupby("disease_id").hpo_id.apply(set).to_dict()
    family = dict(zip(folds.disease_id.astype(str),folds.disease_family_id.astype(str)))
    genes = set(read(c["candidate_catalog"]).gene_id.astype(str))
    adjacency,ppi_audit = ppi_adjacency(read(c["ppi"]))
    save("ppi_audit",ppi_audit)
    with zipfile.ZipFile(pin(c["archive"])) as archive:
        source = pd.read_parquet(BytesIO(archive.read("outputs_data/module_table/module_table.parquet")))
    registry, imported, issues, counts = import_modules(source,folds,genes,
        source="Zephyrantika/cvd_v1_d2@"+c["source_commit"]+";release=v2.11")
    save("external_module_registry",registry); save("external_module_members",imported); save("import_audit",issues)
    write_json(out/"import_counts.json",counts)
    imported_sets = imported.groupby("disease_id").gene_id.apply(set).to_dict()
    # Record the analysis contract before generating or inspecting comparative outcomes.
    write_json(out/"protocol_frozen.json",dict(config=c,initial_inputs=inputs.copy(),
        protected_defaults=protected,source_module_rows=len(source),
        import_fold_agreement=int(registry.fold_agrees.sum()),
        exact_upstream_pipeline=False,labels_opened=False))

    predictions, moves, backgrounds, audit = [],[],[],[]
    universes: dict[str,set[str]] = {}
    parameters = c["refinement"]
    for fold in sorted(folds.fold.unique()):
        prefix = f"data/folds/fold_{fold}"
        leakage = json.loads(pin(prefix+"/leakage_report.json").read_text(encoding="utf-8"))
        pin(f"data/graphs/fold_{fold}/transition_matrix.npz")
        pin(f"data/graphs/fold_{fold}/node_map.parquet")
        ranks = read(f"outputs/rankings/fold_{fold}/rwr/rankings.parquet")
        qc = json.loads(pin(f"outputs/rankings/fold_{fold}/rwr/rwr_qc.json").read_text(encoding="utf-8"))
        validate_fold_receipt(qc,leakage)
        test_ids = sorted(pin(prefix+"/test_diseases.txt").read_text(encoding="utf-8").split())
        if set(ranks.disease_id) != set(test_ids) or ranks.duplicated(["disease_id","gene_id"]).any():
            raise ValueError("Rankings must contain exactly this fold's test queries without duplicates")
        if set(test_ids) != set(folds.loc[folds.fold.eq(fold),"disease_id"]):
            raise ValueError("Fold membership mismatch")
        genes_fold = sorted(set(ranks.gene_id.astype(str)),key=int)
        matrix = ranks.pivot(index="disease_id",columns="gene_id",values="raw_rwr_score").reindex(index=test_ids,columns=genes_fold).to_numpy(float)
        if not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("A complete finite per-fold score matrix is required")
        percentiles = rankdata(matrix,axis=1,method="average")/len(genes_fold)
        position = {g:i for i,g in enumerate(genes_fold)}
        disease_index = {d:i for i,d in enumerate(test_ids)}
        ic_frame = read(prefix+"/train_hpo_ic.parquet")
        ic = dict(zip(ic_frame.hpo_id.astype(str),ic_frame.ic.astype(float)))
        background = background_diseases(test_ids,family,terms,ic,count=parameters["backgrounds"])
        best = modules.loc[modules.fold.eq(fold)].sort_values(
            ["disease_id","module_size","module_id"],ascending=[True,False,True]).drop_duplicates("disease_id")
        module_lookup = dict(zip(best.disease_id,best.module_id))
        member_groups = {k:g for k,g in members.loc[members.fold.eq(fold)].groupby("module_id")}
        for disease in test_ids:
            universes[disease] = set(genes_fold)
            if disease not in module_lookup:
                audit.append(dict(disease_id=disease,original_id="",reason="no_baseline_module",detail="")); continue
            own = percentiles[disease_index[disease]]
            back = percentiles[[disease_index[d] for d in background[disease]]]
            backgrounds.extend(dict(disease_id=disease,background_disease_id=d,
                target_family=family[disease],background_family=family[d],fold=int(fold)) for d in background[disease])
            rows = member_groups[module_lookup[disease]]
            original = set(rows.gene_id)
            for g in sorted(original-set(genes_fold),key=int):
                audit.append(dict(disease_id=disease,original_id=g,reason="baseline_member_outside_fold_universe",detail=""))
            full = original & set(genes_fold)
            if len(full) < 5:
                audit.append(dict(disease_id=disease,original_id="",reason="fewer_than_five_baseline_members",detail=str(len(full)))); continue
            initial = set(sorted(full,key=lambda g:(-own[position[g]],int(g)))[:parameters["size"]])
            frequency = dict(zip(rows.gene_id,rows.consensus_frequency.astype(float)))
            refined, trace = refine_module(initial,own,back,genes_fold,frequency,adjacency,
                top_k=parameters["top_k"],steps=parameters["steps"],lam=parameters["lambda"],mu=parameters["mu"])
            moves.extend(dict(disease_id=disease,fold=int(fold),**r) for r in trace)
            variants = {"baseline_full":full,"baseline_top25":initial,"D2_fixed_refinement":refined}
            if disease in imported_sets:
                external = imported_sets[disease]
                for g in sorted(external-set(genes_fold),key=int):
                    audit.append(dict(disease_id=disease,original_id=g,reason="external_member_outside_fold_universe",detail=""))
                variants["external_historical_only"] = external & set(genes_fold)
            for variant,selected in variants.items():
                predictions.append(dict(disease_id=disease,fold=int(fold),disease_family_id=family[disease],
                    variant=variant,gene_ids=sorted(selected,key=int),**topology(selected,adjacency),
                    z_spec=specificity(own,back,[position[g] for g in sorted(selected,key=int)]) if len(selected)>=5 else None,
                    mean_consensus_frequency=float(np.mean([frequency.get(g,0.) for g in sorted(selected,key=int)])) if selected else 0.,
                    new_significance_validated=False))
        LOGGER.info("event=fold_refinement_complete fold=%s diseases=%d genes=%d",fold,len(test_ids),len(genes_fold))
    save("predictions",pd.DataFrame(predictions)); save("swaps",pd.DataFrame(moves)); save("backgrounds",pd.DataFrame(backgrounds))
    save("prediction_audit",pd.DataFrame(audit,columns=AUDIT_COLUMNS))
    write_json(out/"prediction_freeze.json",dict(inputs=inputs.copy(),labels_opened=False,
        predictions_sha256=file_hash(proc/"predictions.parquet"),backgrounds_sha256=file_hash(proc/"backgrounds.parquet")))

    labels = read(c["labels"])
    label_audit, label_sets = [],{}
    seen = set()
    for row in labels.itertuples(index=False):
        d,g = str(row.disease_id),str(row.gene_id)
        reason = ("duplicate_label" if (d,g) in seen else "label_outside_local_cohort" if d not in universes
            else "label_outside_fold_universe" if g not in universes[d] else "")
        seen.add((d,g))
        if reason:
            label_audit.append(dict(disease_id=d,original_id=g,reason=reason,detail=""))
        else:
            label_sets.setdefault(d,set()).add(g)
    save("label_audit",pd.DataFrame(label_audit,columns=AUDIT_COLUMNS))
    evidence = []
    for row in predictions:
        known = label_sets.get(row["disease_id"],set())
        hits = set(row["gene_ids"]) & known
        evidence.append(dict(**row,known_count=len(known),known_hits=len(hits),
            hit_gene_ids=sorted(hits,key=int),recall=len(hits)/len(known) if known else None,
            known_member_fraction=len(hits)/row["gene_count"] if row["gene_count"] else 0.))
    metrics = pd.DataFrame(evidence); save("module_metrics",metrics)
    summaries = []
    for variant,group in metrics.groupby("variant",sort=True):
        eligible = group.loc[group.known_count.gt(0)]
        summaries.append(dict(variant=variant,diseases=len(group),evaluable_diseases=len(eligible),
            known_pairs=int(eligible.known_count.sum()),hit_pairs=int(eligible.known_hits.sum()),
            diseases_with_hit=int(eligible.known_hits.gt(0).sum()),macro_recall=float(eligible.recall.mean()),
            mean_known_member_fraction=float(eligible.known_member_fraction.mean()),
            mean_size=float(group.gene_count.mean()),median_size=float(group.gene_count.median()),
            mean_density=float(group.density.mean()),median_density=float(group.density.median()),
            mean_hub=float(group.hub.mean()),median_hub=float(group.hub.median()),
            connected_modules=int(group.connected.sum()),median_z_spec=float(group.z_spec.median())))
    summary = pd.DataFrame(summaries); save("summary",summary)
    summary.to_csv(out/"summary.csv",index=False,encoding="utf-8-sig")
    comparisons = []
    refined = metrics.loc[metrics.variant.eq("D2_fixed_refinement") & metrics.known_count.gt(0)]
    for reference in ["baseline_top25","baseline_full"]:
        base = metrics.loc[metrics.variant.eq(reference),["disease_id","recall"]]
        paired = refined[["disease_id","disease_family_id","recall"]].merge(base,on="disease_id",validate="one_to_one",suffixes=("_new","_old"))
        paired["delta"] = paired.recall_new-paired.recall_old
        comparisons.append(dict(reference=reference,**paired_family_bootstrap(paired,seed=c["seed"],draws=c["bootstrap_draws"])))
    save("paired_recall",pd.DataFrame(comparisons))
    write_json(out/"transformation_counts.json",dict(import_counts=counts,
        ppi_input_rows=len(pd.read_parquet(root/c["ppi"])),ppi_output_undirected_edges=sum(map(len,adjacency.values()))//2,
        ppi_removed_records=len(ppi_audit),ppi_unresolved_records=int(ppi_audit.reason.eq("malformed_edge").sum()),
        prediction_input_diseases=len(folds),prediction_output_diseases=len({r["disease_id"] for r in predictions}),
        prediction_removed_diseases=len(folds)-len({r["disease_id"] for r in predictions}),
        prediction_audit_rows=len(audit),prediction_unresolved_records=sum("outside" in r["reason"] for r in audit),
        labels_input_rows=len(labels),labels_output_pairs=sum(map(len,label_sets.values())),
        labels_removed_rows=len(label_audit),labels_unresolved_records=sum("outside" in r["reason"] for r in label_audit)))
    decision = dict(default_changed=False,ranking_scores_changed=False,full_author_reproduction=False,
        author_grades_validated=False,new_independent_functional_validation=False,
        portable_core_refinement_completed=True,import_fold_disagreements=int((~registry.fold_agrees).sum()),
        paired_recall=comparisons,reported_metrics=summary.to_dict("records"))
    write_json(out/"decision.json",decision)
    lines = ["# 本科生方向二接入：本地结果", "", "日期：2026-11-28。完整背景与口径见 docs/cardio_undergraduate_integration_protocol_20261128.md。", "",
        "已完成模块表接入，并在本项目历史五折上重新运行固定参数核心精修；不是完整 Pareto/评级流水线复现。", "",
        f"导入 {len(registry)} 个共同疾病；{int((~registry.fold_agrees).sum())} 个折号不同。外部模块仅为历史旁证。", "",
        "## 本地结果（相同已知标签；探索性知识恢复）", "",
        "| 方法 | 疾病数/有标签 | 平均基因数 | 已知基因命中/标签对 | 命中疾病数 | 宏 Recall | 平均密度 | 平均 hub | 连通模块数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"| {r['variant']} | {r['diseases']}/{r['evaluable_diseases']} | {r['mean_size']:.2f} | {r['hit_pairs']}/{r['known_pairs']} | {r['diseases_with_hit']} | {r['macro_recall']:.6f} | {r['mean_density']:.4f} | {r['mean_hub']:.4f} | {r['connected_modules']} |")
    lines += ["", "完整指标、逐疾病命中与成员：summary.csv、data/processed/cardio_undergraduate_integration/undergraduate_20261128_v1/module_metrics.parquet。", "",
        "## 家族整簇 bootstrap 的宏 Recall 差值", ""]
    for r in comparisons:
        lines.append(f"- 固定精修 − {r['reference']}：{r['delta']:.6f}，95% CI [{r['ci_low']:.6f}, {r['ci_high']:.6f}]；{r['families']} 个家族。")
    lines += ["", "## 应如何使用", "", "该组件接在排序之后；本轮没有修改 HiPhive 排序或 C0，所以不会提高主排序 MRR/Hit/Recall。", "",
        "z 是搜索目标，提升 z 本身不是独立生物学收益。结构密度、已知基因恢复和稳定性需要分别评价；本轮没有新增显著机制模块。", "",
        "本轮疾病知识恢复与 LDL/CRP 功能筛选不是同一终点，不把历史疾病模块强配给四个新表型查询。后续迁移需要 C0 背景分数矩阵、独立扰动和选择校正零模型。", "",
        "作者 A 级/固定模块 p 值不等价于本系统选择校正后的 q 值；保留原字段作来源信息，不自动授予机制可靠性。", ""]
    (out/"report_zh.md").write_text("\n".join(lines),encoding="utf-8")
    for path,digest in protected.items():
        if file_hash(root/path) != digest:
            raise ValueError("Protected default changed")
    outputs = {p.relative_to(root).as_posix():file_hash(p) for parent in (out,proc)
        for p in parent.rglob("*") if p.is_file() and p.name != "completion_manifest.json"}
    write_json(out/"completion_manifest.json",dict(status="complete",inputs=inputs,outputs=outputs,
        protected_defaults=protected,default_changed=False))
    verify(root,config_path)


def verify(root: Path, config_path: Path) -> None:
    """Verify immutable inputs, predictions, outputs and the default interface."""
    c = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads((root/c["output"]/"completion_manifest.json").read_text(encoding="utf-8"))
    for category in ["inputs","outputs","protected_defaults"]:
        for relative,digest in manifest[category].items():
            if file_hash(root/relative) != digest:
                raise ValueError("Hash mismatch: "+relative)
    freeze = json.loads((root/c["output"]/"prediction_freeze.json").read_text(encoding="utf-8"))
    if freeze["labels_opened"] or c["labels"] in freeze["inputs"]:
        raise ValueError("Labels were accessed before prediction freeze")
    if file_hash(root/c["processed"]/"predictions.parquet") != freeze["predictions_sha256"]:
        raise ValueError("Predictions changed after evaluation")
    LOGGER.info("event=undergraduate_integration_verified status=complete default_changed=false")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/cardio_undergraduate_integration.json")
    parser.add_argument("--stage",choices=["run","verify"],default="run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT/args.config
    (run if args.stage == "run" else verify)(ROOT,config)


if __name__ == "__main__":
    main()
