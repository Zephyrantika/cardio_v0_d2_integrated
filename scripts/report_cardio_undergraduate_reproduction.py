"""Verify completed author folds and compare recomputed module outcomes."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import logging
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.undergraduate_integration import ppi_adjacency,topology

LOGGER = logging.getLogger(__name__)


def report(root: Path, c: dict) -> None:
    """Seal complete stages before inspecting known disease–gene labels."""
    out,proc,work = root/c["output"],root/c["processed"],root/c["workspace"]
    if (out/"completion_manifest.json").exists():
        manifest = json.loads((out/"completion_manifest.json").read_text(encoding="utf-8"))
        for kind in ["inputs","outputs"]:
            for p,h in manifest[kind].items():
                if file_hash(root/p) != h: raise ValueError("Hash mismatch: "+p)
        LOGGER.info("event=author_reproduction_verified status=complete")
        return
    frozen = json.loads((out/"inputs_frozen.json").read_text(encoding="utf-8"))
    inputs = frozen["inputs"]
    amendments = {}
    for p,h in list(inputs.items()):
        current = file_hash(root/p)
        if current == h:
            continue
        amendment_path = out/"runner_amendment.json"
        if p != "scripts/run_cardio_undergraduate_reproduction.py" or not amendment_path.exists():
            raise ValueError("Frozen input mismatch: "+p)
        amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
        if (amendment["original_sha256"] != h or amendment["current_sha256"] != current
                or file_hash(root/amendment["original_snapshot"]) != h):
            raise ValueError("Reproduction runner amendment failed verification")
        inputs[p] = current
        inputs[amendment["original_snapshot"]] = h
        for version in amendment.get("intermediate_versions",[]):
            if file_hash(root/version["snapshot"]) != version["sha256"]:
                raise ValueError("Intermediate runner snapshot differs")
            inputs[version["snapshot"]] = version["sha256"]
        amendments[p] = amendment
    score_receipt = root/(c["output"]+"_acceptance")/"recomputed_score_verification.json"
    if not score_receipt.exists():
        raise ValueError("Run verify_cardio_undergraduate_reproduction_inputs.py before sealing")
    verified_scores = json.loads(score_receipt.read_text(encoding="utf-8"))
    if (not verified_scores["all_scores_match_float32"] or not verified_scores["all_ranks_identical"]
            or verified_scores["total_queries"] != 452):
        raise ValueError("Author score input verification did not match all original queries")
    inputs[score_receipt.relative_to(root).as_posix()] = file_hash(score_receipt)
    baseline_receipt = root/(c["output"]+"_acceptance")/"recomputed_baseline_verification.json"
    baseline_verified = json.loads(baseline_receipt.read_text(encoding="utf-8"))
    if baseline_verified["v0_identical"] != 452 or baseline_verified["modules_doc_identical"] != 452:
        raise ValueError("Author Leiden baseline did not reproduce all 452 disease module sets")
    inputs[baseline_receipt.relative_to(root).as_posix()] = file_hash(baseline_receipt)
    for relative in [c["release_v2"],"scripts/verify_cardio_undergraduate_reproduction_inputs.py",
            "scripts/workers/fetch_undergraduate_reproduction_assets.py",
            "src/cardio_mechanism_system/undergraduate_integration.py",
            "docs/cardio_undergraduate_reproduction_usage_20261128.md"]:
        inputs[relative] = file_hash(root/relative)
    for fold in c["folds"]:
        if not (out/f"stages/fold_{fold}_complete.json").exists():
            raise ValueError(f"Fold {fold} has not completed all stages")
    # Verify executed copies as well as the pinned original source files.
    runtime_inputs = {}
    for source in (root/c["raw"]/"runtime_v1").rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(root/c["raw"]/"runtime_v1")
        if relative.as_posix() == "direction2/configs/paths.yaml":
            continue
        relative = Path("phenotype-network-v0",*relative.parts[1:]) if relative.parts[0] == "v0" else relative
        target = work/relative
        if file_hash(target) != file_hash(source):
            raise ValueError("Executed runtime differs from original: "+str(relative))
        runtime_inputs[target.relative_to(root).as_posix()] = file_hash(target)
    for stage in (out/"stages").glob("fold_*.json"):
        receipt = json.loads(stage.read_text(encoding="utf-8"))
        if "script" not in receipt:
            continue
        target = work/"direction2/scripts"/receipt["script"]
        source = root/c["source_root"]/"code"/receipt["script"]
        if not source.exists():
            source = root/c["raw"]/"runtime_v1/direction2/scripts"/receipt["script"]
        if file_hash(source) != file_hash(target):
            raise ValueError("Executed mainline script differs from source: "+str(target))
        runtime_inputs[target.relative_to(root).as_posix()] = file_hash(target)
    inputs.update(runtime_inputs)
    write_json(out/"runtime_verification.json",dict(verified_files=len(runtime_inputs),
        scientific_source_modified=False,python=sys.version,platform=platform.platform(),amendments=amendments))
    convergence = []
    convergence_counts = []
    for fold in c["folds"]:
        receipt = json.loads((out/f"stages/fold_{fold}_complete.json").read_text(encoding="utf-8"))
        counts = receipt["cache_counts"]
        convergence_counts.append(dict(fold=fold,unique_nonconverged_calls=counts["convergence_failures"],
            total_rwr_calls=counts["rwr_calls"],cache_hits=counts["rwr_cache_hits"]))
        convergence.extend(dict(fold=fold,**row) for row in counts.get("convergence_audit",[]))
    write_json(out/"author_convergence_audit.json",dict(folds=convergence_counts,calls=convergence,
        author_iteration_cap_preserved=True,nonconverged_scores_promoted_as_converged=False))
    for name in ["tests.json","environment.json","input_manifest_crosscheck.json"]:
        path = root/(c["output"]+"_acceptance")/name
        inputs[path.relative_to(root).as_posix()] = file_hash(path)
    author = work/"direction2/outputs"
    v0 = work/"phenotype-network-v0"
    # Freeze every scientific output before opening evaluation labels.
    prediction_hashes = {p.relative_to(root).as_posix():file_hash(p)
        for p in author.rglob("*") if p.is_file() and p.suffix in {".parquet",".npz",".json"}}
    write_json(out/"evaluation_prediction_freeze.json",dict(predictions=prediction_hashes,
        disease_gene_evaluation_labels_opened=False,author_label_count_tiers_used=True))
    proc.mkdir(parents=True,exist_ok=True)
    per_fold,graded_rows,quality,cf,cores,seeds = [],[],[],[],[],[]
    all_folds = pd.read_parquet(v0/"data/folds/disease_fold_assignments.parquet")
    labels = pd.read_parquet(v0/"data/processed/cardiovascular_disease_genes.parquet")
    labels.gene_id = labels.gene_id.astype(str)
    label_sets = labels.groupby("disease_id").gene_id.apply(set).to_dict()
    edges = pd.read_parquet(v0/"data/processed/string_gene_edges_700.parquet",columns=["gene_a","gene_b","weight"])
    adjacency,edge_audit = ppi_adjacency(edges)
    edge_audit.to_parquet(proc/"ppi_audit.parquet",index=False)
    audits = []
    with zipfile.ZipFile(root/c["release_v2"]) as archive:
        reference = pd.read_parquet(BytesIO(archive.read("outputs_data/module_table/module_table.parquet")))
    reference.to_parquet(proc/"published_reference.parquet",index=False)
    overlaps,consensus_checks,candidate_counts = [],[],[]
    foundation = json.loads((root/c["raw"]/"foundation_receipt.json").read_text(encoding="utf-8"))
    for fold in c["folds"]:
        original_name = next(r["name"] for r in foundation["entries"]
            if r["name"].endswith(f"/consensus/fold_{fold}/consensus_members.parquet"))
        original = pd.read_parquet(root/c["raw"]/"v1_entries"/original_name)
        computed = pd.read_parquet(author/f"consensus/fold_{fold}/consensus_members.parquet")
        keys = ["module_id","gene_id"]
        original_keys = set(original[keys].astype(str).itertuples(index=False,name=None))
        computed_keys = set(computed[keys].astype(str).itertuples(index=False,name=None))
        consensus_checks.append(dict(fold=fold,original_rows=len(original),recomputed_rows=len(computed),
            members_identical=original_keys==computed_keys,symmetric_difference=len(original_keys^computed_keys)))
        selected = pd.read_parquet(author/f"pareto_r1/selected_fold{fold}.parquet")
        candidate_counts.append(dict(fold=fold,unique_refinement_parameter_combinations=23,
            legacy_aliases=5,baseline_candidates=1,
            mean_usable_candidates=float(selected.n_candidates.mean()),
            minimum_usable_candidates=int(selected.n_candidates.min()),
            maximum_usable_candidates=int(selected.n_candidates.max()),
            selected_sources={str(k):int(v) for k,v in selected.source.value_counts().items()}))
        candidate = pd.read_parquet(v0/f"data/folds/fold_{fold}/candidate_gene_universe.parquet")
        universe = set(candidate.gene_id.astype(str))
        local = {}
        for variant,tag in [("baseline","base_same"),("r1","r1"),("fair_baseline","base_fair")]:
            grade = pd.read_parquet(author/f"refined_grading/fold_{fold}_{tag}/refined_graded.parquet")
            grade["fold"],grade["variant"] = fold,variant
            local[variant] = grade
            graded_rows.append(grade)
            if variant == "baseline": members_path = author/f"pareto/base_members_fold{fold}.parquet"
            elif variant == "r1": members_path = author/f"pareto_r1/members_fold{fold}.parquet"
            else: members_path = author/f"fair_baseline/fold_{fold}/fair_members.parquet"
            members = pd.read_parquet(members_path); members.gene_id = members.gene_id.astype(str)
            if members.duplicated(["disease_id","gene_id"]).any():
                raise ValueError("Duplicate selected member")
            sets = members.groupby("disease_id").gene_id.apply(set).to_dict()
            for d,g in sets.items():
                for gene in sorted(g-universe,key=int):
                    audits.append(dict(fold=fold,variant=variant,disease_id=d,gene_id=gene,reason="member_outside_candidate_universe"))
                known = label_sets.get(d,set()) & universe
                hit = known & g
                quality.append(dict(fold=fold,variant=variant,disease_id=d,gene_ids=sorted(g,key=int),
                    **topology(g,adjacency),known_count=len(known),known_hits=len(hit),
                    hit_gene_ids=sorted(hit,key=int),recall=len(hit)/len(known) if known else None))
            per_fold.append(dict(fold=fold,variant=variant,diseases=len(grade),
                A=int(grade.grade.eq("A").sum()),B=int(grade.grade.eq("B").sum()),C=int(grade.grade.eq("C").sum()),
                mean_replication=float(grade.replication.mean()),p_pass=int(grade.p_spec.le(.01).sum()),
                q_pass=int(grade.q_spec.le(.05).sum())))
        new_sets = pd.read_parquet(author/f"pareto_r1/members_fold{fold}.parquet").groupby("disease_id").gene_id.apply(lambda s:set(map(str,s))).to_dict()
        for r in reference.loc[reference.fold.eq(fold)].itertuples():
            a,b = set(str(r.gene_ids).split(",")),new_sets.get(r.disease_id,set())
            overlaps.append(dict(fold=fold,disease_id=r.disease_id,member_jaccard=len(a&b)/len(a|b) if a|b else 0.,
                author_grade=r.grade,recomputed_grade=local["r1"].set_index("disease_id").grade.get(r.disease_id,"missing")))
        cross = pd.read_parquet(author/f"crossfit/fold_{fold}/crossfit.parquet");cross["fold"] = fold;cf.append(cross)
        core = pd.read_parquet(author/f"core_jaccard/fold_{fold}/core_jaccard.parquet");core["fold"] = fold;cores.append(core)
        reseed = pd.read_parquet(author/f"reseed/fold_{fold}_seed{c['evaluation_seed']}/reseed.parquet");reseed["fold"] = fold;seeds.append(reseed)
    graded,metrics,cross,core,reseed = pd.concat(graded_rows,ignore_index=True),pd.DataFrame(quality),pd.concat(cf,ignore_index=True),pd.concat(cores,ignore_index=True),pd.concat(seeds,ignore_index=True)
    for name,frame in dict(graded_modules=graded,module_quality=metrics,crossfit=cross,core_jaccard=core,
            reseed=reseed,per_fold=pd.DataFrame(per_fold),published_overlap=pd.DataFrame(overlaps),
            member_audit=pd.DataFrame(audits,columns=["fold","variant","disease_id","gene_id","reason"])).items():
        frame.to_parquet(proc/(name+".parquet"),index=False)
    summary = []
    for variant in ["baseline","fair_baseline","r1"]:
        grade = graded.loc[graded.variant.eq(variant)]
        q = metrics.loc[metrics.variant.eq(variant)]
        evaluable = q.loc[q.known_count.gt(0)]
        perturb = reseed.loc[reseed.variant.eq(variant)]
        cc = core.loc[core.variant.eq(variant)]
        summary.append(dict(variant=variant,diseases=len(grade),A=int(grade.grade.eq("A").sum()),
            B=int(grade.grade.eq("B").sum()),C=int(grade.grade.eq("C").sum()),A_fraction=float(grade.grade.eq("A").mean()),
            p_pass=int(grade.p_spec.le(.01).sum()),q_pass=int(grade.q_spec.le(.05).sum()),
            selection_replication=float(grade.replication.mean()),independent_replication=float(perturb.replication_reseed.mean()) if len(perturb) else None,
            independent_diseases=int(len(perturb)),core_diseases=int(len(cc)),
            core_jaccard=float(cc.core_jaccard.mean()) if len(cc) else None,
            mean_size=float(q.gene_count.mean()),mean_density=float(q.density.mean()),median_density=float(q.density.median()),
            mean_hub=float(q.hub.mean()),connected=int(q.connected.sum()),known_pairs=int(evaluable.known_count.sum()),
            hit_pairs=int(evaluable.known_hits.sum()),evaluable_diseases=len(evaluable),
            diseases_hit=int(evaluable.known_hits.gt(0).sum()),macro_recall=float(evaluable.recall.mean())))
    table = pd.DataFrame(summary);table.to_parquet(proc/"summary.parquet",index=False)
    table.to_csv(out/"summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(per_fold).to_csv(out/"per_fold.csv",index=False,encoding="utf-8-sig")
    # Grade with the independent replication column, retaining all other author criteria.
    independent = graded.merge(reseed,on=["disease_id","fold","variant"],how="inner",validate="one_to_one")
    independent["independent_A"] = (independent.p_spec.le(.01)&independent.replication_reseed.ge(.7)&independent.hub.le(.5)&independent.go_fdr.le(.05))
    independent.to_parquet(proc/"independent_grades.parquet",index=False)
    independent_counts = [dict(variant=v,diseases=len(g),A=int(g.independent_A.sum()),
        fraction_A=float(g.independent_A.mean())) for v,g in independent.groupby("variant")]
    write_json(out/"independent_grade_summary.json",dict(seed=c["evaluation_seed"],variants=independent_counts))
    write_json(out/"consensus_original_comparison.json",dict(folds=consensus_checks,
        all_members_identical=all(r["members_identical"] for r in consensus_checks)))
    write_json(out/"candidate_pool_summary.json",dict(folds=candidate_counts,
        uniform_parameter_grid=True,published_per_fold_grids_identical=False))
    cross_result = dict(diseases=len(cross),in_sample_base=float(cross.z_A_in_sample_base.median()),
        in_sample_refined=float(cross.z_A_in_sample_refined.median()),heldout_base=float(cross.z_B_heldout_base.median()),
        heldout_refined=float(cross.z_B_heldout_refined.median()),wins=int((cross.z_B_heldout_refined>cross.z_B_heldout_base).sum()),
        paired_p=float(wilcoxon(cross.z_B_heldout_refined,cross.z_B_heldout_base).pvalue))
    write_json(out/"crossfit_summary.json",cross_result)
    label_audits = []
    for fold in c["folds"]:
        universe = set(pd.read_parquet(v0/f"data/folds/fold_{fold}/candidate_gene_universe.parquet").gene_id.astype(str))
        cohort = set(all_folds.loc[all_folds.fold.eq(fold),"disease_id"].astype(str))
        rows = labels.loc[labels.disease_id.isin(cohort)]
        seen = set()
        for row in rows.itertuples():
            key = str(row.disease_id),str(row.gene_id)
            reason = "duplicate_source_label" if key in seen else "label_outside_candidate_universe" if key[1] not in universe else ""
            seen.add(key)
            if reason: label_audits.append(dict(fold=fold,disease_id=key[0],gene_id=key[1],reason=reason))
    pd.DataFrame(label_audits,columns=["fold","disease_id","gene_id","reason"]).to_parquet(proc/"label_audit.parquet",index=False)
    write_json(out/"transformation_counts.json",dict(input_label_rows=len(labels),
        output_label_pairs=int(table.loc[table.variant.eq("baseline"),"known_pairs"].iloc[0]),
        removed_label_rows=len(label_audits),unresolved_label_rows=sum("outside" in r["reason"] for r in label_audits),
        module_output_rows=len(metrics),unresolved_member_records=len(audits),
        ppi_input_rows=len(edges),ppi_output_edges=sum(map(len,adjacency.values()))//2,ppi_removed_records=len(edge_audit)))
    lines = ["# 本科生方向二完整主线复现结果", "", "2026-11-28。作者452疾病、16,992候选基因、原五折图；Python3.11/CPU。", "",
        "实际重算：100次扰动共识、参数候选网格、Pareto选点、100次随机表型评级、seed999独立扰动、表型交叉拟合、核心Jaccard、可选尺寸公平基线。", "",
        "## 重算绝对结果", "", "| 方法 | 疾病数 | A/B/C | A比例 | 平均模块大小 | 已知基因命中/标签对 | 宏Recall | 平均密度 | 连通模块 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['variant']} | {r['diseases']} | {r['A']}/{r['B']}/{r['C']} | {r['A_fraction']:.2%} | {r['mean_size']:.2f} | {r['hit_pairs']}/{r['known_pairs']} | {r['macro_recall']:.4%} | {r['mean_density']:.4f} | {r['connected']} |")
    lines += ["", "## 稳定性与样本外评价", "", "| 方法 | 作者原口径复现率 | 独立seed999复现率 | 核心Jaccard |", "|---|---:|---:|---:|"]
    for r in summary:
        display = lambda v: f"{v:.6f}" if v is not None else "未计算"
        lines.append(f"| {r['variant']} | {r['selection_replication']:.6f} | {display(r['independent_replication'])} | {display(r['core_jaccard'])} |")
    lines += ["", "独立seed999重新评级：", ""]
    for r in independent_counts:
        lines.append(f"- {r['variant']}：{r['A']}/{r['diseases']}（{r['fraction_A']:.2%}）A级。")
    lines += ["",f"表型交叉拟合共 {len(cross)} 疾病，样本外z中位 {cross_result['heldout_base']:.6f} → {cross_result['heldout_refined']:.6f}；{cross_result['wins']}病提高。这里比较的是原脚本的纯z精修与基线，不等于Pareto R1已完成相同的样本外检验。", "",
        "## 与发布数字的关系", "", "作者报告基线A级22.6%、公平基线26.8%、R1 50.9%；这些是待比较的历史数字。", "",
        "本轮五折统一重算23个唯一参数配置（另有5个旧目录别名与1个基线候选）。作者发布包fold0有34个候选目录（含后加的Top500/STRING900旁支），fold1–4各8个，无法将发布目录的最终状态直接视为历史选点时的同一网格。因此这是固定完整网格的主线重算，并非保证逐数字一致的历史运行回放。", "",
        f"重算R1与发布模块的平均成员Jaccard={np.mean([r['member_jaccard'] for r in overlaps]):.6f}；等级一致{sum(r['author_grade']==r['recomputed_grade'] for r in overlaps)}/{len(overlaps)}。", "",
        f"共识模块五折成员完全一致：{sum(r['members_identical'] for r in consensus_checks)}/5；实际运行的{len(runtime_inputs)}个源文件/原配置已逐一核对哈希。", "",
        "额外重新运行原排序与单次Leiden基线：452/452个疾病的全部基因排名与模块成员集合均与归档一致，分数在float32下逐项一致；不只是载入归档表作为结果。", "",
        "已固定PYTHONHASHSEED=0；发布代码中的set截取、候选目录旧输出覆盖与每折网格不同，会影响结果。实际候选数、每组参数和逐折日志完整保留，不能将偏差归结为随机波动而不核查。", "",
        "## 科学解释与接入边界", "", "这里的A级严格沿用作者定义：p≤0.01、复现率≥0.7、hub≤0.5、GO FDR≤0.05。它不等于我们的选择校正后q通过，也不证明因果机制。", "",
        "作者评级的随机表型零模型固定模块，未重跑模块搜索及Pareto选择；核心Jaccard也不是完整成员稳定性或独立生物学验证。", "",
        "本次恢复处理后公开数据与原分数矩阵，重新执行模块主线；未重新清洗所有原始数据库，也未复跑所有旁支实验。HiPhive主排序和C0默认流程未改，当前四个新表型查询的功能筛选指标不由本实验更新。", "",
        "本表是作者452疾病/16,992候选基因的同折对照，不能直接与上一轮本地451疾病/16,606候选基因的47/553命中混算。模块召回和主排序MRR/Hit属于不同指标。", "",
        "原脚本的基线set截取及基线z/复现率成员口径问题均保留以核对原流程，应在后续方法修订中另作严格对照。", "",
        f"原模块脚本使用函数默认200次迭代，未检查converged；本轮保留原返回值，完整记录{len(convergence)}次未收敛计算（实际执行调用，不含缓存命中）。原排序输入另按graph.yaml的500次上限重算核验；两者口径明确分开。", "",
        "复现：python scripts/run_cardio_undergraduate_reproduction.py --stage run；核验：python scripts/report_cardio_undergraduate_reproduction.py。", ""]
    (out/"report_zh.md").write_text("\n".join(lines),encoding="utf-8")
    inputs["scripts/report_cardio_undergraduate_reproduction.py"] = file_hash(Path(__file__))
    outputs = {p.relative_to(root).as_posix():file_hash(p) for directory in (out,proc,author) for p in directory.rglob("*")
        if p.is_file() and p.name != "completion_manifest.json" and p.suffix != ".log"}
    write_json(out/"completion_manifest.json",dict(status="complete",inputs=inputs,outputs=outputs,
        author_module_mainline_recomputed=True,all_raw_preprocessing_repeated=False,all_side_experiments_repeated=False,
        default_changed=False,author_significance_only=True))
    LOGGER.info("event=author_reproduction_report_complete rows=%d",len(metrics))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/cardio_undergraduate_reproduction.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT/args.config
    report(ROOT,json.loads(config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
