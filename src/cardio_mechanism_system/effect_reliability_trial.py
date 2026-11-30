"""Finite real-data repeat sensitivity and author-scale condition comparisons."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
import logging
from pathlib import Path
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cardio_mechanism_system.io import configure_logger, file_hash

LOGGER = logging.getLogger(__name__)
RUN_ID = "alternative_methods_20261126_v1"
TARGETS = ("CYP51A1", "DHCR24", "SC5D")


def exclusive_json(path: Path, value: object) -> None:
    """Create immutable provenance without accepting nonfinite JSON values."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError("Existing receipt differs from current provenance")
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def fetch(url: str, path: Path, *, maximum_bytes: int = 20_000_000) -> dict:
    """Capture one official response, including failure bodies, without overwrite."""
    receipt = path.with_name(path.name + ".receipt.json")
    if receipt.exists():
        item = json.loads(receipt.read_text(encoding="utf-8"))
        if item["url"] != url or (item["sha256"] is not None and file_hash(path) != item["sha256"]):
            raise ValueError("Source identity changed")
        return item
    item = dict(url=url, timestamp_utc=datetime.now(timezone.utc).isoformat(), status="failed",
                http_status=None, bytes=0, sha256=None, error=None)
    body = None
    try:
        with urlopen(Request(url,headers={"User-Agent":"CardioEffectReliability/1.0"}),timeout=25) as response:
            item["http_status"] = response.status
            body = response.read(maximum_bytes+1)
            if len(body)>maximum_bytes: raise ValueError("Bounded resource too large")
            item["status"] = "downloaded" if response.status == 200 and len(body)>0 else "empty_or_incomplete"
    except HTTPError as error:
        item.update(http_status=error.code,error=str(error));body=error.read(200_000)
    except (OSError,ValueError) as error:
        item["error"] = str(error)
    if body is not None:
        with path.open("xb") as stream: stream.write(body[:maximum_bytes])
        item.update(bytes=min(len(body),maximum_bytes),sha256=file_hash(path))
    exclusive_json(receipt,item)
    return item


def package_record(body: bytes, name: str) -> dict[str,str]:
    """Parse one official DCF record from a gzip package index."""
    text=gzip.decompress(body).decode("utf-8")
    for block in text.split("\n\n"):
        lines=block.splitlines()
        if lines and lines[0] == f"Package: {name}":
            result={};last=""
            for line in lines:
                if line.startswith(" ") and last: result[last]+=" "+line.strip()
                elif ": " in line:
                    last,value=line.split(": ",1);result[last]=value
            return result
    raise ValueError("Required official package absent: "+name)


def repeat_sensitivity(expression: pd.DataFrame, samples: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Report every primary target and each well-deletion without new p values."""
    if expression.gene_id.duplicated().any() or samples.sample_id.duplicated().any():
        raise ValueError("Duplicated expression or sample identity")
    selected=samples.loc[samples.primary_analysis].copy()
    targets=sorted(selected.loc[selected.role.ne("control"),"target"].unique())
    if targets != list(TARGETS): raise ValueError("Primary target scope changed")
    controls=selected.loc[selected.role.eq("control"),"sample_id"].tolist()
    if len(controls)!=3: raise ValueError("Three control culture wells required")
    matrix=expression.set_index("gene_id")
    if not np.isfinite(matrix[selected.sample_id].to_numpy(float)).all():
        raise ValueError("Nonfinite primary expression")
    rows=[];metrics=[];splits=[]
    for target in TARGETS:
        treatment=selected.loc[selected.target.eq(target),"sample_id"].tolist()
        if len(treatment)!=3: raise ValueError("Three treatment culture wells required")
        full=matrix[treatment].mean(axis=1)-matrix[controls].mean(axis=1)
        deleted=[]
        for remove in controls+treatment:
            c=[s for s in controls if s!=remove];t=[s for s in treatment if s!=remove]
            deleted.append((matrix[t].mean(axis=1)-matrix[c].mean(axis=1)).to_numpy())
        leave=np.column_stack(deleted)
        sign=np.where(np.abs(full.to_numpy())<=1e-12,0,np.sign(full.to_numpy()))
        agreements=(np.sign(leave)==sign[:,None]).mean(axis=1)
        allstable=(agreements==1)&(sign!=0)
        tab=pd.DataFrame(dict(gene_id=expression.gene_id.astype(str),target=target,
            mean_difference_RMA_log2=full.to_numpy(),leave_one_well_out_min=leave.min(axis=1),
            leave_one_well_out_max=leave.max(axis=1),leave_one_well_out_direction_fraction=agreements,
            all_six_deletions_keep_direction=allstable))
        for j,s in enumerate(controls+treatment):tab["drop_"+s]=leave[:,j]
        rows.append(tab)
        for c in controls:
            for t in treatment:
                one=matrix[t]-matrix[c]
                other=matrix[[s for s in treatment if s!=t]].mean(axis=1)-matrix[[s for s in controls if s!=c]].mean(axis=1)
                corr=float(spearmanr(one,other).statistic) if np.ptp(one)>0 and np.ptp(other)>0 else None
                splits.append(dict(target=target,one_control=c,one_treatment=t,genes=len(matrix),
                    spearman_disjoint_one_pair_vs_other_two_pairs=corr,
                    direction_agreement=float((np.sign(one)==np.sign(other)).mean()),
                    independent_study=False))
        subset=[r["spearman_disjoint_one_pair_vs_other_two_pairs"] for r in splits
                if r["target"]==target and r["spearman_disjoint_one_pair_vs_other_two_pairs"] is not None]
        metrics.append(dict(target=target,input_genes=len(matrix),output_genes=len(matrix),removed_genes=0,
            unresolved_identifiers=0,controls=3,treatment_wells=3,
            median_abs_mean_difference=float(np.median(np.abs(full))),
            fraction_direction_stable_under_all_six_deletions=float(allstable.mean()),
            median_disjoint_split_spearman=float(np.median(subset)) if subset else None,
            minimum_disjoint_split_spearman=float(min(subset)) if subset else None,
            maximum_disjoint_split_spearman=float(max(subset)) if subset else None,
            role="descriptive_culture_well_sensitivity_not_external_validation"))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(metrics),pd.DataFrame(splits)


def condition_pairs(facts: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Retain measured unions and refuse FDR-selected proxies as continuous effects."""
    pairs=[("Emmer2021","LDL_rich","LDL_depleted")]
    for lib in ("17K","7k_hTF"):
        for temp in ("b12_t12","b37_t37"):
            pairs.append(("Hamilton2023",f"hamilton_{lib}_SER_{temp}",f"hamilton_{lib}_SS_{temp}"))
        for culture in ("SER","SS"):
            pairs.append(("Hamilton2023",f"hamilton_{lib}_{culture}_b12_t12",f"hamilton_{lib}_{culture}_b37_t37"))
    records=[];audit=[];summary=[]
    for study,left,right in pairs:
        a=facts.loc[facts.assay_id.eq(left)].copy();b=facts.loc[facts.assay_id.eq(right)].copy()
        if a.gene_id.duplicated().any() or b.gene_id.duplicated().any(): raise ValueError("Duplicate assay gene")
        scales=set(a.effect_scale)|set(b.effect_scale)
        safe=scales=={"MAGeCK_reported_LFC"}
        reason="same_author_LFC_descriptive_only_no_raw_replicate_interaction" if safe else "FDR_selected_signed_proxy_not_common_continuous_channel"
        keys=["gene_id","effect","detected_decrease","detected_increase","effect_scale"]
        joined=a[keys].merge(b[keys],on="gene_id",how="outer",suffixes=("_left","_right"),indicator=True)
        valid=joined._merge.eq("both") & np.isfinite(joined.effect_left) & np.isfinite(joined.effect_right)
        joined["effect_delta_left_minus_right"]=np.where(valid & safe,joined.effect_left-joined.effect_right,np.nan)
        joined["study_id"]=study;joined["left_assay"]=left;joined["right_assay"]=right
        joined["continuous_comparison_eligible"]=valid & safe;joined["qualification_reason"]=reason
        joined["author_decrease_discordant"]=np.where(joined._merge.eq("both"),joined.detected_decrease_left.fillna(False)!=joined.detected_decrease_right.fillna(False),None)
        records.append(joined.drop(columns="_merge"))
        audit.append(dict(study_id=study,left_assay=left,right_assay=right,
            input_rows=len(a)+len(b),output_union_genes=len(joined),removed_records=0,
            unresolved_identifiers=0,paired_genes=int(joined._merge.eq("both").sum()),
            unpaired_genes=int(joined._merge.ne("both").sum()),qualified_continuous=bool(safe),reason=reason))
        summary.append(dict(study_id=study,left_assay=left,right_assay=right,paired_genes=int(valid.sum()),
            continuous_qualified=bool(safe),spearman_effects=float(spearmanr(joined.loc[valid,"effect_left"],joined.loc[valid,"effect_right"]).statistic) if safe and valid.sum()>2 else None,
            median_effect_difference=float(joined.loc[valid,"effect_delta_left_minus_right"].median()) if safe else None,
            decrease_hit_discordant_genes=int(pd.Series(joined.loc[valid,"author_decrease_discordant"]).fillna(False).sum()),
            interaction_p_value_generated=False))
    return pd.concat(records,ignore_index=True),pd.DataFrame(audit),pd.DataFrame(summary)


def try_limma(root: Path, raw: Path, processed: Path, out: Path, expression: pd.DataFrame, samples: pd.DataFrame) -> dict:
    """Use official matched-R binaries in this run's private library or report failure."""
    result=dict(executed=False,method="descriptive_mean_difference_and_well_deletion",stop_reasons=[],packages=[])
    urls=[("limma","https://bioconductor.org/packages/release/bioc/bin/windows/contrib/4.6/"),
          ("statmod","https://cloud.r-project.org/bin/windows/contrib/4.6/")]
    packages=[]
    for name,base in urls:
        meta=raw/(name+"_PACKAGES.gz")
        rec=fetch(base+"PACKAGES.gz",meta)
        if rec["status"]!="downloaded":result["stop_reasons"].append(name+"_official_metadata_unavailable");continue
        try:record=package_record(meta.read_bytes(),name)
        except (ValueError,OSError) as e:result["stop_reasons"].append(str(e));continue
        filename=record.get("File",name+"_"+record["Version"]+".zip")
        binary=raw/filename;r=fetch(base+filename,binary)
        result["packages"].append(dict(name=name,metadata=record,acquisition=r))
        if r["status"]=="downloaded":packages.append(binary)
        else:result["stop_reasons"].append(name+"_official_binary_unavailable")
    if len(packages)!=2:return result
    rscript=root/".external_envs/cardio_author_R/bin/Rscript.exe"
    if not rscript.exists():result["stop_reasons"].append("R4.6_runtime_unavailable");return result
    selected=samples.loc[samples.primary_analysis].copy()
    expr=processed/"limma_expression_input.csv";design=processed/"limma_sample_input.csv"
    expression[["gene_id",*selected.sample_id]].to_csv(expr,index=False)
    selected.to_csv(design,index=False)
    library=processed/"isolated_R_library"
    cmd=[str(rscript),"--vanilla",str(root/"scripts/workers/cardio_effect_limma.R"),str(expr),str(design),str(library),str(out),*[str(p) for p in packages]]
    result["isolated_library"]=library.relative_to(root).as_posix()
    result["command"]=cmd
    completed=subprocess.run(cmd,cwd=root,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=120)
    (out/"limma_worker.log").write_text(completed.stdout+"\n"+completed.stderr,encoding="utf-8")
    result["exit_code"]=completed.returncode
    if completed.returncode==0 and (out/"limma_results.csv").exists():
        table=pd.read_csv(out/"limma_results.csv",dtype={"gene_id":str})
        if len(table)!=len(expression)*3:raise ValueError("Official result lost response rows")
        table.to_parquet(processed/"limma_results.parquet",index=False)
        result.update(executed=True,method="official_limma_lmFit_contrastsFit_eBayes_trend_TRUE_robust_FALSE",
                      output_rows=len(table),variance_shrinkage_not_logFC_shrinkage=True)
    else:result["stop_reasons"].append("official_limma_worker_failed")
    return result


def verify_limma_effects(processed: Path, out: Path) -> dict:
    """Check official coefficients against means and summarise variance moderation."""
    path=processed/"limma_results.parquet"
    if not path.exists():return {"limma_effect_verification":"not_available"}
    official=pd.read_parquet(path)
    ordinary=pd.read_parquet(processed/"well_deletion_effects.parquet")
    joined=official.merge(ordinary[["gene_id","target","mean_difference_RMA_log2"]],
                          on=["gene_id","target"],how="outer",validate="one_to_one",indicator=True)
    if not joined._merge.eq("both").all():raise ValueError("Official coefficients lost target-gene keys")
    error=float(np.max(np.abs(joined.logFC-joined.mean_difference_RMA_log2)))
    if error>1e-10:raise ValueError("limma mean contrast differs from fixed author-RMA mean contrast")
    rows=[]
    for target,part in official.groupby("target",sort=True):
        rows.append(dict(target=target,response_genes=len(part),
            significant_within_target_q05=int(part.q_value_within_target.lt(.05).sum()),
            significant_all_three_targets_q05=int(part.q_value_all_three_targets.lt(.05).sum()),
            median_raw_residual_variance=float(part.residual_variance_unmoderated.median()),
            median_moderated_residual_variance=float(part.residual_variance_moderated.median()),
            median_residual_degrees_freedom=float(part.residual_df.median()),
            unmoderated_vs_moderated_abs_t_rank_spearman=float(spearmanr(part.unmoderated_t.abs(),part.moderated_t.abs()).statistic),
            differential_expression_not_LDL_uptake_hit=True,
            culture_wells_not_independent_donors=True))
    table=pd.DataFrame(rows)
    table.to_parquet(processed/"limma_summary.parquet",index=False)
    result=dict(maximum_absolute_logFC_difference_from_original_mean_contrast=error,
        input_target_gene_rows=len(ordinary),official_target_gene_rows=len(official),
        output_target_gene_rows=len(joined),removed_rows=0,unresolved_identifiers=0,
        empirical_bayes_changes_variance_not_mean_logFC=True,summary=rows)
    exclusive_json(out/"limma_effect_verification.json",result)
    installation=processed/"isolated_R_library"
    descriptions=[installation/package/"DESCRIPTION" for package in ("limma","statmod")]
    exclusive_json(out/"isolated_library_verification.json",dict(
        library_relative_to_branch=installation.relative_to(processed).as_posix(),
        package_description_sha256={p.relative_to(processed).as_posix():file_hash(p) for p in descriptions},
        session_info_sha256=file_hash(out/"limma_session_info.txt"),
        no_existing_R_library_modified=True))
    lines=["# 官方limma执行补充核验", "",f"54,864个靶点×基因系数与原作者RMA均值差最大绝对误差{error:.3g}。",
        "该核验确认经验贝叶斯未改变普通均值logFC；主要改变残差方差和检验统计量。", "",
        "| 靶点 | 基因数 | 每靶BH q<0.05 | 三对比联合BH q<0.05 |", "| --- | ---: | ---: | ---: |"]
    lines.extend(f"| {r['target']} | {r['response_genes']} | {r['significant_within_target_q05']} | {r['significant_all_three_targets_q05']} |" for r in rows)
    lines += ["", "上述为12个培养孔、4组模型的差异表达，不是新的LDL摄取功能命中、独立人群结论或机制验证。",
        "安装仅写本轮processed目录下新建isolated_R_library；官方二进制、获取回执、R sessionInfo和输入输出均保留。"]
    report=out/"limma_verification_zh.md"
    content="\n".join(lines)+"\n"
    if not report.exists():report.write_text(content,encoding="utf-8")
    return result


def seal_evidence(root: Path, raw: Path, processed: Path, out: Path) -> None:
    """Bind the executed code, real inputs and all isolated package evidence."""
    destination=out/"completion_manifest.json"
    if destination.exists():
        receipt=json.loads(destination.read_text(encoding="utf-8"))
        for group in ("inputs","outputs"):
            for name,digest in receipt[group].items():
                if file_hash(root/name)!=digest:raise ValueError("Sealed reliability evidence changed: "+name)
        return
    inputs=json.loads((out/"input_manifest.json").read_text(encoding="utf-8"))
    code=["src/cardio_mechanism_system/effect_reliability_trial.py",
          "scripts/run_cardio_effect_reliability.py","scripts/workers/cardio_effect_limma.R",
          "tests/cardio_system/test_effect_reliability_trial.py"]
    inputs.update({name:file_hash(root/name) for name in code})
    files=[p for base in (raw,processed,out) for p in base.rglob("*") if p.is_file() and p!=destination]
    exclusive_json(destination,dict(status="complete",inputs=inputs,
        outputs={p.relative_to(root).as_posix():file_hash(p) for p in files},
        new_gene_ranking=False,new_independent_validation=False,limma_is_official=True))


def run_trial(root: Path) -> dict:
    """Execute real local analyses and preserve the scientific limits in receipts."""
    root=root.resolve();rel=Path("cardio_alternative_methods")/RUN_ID/"reliability"
    raw,processed,out=[root/area/rel for area in ("data/raw","data/processed","outputs")]
    for p in (raw,processed,out):p.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():
        inputs=json.loads((out/"input_manifest.json").read_text(encoding="utf-8"))
        if any(file_hash(root/name)!=digest for name,digest in inputs.items()):
            raise ValueError("Effect reliability source changed")
        verify_limma_effects(processed,out)
        seal_evidence(root,raw,processed,out)
        return json.loads((out/"summary.json").read_text(encoding="utf-8"))
    base=root/"data/processed/cardio_perturbation_transcriptome/perturbation_transcriptome_20261106_v1"
    inputs=[base/"gene_expression_author_RMA.parquet",base/"sample_design.parquet",
        root/"data/processed/cardio_condition_recovery/condition_recovery_20261117_v2/repaired_facts.parquet",
        root/"docs/cardio_effect_reliability_protocol_20261126.md"]
    exclusive_json(out/"input_manifest.json",{p.relative_to(root).as_posix():file_hash(p) for p in inputs})
    LOGGER.info("stage=effect_reliability_read_inputs")
    expression,samples,facts=[pd.read_parquet(p) for p in inputs[:3]]
    LOGGER.info("stage=effect_reliability_repeat_sensitivity")
    table,metrics,splits=repeat_sensitivity(expression,samples)
    table.to_parquet(processed/"well_deletion_effects.parquet",index=False)
    metrics.to_parquet(processed/"metrics.parquet",index=False)
    splits.to_parquet(processed/"disjoint_well_sensitivity.parquet",index=False)
    sample_audit=samples.copy();sample_audit["exclusion_reason"]=np.where(sample_audit.primary_analysis,"","source_primary_analysis_excluded")
    sample_audit.to_parquet(processed/"sample_audit.parquet",index=False)
    comparisons,pair_audit,pair_summary=condition_pairs(facts)
    comparisons.to_parquet(processed/"condition_gene_comparisons.parquet",index=False)
    pair_audit.to_parquet(processed/"condition_qualification.parquet",index=False)
    pair_summary.to_parquet(processed/"condition_summary.parquet",index=False)
    limma=try_limma(root,raw,processed,out,expression,samples)
    verify_limma_effects(processed,out)
    exclusive_json(out/"limma_receipt.json",limma)
    summary=dict(status="completed_real_effect_reliability_analysis",stop_reasons=limma["stop_reasons"],
        limma_executed=limma["executed"],true_method=limma["method"],
        input_counts=dict(expression_genes=len(expression),source_samples=len(samples),primary_samples=int(samples.primary_analysis.sum()),
            functional_records=len(facts),functional_conditions=int(facts.assay_id.nunique())),
        output_counts=dict(targets=3,effect_rows=len(table),well_split_rows=len(splits),condition_pairs=len(pair_summary),
            continuous_qualified_pairs=int(pair_summary.continuous_qualified.sum()),condition_gene_rows=len(comparisons),
            limma_rows=int(limma.get("output_rows",0))),
        well_sensitivity=metrics.to_dict("records"),new_gene_rankings=0,new_independent_validation=False,
        functional_AP_improvement_not_estimated=True,default_changed=False,
        scientific_scope="culture_well_repeat_sensitivity_and_descriptive_conditions_not_mechanism_validation")
    exclusive_json(out/"summary.json",summary)
    exclusive_json(out/"transformation_counts.json",dict(expression_input=len(expression),expression_output=len(expression),expression_removed=0,
        source_samples=len(samples),selected_samples=int(samples.primary_analysis.sum()),excluded_samples=int((~samples.primary_analysis).sum()),
        unresolved_identifiers=0,condition_pairs=pair_audit.to_dict("records")))
    lines=["# 扰动效应可靠性与条件差异：真实结果","",f"limma实际运行：{limma['executed']}；方法：{limma['method']}。", "",
        "三靶点为全部primary KO，培养孔不是独立供者。逐一删除孔和不共享孔拆分仅描述重复敏感性，不产生新外部验证。","",
        metrics.to_string(index=False),"", "## 条件比较", "",pair_summary.to_string(index=False),"",
        "Emmer只计算相同作者LFC的描述性差异，无原始重复，未生成interaction p值。Hamilton的minFDR signed proxy不适合连续相减，全部8个预定条件对保留资格失败和作者命中差异。","",
        "经验贝叶斯若成功运行主要调节方差而非改变均值logFC；不能据此宣称效应方向变得更可重复。结果没有用于选择下游模型或改变图/排序。"]
    (out/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    seal_evidence(root,raw,processed,out)
    LOGGER.info("stage=effect_reliability targets=3 genes=%d limma=%s",len(expression),limma["executed"])
    return summary
