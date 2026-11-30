"""Describe frozen functional transfer failures without refitting any predictor."""
from __future__ import annotations

from itertools import combinations
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Audit overlap on shared measured genes and retain every primary hit rank."""
    logging.basicConfig(level=logging.INFO,format="%(levelname)s %(name)s %(message)s")
    config_path=ROOT/"configs/cardio_functional_transfer.json"
    config=json.loads(config_path.read_text(encoding="utf-8"))
    out=ROOT/config["output"]/"diagnostics"
    proc=ROOT/config["processed"]/"diagnostics"
    out.mkdir(exist_ok=True)
    proc.mkdir(exist_ok=True)
    receipt=out/"diagnostic_manifest.json"
    if receipt.exists():
        old=json.loads(receipt.read_text(encoding="utf-8"))
        verify_hashes(ROOT,old["inputs"])
        verify_hashes(ROOT,old["outputs"])
        LOGGER.info("functional_compatibility_diagnostic_verified")
        return
    inputs=[config_path,Path(__file__).resolve(),ROOT/config["plan"],
        ROOT/config["output"]/"predictions_frozen.json",
        ROOT/config["data_processed"]/"functional_endpoint_facts.parquet",
        ROOT/config["processed"]/"predictions/Emmer2021_lipid_HuH7.parquet",
        ROOT/config["processed"]/"folds/Emmer2021/training_prior.parquet",
        ROOT/config["catalog"]]
    frozen=json.loads(inputs[3].read_text(encoding="utf-8"))
    verify_hashes(ROOT,frozen["outputs"])
    facts=pd.read_parquet(inputs[4])
    binary=facts.loc[facts.binary_defined].copy()
    binary["hit"]=(binary.detected_increase|binary.detected_decrease).astype(bool)
    aggregate=binary.groupby(["study_id","gene_id"],sort=True).agg(
        hit=("hit","max"),increase=("detected_increase","max"),decrease=("detected_decrease","max"),
        measured_conditions=("assay_id","nunique")).reset_index()
    pair_rows=[]
    shared_rows=[]
    for left,right in combinations(sorted(aggregate.study_id.unique()),2):
        shared=aggregate.loc[aggregate.study_id.eq(left)].merge(aggregate.loc[aggregate.study_id.eq(right)],
            on="gene_id",suffixes=("_left","_right"),validate="one_to_one")
        both=shared.hit_left & shared.hit_right
        n,a,b,c=len(shared),int(shared.hit_left.sum()),int(shared.hit_right.sum()),int(both.sum())
        test=fisher_exact([[c,a-c],[b-c,n-a-b+c]],alternative="greater")
        concordant=(shared.increase_left & shared.increase_right)|(shared.decrease_left & shared.decrease_right)
        opposite=(shared.increase_left & shared.decrease_right)|(shared.decrease_left & shared.increase_right)
        pair_rows.append(dict(left_study=left,right_study=right,shared_measured_genes=n,
            left_hits_in_shared=a,right_hits_in_shared=b,shared_hits=c,independence_expected_hits=a*b/n,
            hit_set_Jaccard=c/(a+b-c) if a+b-c else np.nan,odds_ratio=test.statistic,
            fisher_upper_p_nominal=test.pvalue,multiple_comparisons_adjusted=False,
            shared_hits_same_direction=int((both & concordant).sum()),
            shared_hits_opposite_direction=int((both & opposite).sum()),
            study_condition_aggregation="any_author_detection_across_actual_conditions",
            scope="descriptive_shared_measured_genes_not_independent_validation"))
        shared["left_study"],shared["right_study"]=left,right
        shared_rows.append(shared)
    pairs=pd.DataFrame(pair_rows)
    prior=pd.read_parquet(inputs[6])
    rankings=pd.read_parquet(inputs[5]).set_index("gene_id")
    target=facts.loc[facts.assay_id.eq("LDL_rich")].copy()
    target["hit"]=(target.detected_increase|target.detected_decrease).astype(bool)
    target=target.merge(prior,on="gene_id",how="left",validate="one_to_one")
    symbols=pd.read_parquet(inputs[7]).set_index("gene_id").gene_symbol
    target["current_gene_symbol"]=target.gene_id.map(symbols)
    for arm in ["C0_original","C0_expression_fixed","functional_lookup","functional_PPI","C0_lookup_fusion","C0_functional_fusion"]:
        values=rankings[arm].reindex(target.gene_id).to_numpy(float)
        order=np.lexsort((target.gene_id.to_numpy().astype(np.int64),-values))
        rank=np.empty(len(order),int)
        rank[order]=np.arange(1,len(order)+1)
        target[arm+"_rank"]=rank
        target[arm+"_score"]=values
    target["C0_top500"]=target.C0_original_rank.le(500)
    target["functional_fusion_top500"]=target.C0_functional_fusion_rank.le(500)
    target["lookup_fusion_top500"]=target.C0_lookup_fusion_rank.le(500)
    hits=target.loc[target.hit].sort_values("C0_original_rank").copy()
    changes=hits.groupby(["C0_top500","functional_fusion_top500"],sort=True).size().rename("author_hits").reset_index()
    top_changes=hits.loc[hits.C0_top500 | hits.functional_fusion_top500]
    if len(target)!=19314 or len(hits)!=75 or hits.gene_id.duplicated().any():
        raise ValueError("Primary full-universe diagnostic contract changed")
    outputs=[]
    for name,frame in [("study_compatibility",pairs),("shared_study_gene_states",pd.concat(shared_rows,ignore_index=True)),
            ("primary_all_gene_ranks",target),("primary_all_hit_ranks",hits),("primary_top500_changes",changes)]:
        p=proc/(name+".parquet")
        frame.to_parquet(p,index=False)
        outputs.append(p)
        if name!="shared_study_gene_states":
            csv=out/(name+".csv")
            frame.to_csv(csv,index=False,encoding="utf-8-sig")
            outputs.append(csv)
    lines=["# 为什么功能先验没有稳定迁移", "", "这是冻结实验后的描述性诊断，不改方法、参数或接入门槛，也不是新增独立验证。", "",
        "## 共同实测总体中的命中重合", "", "先按论文汇总任一条件命中，再只在两论文都实际测过的基因中计算；不同条件的方向冲突另外保留，不能把跨条件并集当同条件重复。", "",
        "| 研究对 | 共同实测 | 左侧命中 | 右侧命中 | 两侧命中 | 独立分配期望 | 命中Jaccard |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in pairs.itertuples(index=False):
        lines.append(f"| {row.left_study} / {row.right_study} | {row.shared_measured_genes} | {row.left_hits_in_shared} | {row.right_hits_in_shared} | {row.shared_hits} | {row.independence_expected_hits:.2f} | {row.hit_set_Jaccard:.4f} |")
    lines += ["", "Emmer和Goedeke虽都是HuH7 LDL摄取，但共同实测17,294基因中，两篇命中只重合7个，独立分配期望约6.27。该描述不支持把两篇所有阳性当可互换训练标签。CRISPR完全敲除与RNAi、培养条件和作者命中规则不同；目前不能将低重合唯一归因于某一种原因或断定原始数据错误。",
        "Hamilton与Emmer存在一定共享命中，但Hamilton本来是GWAS邻近/转录因子定向文库，因此它的改善不能代表全基因组研究普遍改善。Fisher名义统计在表中完整保留，只作探索，没有作为新门槛。", "",
        "## 主终点功能先验覆盖", "", f"主条件75个作者命中中，训练论文已命中{int(hits.positive_seed.sum())}个；没有借用既有命中的{int((~hits.positive_seed).sum())}个。训练论文完全未测的仅{int((~hits.training_measured).sum())}个，无法靠这个小范围判断稳健泛化。", "",
        "## 原或新Top500中的全部命中", "", "| 基因 | 原C0排名 | 功能融合排名 | 查表融合排名 | 训练已命中 |", "| --- | ---: | ---: | ---: | --- |"]
    for row in top_changes.itertuples(index=False):
        lines.append(f"| {row.current_gene_symbol} | {row.C0_original_rank} | {row.C0_functional_fusion_rank} | {row.C0_lookup_fusion_rank} | {'是' if row.positive_seed else '否'} |")
    lines += ["", "完整75个命中及全部19,314个实测基因的排名、作者标签和训练先验状态均落表，没有只挑代表基因。", "",
        "## 这次应采取的动作", "", "保留原默认C0。直接查表融合的AP上升不伴随Top500覆盖增加，排除训练阳性后排序与原C0一致；它是已有知识支持，不是新发现能力。功能PPI融合没有通过主终点和跨研究规则，不接入机制模块。",
        "后续数据优先按细胞、干预、培养条件和终点区分证据角色；作者阳性保持原规则，不改阈值迎合排名。新增数据须保留完整受测总体和方向信息，并先检查与现有研究能否复现已知结果，再作为可选功能输入。", "",
        "不能为展示更好数字而把RNAi直接删掉、只留下收益较大的Hamilton，或者混合不同分母的AP。任何更严格的来源选择需要另立、先冻结的协议和新的比较。", ""]
    report=out/"interpretation_zh.md"
    report.write_text("\n".join(lines),encoding="utf-8")
    outputs.append(report)
    counts=pd.DataFrame([dict(operation="binary_rows_to_study_gene_states",input_count=len(binary),output_count=len(aggregate),
        merged_condition_rows=len(binary)-len(aggregate),unresolved_identifiers=int(binary.gene_id.isna().sum())),
        dict(operation="primary_full_universe_diagnostic",input_count=len(target),output_count=len(target),merged_condition_rows=0,unresolved_identifiers=0),
        dict(operation="primary_author_hits",input_count=len(target),output_count=len(hits),merged_condition_rows=0,unresolved_identifiers=0)])
    counts.to_parquet(proc/"transformation_counts.parquet",index=False)
    outputs.append(proc/"transformation_counts.parquet")
    write_json(receipt,dict(inputs=relative_hashes(ROOT,inputs),outputs=relative_hashes(ROOT,outputs),
        posthoc_descriptive=True,predictors_refitted=False,default_changed=False,
        primary_measured_genes=len(target),primary_author_hits=len(hits),study_pairs=len(pairs)))
    LOGGER.info("functional_compatibility_diagnostic_complete pairs=%d primary_hits=%d",len(pairs),len(hits))


if __name__=="__main__":
    main()
