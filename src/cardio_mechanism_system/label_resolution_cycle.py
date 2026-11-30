"""Finite source-label audit without changing historical data or predictions."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.label_resolution import (
    endpoint_pairs, identifier_channels, replicate_rules, source_use_contract, study_hit_pairs,
)
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet, sheet_table

LOGGER = logging.getLogger(__name__)


class LabelResolutionCycle(ContextEffectCycle):
    """Reuse tested stage receipts and full test execution, keeping outputs local."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proc, self.out = (self.root/self.c[k] for k in ("processed","output"))
        for folder in (self.proc,self.out):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe audit output path")
            folder.mkdir(parents=True,exist_ok=True)
        self.inputs: dict[str,str] = {}
        self.counts: list[dict[str,Any]] = []

    def raw_input(self, name: str | Path) -> Path:
        """Read a raw resource only after checking its existing download receipt."""
        p=self.input(name)
        receipt=self.input(Path(str(p)+".receipt.json"))
        data=json.loads(receipt.read_text(encoding="utf-8"))
        if file_hash(p)!=data["sha256"]:
            raise ValueError("Raw source receipt hash differs: "+str(p))
        return p

    def freeze(self) -> None:
        """Freeze a new diagnostic protocol and verify all parent results read-only."""
        if self.done("freeze"):
            return
        for name in [self.config_path,self.c["plan"],"AGENTS.md",
                "src/cardio_mechanism_system/label_resolution.py",
                "src/cardio_mechanism_system/label_resolution_cycle.py",
                "scripts/run_cardio_label_resolution.py",
                "tests/cardio_system/test_label_resolution.py"]:
            self.input(name)
        parent=json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        verify_hashes(self.root,parent["inputs"])
        verify_hashes(self.root,parent["outputs"])
        self.inputs.update(parent["inputs"])
        self.inputs.update(parent["outputs"])
        p=self.out/"protocol_frozen.json"
        write_json(p,dict(created_utc=datetime.now(timezone.utc).isoformat(),config=self.c,
            posthoc_diagnostic=True,new_predictions=False,new_data_downloads=False,
            author_labels_overridden=False,model_parameters_changed=False,
            purpose="separate_data_integrity_source_rule_and_experimental_compatibility"))
        self.count("parent_hash_verification",len(parent["inputs"])+len(parent["outputs"]),len(parent["inputs"])+len(parent["outputs"]))
        self.complete("freeze",[p])

    def _compare(
        self, assay: str, selected: pd.DataFrame, old: pd.DataFrame, columns: list[str], checks: list[dict[str,Any]],
    ) -> None:
        if selected.gene_id.duplicated().any() or old.gene_id.duplicated().any():
            raise ValueError("Duplicate canonical comparison identity")
        a,b=(frame.set_index("gene_id").sort_index() for frame in (selected,old))
        same=a.index.equals(b.index)
        checks.append(dict(assay=assay,check="measured_gene_universe",passed=same,source_genes=len(a),historical_genes=len(b)))
        if not same:
            mismatch=pd.DataFrame(dict(gene_id=sorted(set(a.index)^set(b.index))))
            self.save("unexpected_"+assay+"_universe_difference",mismatch,readable=True)
            raise ValueError("Independently audited universe differs from history: "+assay)
        for column in columns:
            left,right=(pd.to_numeric(frame[column]).to_numpy(float) for frame in (a,b))
            passed=bool(np.allclose(left,right,rtol=0,atol=1e-12,equal_nan=True))
            checks.append(dict(assay=assay,check="numeric_or_author_state_"+column,passed=passed,source_genes=len(a),historical_genes=len(b)))
            if not passed:
                raise ValueError("Original numeric or author state differs: "+assay+"/"+column)

    def reconstruct(self) -> None:
        """Audit original identity/numerics instead of reusing processed hit lists."""
        if self.done("reconstruct"):
            return
        catalog=self.read(self.c["catalog"])
        paths,checks,mapping,records=[],[],[],[]
        for number,assay,sheet in [(1,"LDL_rich","LP-rich_gene"),(2,"LDL_depleted","LP-depl_gene")]:
            raw=self.raw_input(self.c["raw_emmer"]+f"/ldl_primary_table_S{number}.xlsx")
            source=sheet_table(read_xlsx_sheet(raw,sheet),{"id","neg|fdr","pos|fdr"})
            source["source_record"]=source.source_excel_row.astype(str)
            audit=identifier_channels(source,catalog,symbol="id")
            joined=source.merge(audit,on="source_record",validate="one_to_one")
            neg,pos=(pd.to_numeric(joined[column],errors="coerce") for column in ["neg|fdr","pos|fdr"])
            joined["numeric_valid"]=np.isfinite(neg)&np.isfinite(pos)&neg.between(0,1)&pos.between(0,1)
            joined["eligible_audit"]=joined.identity_eligible & joined.numeric_valid
            joined["author_decrease_FDR_hit"]=neg.lt(.05)&joined.numeric_valid
            joined["author_increase_FDR_hit"]=pos.lt(.05)&joined.numeric_valid
            joined["exclusion_reason"]=joined.identifier_reason
            joined.loc[joined.exclusion_reason.eq("") & ~joined.numeric_valid,"exclusion_reason"]="invalid_source_numeric"
            selected=joined.loc[joined.eligible_audit].copy()
            old=self.read(self.c["reconstructed"]+"/"+assay+".parquet")
            self._compare(assay,selected,old,["neg|fdr","pos|fdr","neg|lfc","pos|lfc"],checks)
            joined["assay_id"]=assay
            paths.append(self.save("raw_audit/"+assay,joined))
            mapping.append(joined[["assay_id","source_record","original_symbol","original_explicit_id","gene_id",
                "identifier_reason","identity_eligible","symbol_channel","symbol_independently_agrees","duplicate_canonical_gene","eligible_audit","exclusion_reason"]])
            records.append(dict(assay=assay,input_rows=len(source),eligible_rows=len(selected),removed_rows=len(source)-len(selected),
                unresolved_identifiers=int(joined.gene_id.isna().sum()),author_hits=int((selected.author_decrease_FDR_hit|selected.author_increase_FDR_hit).sum())))
            self.count("raw_identity_"+assay,len(source),len(selected),int(joined.gene_id.isna().sum()))
        pages=[]
        for page in range(5):
            path=self.raw_input(self.c["raw_goedeke"]+f"/pubchem_1671195_page_{page:02d}.csv")
            frame=pd.read_csv(path,dtype=str,keep_default_na=False)
            frame["download_page"]=page
            frame["page_record_ordinal"]=np.arange(len(frame))
            pages.append(frame)
        allrows=pd.concat(pages,ignore_index=True)
        headers=allrows.loc[allrows.PUBCHEM_RESULT_TAG.eq("RESULT_TYPE")].copy()
        source=allrows.loc[~allrows.PUBCHEM_RESULT_TAG.eq("RESULT_TYPE")].reset_index(drop=True)
        source["source_record"]=source.index.astype(str)
        source["source_row"]=source.index
        sid_path=self.raw_input(self.c["raw_goedeke"]+"/pubchem_all_sids.json")
        sids=json.loads(sid_path.read_text(encoding="utf-8"))["InformationList"]["Information"][0]["SID"]
        if source.PUBCHEM_SID.duplicated().any() or set(source.PUBCHEM_SID.astype(int))!=set(sids) or len(source)!=len(sids):
            raise ValueError("Incomplete or duplicated PubChem source SID universe")
        primary=source.PUBCHEM_ACTIVITY_OUTCOME.isin(["Active","Inactive"])
        audit=identifier_channels(source,catalog,symbol="Gene Symbol",explicit_id="PUBCHEM_NCBI_GENE_ID",
            duplicate_scope=primary)
        joined=source.merge(audit,on="source_record",validate="one_to_one")
        value_columns=["Robust Z-Score "+str(i) for i in [1,2,3]]
        values=joined[value_columns].apply(pd.to_numeric,errors="coerce")
        joined["numeric_valid"]=np.isfinite(values).all(axis=1)
        joined["effect"]=values.mean(axis=1,skipna=False)
        joined["author_hit"]=joined.PUBCHEM_ACTIVITY_OUTCOME.eq("Active")
        joined["classified_noncontrol"]=joined.PUBCHEM_ACTIVITY_OUTCOME.isin(["Active","Inactive"])
        joined["eligible_audit"]=joined.identity_eligible & joined.numeric_valid & joined.classified_noncontrol
        joined["exclusion_reason"]=joined.identifier_reason
        joined.loc[~joined.classified_noncontrol,"exclusion_reason"]="source_control_or_unclassified"
        joined.loc[joined.exclusion_reason.eq("") & ~joined.numeric_valid,"exclusion_reason"]="invalid_source_numeric"
        selected=joined.loc[joined.eligible_audit].copy()
        old=self.read(self.c["reconstructed"]+"/goedeke2021.parquet")
        self._compare("goedeke2021",selected,old,[*value_columns,"effect","author_hit"],checks)
        rules,correlations=replicate_rules(selected[value_columns].reset_index(drop=True),selected.author_hit.reset_index(drop=True))
        rules=pd.concat([selected[["source_record","PUBCHEM_SID","gene_id","Gene Symbol","Plate Name","Well-Location",*value_columns]].reset_index(drop=True),rules],axis=1)
        rules["current_gene_symbol"]=rules.gene_id.map(catalog.set_index("gene_id").gene_symbol)
        joined["assay_id"]="goedeke2021"
        mapping.append(joined[["assay_id","source_record","original_symbol","original_explicit_id","gene_id",
            "identifier_reason","identity_eligible","symbol_channel","symbol_independently_agrees","duplicate_canonical_gene","eligible_audit","exclusion_reason"]])
        records.append(dict(assay="goedeke2021",input_rows=len(source),eligible_rows=len(selected),removed_rows=len(source)-len(selected),
            unresolved_identifiers=int(joined.gene_id.isna().sum()),author_hits=int(selected.author_hit.sum())))
        paths.extend([self.save("raw_audit/goedeke2021",joined),self.save("PubChem_type_rows",headers),
            self.save("identifier_channel_audit",pd.concat(mapping,ignore_index=True)),
            self.save("source_row_accounting",pd.DataFrame(records),readable=True),
            self.save("reproduction_checks",pd.DataFrame(checks),readable=True),
            self.save("replicate_rule_audit",rules),self.save("replicate_correlations",correlations,readable=True),
            self.save("classification_disagreements",rules.loc[rules.strict_rule_disagrees_with_author.fillna(False)],readable=True)])
        summary=dict(PubChem_SID_complete=True,source_rows=len(source),classified_eligible_genes=len(selected),
            original_eligible_Active=int(selected.author_hit.sum()),strict_two_replicates_hits=int(rules.rule_two_replicates_strict.sum()),
            rule_disagreements=int(rules.strict_rule_disagrees_with_author.sum()),
            author_Active_but_not_written_rule=int((rules.author_active&~rules.rule_two_replicates_strict).sum()),
            written_rule_but_author_Inactive=int((~rules.author_active&rules.rule_two_replicates_strict).sum()),
            inclusive_rule_disagreements=int(rules.inclusive_rule_disagrees_with_author.sum()),
            valid_cell_count_available=False,labels_overridden=False,all_reproduction_checks_passed=all(c["passed"] for c in checks),
            independent_symbol_confirmation_genes=int(selected.symbol_independently_agrees.sum()),
            authoritative_ID_without_unique_symbol_confirmation=int((~selected.symbol_independently_agrees).sum()))
        p=self.out/"source_integrity.json"
        write_json(p,summary)
        paths.append(p)
        self.count("PubChem_nondata_type_rows",len(allrows),len(source))
        self.count("PubChem_SID_records",len(sids),len(source))
        self.count("raw_identity_goedeke2021",len(source),len(selected),int(joined.gene_id.isna().sum()))
        self.count("source_rule_comparison",len(selected),len(rules))
        self.complete("reconstruct",paths,raw_identity_and_numeric_reproduced=True,source_rule_disagreements=summary["rule_disagreements"])

    def compatibility(self) -> None:
        """Audit all assay pairs and preserve quote-level source method evidence."""
        if self.done("compatibility"):
            return
        facts=self.read(self.c["facts"])
        registry=self.read(self.c["registry"])
        continuous,binary=endpoint_pairs(facts,registry)
        studies=study_hit_pairs(facts,registry)
        if len(continuous)!=len(registry)*(len(registry)-1)//2:
            raise ValueError("Incomplete all-condition compatibility audit")
        integrity=json.loads(self.input(self.out/"source_integrity.json").read_text(encoding="utf-8"))
        contract=source_use_contract(registry,rule_disagreements=integrity["rule_disagreements"])
        desc_path=self.raw_input(self.c["raw_goedeke"]+"/pubchem_1671195_description.json")
        desc=json.loads(desc_path.read_text(encoding="utf-8"))["PC_AssayContainer"][0]["assay"]["descr"]
        if desc["aid"]["id"]!=1671195:
            raise ValueError("PubChem assay metadata identity differs")
        snippets=[]
        for field in ["name","description","protocol","comment"]:
            values=desc[field] if isinstance(desc[field],list) else [desc[field]]
            for number,value in enumerate(values):
                snippets.append(dict(source="PubChem_AID1671195",source_path=desc_path.relative_to(self.root).as_posix(),
                    locator=f"PC_AssayContainer[0].assay.descr.{field}[{number}]",text=value,source_sha256=file_hash(desc_path)))
        for filename,source_id in [("goedeke2021_fulltext.xml","PMID34750386"),("lucero2022_fulltext.xml","PMID34902367")]:
            path=self.raw_input(self.c["raw_goedeke"]+"/"+filename)
            tree=ET.parse(path)
            for number,paragraph in enumerate(tree.findall(".//p")):
                text="".join(paragraph.itertext())
                if any(token in text.lower() for token in ["screening","robust z","robust-z","knockout","crispr","ldl uptake","genome-wide"]):
                    snippets.append(dict(source=source_id,source_path=path.relative_to(self.root).as_posix(),
                        locator=f"all_p_paragraph_ordinal:{number}",text=text,source_sha256=file_hash(path)))
        path=self.raw_input(self.c["raw_hamilton"]+"/hamilton2023_fulltext.xml")
        for number,paragraph in enumerate(ET.parse(path).findall(".//p")):
            text="".join(paragraph.itertext())
            if any(token in text.lower() for token in ["ko-library 1","ko-library 3","gwas","serum-starved condition"]):
                snippets.append(dict(source="PMID37228746",source_path=path.relative_to(self.root).as_posix(),
                    locator=f"all_p_paragraph_ordinal:{number}",text=text,source_sha256=file_hash(path)))
        # Author-label benchmark is retained; this is a source-use version, not new labels.
        version=facts.merge(contract[["assay_id","unconditional_pooled_binary_training_eligible",
            "retrospective_endpoint_eligible","rule_disagreements_requiring_source_clarification","reason"]],on="assay_id",validate="many_to_one")
        version["source_label_rewritten"]=False
        version["data_version"]=self.c["run_id"]
        quality=pd.DataFrame([dict(check="all_13_assays_preserved",passed=len(registry)==13),
            dict(check="all_111530_facts_preserved",passed=len(version)==111530),
            dict(check="no_duplicate_assay_gene",passed=not version.duplicated(["assay_id","gene_id"]).any()),
            dict(check="all_source_reproduction_passed",passed=integrity["all_reproduction_checks_passed"]),
            dict(check="written_rule_matches_author_everywhere",passed=integrity["rule_disagreements"]==0),
            dict(check="valid_cell_count_available_for_toxicity_filter",passed=integrity["valid_cell_count_available"]),
            dict(check="new_labels_written",passed=False)])
        quality["check_kind"]=["integrity"]*4+["unresolved_source_rule","missing_source_field","expected_no_mutation"]
        if not quality.loc[quality.check_kind.eq("integrity"),"passed"].all():
            raise ValueError("Data integrity audit failed")
        self.count("complete_functional_facts_with_role_contract",len(facts),len(version))
        self.count("all_condition_pairs",len(registry)*(len(registry)-1)//2,len(continuous))
        self.count("condition_level_binary_direction_pairs",len(binary),len(binary))
        self.count("study_level_binary_direction_pairs",len(studies),len(studies))
        self.complete("compatibility",[self.save("all_condition_effect_pairs",continuous,readable=True),
            self.save("all_condition_hit_pairs",binary,readable=True),
            self.save("study_hit_pairs",studies,readable=True),
            self.save("source_use_contract",contract,readable=True),self.save("functional_facts_role_version",version),
            self.save("method_source_passages",pd.DataFrame(snippets)),self.save("quality_status",quality,readable=True)],
            papers_merged_as_interchangeable_labels=False,source_rule_clarification_required=True)

    def report(self) -> None:
        """Write the measured findings and the dependency-ordered next actions."""
        if self.done("report"):
            return
        integrity=json.loads(self.input(self.out/"source_integrity.json").read_text(encoding="utf-8"))
        tests=json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        counts=self.read(self.proc/"source_row_accounting.parquet")
        correlations=self.read(self.proc/"replicate_correlations.parquet")
        pairs=self.read(self.proc/"all_condition_effect_pairs.parquet")
        binary=self.read(self.proc/"all_condition_hit_pairs.parquet")
        studies=self.read(self.proc/"study_hit_pairs.parquet")
        lines=["# 数据问题定位：原始记录、标签口径与实验差异", "",f"运行：`{self.c['run_id']}`。完成完整方案D0—D2；未生成新预测、未改作者标签、未替换C0。", "",
            "## 实际核验结果", "", "| 原始表 | 输入记录 | 合格基因 | 排除记录 | 未解析ID记录 | 作者命中 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in counts.itertuples(index=False):
            lines.append(f"| {row.assay} | {row.input_rows} | {row.eligible_rows} | {row.removed_rows} | {row.unresolved_identifiers} | {row.author_hits} |")
        lines += ["", "从原XLSX/CSV重取记录，NCBI显式ID与符号分别解析，逐基因复核历史数值、原作者分类和完整实测总体。检查全部通过，PubChem SID全集无缺失或重复。没有发现本轮覆盖的主要原始表被错位拼接、数值错读或当前身份映射改变；这不代表已证明所有历史数据和生物学标签正确。",
            f"Goedeke显式ID同时获得当前符号/唯一别名确认的合格基因为{integrity['independent_symbol_confirmation_genes']:,}，没有唯一符号确认但显式ID有效的为{integrity['authoritative_ID_without_unique_symbol_confirmation']:,}。所有源记录、未映射、冲突和canonical重复均保留，不靠名字相似度救回。", "",
            "## 作者分类与文字规则的差异", "", f"在{integrity['classified_eligible_genes']:,}个合格基因中，PubChem原Active={integrity['original_eligible_Active']:,}；按其说明的至少两个重复robust-z>2或<-2重算为{integrity['strict_two_replicates_hits']:,}。共{integrity['rule_disagreements']}条不一致，其中原Active但不满足该重算规则{integrity['author_Active_but_not_written_rule']}条，重算满足但原Inactive为{integrity['written_rule_but_author_Inactive']}条。",
            f"阈值改成≥2/≤−2后仍有{integrity['inclusive_rule_disagreements']}条差异，因此仅阈值边界无法解释。完整差异表保留三个原始重复、SID、基因、孔位和作者状态；没有替换原作者分类。",
            "PubChem另提到有效细胞数<500的毒性过滤，但当前导出没有有效细胞计数，无法从现有表完整重建最终判定。此为缺失字段和待澄清口径，不能认定所有197条都是错误，也不能声称毒性已经解释全部差异。", "",
            "## RNAi内部重复", "", "| 重复对 | 共同基因 | Spearman |", "| --- | ---: | ---: |"]
        for row in correlations.itertuples(index=False):
            lines.append(f"| {row.left_replicate}/{row.right_replicate} | {row.common_rows} | {row.spearman:.6f} |")
        lines += ["", "内部重复有较强秩一致性，低跨研究重合不能简单解释为这份RNAi表所有测量都随机。重复是技术筛选重复，不是独立论文或患者。", "",
            "## 跨条件诊断", "", f"全13条件的{len(pairs)}对连续描述、{len(binary)}条方向命中比较均保存；未只挑相关高的条件，未按相关方向翻转原效应。下表列三个核心研究及Emmer内部条件的全部配对。", "",
            "| 左条件 | 右条件 | 共同实测 | 原有符号效应Spearman |", "| --- | --- | ---: | ---: |"]
        focus={"LDL_rich","LDL_depleted","goedeke2021","lucero2022"}
        for row in pairs.loc[pairs.left_assay.isin(focus)&pairs.right_assay.isin(focus)].itertuples(index=False):
            lines.append(f"| {row.left_assay} | {row.right_assay} | {row.shared_measured_genes} | {row.signed_effect_spearman:.6f} |")
        lines += ["", "Emmer此处是MAGeCK负选择LFC描述，不是给双方向FDR命中另行定义效应。不同干预/培养/量纲的相关不能直接当生物复现率，更不能把近0相关等同映射错误。", "",
            "论文条件并集的命中对照如下。共同总体只使用两边都测过的基因；并集不代表同条件复现，独立分配期望只作描述。", "",
            "| 左论文 | 右论文 | 共同实测 | 左命中 | 右命中 | 重合 | 独立分配期望 | Jaccard |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in studies.loc[studies.direction.eq("any")].itertuples(index=False):
            lines.append(f"| {row.left_study} | {row.right_study} | {row.shared_measured_genes} | {row.left_author_hits} | {row.right_author_hits} | {row.overlap_author_hits} | {row.independence_expected_hits:.4f} | {row.hit_Jaccard:.6f} |")
        lines += ["",
            "## 现在可用的数据版本", "", "所有111,530条功能事实和13条件仍在。新role版本逐条标明：可继续作为原作者定义的回顾评价；不得无条件混成通用二元训练标签；Goedeke分类口径需澄清；Hamilton保留定向文库旁证；Lucero/Kraehling只保留连续终点。未测不补阴性。",
            "低重合、分类口径差异和实验不匹配是三类问题。本轮排查了主要表的原始记录/映射错误，记录了源分类不一致；尚不能给每项实验差异分配因果贡献，故没有声称已经修好模型效果。", "",
            "## 接下来依赖顺序", "", "1. D3优先补作者最终分类所需的原始QC/最终名单及一项完整同端点筛选；已阻断的仓储入口不自动重试。新增资料到位后独立审映射、完整总体和来源重叠。",
            "2. 数据资格满足后再冻结D4输入适配。保持表型持续约束，不再直接50:50混合不兼容论文；原C0、查表、随机/错配、完整总体与无借用阳性范围都保留。",
            "3. 若有可重复排序增益，D5另算模块结构稳定性、匹配HPO特异性、来源删除和节点贡献；排序改善不自动证明机制。",
            "完整D0—D5方案见`docs/cardio_data_resolution_plan_20261117.md`，包含尿酸/炎症支线、公开补缺来源与服务器迁移。", "",
            "## 验收", "", f"全套测试：{tests['summary']}。默认C0和上轮排序结果保持原封存；本轮是审计和角色版本，不产生新的AP提升数字。",
            "关键文件：source_integrity.json、source_row_accounting.csv、classification_disagreements.csv、all_condition_effect_pairs.csv、all_condition_hit_pairs.csv、study_hit_pairs.csv、source_use_contract.csv、quality_status.csv；完整逐记录表见配置processed目录。",
            "复现：`python scripts/run_cardio_label_resolution.py`；只读核验：`python scripts/run_cardio_label_resolution.py --stage verify`。封存路径为仓库相对路径，迁移需复制清单全部输入/输出。", ""]
        p=self.out/"report_zh.md"
        p.write_text("\n".join(lines),encoding="utf-8")
        self.count("condition_contracts",13,13)
        self.complete("report",[p],data_audit_complete=True,labels_rewritten=False,new_predictions=False)

    def seal(self) -> None:
        """Capture the new finite audit package without touching its parents."""
        for stage in ["freeze","reconstruct","compatibility","test","report"]:
            if not self.done(stage):
                raise ValueError("Incomplete audit stage "+stage)
        for name in ["tests/cardio_system/test_label_resolution.py","CARDIO_LABEL_RESOLUTION_ENTRY.md",
                "src/phenotype_network_v0/evaluation/cardio_optimization.py"]:
            self.input(name)
        paths=[p for folder in (self.proc,self.out) for p in folder.rglob("*") if p.is_file() and p.name!="completion_manifest.json"]
        write_json(self.out/"completion_manifest.json",dict(run_id=self.c["run_id"],inputs=self.inputs,
            outputs=relative_hashes(self.root,paths),runtime=runtime_versions(),new_predictions=False,
            new_blind_validation=False,default_changed=False,labels_overridden=False,stages_completed=["D0","D1","D2"]))
        self.verify()

    def run(self, stage: str="all") -> None:
        """Run a bounded audit and stop after its reviewable delivery is complete."""
        if stage=="verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        stages=dict(freeze=self.freeze,reconstruct=self.reconstruct,compatibility=self.compatibility,test=self.tests,report=self.report)
        if stage!="all" and stage not in stages:
            raise ValueError("Unknown source audit stage")
        for name,action in stages.items():
            action()
            if stage==name:
                return
        self.seal()
