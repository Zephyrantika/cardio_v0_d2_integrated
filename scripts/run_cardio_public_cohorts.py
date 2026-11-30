"""Materialize two genuinely paired public data lines and audit alternatives."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.public_cohorts import (
    map_geo_probes, parse_geo_metadata, read_geo_expression, read_nhanes_mortality,
)

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/public_cohort_review/cohort_review_20261030_v1'
DATA=ROOT/'data/processed/cardio_public_cohorts/cohort_review_20261030_v1'
OUT=ROOT/'outputs/cardio_public_cohorts/cohort_review_20261030_v1'
PARENT=ROOT/'data/processed/cardio_data_line/data_line_20261030_v1'


def save(name: str, frame: pd.DataFrame) -> None:
    """Write a public processed table with structured dimension logging."""
    frame.to_parquet(DATA/(name+'.parquet'),index=False)
    configure_logger().info(json.dumps({'table':name,'rows':len(frame),'columns':len(frame.columns)}))


def build() -> dict[str, Any]:
    """Build paired tables without merging people across independent cohorts."""
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    inputs=sorted([p for p in RAW.iterdir() if p.is_file()])+[
        PARENT/'candidate_dimension.parquet',PARENT/'participant_signals.parquet',PARENT/'participant_inclusion_audit.parquet',
        PARENT/'participant_measurement_links.parquet',ROOT/'src/cardio_mechanism_system/public_cohorts.py',Path(__file__)]
    frozen={p.relative_to(ROOT).as_posix():{'sha256':file_hash(p),'bytes':p.stat().st_size} for p in inputs}
    freeze_path=OUT/'input_freeze.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text(encoding='utf-8'))!=frozen:
        raise ValueError('Cohort inputs changed; use new run')
    write_json(freeze_path,frozen)
    candidates=pd.read_parquet(PARENT/'candidate_dimension.parquet')
    metadata=[];fields=[]
    for acc in ['GSE135134','GSE90074','GSE56045']:
        wide,long=parse_geo_metadata((RAW/(acc+'_metadata_header.txt')).read_text(encoding='utf-8'),acc)
        save(acc+'_public_samples',wide);save(acc+'_sample_field_audit',long)
        metadata.append({'accession':acc,'samples':len(wide),'fields':list(wide.columns),
                         'contains_ldl_c':False,'contains_uric_acid':False,'contains_crp':False,
                         'finding':'three_requested_biomarkers_absent_from_downloaded_GEO_sample_characteristics'})
        for col in long.field.unique():
            values=long.loc[long.field.eq(col),'value_original']
            numeric=pd.to_numeric(values,errors='coerce')
            fields.append({'accession':acc,'field':col,'sample_rows':len(values),
                           'numeric_available':int(numeric.notna().sum()),
                           'missing_or_nonnumeric':int(numeric.isna().sum()),
                           'source_scope':'actual_downloaded_GEO_header'})
    save('candidate_cohort_field_inventory',pd.DataFrame(fields))
    write_json(OUT/'actual_public_field_audit.json',metadata)

    mesa,long=parse_geo_metadata((RAW/'GSE56045_metadata_header.txt').read_text(encoding='utf-8'),'GSE56045')
    mesa['cohort_id']='MESA_GSE56045_public'
    mesa['subject_id']=mesa.sample_id  # Local public sample identity; not a dbGaP/MESA subject crosswalk.
    mesa['subject_identity_scope']='one_public_expression_sample_per_participant_as_reported_no_reidentification'
    mesa['expression_sampling_context']='Exam5_as_described_in_GEO'
    mesa['age_time_context']='Exam1_as_described_in_GEO_not_assumed_expression_visit'
    for col in ['age','plaque','cac','bcell','tcell','nkcell','neutro']:
        mesa[col+'_numeric']=pd.to_numeric(mesa[col],errors='coerce')
    mesa['three_requested_biomarkers_available']=False
    mesa['IVUS_available']=False
    mesa['outcome_timing_verified']=False
    mesa['prospective_prediction_claimed']=False
    if not mesa.plaque_numeric.dropna().between(0,12).all() or mesa.cac_numeric.dropna().lt(0).any():
        raise ValueError('Unexpected published atherosclerosis values')
    save('mesa_subjects',mesa)
    outcome_parts=[]
    for field,definition in [('plaque','published_plaque_score_0_to12_timing_not_verified'),
                             ('cac','published_coronary_artery_calcium_score_timing_not_verified')]:
        outcome_parts.append(pd.DataFrame({'sample_id':mesa.sample_id,'endpoint_id':field,
            'value_original':mesa[field],'value':mesa[field+'_numeric'],
            'observed':mesa[field+'_numeric'].notna(),'definition':definition,
            'not_IVUS':True,'analysis_role':'association_endpoint_not_expression_model_predictor',
            'outcome_time_verified':False}))
    save('mesa_atherosclerosis_outcomes',pd.concat(outcome_parts,ignore_index=True))
    raw_matrix=RAW/'GSE56045_series_matrix.txt.gz'
    matrix=read_geo_expression(raw_matrix,mesa.sample_id.tolist())
    save('mesa_expression_by_probe',matrix)
    # Header downloaded separately must be identical to the complete matrix header.
    with gzip.open(raw_matrix,'rt',encoding='utf-8') as stream:
        lines=[]
        for line in stream:
            lines.append(line)
            if line.startswith('!series_matrix_table_begin'):break
    if ''.join(lines)!=(RAW/'GSE56045_metadata_header.txt').read_text(encoding='utf-8'):
        raise ValueError('Matrix metadata changed between header audit and full acquisition')
    with gzip.open(RAW/'GPL10558.annot.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('!platform_table_begin'):break
        else:raise ValueError('Missing platform annotation table')
        annotation=pd.read_csv(stream,sep='\t',comment='!',dtype=str,low_memory=False)
    probe_map=map_geo_probes(annotation,candidates)
    if not set(matrix.probe_id).issubset(set(probe_map.probe_id)):raise ValueError('Matrix probes absent from platform')
    probe_map['present_in_expression_matrix']=probe_map.probe_id.isin(matrix.probe_id)
    save('mesa_probe_gene_mapping_audit',probe_map)
    eligible=probe_map.loc[probe_map.eligible_gene_mapping & probe_map.present_in_expression_matrix,['probe_id','gene_id']]
    joined=eligible.merge(matrix,on='probe_id',validate='one_to_one')
    gene_expression=joined.drop(columns='probe_id').groupby('gene_id',sort=True).median(numeric_only=True).reset_index()
    save('mesa_expression_by_gene',gene_expression)
    aggregation=joined.groupby('gene_id').agg(probe_count=('probe_id','size'),probe_ids=('probe_id',list)).reset_index()
    aggregation['aggregation']='unweighted_per_sample_median_of_all_uniquely_mapped_probes'
    aggregation['selected_by_outcome']=False
    save('mesa_gene_aggregation',aggregation)
    feature_covariates=mesa[['sample_id','age_numeric','racegendersite','bcell_numeric','tcell_numeric','nkcell_numeric','neutro_numeric']].copy()
    feature_covariates['age_time_context']='Exam1_not_expression_visit'
    save('mesa_covariates_not_outcomes',feature_covariates)
    node_members=pd.read_parquet(PARENT/'module_gene_membership.parquet')
    coverage=node_members.merge(aggregation[['gene_id','probe_count']],on='gene_id',how='left',validate='many_to_one')
    coverage['expression_measured']=coverage.probe_count.notna()
    coverage['endpoint_role']='module_expression_association_with_plaque_or_CAC_not_three_biomarker_validation'
    save('mesa_module_gene_coverage',coverage)

    mortality=pd.concat([
        read_nhanes_mortality(RAW/'NHANES_2015_2016_MORT_2019_PUBLIC.dat','2015-2016'),
        read_nhanes_mortality(RAW/'NHANES_2017_2018_MORT_2019_PUBLIC.dat','2017-2018')],ignore_index=True)
    save('nhanes_mortality_source_rows',mortality)
    people=pd.read_parquet(PARENT/'participant_signals.parquet')
    paired=people[['participant_id','cycle']].merge(mortality.drop(columns='cycle'),on='participant_id',how='left',validate='one_to_one',indicator=True)
    if not paired._merge.eq('both').all():raise ValueError('No exact mortality match for existing participant')
    paired=paired.drop(columns='_merge')
    paired['eligible_for_followup']=paired.ELIGSTAT.eq(1)
    paired['all_cause_event']=paired.MORTSTAT.eq(1).astype('boolean').mask(~paired.eligible_for_followup)
    # Preserve unknown death causes; this registry does not train cause-specific models.
    paired['disease_of_heart_death_record']=paired.UCOD_LEADING.eq(1).astype('boolean').mask(~paired.eligible_for_followup)
    paired['cerebrovascular_death_record']=paired.UCOD_LEADING.eq(5).astype('boolean').mask(~paired.eligible_for_followup)
    paired['followup_exclusion']=np.where(paired.eligible_for_followup,'','ELIGSTAT_not_1_no_mortality_label')
    save('nhanes_paired_mortality_registry',paired)
    audit=pd.read_parquet(PARENT/'participant_inclusion_audit.parquet')
    covcols=['participant_id','RIDAGEYR','RIAGENDR','BMXBMI','SDMVSTRA','SDMVPSU','WTSAF2YR','cholesterol_medication_status']
    clinical=people.merge(audit[covcols].drop(columns=['SDMVSTRA','SDMVPSU','WTSAF2YR']),on='participant_id',validate='one_to_one')
    save('nhanes_inputs_and_covariates',clinical)

    n_eligible=int(paired.eligible_for_followup.sum())
    summary={'run_id':'cohort_review_20261030_v1','mesa_samples':len(mesa),
        'mesa_expression_probes':len(matrix),'mesa_gene_mapped_probes':len(joined),'mesa_current_genes':len(gene_expression),
        'mesa_expression_values':int(matrix.shape[0]*(matrix.shape[1]-1)),
        'mesa_plaque_observed':int(mesa.plaque_numeric.notna().sum()),'mesa_CAC_observed':int(mesa.cac_numeric.notna().sum()),
        'mesa_both_outcomes':int(mesa[['plaque_numeric','cac_numeric']].notna().all(axis=1).sum()),
        'mesa_unmapped_or_ambiguous_matrix_probes':len(matrix)-len(joined),
        'mesa_current_module_members_measured':int(coverage.expression_measured.sum()),
        'nhanes_input_people':len(paired),'nhanes_followup_eligible':n_eligible,
        'nhanes_followup_ineligible':len(paired)-n_eligible,'nhanes_all_cause_deaths':int(paired.all_cause_event.sum()),
        'nhanes_disease_of_heart_death_records':int(paired.disease_of_heart_death_record.sum()),
        'nhanes_followup_end':'2019-12-31','cohorts_merged_as_same_people':False,
        'all_requested_biomarkers_plus_omics_plus_IVUS_in_one_open_file_verified':False,
        'new_accuracy_claimed':False,'clinical_mechanism_validation_claimed':False}
    write_json(OUT/'summary.json',summary)
    write_json(OUT/'processing_qc.json',{
        'matrix':{'input_probes':len(matrix),'mapped_probes':len(joined),'excluded_from_gene_aggregation':len(matrix)-len(joined),
                  'output_genes':len(gene_expression),'removed_raw_rows':0,'mapping_policy':'single_published_current_NCBI_Gene_ID_only',
                  'unresolved_probe_audit':'mesa_probe_gene_mapping_audit.parquet'},
        'mortality':{'source_rows':len(mortality),'paired_existing_input_people':len(paired),
                     'unmatched_people':0,'ineligible_for_followup':len(paired)-n_eligible,'outcome_not_in_input_features':True},
        'all_public_sample_fields_preserved':True,'expression_normalization':'inherited_author_quantile_normalized_values',
        'new_expression_gene_summary':'median_all_uniquely_mapped_probes_no_outcome_selection'})
    cohort_report(summary)
    return summary


def cohort_report(s: dict[str,Any]) -> None:
    """Explain actual coverage rather than promised cohort catalogue coverage."""
    text=f'''# 大型公开队列：哪些真的能串起来

核对与处理日期：2026年10月30日。

**优先采用一套主队列覆盖大部分需求，这个方向合理。但本次核验没有找到已确认可直接下载、同时含三项化验、同人分子数据和IVUS的完整大型数据包。** 不把“队列有这个字段”写成“公开下载的文件也有”。

## 对比结果

| 资源 | 可连接的数据 | 当前获取情况 | 对项目的用途和缺口 |
| --- | --- | --- | --- |
| NHANES 2015—2018 | LDL-C、尿酸、hs-CRP、协变量、同人死亡随访 | 已有4,289人三项输入；本次接入其中4,272人可用随访 | 三指标与结局主线可运行；缺同人转录组与IVUS |
| MESA GSE56045 | 1,202人单核细胞表达、斑块字段、CAC及部分协变量 | 全部公开表达矩阵与样本表已实际下载和处理 | 可作机制模块与动脉粥样硬化表型的同人关联子任务；本下载没有三项化验 |
| METSIM GSE135134 | 434名男性脂肪组织RNA-seq、年龄、BMI、批次等 | 已核对全部434个公开样本表字段 | 公共样本表没有LDL-C、尿酸、CRP；不能因原队列有化验就补写 |
| SAMARA GSE90074 | 143人外周血单核细胞表达、CAD分级、部分病史 | 已核对公开样本表 | 可作较小的CAD表达关联资料；缺三项数值，不作为大型主队列 |
| STARNET | 冠心病多组织RNA、遗传、临床指标及病变严重度 | 同人完整数据需申请dbGaP；公开论文有LDL、CRP与SYNTAX/Duke等记录 | 方法学最贴近draft的候选之一；尿酸和可获子集仍需查数据字典，不能直接宣称三指标齐全 |
| UK Biobank | 三项生化、遗传、组学子集、影像与医疗结局 | 需机构研究申请及平台权限；本次未获取个体数据 | 大规模全面资源，但各模态重叠人数须另查，不能当当前立即可用数据；常规影像不等于IVUS |

依据：[CDC公开死亡随访](https://www.cdc.gov/nchs/linked-data/mortality-files/index.html)、[GSE56045](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56045)、[GSE135134](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135134)、[GSE90074](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90074)、[STARNET原研究及数据可用性](https://pmc.ncbi.nlm.nih.gov/articles/PMC9583458/)、[STARNET后续组学研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC11839005/)、[UKB申请](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/)、[UKB LDL](https://biobank.ndph.ox.ac.uk/ukb/field.cgi?id=30780)、[UKB尿酸](https://biobank.ndph.ox.ac.uk/ukb/field.cgi?id=30880)、[UKB CRP](https://biobank.ndph.ox.ac.uk/ukb/field.cgi?id=30710)。UKB申请政策会变动：本次官方页面写明新申请暂停、计划2026年晚些时候恢复，不能承诺马上获得。

## 已经实际补上的两条线

### 人体输入与结局：NHANES同人连接

现有{s['nhanes_input_people']:,}人按周期+SEQN与CDC公开死亡表一对一连接，{s['nhanes_followup_eligible']:,}人可用，{s['nhanes_followup_ineligible']}人不满足随访资格，保留缺失而非填为存活。记录到{s['nhanes_all_cause_deaths']}例全因死亡、{s['nhanes_disease_of_heart_death_records']}例心脏疾病死因记录。公开随访截至{s['nhanes_followup_end']}，近年周期的随访较短，不能期待很多事件。

```mermaid
flowchart LR
  A[同一NHANES参与者三项化验] --> B[既有参考编码与推断]
  B -. 后续预先固定统计检验 .-> C[同人死亡随访]
  A --> D[年龄性别BMI用药与抽样设计]
```

这让同人结局成为可用数据，但本次仅登记和整理，尚未训练、校准或验证临床模型。机制真值和IVUS仍缺失。不能把当前图机制输出的死亡关联直接等同机制因果证据。全因死亡127例、心脏死因33例也限制了后续模型复杂度。

CDC说明：公开文件部分随访时长或死因经过扰动，存活状态未扰动；2022年随访是受限访问，本次用的是2019公开版。死因定义与“心血管复合事件”不同。结局表独立保存，不进入输入编码或任何当前特征。

### 机制模块与病变表型：MESA同样本连接

已下载完整公开归一化矩阵，{s['mesa_expression_probes']:,}探针×{s['mesa_samples']:,}样本（{s['mesa_expression_values']:,}个测量位置）。采用平台公布的唯一且在当前候选目录中的NCBI Gene编号，{s['mesa_gene_mapped_probes']:,}探针可映射，汇总成{s['mesa_current_genes']:,}基因；{s['mesa_unmapped_or_ambiguous_matrix_probes']:,}个无唯一当前基因的探针保留审计。多个探针对同一基因取逐人中位数，不按结局挑探针，不重新归一化。原探针矩阵仍保留。

斑块字段有{s['mesa_plaque_observed']:,}人可用，CAC有{s['mesa_CAC_observed']:,}人，两者均有{s['mesa_both_outcomes']:,}人。公开字段的确切测量时间未完整核实，因此仅定义为后续横断面/观察性关联资料，不称前瞻性预测；GEO说明表达来自Exam5，年龄描述来自Exam1，年龄不自动视为表达当时年龄。这里的plaque/CAC不是冠脉IVUS。

```mermaid
flowchart LR
  A[同一GSM样本单核细胞表达] --> B[既有模块在该人的表达汇总]
  B -. 下一步预注册后检验 .-> C[该样本配套plaque/CAC]
  K[既有冻结模块与基因] --> B
```

已生成现有模块的表达覆盖表，下一步可以先检查模块成员覆盖、表达变异和预定义模块分数，再评估与公开病变字段的关联。**尚未进行该关联分析**，不能提前说能提高效果。缺少三指标意味着它不能独立验证“三化验→机制→结局”的全链。

## 如何选择主数据

在当前“无需申请、立即可下载”的约束下，建议NHANES继续承担三表型与真实结局主线，MESA成为机制层最集中的配套验证队列；外部细胞筛选只保留为基因功能参照。它们各自按本队列编号连接，不把NHANES人和MESA人进行虚假配对。

如果必须在同一批人中尽量覆盖临床指标、分子机制和病变，应优先评估STARNET的机构申请条件与数据字典；若更看重大样本三指标与多模态结局，则评估UK Biobank。没有取得权限前不以其替代现有公开方案，也不请求用户反复确认常规处理步骤。

## 文件

处理目录：`{DATA.as_posix()}`。

- `mesa_subjects / mesa_atherosclerosis_outcomes`：真实样本键及配套表型；缺失保留。
- `mesa_expression_by_probe / mesa_expression_by_gene / mesa_probe_gene_mapping_audit / mesa_gene_aggregation`：原矩阵、基因汇总及完整映射依据。
- `mesa_module_gene_coverage`：现有模块在该队列的覆盖。
- `nhanes_inputs_and_covariates / nhanes_paired_mortality_registry`：人体输入和结局分别保存。
- `candidate_cohort_field_inventory`：实际核对的三个GEO样本表字段。

全部是Parquet；构建命令：`.venv/python.exe scripts/run_cardio_public_cohorts.py`。这次补上数据与连接，不生成新的模型性能数字。
'''
    (OUT/'大型公开队列筛选与实际接入.md').write_text(text,encoding='utf-8')


if __name__=='__main__':build()
