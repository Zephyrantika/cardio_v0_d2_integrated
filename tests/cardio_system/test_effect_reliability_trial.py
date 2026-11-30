"""Small fixtures exercise real repeat structure and scale-qualification decisions."""
import gzip
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.effect_reliability_trial import TARGETS,condition_pairs,package_record,repeat_sensitivity


def fixture_data() -> tuple[pd.DataFrame,pd.DataFrame]:
    columns=[f"s{i}" for i in range(12)]
    matrix=np.tile(np.arange(12,dtype=float),(8,1))
    expression=pd.DataFrame(matrix,columns=columns);expression.insert(0,"gene_id",[str(i) for i in range(8)])
    samples=pd.DataFrame(dict(sample_id=columns,target=["Native"]*3+[t for t in TARGETS for _ in range(3)],
        primary_analysis=[True]*12,role=["control"]*3+["gene_KO"]*9))
    return expression,samples


def test_repeat_analysis_preserves_three_targets_and_all_genes() -> None:
    expression,samples=fixture_data()
    rows,summary,splits=repeat_sensitivity(expression,samples)
    assert len(rows)==24 and len(summary)==3 and len(splits)==27
    assert summary.removed_genes.sum()==0
    assert rows.all_six_deletions_keep_direction.all()
    altered=expression.copy();altered.loc[0,"s3"]=-100
    changed,_,_=repeat_sensitivity(altered,samples)
    assert not changed.iloc[0].all_six_deletions_keep_direction


def test_nonfinite_or_duplicate_expression_cannot_silently_disappear() -> None:
    expression,samples=fixture_data();expression.loc[0,"s0"]=np.nan
    with pytest.raises(ValueError,match="Nonfinite"):repeat_sensitivity(expression,samples)


def test_continuous_proxy_is_not_subtracted_and_unmatched_gene_retained() -> None:
    assays=["LDL_rich","LDL_depleted"]+[f"hamilton_{lib}_{c}_{t}" for lib in ("17K","7k_hTF") for c in ("SER","SS") for t in ("b12_t12","b37_t37")]
    facts=pd.DataFrame([dict(assay_id=a,study_id="Emmer2021" if a.startswith("LDL") else "Hamilton2023",gene_id=g,
        effect=float(i),effect_scale="MAGeCK_reported_LFC" if a.startswith("LDL") else "MAGeCK_LFC_minFDR_signed_proxy",
        detected_decrease=False,detected_increase=False) for a in assays for i,g in enumerate(["1","2","3"])])
    facts=facts.loc[~(facts.assay_id.eq("LDL_rich")&facts.gene_id.eq("3"))]
    rows,audit,summary=condition_pairs(facts)
    assert len(audit)==9 and audit.qualified_continuous.sum()==1
    assert audit.unpaired_genes.sum()==1
    assert rows.loc[rows.study_id.eq("Hamilton2023"),"effect_delta_left_minus_right"].isna().all()
    assert not summary.interaction_p_value_generated.any()


def test_official_package_index_selects_exact_name() -> None:
    body=gzip.compress(b"Package: other\nVersion: 1\n\nPackage: limma\nVersion: 2\nFile: limma_2.zip\n")
    assert package_record(body,"limma")["File"]=="limma_2.zip"
    with pytest.raises(ValueError):package_record(body,"statmod")
