"""Evaluate two complete cellular sources after freezing the legacy comparator."""
from __future__ import annotations
import json
from pathlib import Path
from zipfile import is_zipfile
import numpy as np
import pandas as pd
from cardio_mechanism_system.functional_transfer import (
    parse_lucero_pdf,pubchem_primary_frames,continuous_rank_tests,tie_sensitivity,
)
from cardio_mechanism_system.functional_validation import benjamini_hochberg
from cardio_mechanism_system.translation_validation import map_functional_table,module_tests,ranking_tests
from cardio_mechanism_system.io import write_json,file_hash,configure_logger
ROOT=Path(__file__).resolve().parents[1]


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_holdout_round2.json').read_text(encoding='utf-8'))
    out,raw,data=[ROOT/c[k] for k in ['output','raw','processed']]
    if (out/'completion_manifest.json').exists():raise ValueError('Completed run is immutable')
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    for name in ['protocol.json','linear_comparator_protocol.json','linear_prediction_freeze.json']:
        p=json.loads((out/name).read_text(encoding='utf-8'))
        for item in p.get('inputs',p.get('files',[])):
            if file_hash(ROOT/item['path'])!=item['sha256']:raise ValueError('Frozen input changed: '+item['path'])
    for receipt in raw.glob('*.receipt.json'):
        original=receipt.with_name(receipt.name.removesuffix('.receipt.json'))
        if file_hash(original)!=json.loads(receipt.read_text(encoding='utf-8'))['sha256']:raise ValueError('Raw source changed')
    (data/'assays').mkdir(parents=True,exist_ok=True)
    candidates=pd.read_parquet(ROOT/protocol['candidates']);members=set(protocol['module_gene_ids'])
    rankings={k:pd.read_parquet(ROOT/v) for k,v in protocol['rankings'].items()}
    rankings['legacy_linear_fusion']=pd.read_parquet(data/'legacy_linear_fusion_ranking.parquet')
    pages=[pd.read_csv(raw/f'pubchem_1671195_page_{i:02d}.csv',dtype=str,keep_default_na=False) for i in range(5)]
    primary,controls,source_qc=pubchem_primary_frames(pages)
    all_sids=json.loads((raw/'pubchem_all_sids.json').read_text(encoding='utf-8'))['InformationList']['Information'][0]['SID']
    observed=pd.concat([primary,controls]).PUBCHEM_SID.astype(int)
    if len(observed)!=len(all_sids) or set(observed)!=set(all_sids):raise ValueError('Incomplete PubChem universe')
    full,measured,counts=map_functional_table(primary,candidates,symbol='Gene Symbol',ncbi_id='PUBCHEM_NCBI_GENE_ID')
    controls=controls.assign(gene_id=None,mapping_status='control_or_unclassified_not_mapped',exclusion_reason='Probe_control_or_unclassified',eligible_assay=False)
    full=pd.concat([full,controls],ignore_index=True).sort_values('source_row').reset_index(drop=True)
    if len(full)!=len(all_sids) or full.eligible_assay.sum()!=len(measured):raise ValueError('PubChem row accounting failed')
    counts.update(input_rows=len(full),excluded_rows=len(full)-len(measured),control_rows_excluded_before_gene_duplicates=len(controls),
        reason_counts={str(k):int(v) for k,v in full.loc[~full.eligible_assay,'exclusion_reason'].value_counts().items()})
    full.to_parquet(data/'assays/goedeke2021_all_rows.parquet',index=False)
    measured.to_parquet(data/'assays/goedeke2021_measured.parquet',index=False)
    full.loc[full.source_author_rule_disagreement].to_parquet(data/'pubchem_author_rule_disagreements.parquet',index=False)
    assays={'goedeke2021':measured};qcs=[{'endpoint':'goedeke2021',**counts,**source_qc,'measured_module_members':int(measured.gene_id.isin(members).sum())}]
    source,lucero_qc=parse_lucero_pdf(raw/'lucero_tables.pdf')
    source.to_parquet(data/'lucero_source_table.parquet',index=False)
    write_json(out/'lucero_extraction_qc.json',lucero_qc)
    full,measured,counts=map_functional_table(source,candidates,symbol='published_symbol')
    full.to_parquet(data/'assays/lucero2022_all_rows.parquet',index=False)
    measured.to_parquet(data/'assays/lucero2022_measured.parquet',index=False)
    full.loc[full.available_guide_count.lt(4)|~full.guide_order_descending].to_parquet(data/'lucero_guide_quality_audit.parquet',index=False)
    assays['lucero2022']=measured;qcs.append({'endpoint':'lucero2022',**counts,'measured_module_members':int(measured.gene_id.isin(members).sum())})
    tests,cards=[],[]
    for endpoint,a in assays.items():
        rows,card=module_tests(a,members,endpoint,binary=endpoint=='goedeke2021');tests.extend(rows);cards.append(card)
        if endpoint=='goedeke2021':tests.extend(ranking_tests(a,rankings,endpoint))
        else:
            rows,correlations=continuous_rank_tests(a,rankings,endpoint);tests.extend(rows)
            correlations.to_parquet(data/'continuous_rank_correlations.parquet',index=False)
    result=pd.DataFrame(tests)
    result=tie_sensitivity(result,assays,rankings)
    result['q_joint']=benjamini_hochberg(result.p_nominal.to_numpy(float))
    result['q_tie_worst_joint']=benjamini_hochberg(result.p_tie_worst.to_numpy(float))
    parent=pd.read_parquet(ROOT/'data/processed/cardio_public_translation/public_translation_20261027_v1/external_tests.parquet')
    cumulative=pd.concat([parent.assign(validation_round=1),result.assign(validation_round=2)],ignore_index=True)
    cumulative['q_two_round_context']=benjamini_hochberg(cumulative.p_nominal.to_numpy(float))
    result['q_two_round_context']=cumulative.loc[cumulative.validation_round.eq(2),'q_two_round_context'].to_numpy()
    result.to_parquet(data/'external_tests.parquet',index=False);cumulative.to_parquet(data/'two_round_tests.parquet',index=False)
    pd.concat(cards,ignore_index=True).to_parquet(data/'module_gene_results.parquet',index=False)
    # JSON stores nested source audits without flattening away exclusion categories.
    write_json(out/'assay_qc.json',qcs)
    ledger=pd.read_parquet(ROOT/'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/source_ledger.parquet')
    lineage=[]
    for study,pmid in [('goedeke2021','34750386'),('lucero2022','34902367')]:
        a=ledger.loc[ledger.relation_kind.eq('phenotype')]
        overlap=a.loc[a.explicit_phenotype_pmids.apply(lambda v:pmid in list(v))]
        overlap.to_parquet(data/(study+'_phenotype_reference_overlap.parquet'),index=False)
        lineage.append({'study':study,'pmid':pmid,'exact_phenotype_reference_rows':len(overlap),'HiPhive_pretraining_overlap':'unknown',
            'different_experiment_not_unseen_genes':True,'complete_independence_proven':False})
    write_json(out/'source_lineage_audit.json',lineage)
    smith=raw/'smith2022_supplementary.zip'
    if is_zipfile(smith):raise ValueError('Smith acquisition changed; source requalification required')
    write_json(out/'final_source_audit.json',{'eligible':['goedeke2021','lucero2022'],
        'excluded':[{'study':'smith2022','http_status':200,'bytes':smith.stat().st_size,'actual_content':'XML_error_not_ZIP',
            'reason':'complete_genewise_table_unavailable;LDLR_abundance_not_uptake','error_text':smith.read_text(encoding='utf-8')}],
        'no_third_search_round':True,'paper1491_vs_depositor1504_active':'source_discrepancy_retained;depositor_classification_frozen_not_retuned',
        'new_outcomes_entered_graph':False,'source_lineage_independence_fully_proven':False})
    summary={'endpoints':2,'test_rows':len(result),'performed_tests':int(result.p_nominal.notna().sum()),
        'significant_joint':int(result.q_joint.lt(.05).sum()),'significant_tie_worst_joint':int(result.q_tie_worst_joint.lt(.05).sum()),
        'two_round_performed_tests':int(cumulative.p_nominal.notna().sum()),'significant_new_in_two_round_context':int(result.q_two_round_context.lt(.05).sum()),
        'measured_gene_counts':{k:len(v) for k,v in assays.items()},'M006_measured_counts':{k:int(v.gene_id.isin(members).sum()) for k,v in assays.items()},
        'learned_model_fitted_only_legacy':True,'new_outcomes_used_for_training':False,'default_replaced':False,'clinical_effect_established':False,
        'algorithm_superiority_test_performed':False,'gene_dependence_limits_nominal_pvalues':True}
    write_json(out/'functional_evaluation.json',summary)
    configure_logger().info('stage=round2_evaluation status=complete summary=%s',summary)


if __name__=='__main__':main()
