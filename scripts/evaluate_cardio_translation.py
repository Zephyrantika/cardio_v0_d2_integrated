"""Evaluate newly acquired functional tables against frozen module/rankings."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet,sheet_table
from cardio_mechanism_system.functional_validation import benjamini_hochberg
from cardio_mechanism_system.io import write_json,file_hash,configure_logger
from cardio_mechanism_system.translation_validation import map_functional_table,module_tests,ranking_tests
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'));out,raw,data=[ROOT/c[k] for k in ['output','raw','processed']]
    if (out/'completion_manifest.json').exists(): raise ValueError('Completed run is immutable')
    p=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    for item in p['inputs']:
        if file_hash(ROOT/item['path'])!=item['sha256']:raise ValueError('Frozen input changed')
    endpoint=json.loads((out/'endpoint_protocol.json').read_text(encoding='utf-8'))
    if file_hash(ROOT/endpoint['path'])!=endpoint['sha256']:raise ValueError('Endpoint contract changed')
    if not (out/'header_clarification.json').exists():raise ValueError('Missing pre-outcome header clarification')
    correction=out/'identifier_clarification.json'
    if not correction.exists():write_json(correction,{'rule':'published_Entrez_field_has_priority_if_current_candidate_and_no_symbol_conflict;symbol_only_numeric_values_not_NCBI',
        'reason':'Excel_symbol_cells_have_date_serials;Entrez_field_unambiguous;no_outcome_selection',
        'exposure':'headers_and_some_arbitrary_rows_and_LDLR_MY LIP_controls_seen_before_this_ID_clarification',
        'Kraehling_quality':'GW_siRNA_screen_is_author_primary_export;all_three_finite_replicates_mean;do_not_invent_new_plate_or_cellcount_cutoffs',
        'primary_endothelial_author_QC_independent_reproduction':'not_possible_without_images;raw_other_tabs_retained'})
    data.mkdir(parents=True,exist_ok=True);(data/'assays').mkdir(exist_ok=True)
    candidates=pd.read_parquet(ROOT/p['candidates']);members=set(p['module_gene_ids'])
    rankings={k:pd.read_parquet(ROOT/v) for k,v in p['rankings'].items()}
    source=sheet_table(read_xlsx_sheet(raw/'hamilton_table_S2.xlsx','data'),{'type','id','17K library'})
    tables=[]
    for library in ['17K','7k_hTF']:
        for condition in ['SER','SS']:
            for bins in ['b37_t37','b12_t12']:
                prefix='_'.join([library,condition,bins]);effect=pd.to_numeric(source[prefix+'_lfc'],errors='coerce');fdr=pd.to_numeric(source[prefix+'_min_FDR'],errors='coerce')
                frame=source[['source_excel_row','id']].copy();frame['effect']=effect;frame['author_min_fdr']=fdr
                frame['numeric_valid']=np.isfinite(effect)&np.isfinite(fdr)&fdr.between(0,1)
                frame['author_hit']=pd.array(np.where(frame.numeric_valid,fdr.lt(.1),None),dtype='boolean')
                tables.append(('hamilton_'+prefix,frame,'id',None,True))
    source=sheet_table(read_xlsx_sheet(raw/'kraehling_primary.xlsx','GW siRNA screen'),{'Gene Symbol','Entrez Gene ID','RZ Spot Intensity 1'})
    frame=source.copy();values=frame[['RZ Spot Intensity '+str(i) for i in [1,2,3]]].apply(pd.to_numeric,errors='coerce')
    frame['numeric_valid']=np.isfinite(values).all(axis=1);frame['effect']=values.mean(axis=1,skipna=False)
    tables.append(('kraehling_endothelial_primary',frame,'Gene Symbol','Entrez Gene ID',False))
    tests,cards,qc=[],[],[]
    for name,frame,symbol,ncbi,binary in tables:
        full,measured,counts=map_functional_table(frame,candidates,symbol=symbol,ncbi_id=ncbi)
        full.to_parquet(data/'assays'/(name+'_all_rows.parquet'),index=False)
        measured.to_parquet(data/'assays'/(name+'_measured.parquet'),index=False)
        rows,card=module_tests(measured,members,name,binary=binary);tests.extend(rows);cards.append(card)
        if binary:tests.extend(ranking_tests(measured,rankings,name))
        qc.append({'endpoint':name,**counts,'measured_module_members':int(measured.gene_id.isin(members).sum())})
        configure_logger().info('stage=translation_assay endpoint=%s measured=%s module=%s',name,len(measured),qc[-1]['measured_module_members'])
    result=pd.DataFrame(tests);result['q_joint']=benjamini_hochberg(result.p_nominal.to_numpy(float))
    result.to_parquet(data/'external_tests.parquet',index=False)
    pd.concat(cards,ignore_index=True).to_parquet(data/'module_gene_results.parquet',index=False)
    pd.DataFrame(qc).to_parquet(data/'assay_qc.parquet',index=False)
    ledger=pd.read_parquet(ROOT/'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/source_ledger.parquet')
    pmids={'hamilton':'37228746','lucero':'34902367','kraehling':'27869117'}
    lineage=[]
    phenotype=ledger.loc[ledger.relation_kind.eq('phenotype')]
    for study,pmid in pmids.items():
        overlap=phenotype.loc[phenotype.explicit_phenotype_pmids.apply(lambda x:pmid in list(x))]
        overlap.to_parquet(data/(study+'_phenotype_reference_overlap.parquet'),index=False)
        lineage.append({'study':study,'pmid':pmid,'exact_phenotype_reference_rows':len(overlap),'gene_association_study_metadata':'unknown','HiPhive_training_overlap':'unknown','completely_independent_proven':False})
    focus=ledger.loc[ledger.disease_id.eq('MONDO:0014789')]
    focus.to_parquet(data/'M006_dominant_disease_source_rows.parquet',index=False)
    write_json(out/'source_lineage_audit.json',{'studies':lineage,'M006_dominant_disease_rows':len(focus),
        'M006_direct_ldl_phenotype_references':sorted({s for a in focus.loc[focus.hpo_id.eq('HP:0003141'),'explicit_phenotype_pmids'] for s in a}),
        'new_gene_association_publications_recovered':0,'missing_gene_metadata_not_filled_with_phenotype_PMIDs':True})
    write_json(out/'functional_evaluation.json',{'endpoints':len(qc),'test_rows':len(result),'performed_tests':int(result.p_nominal.notna().sum()),
        'significant_tests_joint_q_lt_005':int(result.q_joint.lt(.05).sum()),'M006_coverage_by_endpoint':{r['endpoint']:r['measured_module_members'] for r in qc},
        'new_outcomes_used_for_training':False,'default_replaced':False,'clinical_effect_established':False,
        'Hamilton_Library2_and4_excluded':'outcome_selected;Library4_reuses_prior_Huh7_discovery_genes',
        'Kraehling_context':'endothelial_not_hepatic','Lucero_status':'excluded_complete_primary_universe_not_acquired_bounded_access'})

if __name__=='__main__':main()
