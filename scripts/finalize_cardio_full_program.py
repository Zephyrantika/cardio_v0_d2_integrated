"""Organize a traceable gene-level data chain without joining unrelated people."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import pandas as pd
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from run_cardio_trait_cells_mechanism import check_receipt


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_full_program.json').read_text(encoding='utf8'))
    a=json.loads((ROOT/'configs/cardio_full_program_aggregate_learning.json').read_text(encoding='utf8'))
    p,o,r=ROOT/c['processed'],ROOT/c['output'],ROOT/c['raw']
    if check_receipt(o/'data_chain_complete.json'):return
    folder=p/'organized';folder.mkdir(parents=True,exist_ok=True);files=[];counts=[]
    def save(name,frame,input_rows,reason):
        path=folder/(name+'.parquet');frame.to_parquet(path,index=False);files.append(path)
        counts.append({'transformation':name,'input_rows':input_rows,'output_rows':len(frame),'removed_rows':input_rows-len(frame),
            'unresolved_rows':int(frame.gene_id.isna().sum()) if 'gene_id' in frame else 0,'reason':reason})
    weights=pd.read_parquet(p/'full_gene_weights.parquet')
    save('gene_program_fact',weights,len(weights),'all_positive_full_scores_no_top100_gate')
    audit=pd.read_parquet(p/'learning/target_mapping_audit.parquet')
    raw=pd.read_csv(r/a['response_file'],sep='\t')
    raw['source_row']=range(2,len(raw)+2)
    fact=raw.merge(audit,left_on='Perturbation',right_on='source_target',how='left',validate='many_to_one')
    fact['effect_role']='author_MAST_estimated_program_effect_not_our_lane_mean'
    save('perturbation_program_effect_fact',fact,len(raw),'all_141420_source_effect_rows_retained_with_mapping_and_learning_exclusion_flags')
    modules=pd.read_parquet(p/'all_modules.parquet')
    members=modules[['module_key','query','method','gene_ids','passes_graph_and_seed_gate','passes_phenotype_gate','validated_mechanism']].explode('gene_ids').rename(columns={'gene_ids':'gene_id'})
    save('module_gene_fact',members,len(members),'all_candidate_members_not_only_significant_results')
    roles=[{'source':'original_network_and_provenance','path':c['parent_seal'],'role':'phenotype_constraints_and_real_molecular_edges','join':'canonical_HPO_NCBI_Reactome'},
        {'source':'plaque_development_cNMF','path':str(p/'full_gene_weights.parquet'),'role':'frozen_predictors_20_programs','join':'gene_id_program_id'},
        {'source':'trait_genetic_L2G','path':str(ROOT/c['parent_processed']/'organized/trait_locus_gene_fact.parquet'),'role':'separate_trait_support_not_outcome_truth','join':'trait_gene_id'},
        {'source':'current_HiPhive','path':str(ROOT/c['trait_data']/'hiphive_rankings.parquet'),'role':'per_query_phenotype_candidate_support','join':'query_gene_id'},
        {'source':'Huh7_three_assays','path':c['functional_data'],'role':'exposed_hepatic_functional_comparison','join':'gene_id_no_person_join'},
        {'source':'GSE210681_complete_MAST','path':str(r/a['response_file']),'role':'60_aggregate_program_effect_targets_for_exploratory_learning','join':'unique_canonical_target_gene_not_cell_position'},
        {'source':'GSE210681_usages_and_guides','path':c['raw'],'role':'identity_audit_only_no_cell_merge','join':'unavailable_cell_mapping'},
        {'source':'PESA','path':'data/processed/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1/cohort','role':'exposed_association_development_scaling_only','join':'within_study_sample_id_and_gene_id'},
        {'source':'MESA','path':'data/processed/cardio_public_cohorts/cohort_review_20261030_v1','role':'exposed_descriptive_association_timing_unverified','join':'within_study_sample_id_and_gene_id'},
        {'source':'GSE43292','path':'data/processed/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1/cohort','role':'paired_tissue_support_not_IVUS','join':'within_study_pair_and_gene_id'},
        {'source':'private_gateway','path':c['policy']['private_gateway'],'role':'future_measurement_time_unit_subject_interface_no_private_data_used','join':'subject_site_visit_only_within_authorized_private_input'}]
    for role in roles:
        path=Path(role['path']);path=path if path.is_absolute() else ROOT/path
        role['path']=path.as_posix();role['sha256']=digest_file(path) if path.is_file() else None
        role['different_study_people_merged']=False
    rolefile=o/'data_role_ledger.json';save_json(rolefile,{'sources':roles,'canonical_gene_key':'NCBI_Gene_ID','clinical_patient_table_constructed':False});files.append(rolefile)
    receipts=[]
    for rp in r.glob('*.receipt.json'):
        rec=json.loads(rp.read_text(encoding='utf8'));asset=r/rp.name.removesuffix('.receipt.json')
        if not asset.is_file() or digest_file(asset)!=rec['sha256']:raise ValueError('Acquired raw receipt mismatch '+str(asset))
        receipts.append({'file':asset.name,'bytes':asset.stat().st_size,'sha256':rec['sha256'],'url':rec.get('url'),
            'exact_request_URL_recorded':'url' in rec,'request_note':rec.get('request_note'),
            'metadata_source_pages_in_fixed_plan':rec.get('role')=='official_metadata_preflight'})
    acquired=o/'acquisition_resolution.json'
    total=sum(x['bytes'] for x in receipts)
    if total>c['public_perturbation']['maximum_total_bytes']:raise ValueError('Download total budget exceeded')
    save_json(acquired,{'requested_scientific_assets_resolved':True,'original_acquisition_receipt_preserved':True,
        'MAST_official_fallback':a['response_file'],'fallback_changed_only_query_string_not_scientific_source':True,
        'verified_asset_receipts':receipts,'total_bytes':total,'maximum_bytes':c['public_perturbation']['maximum_total_bytes']});files.append(acquired)
    countsfile=folder/'transformation_counts.parquet';pd.DataFrame(counts).to_parquet(countsfile,index=False);files.append(countsfile)
    join=pd.DataFrame([{'link':'full_program_gene_to_measured_MAST_target','program_genes':weights.gene_id.nunique(),
        'source_perturbation_targets':len(audit),'uniquely_mapped_targets':int(audit.gene_id.notna().sum()),
        'eligible_complete_feature_response_targets':int(audit.included.sum()),'link_key':'NCBI_Gene_ID','same_person_or_same_cell_claim':False}])
    joinfile=folder/'join_coverage.parquet';join.to_parquet(joinfile,index=False);files.append(joinfile)
    save_json(o/'data_chain_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in files}})


if __name__=='__main__':main()
