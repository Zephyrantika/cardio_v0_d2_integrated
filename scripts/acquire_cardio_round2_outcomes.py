"""Freeze endpoint rules then acquire complete primary results without fitting."""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
import re
from fetch_cardio_holdout_round2 import acquire,freeze
from cardio_mechanism_system.io import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    c=freeze();raw,out=ROOT/c['raw'],ROOT/c['output']
    contract=out/'endpoint_protocol.json'
    if not contract.exists():
        write_json(contract,{'utc':datetime.now(timezone.utc).isoformat(),'frozen_before_new_outcome_tables':True,
            'goedeke2021':{'aid':1671195,'source':'https://pubchem.ncbi.nlm.nih.gov/bioassay/1671195',
                'primary_readout':'DiI_LDL_uptake_in_Huh7','primary_universe':'all_complete_current_gene_mapped_noncontrol_primary_rows',
                'classification':'depositor_ACTIVITY_OUTCOME_Active_only;Inactive_is_assay_nonhit_not_disease_negative;Probe_controls_excluded',
                'author_definition':'at_least_two_replicates_robust_z_above_2_or_below_minus2',
                'direction':'positive_mean_z_increased_uptake_negative_mean_z_decreased_uptake',
                'continuous_score':'author_mean_robust_z_or_mean_of_three_explicit_replicates',
                'RNAi_duplicate_gene_rows':'do_not_choose_best;aggregate_only_predeclared_equal_replicate_structure;otherwise_exclude_ambiguity',
                'primary_classifier_source':'PubChem_assay_description_not_selected_250_paper_hits',
                'same_endpoint_other_labs':'candidate_new_experiment_not_proven_HiPhive_training_disjoint'},
            'smith2022':{'primary_LDLR_abundance':'complementary_readout_not_LDL_uptake','eligibility':'complete_genewise_table_required',
                'selected_LDL_followup':'descriptive_only_not_unbiased_holdout'},
            'lucero2022':{'complete_genomewide_LFC_required':True,'effect_direction':'positive_lowuptake_gate_enrichment_means_KO_decreases_uptake',
                'binary_hit_threshold':'not_invented','selected_gene_list':'exclude_from_primary_tests'},
            'methods_exposure':'maintext_methods_and_controls_seen_not_preregistered_or_blind',
            'comparisons':'inherit_config_fixed_member_module_and_five_rankings_no_parameter_search',
            'multiplicity':'round_joint_BH_and_combined_with_all_178_performed_parent_tests_context'})
    # The correct Lucero PII is verified independently in Crossref metadata.
    lucero=json.loads((raw/'lucero2022_crossref.json').read_text(encoding='utf-8'))['message']
    urls=[r['URL'] for r in lucero.get('link',[])];identifiers=set()
    for u in urls:identifiers.update(re.findall(r'S[0-9]{16}',u))
    if identifiers!={'S0022227521001437'}:raise ValueError('Unresolved Lucero publisher identity')
    sources=[('pubchem_1671195.csv','https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1671195/CSV?response_type=save',70),
        ('lucero_tables.pdf','https://ars.els-cdn.com/content/image/1-s2.0-S0022227521001437-mmc1.pdf',45),
        ('smith2022_supplementary.zip','https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10174261/supplementaryFiles',70)]
    rows=[]
    for name,url,timeout in sources:
        row={'filename':name,'url':url}
        try:row['receipt']=acquire(raw/name,url,timeout=timeout);row['status']='acquired'
        except Exception as e:row.update(status='bounded_failure',error=str(e))
        rows.append(row)
    write_json(out/'outcome_acquisition.json',rows)

if __name__=='__main__':main()
