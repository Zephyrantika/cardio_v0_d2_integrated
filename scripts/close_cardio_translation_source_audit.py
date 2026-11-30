"""Close bounded source discovery without relaunching failed access routes."""
from __future__ import annotations
import json
from pathlib import Path
from cardio_mechanism_system.io import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'))
    out,raw=ROOT/c['output'],ROOT/c['raw'];target=out/'final_source_audit.json'
    if target.exists():return
    records=[]
    for key,pmid,table,scope in [('hamilton2023','37228746','hamilton_table_S2.xlsx','two_nonadaptive_selected_libraries_eight_condition_bin_endpoints'),
            ('kraehling2016','27869117','kraehling_primary.xlsx','endothelial_primary_18119_source_rows'),
            ('lucero2022','34902367',None,'primary_complete_universe_unavailable_after_bounded_access')]:
        records.append({'key':key,'pmid':pmid,'methods_path':(raw/(key+'_fulltext.xml')).relative_to(ROOT).as_posix(),
            'methods_sha256':file_hash(raw/(key+'_fulltext.xml')),'scope':scope,
            'table_acquired':table is not None,'table':str((raw/table).relative_to(ROOT)).replace('\\','/') if table else None,
            'table_sha256':file_hash(raw/table) if table else None,
            'actual_receipt':json.loads((raw/(table+'.receipt.json')).read_text(encoding='utf-8')) if table else None,
            'eligible_for_outcome_analysis':table is not None,'proven_complete_training_source_disjointness':False})
    write_json(target,{'studies':records,'discovery_rounds_used':1,'candidate_studies_considered':3,'maximum_search_rounds':2,
        'additional_round_not_needed':'two_usable_experiments_acquired_bounded_scope_complete_no_success_chasing',
        'method_metadata_search_503':'EuropePMC search failed; article frontmatter supplies PMID/DOI; not fabricated',
        'routes':[{'name':'hamilton_publisher','status':'acquired_xlsx'},
            {'name':'kraehling_guessed_MOESM4','status':'404_preserved_in_table_acquisition'},
            {'name':'kraehling_resolved_from_publisher_actual_MOESM1549','status':'acquired_xlsx'},
            {'name':'lucero_publisher_attachment_guessed_PII','status':'404_not_retried'},
            {'name':'lucero_JLR_fulltext','status':'HTTP403_stopped'},
            {'name':'lucero_EuropePMC_supplementaryFiles','status':'180_second_timeout_partial_bytes_discarded_not_analyzed'},
            {'name':'NCBI_OA_metadata','status':'bounded_failure_no_result_used'}],
        'scope':'targeted_bounded_search_not_systematic_review','private_data_used':False})

if __name__=='__main__':main()
