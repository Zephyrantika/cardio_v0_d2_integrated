"""Freeze a single lightweight comparator before opening full new outcome tables."""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
from cardio_mechanism_system.io import file_hash,write_json
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    config=ROOT/'configs/cardio_round2_linear_comparator.json';c=json.loads(config.read_text(encoding='utf-8'))
    out=ROOT/'outputs/cardio_holdout_round2/holdout_round2_20261027_v1';target=out/'linear_comparator_protocol.json'
    if target.exists():
        old=json.loads(target.read_text(encoding='utf-8'))
        for r in old['inputs']:
            if file_hash(ROOT/r['path'])!=r['sha256']:raise ValueError('Comparator frozen input changed')
        return
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    paths=[config,ROOT/c['training_assay'],*[ROOT/protocol['rankings'][k] for k in c['features']]]
    write_json(target,{'utc':datetime.now(timezone.utc).isoformat(),'config':c,'inputs':[{'path':p.relative_to(ROOT).as_posix(),'sha256':file_hash(p)} for p in paths],
        'added_after_source_eligibility_found':True,'fitting_study':'Emmer2021_previously_exposed_development_only',
        'new_full_gene_level_PubChem_and_Lucero_tables_analyzed_before_freeze':False,
        'known_new_study_exposure':['Lucero_table_first_two_pages_top85_genes_and_LDLR_control_seen_while_inspecting_schema','PubChem_two_arbitrary_inactive_rows_BIN1_and_DDX53_seen_while_testing_pagination'],
        'preregistered_or_blind':False,'limited_exposure_cannot_be_undone':True,
        'relation_to_initial_protocol':'addendum_single_new_comparator_fitted_only_on_legacy_training_labels;existing_five_rankings_frozen;no_new_graph_or_test_outcome_tuning',
        'reason':'two_complete_new_study_level_assay_sources_identified;test_regularized_linear_fusion_without_GNN_or_MAML'})

if __name__=='__main__':main()
