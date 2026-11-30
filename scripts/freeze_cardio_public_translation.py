"""Freeze a bounded external functional check and public/private translation cycle."""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd
import yaml
from cardio_mechanism_system.io import file_hash, write_json, configure_logger

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/cardio_public_translation.json'

def main() -> None:
    c = json.loads(CONFIG.read_text(encoding='utf-8'))
    out = ROOT / c['output']; out.mkdir(parents=True, exist_ok=True)
    p = out / 'protocol.json'
    if p.exists():
        frozen = json.loads(p.read_text(encoding='utf-8'))
        for item in frozen['inputs']:
            if file_hash(ROOT / item['path']) != item['sha256']:
                raise ValueError('Frozen input changed: ' + item['path'])
        return
    parent = yaml.safe_load((ROOT / c['parent_config']).read_text(encoding='utf-8'))
    paths = [str(CONFIG.relative_to(ROOT)).replace('\\','/'), c['parent_config'], c['parent_cards'], c['reference_knots'], parent['candidates'], *parent['rankings'].values()]
    cards = pd.read_parquet(ROOT / c['parent_cards'])
    card = cards.loc[cards.branch.eq('lipid') & cards.module_id.eq('M006')].iloc[0]
    write_json(p, {'created_utc': datetime.now(timezone.utc).isoformat(), 'config': c,
        'inputs': [{'path': s, 'sha256': file_hash(ROOT / s)} for s in paths],
        'rankings': parent['rankings'], 'candidates': parent['candidates'],
        'module_gene_ids': list(map(str, card.gene_ids)),
        'title_abstract_methods_and_maintext_examples_exposed': True,
        'gene_level_new_supplement_tables_read_before_freeze': False,
        'prospective_blind_or_preregistered': False,
        'development_result_exposure': 'M006 three LDL-rich hits and q=0.006914 from prior exposed screen; not retuned here',
        'new_outcomes_added_to_training_graph': False, 'private_patient_data_available': False,
        'HiPhive_pretraining_study_disjointness': 'unknown',
        'source_search_scope': 'bounded_three_first_round_candidates_not_systematic_review'})
    write_json(out / 'execution_status.json', {'phase': 'frozen', 'complete': ['T0'],
        'remaining': ['T1','T2','T3','T4','T5'], 'routine_continue_prompt_required': False})
    configure_logger().info('stage=public_translation status=frozen')

if __name__ == '__main__':
    main()
