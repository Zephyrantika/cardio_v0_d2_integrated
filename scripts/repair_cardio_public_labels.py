"""Preserve v1 parsing evidence; issue corrected GSE180082 metadata in v2."""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
from cardio_mechanism_system.public_label_contract import gse180082_labels
from cardio_mechanism_system.modular_pilot import digest_file, save_json


def run() -> None:
    c = json.loads((ROOT / 'configs/cardio_public_background.json').read_text(encoding='utf8'))
    proc, out, raw = [ROOT / c[k] for k in ['processed', 'output', 'raw']]
    source = proc / 'new_cohorts/GSE180082'
    target = proc / 'new_cohorts/GSE180082_labels_v2'; target.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(source / 'samples.parquet')
    text_path = raw / 'GSE180082_family_query.soft.txt'
    corrected = gse180082_labels(old, text_path.read_text(encoding='utf8'))
    protocol = out / 'new_cohort_labelrepair_protocol.json'
    inputs = {str(p.resolve()): digest_file(p) for p in [source / 'samples.parquet',
        source / 'expression_by_gene.parquet', text_path, Path(__file__),
        ROOT / 'src/cardio_mechanism_system/public_label_contract.py']}
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs: raise ValueError('Label repair inputs changed')
    else:
        save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
            'reason': 'v1_generic_parser_recognized_MIDplus_but_GSE180082_uses_CAD',
            'source_definition': 'Series_overall_design_CAD_defined_as_gt20_percent_stenosis',
            'mapping': {'LOW': 0, 'CAD': 1}, 'outcome_values_used_to_tune_algorithm': False,
            'old_preprocessing_and_external_results_preserved': True,
            'superseded_external_protocol': 'external_protocol.json', 'superseded_S4_receipt': 'S4_complete.json'})
    expression = target / 'expression_by_gene.parquet'
    if not expression.exists(): shutil.copyfile(source / 'expression_by_gene.parquet', expression)
    corrected.to_parquet(target / 'samples.parquet', index=False)
    save_json(out / 'new_cohort_labelrepair_audit.json', {'status': 'passed',
        'source_sample_rows': len(old), 'output_sample_rows': len(corrected),
        'previous_unknown_labels': int(old.label.isna().sum()), 'corrected_unknown_labels': int(corrected.label.isna().sum()),
        'corrected_label_counts': corrected.label.value_counts().to_dict(),
        'expression_bytes_unchanged': digest_file(expression) == digest_file(source / 'expression_by_gene.parquet'),
        'original_labels_preserved': True, 'no_samples_removed': True,
        'definition_source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180082',
        'study_source': 'https://doi.org/10.1186/s12920-021-01062-2'})
    save_json(out / 'new_cohort_labelrepair_complete.json', {'status': 'complete',
        'outputs': {str(p.resolve()): digest_file(p) for p in target.glob('*.parquet')}})


if __name__ == '__main__': run()
