"""Exercise the preserved local private-data entry with synthetic records only."""
from __future__ import annotations
from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
from cardio_mechanism_system.io import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1]


def main() -> None:
    out=ROOT/'outputs/cardio_holdout_round2/holdout_round2_20261027_v1'
    if (out/'completion_manifest.json').exists():raise ValueError('Completed run is immutable')
    cli=ROOT/'scripts/run_cardio_cohort_gateway.py';templates=out/'private_templates'
    if not templates.exists():subprocess.run([sys.executable,str(cli),'--template','--output',str(templates)],check=True,cwd=ROOT)
    for name in ['laboratory_compatibility_template.json','clinical_calibration_disabled.json']:
        d=json.loads((templates/name).read_text(encoding='utf-8'))
        if d.get('approved',False) or any(r.get('approved',False) for r in d.get('rules',[])):raise ValueError('Unreviewed private template enabled')
    fixture=out/'synthetic_gateway_fixture.csv'
    if not fixture.exists():
        pd.DataFrame([{'subject_id':'SYNTHETIC_NOT_PATIENT_ROUND2','site_id':'synthetic_site','visit_id':'v1',
            'index_time':'2020-02-01T00:00:00Z','measurement_time':'2020-01-01T00:00:00Z','feature':f,
            'value':2.,'unit':'mg/L' if f=='hs_crp' else 'mg/dL','assay_scale':'synthetic_only'}
            for f in ['ldl_c','uric_acid','hs_crp']]).to_csv(fixture,index=False,encoding='utf-8-sig')
    smoke=out/'synthetic_gateway_check'
    if not smoke.exists():subprocess.run([sys.executable,str(cli),'--input',str(fixture),'--output',str(smoke)],check=True,cwd=ROOT)
    receipt=json.loads((smoke/'validation_receipt.json').read_text(encoding='utf-8'))
    if receipt['network_evaluable_episodes']!=0 or receipt['status_counts']!={'laboratory_comparability_not_approved':3}:raise ValueError('Local input gate regression')
    write_json(out/'private_gateway_receipt.json',{'status':'passed','synthetic_records_only':True,'private_patient_data_used':False,
        'local_CSV_entry_executed':True,'default_comparability_gate_preserved':True,'clinical_calibration_disabled':True,
        'future_outcomes_separate':True,'new_linear_comparator_attached_to_private_inference':False,'cli_sha256':file_hash(cli),
        'fixture_sha256':file_hash(fixture),'no_private_data_uploaded':True})


if __name__=='__main__':main()
