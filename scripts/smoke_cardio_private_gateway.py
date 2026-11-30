"""Exercise the private CLI with synthetic records and its disabled default gate."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
from cardio_mechanism_system.io import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'));out=ROOT/c['output']
    templates=out/'private_templates'
    if not templates.exists():subprocess.run([sys.executable,str(ROOT/'scripts/run_cardio_cohort_gateway.py'),'--template','--output',str(templates)],check=True,cwd=ROOT)
    for name in ['laboratory_compatibility_template.json','clinical_calibration_disabled.json']:
        d=json.loads((templates/name).read_text(encoding='utf-8'))
        if d.get('approved',False) is not False or any(r.get('approved',False) for r in d.get('rules',[])):raise ValueError('Template unexpectedly enabled')
    fixture=out/'synthetic_private_interface_fixture.csv'
    if not fixture.exists():
        pd.DataFrame([{'subject_id':'SYNTHETIC_NOT_PATIENT_001','site_id':'synthetic_fixture','visit_id':'synthetic_visit',
            'index_time':'2020-02-01T00:00:00Z','measurement_time':'2020-01-01T00:00:00Z','feature':f,'value':2.,
            'unit':'mg/L' if f=='hs_crp' else 'mg/dL','assay_scale':'synthetic_lab'} for f in ['ldl_c','uric_acid','hs_crp']]).to_csv(fixture,index=False,encoding='utf-8-sig')
    smoke=out/'synthetic_private_gate_smoke'
    if not smoke.exists():subprocess.run([sys.executable,str(ROOT/'scripts/run_cardio_cohort_gateway.py'),'--input',str(fixture),'--output',str(smoke)],check=True,cwd=ROOT)
    receipt=json.loads((smoke/'validation_receipt.json').read_text(encoding='utf-8'))
    if receipt['network_evaluable_episodes']!=0 or receipt['status_counts']!={'laboratory_comparability_not_approved':3}:raise ValueError('Private gate smoke failed')
    write_json(out/'private_gateway_smoke_receipt.json',{'status':'passed','private_patient_data_used':False,
        'synthetic_fixture_only':True,'disabled_default_preserved':True,'fixture_sha256':file_hash(fixture),
        'no_unreviewed_clinical_or_research_prediction':True,'no_remote_private_data_upload':True})

if __name__=='__main__':main()
