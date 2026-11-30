"""Resumable public-data validation and local private-data gateway cycle.

Completed cycles are immutable: the same command verifies their sealed inputs
and outputs. Failed stages preserve their status; no background schedule starts.
"""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile
from cardio_mechanism_system.io import write_json,file_hash,configure_logger
from freeze_cardio_public_translation import main as freeze
ROOT=Path(__file__).resolve().parents[1]
STATIC=[
    'CARDIO_PUBLIC_TRANSLATION_PLAN.md','configs/cardio_public_translation.json','configs/cardio_translation_endpoints.json',
    'docs/cardio_cohort_gateway.md',
    *['src/cardio_mechanism_system/'+x+'.py' for x in ['cohort_gateway','cohort_inference','translation_validation']],
    *['scripts/'+x+'.py' for x in ['freeze_cardio_public_translation','fetch_cardio_translation_methods','fetch_cardio_translation_tables',
        'close_cardio_translation_source_audit','evaluate_cardio_translation','run_cardio_cohort_gateway','validate_cardio_public_gateway',
        'verify_cardio_public_translation','report_cardio_public_translation','smoke_cardio_private_gateway','run_cardio_public_translation']],
    'tests/cardio_system/test_cohort_gateway.py','tests/cardio_system/test_translation_validation.py']

def now() -> str:return datetime.now(timezone.utc).isoformat()

def run_script(name: str) -> None:
    """Run one local phase synchronously; subprocess errors stop dependent stages."""
    configure_logger().info('stage=public_translation child=%s status=running',name)
    subprocess.run([sys.executable,str(ROOT/'scripts'/name)],check=True,cwd=ROOT)

def verify_items(items: list[dict]) -> None:
    for item in items:
        if file_hash(ROOT/item['path'])!=item['sha256']:raise ValueError('Changed sealed artifact: '+item['path'])

def items(paths: list[Path]) -> list[dict]:
    return [{'path':p.relative_to(ROOT).as_posix(),'sha256':file_hash(p),'bytes':p.stat().st_size} for p in sorted(set(paths)) if p.is_file()]

def main() -> None:
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'));out,data,raw=[ROOT/c[k] for k in ['output','processed','raw']]
    freeze();seal=out/'completion_manifest.json';state_path=ROOT/'CARDIO_PROJECT_STATE.json'
    if seal.exists():
        manifest=json.loads(seal.read_text(encoding='utf-8'));verify_items(manifest['files'])
        code=json.loads((out/'implementation_freeze.json').read_text(encoding='utf-8'));verify_items(code['files'])
        configure_logger().info('run=%s status=complete_read_only_verified files=%s',c['run_id'],len(manifest['files']));return
    # These schemas are known from the archived article/table headers and are
    # frozen before any acquisition when starting from an empty output folder.
    endpoint_path=out/'endpoint_protocol.json'
    if not endpoint_path.exists():
        rules=ROOT/'configs/cardio_translation_endpoints.json'
        write_json(endpoint_path,{'path':rules.relative_to(ROOT).as_posix(),'sha256':file_hash(rules),
            'rules':json.loads(rules.read_text(encoding='utf-8')),'new_gene_outcome_tables_read_before_freeze':False})
    clarification=out/'header_clarification.json'
    if not clarification.exists():
        write_json(clarification,{'basis':'previously_archived_header_schema_frozen_before_this_execution',
            'hamilton_primary_bins':['b37_t37','b12_t12'],'hamilton_libraries':['17K','7k_hTF'],
            'conditions':['SER','SS'],'total_endpoints':8,'binary_rule':'author_min_FDR<0.1_and_corresponding_LFC_sign',
            'both_bins_reported_without_selection':True,'prospectively_blind_or_preregistered':False})
    code_path=out/'implementation_freeze.json'
    if code_path.exists():verify_items(json.loads(code_path.read_text(encoding='utf-8'))['files'])
    else:write_json(code_path,{'utc':now(),'files':items([ROOT/p for p in STATIC]),'stage_inputs_already_present':'source_downloads_and_initial_evaluation_precede_orchestration_registration;read_checked_then_reused_or_recomputed','protocol_frozen_before_new_outcomes':True})
    state=json.loads(state_path.read_text(encoding='utf-8'))
    if not (out/'prior_project_state.json').exists():write_json(out/'prior_project_state.json',state)
    stages=[('T0','冻结候选与评价规则'),('T1','有限公开来源获取'),('T2','新功能数据与来源验证'),('T3','私有数据接口与隔离验证'),('T4','公共输入与真实图复现'),('T5','独立复核全测报告封存')]
    state.update(active_scientific_run=c['run_id'],status='public_translation_cycle_running',current_stage='T0',updated_utc=now(),
        continuous_runner={'path':'scripts/run_cardio_public_translation.py','config':'configs/cardio_public_translation.json','resumable':True,'completed_runs_read_only':True},
        translation_plan={'path':'CARDIO_PUBLIC_TRANSLATION_PLAN.md','sha256':file_hash(ROOT/'CARDIO_PUBLIC_TRANSLATION_PLAN.md')},
        next_action={'task':'complete_T0_to_T5_without_routine_continue_prompt','routine_continue_prompt_required':False})
    for sid,label in stages:
        if not any(r['id']==sid and r.get('run_id')==c['run_id'] for r in state['stages']):state['stages'].append({'id':sid,'name':label,'run_id':c['run_id'],'status':'pending'})
    def save(sid: str,status: str) -> None:
        state['current_stage']=sid;state['updated_utc']=now()
        for r in state['stages']:
            if r['id']==sid and r.get('run_id')==c['run_id']:
                r['status']=status
                if status=='complete':r['completion_evidence']=[(out/(sid+'_receipt.json')).relative_to(ROOT).as_posix()]
        write_json(state_path,state)
        write_json(out/'execution_status.json',{'run_id':c['run_id'],'phase':sid,'status':status,'utc':now(),
            'completed':[r['id'] for r in state['stages'] if r.get('run_id')==c['run_id'] and r['status']=='complete'],
            'routine_continue_prompt_required':False})
    try:
        for sid,label in stages[:-1]:
            receipt=out/(sid+'_receipt.json')
            if receipt.exists():verify_items(json.loads(receipt.read_text(encoding='utf-8'))['files']);save(sid,'complete');continue
            save(sid,'running')
            if sid=='T0':paths=[out/'protocol.json',out/'implementation_freeze.json',out/'endpoint_protocol.json',out/'header_clarification.json']
            elif sid=='T1':
                if not (out/'final_source_audit.json').exists():
                    run_script('fetch_cardio_translation_methods.py');run_script('fetch_cardio_translation_tables.py');run_script('close_cardio_translation_source_audit.py')
                paths=[*raw.rglob('*'),out/'source_candidates.json',out/'table_acquisition.json',out/'final_source_audit.json']
            elif sid=='T2':
                run_script('evaluate_cardio_translation.py')
                paths=[*data.glob('*'),*data.glob('assays/*'),out/'functional_evaluation.json',out/'source_lineage_audit.json',out/'identifier_clarification.json']
                paths=[p for p in paths if not p.name.startswith('public_')]
            elif sid=='T3':
                run_script('smoke_cardio_private_gateway.py')
                paths=[* (out/'private_templates').rglob('*'),*(out/'synthetic_private_gate_smoke').rglob('*'),out/'synthetic_private_interface_fixture.csv',out/'private_gateway_smoke_receipt.json']
            else:
                run_script('validate_cardio_public_gateway.py')
                paths=[*data.glob('public_*'),*(out/'public_gateway_inference').rglob('*'),out/'public_gateway_validation.json']
            write_json(receipt,{'stage':sid,'name':label,'status':'complete','utc':now(),'files':items(paths),'private_patient_data':False})
            save(sid,'complete')
        save('T5','running');run_script('verify_cardio_public_translation.py')
        test_receipt=out/'pytest_receipt.json'
        if test_receipt.exists():
            existing=json.loads(test_receipt.read_text(encoding='utf-8'))
            if existing['implementation_freeze_sha256']!=file_hash(code_path) or file_hash(out/'pytest_full.log')!=existing['log_sha256'] or existing['exit_code']!=0:raise ValueError('Prior full-test receipt does not match implementation')
        else:
            log=out/'pytest_full.log'
            with log.open('w',encoding='utf-8') as stream:
                result=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
            body=log.read_text(encoding='utf-8');matches=re.findall(r'(\d+) passed',body)
            if result.returncode!=0 or not matches:raise RuntimeError('Full pytest failed; see '+str(log))
            write_json(test_receipt,{'utc':now(),'exit_code':0,'tests_passed':int(matches[-1]),'command':'python -m pytest -q -p no:cacheprovider',
                'scope':'full_project','log_sha256':file_hash(log),'implementation_freeze_sha256':file_hash(code_path)})
        run_script('report_cardio_public_translation.py')
        write_json(out/'T5_receipt.json',{'stage':'T5','status':'complete','utc':now(),'files':items([out/'independent_verification.json',out/'pytest_receipt.json',out/'pytest_full.log',out/'algorithm_decision.json',out/'完整方案与执行结果.md',ROOT/'docs/cardio_public_translation_results.md']),
            'clinical_effect_proven':False})
        save('T5','complete')
        state.update(status='public_translation_cycle_complete_clinical_validation_pending',current_stage='complete',next_stage=None,
            latest_completed_scientific_run=c['run_id'],latest_full_tests=json.loads(test_receipt.read_text(encoding='utf-8')),
            next_action={'task':'new_qualified_same_endpoint_data_or_approved_private_contract_triggers_new_frozen_study','routine_continue_prompt_required':False,'current_cycle_complete':True},updated_utc=now())
        write_json(state_path,state)
        write_json(out/'execution_status.json',{'run_id':c['run_id'],'phase':'complete','status':'complete','utc':now(),
            'completed':[s[0] for s in stages],'routine_continue_prompt_required':False,'background_schedule_configured':False,'clinical_validation_pending':True})
        write_json(out/'project_state_at_completion.json',state)
        # Explicit public-only allowlist. No arbitrary private data/output root is scanned.
        paths=[*raw.rglob('*'),*data.rglob('*'),*out.rglob('*'),*[ROOT/p for p in STATIC],ROOT/'docs/cardio_public_translation_results.md']
        paths=[p for p in paths if p.is_file() and p!=seal and '__pycache__' not in p.parts]
        manifest={'run_id':c['run_id'],'status':'complete','utc':now(),'private_patient_data_included':False,
            'public_and_synthetic_fixtures_only':True,'files':items(paths),'clinical_effect_proven':False,'default_algorithm_replaced':False}
        write_json(seal,manifest)
        archive=out.with_suffix('.zip')
        if archive.exists():raise FileExistsError('Archive already exists; will not overwrite')
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for item in manifest['files']:z.write(ROOT/item['path'],item['path'])
            z.write(seal,seal.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None or len(z.namelist())!=len(manifest['files'])+1:raise ValueError('Archive verification failed')
        write_json(out.parent/(c['run_id']+'_archive_receipt.json'),{'sha256':file_hash(archive),'bytes':archive.stat().st_size,'members':len(manifest['files'])+1,'private_patient_data_included':False,'manifest_sha256':file_hash(seal)})
        configure_logger().info('run=%s status=complete files=%s archive=%s',c['run_id'],len(manifest['files']),archive)
    except Exception as exc:
        write_json(out/'failure_receipt.json',{'utc':now(),'stage':state['current_stage'],'type':type(exc).__name__,'error':str(exc),'resume':'same_total_runner_command','routine_continue_prompt_required':False})
        state['status']='public_translation_cycle_failed_resumable';write_json(state_path,state);raise

if __name__=='__main__':main()
