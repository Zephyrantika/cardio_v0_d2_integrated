"""Finish or resume the qualified round-two study; sealed runs verify read-only."""
from __future__ import annotations
from datetime import datetime,timezone
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile
from cardio_mechanism_system.io import write_json,file_hash,configure_logger
ROOT=Path(__file__).resolve().parents[1]
STATIC=[
    'configs/cardio_holdout_round2.json','configs/cardio_round2_linear_comparator.json',
    'CARDIO_HOLDOUT_ROUND2_PLAN.md','docs/cardio_holdout_round2_execution.md',
    'src/cardio_mechanism_system/functional_transfer.py','tests/cardio_system/test_functional_transfer.py',
    *['scripts/'+n+'.py' for n in ['fetch_cardio_holdout_round2','acquire_cardio_round2_outcomes','fetch_pubchem_round2_pages',
        'freeze_cardio_round2_comparator','train_cardio_round2_comparator','evaluate_cardio_holdout_round2',
        'verify_cardio_holdout_round2','validate_cardio_round2_gateway','report_cardio_holdout_round2','run_cardio_holdout_round2']],
    'docs/cardio_cohort_gateway.md','scripts/run_cardio_cohort_gateway.py',
    'src/cardio_mechanism_system/cohort_gateway.py','src/cardio_mechanism_system/cohort_inference.py',
    'src/cardio_mechanism_system/translation_validation.py','src/cardio_mechanism_system/functional_validation.py',
]
PACKAGES=['numpy','pandas','pyarrow','scipy','scikit-learn','pypdf','pymupdf','pytest']


def now() -> str:return datetime.now(timezone.utc).isoformat()


def items(paths: list[Path]) -> list[dict]:
    return [{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in sorted(set(paths)) if p.is_file()]


def verify_items(entries: list[dict]) -> None:
    for r in entries:
        if file_hash(ROOT/r['path'])!=r['sha256']:raise ValueError('Changed sealed file: '+r['path'])


def child(name: str) -> None:
    configure_logger().info('stage=round2 child=%s status=running',name)
    subprocess.run([sys.executable,str(ROOT/'scripts'/name)],check=True,cwd=ROOT)


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_holdout_round2.json').read_text(encoding='utf-8'))
    out,raw,data=[ROOT/c[k] for k in ['output','raw','processed']]
    seal=out/'completion_manifest.json';archive=out.with_suffix('.zip');archive_receipt=out.parent/(c['run_id']+'_archive_receipt.json')
    if seal.exists():
        manifest=json.loads(seal.read_text(encoding='utf-8'));verify_items(manifest['files'])
        # A completed snapshot is immutable. Only an interrupted archive creation
        # may be resumed, and an existing mismatching archive is never replaced.
        if not archive.exists():
            with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
                for r in manifest['files']:z.write(ROOT/r['path'],r['path'])
                z.write(seal,seal.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None or len(z.namelist())!=len(manifest['files'])+1:raise ValueError('Archive damaged/incomplete')
        if archive_receipt.exists():
            receipt=json.loads(archive_receipt.read_text(encoding='utf-8'))
            if receipt['sha256']!=file_hash(archive) or receipt['manifest_sha256']!=file_hash(seal):raise ValueError('Archive receipt mismatch')
        else:write_json(archive_receipt,{'sha256':file_hash(archive),'bytes':archive.stat().st_size,'members':len(manifest['files'])+1,
            'manifest_sha256':file_hash(seal),'private_patient_data_included':False})
        configure_logger().info('run=%s status=complete_read_only_verified files=%s',c['run_id'],len(manifest['files']));return
    out.mkdir(parents=True,exist_ok=True)
    implementation=out/'implementation_freeze.json'
    if implementation.exists():verify_items(json.loads(implementation.read_text(encoding='utf-8'))['files'])
    else:write_json(implementation,{'utc':now(),'files':items([ROOT/p for p in STATIC]),
        'timing':'orchestration_registered_after_source_qualification_initial_analysis_and_independent_corrections',
        'scientific_rules_and_predictions_precede_full_outcome_evaluation':'see_original_protocols_and_timestamped_addenda',
        'not_blind_or_preregistered':True})
    state_path=ROOT/'CARDIO_PROJECT_STATE.json';state=json.loads(state_path.read_text(encoding='utf-8'))
    stages=[('R0','规则与预测冻结验证'),('R1','完整公开来源验证'),('R2','固定模型跨实验评价'),('R3','私有入口回归'),('R4','独立复核全测报告封存')]
    state.update(active_scientific_run=c['run_id'],status='holdout_round2_running',updated_utc=now(),
        continuous_runner={'path':'scripts/run_cardio_holdout_round2.py','config':'configs/cardio_holdout_round2.json','resumable':True,'completed_runs_read_only':True},
        next_action={'task':'finish_R0_to_R4_without_routine_continue_prompt','routine_continue_prompt_required':False})
    for sid,label in stages:
        if not any(r['id']==sid and r.get('run_id')==c['run_id'] for r in state['stages']):
            state['stages'].append({'id':sid,'name':label,'run_id':c['run_id'],'status':'pending'})
    def save(sid: str,status: str) -> None:
        state['current_stage']=sid;state['updated_utc']=now()
        for r in state['stages']:
            if r['id']==sid and r.get('run_id')==c['run_id']:
                r['status']=status
                if status=='complete':r['completion_evidence']=[(out/(sid+'_receipt.json')).relative_to(ROOT).as_posix()]
        write_json(state_path,state)
        write_json(out/'execution_status.json',{'run_id':c['run_id'],'phase':sid,'status':status,'utc':now(),
            'completed':[r['id'] for r in state['stages'] if r.get('run_id')==c['run_id'] and r['status']=='complete'],
            'routine_continue_prompt_required':False,'background_schedule_configured':False})
    try:
        for sid,label in stages[:-1]:
            receipt=out/(sid+'_receipt.json')
            if receipt.exists():verify_items(json.loads(receipt.read_text(encoding='utf-8'))['files']);save(sid,'complete');continue
            save(sid,'running')
            if sid=='R0':
                # Initial acquisition used bounded, audited routes. This runner
                # resumes their recorded results, never silently resets a freeze.
                for name in ['protocol.json','linear_comparator_protocol.json','linear_prediction_freeze.json']:
                    d=json.loads((out/name).read_text(encoding='utf-8'));verify_items(d.get('inputs',d.get('files',[])))
                paths=[out/'protocol.json',out/'endpoint_protocol.json',out/'linear_comparator_protocol.json',
                    out/'linear_prediction_freeze.json',out/'linear_feature_tie_addendum.json',out/'tie_sensitivity_addendum.json',
                    out/'pdf_parser_clarification.json',out/'pdf_guide_order_clarification.json',out/'pdf_glyph_clipping_correction.json']
            elif sid=='R1':
                child('fetch_pubchem_round2_pages.py')
                for name in ['lucero_tables.pdf','smith2022_supplementary.zip']:
                    f=raw/name;r=json.loads(f.with_name(f.name+'.receipt.json').read_text(encoding='utf-8'))
                    if file_hash(f)!=r['sha256']:raise ValueError('Qualified source changed')
                paths=[*raw.rglob('*'),out/'candidate_methods_audit.json',out/'outcome_acquisition.json',out/'pubchem_complete_universe_receipt.json']
            elif sid=='R2':
                child('train_cardio_round2_comparator.py');child('evaluate_cardio_holdout_round2.py')
                paths=[*data.rglob('*'),out/'assay_qc.json',out/'functional_evaluation.json',out/'source_lineage_audit.json',
                    out/'lucero_extraction_qc.json',out/'final_source_audit.json',out/'linear_training_receipt.json']
            else:
                child('validate_cardio_round2_gateway.py')
                paths=[*(out/'private_templates').rglob('*'),*(out/'synthetic_gateway_check').rglob('*'),
                    out/'synthetic_gateway_fixture.csv',out/'private_gateway_receipt.json']
            write_json(receipt,{'stage':sid,'status':'complete','utc':now(),'files':items(paths),'private_patient_data_used':False})
            save(sid,'complete')
        save('R4','running');child('verify_cardio_holdout_round2.py')
        runtime={name:version(name) for name in PACKAGES}
        versions=out/'runtime_versions.json';requirements=out/'runtime_requirements.txt'
        if versions.exists():
            if json.loads(versions.read_text(encoding='utf-8'))['packages']!=runtime:raise ValueError('Runtime changed during resume')
        else:
            write_json(versions,{'utc':now(),'python':sys.version,'packages':runtime,'scope':'incremental_run_direct_dependencies;requires_existing_project_environment'})
            requirements.write_text('# Direct dependencies of this incremental study; existing project required.\n'+''.join(n+'=='+v+'\n' for n,v in runtime.items()),encoding='utf-8')
        test_receipt=out/'pytest_receipt.json'
        if test_receipt.exists():
            r=json.loads(test_receipt.read_text(encoding='utf-8'))
            if r['implementation_freeze_sha256']!=file_hash(implementation) or r['runtime_versions_sha256']!=file_hash(versions) or r['log_sha256']!=file_hash(out/'pytest_full.log') or r['exit_code']!=0:raise ValueError('Test receipt mismatch')
        else:
            log=out/'pytest_full.log'
            with log.open('w',encoding='utf-8') as stream:
                result=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
            matches=re.findall(r'(\d+) passed',log.read_text(encoding='utf-8'))
            if result.returncode!=0 or not matches:raise RuntimeError('Full pytest failed: '+str(log))
            write_json(test_receipt,{'utc':now(),'exit_code':0,'tests_passed':int(matches[-1]),'command':'python -m pytest -q -p no:cacheprovider','scope':'full_project',
                'log_sha256':file_hash(log),'implementation_freeze_sha256':file_hash(implementation),'runtime_versions_sha256':file_hash(versions)})
        child('report_cardio_holdout_round2.py')
        entry=ROOT/'CARDIO_ROUND2_ENTRY.md'
        entry.write_text('# 当前项目入口：第二轮公开验证完成\n\n'
            '项目：D:/projects/phenotype-network-v0；运行：'+c['run_id']+'。\n\n'
            '- 完整结果：docs/cardio_holdout_round2_results.md\n'
            '- 执行契约与后续路线：docs/cardio_holdout_round2_execution.md\n'
            '- 私有接入：docs/cardio_cohort_gateway.md\n'
            '- 封存：outputs/cardio_holdout_round2/'+c['run_id']+'/completion_manifest.json\n'
            '- 公开增量：outputs/cardio_holdout_round2/'+c['run_id']+'.zip（依赖现有项目与上轮输入）\n\n'
            '总入口：`.venv/python.exe scripts/run_cardio_holdout_round2.py`；完成后只读验证。\n'
            '独立复核：`.venv/python.exe scripts/verify_cardio_holdout_round2.py --read-only`。\n\n'
            '本轮补齐两项完整功能研究，测试单个旧实验训练的L2融合；54项新增检验校正后无显著结果，保留默认算法。'
            '无临床数据，不宣称患者精度提升。后续先处理来源集中与端点一致性；详细任务与结束条件见执行契约。'
            '无需普通阶段逐次确认；未配置后台定时运行。\n',encoding='utf-8')
        write_json(out/'R4_receipt.json',{'stage':'R4','status':'complete','utc':now(),'files':items([out/'independent_verification.json',test_receipt,out/'pytest_full.log',
            versions,requirements,out/'algorithm_decision.json',out/'完整结果与算法决策.md',ROOT/'docs/cardio_holdout_round2_results.md',entry]),'clinical_effect_established':False})
        save('R4','complete')
        state.update(status='holdout_round2_complete_no_supported_replacement',current_stage='complete',next_stage=None,
            latest_completed_scientific_run=c['run_id'],latest_full_tests=json.loads(test_receipt.read_text(encoding='utf-8')),
            artifact_report={'path':'docs/cardio_holdout_round2_results.md','sha256':file_hash(ROOT/'docs/cardio_holdout_round2_results.md')},
            resume_instructions={'path':entry.relative_to(ROOT).as_posix(),'sha256':file_hash(entry),'prior_entries_preserved':True},
            next_action={'task':'source_balanced_mechanism_diagnosis_and_endpoint_contract_in_new_development_cycle',
                'routine_continue_prompt_required':False,'current_cycle_complete':True,'new_holdout_required_for_new_generalization_claim':True},updated_utc=now())
        state['scientific_defaults']['new_algorithms_implemented_by_this_plan']=True
        state['scientific_defaults']['new_L2_comparator_default_promoted']=False
        write_json(state_path,state)
        write_json(out/'execution_status.json',{'run_id':c['run_id'],'phase':'complete','status':'complete','utc':now(),
            'completed':[s[0] for s in stages],'routine_continue_prompt_required':False,'background_schedule_configured':False,'clinical_effect_established':False})
        write_json(out/'project_state_at_completion.json',state)
        # Explicit roots from this public study; no user-supplied private paths.
        paths=[*raw.rglob('*'),*data.rglob('*'),*out.rglob('*'),*[ROOT/p for p in STATIC],ROOT/'docs/cardio_holdout_round2_results.md',entry]
        paths=[p for p in paths if p.is_file() and p!=seal and '__pycache__' not in p.parts]
        manifest={'run_id':c['run_id'],'status':'complete','utc':now(),'files':items(paths),'private_patient_data_included':False,
            'public_and_synthetic_only':True,'package_type':'incremental_requires_existing_project_and_frozen_parent_inputs',
            'clinical_effect_established':False,'default_algorithm_replaced':False}
        write_json(seal,manifest)
        main()  # Sealed branch creates/verifies archive without changing snapshots.
        write_json(ROOT/'CARDIO_ROUND2_DELIVERY.json',{'run_id':c['run_id'],'status':'complete','report':'docs/cardio_holdout_round2_results.md',
            'entry':entry.relative_to(ROOT).as_posix(),'archive':archive.relative_to(ROOT).as_posix(),'archive_sha256':file_hash(archive),
            'manifest_sha256':file_hash(seal),'full_tests':state['latest_full_tests']['tests_passed'],'private_patient_data_included':False})
    except Exception as exc:
        if not seal.exists():
            write_json(out/'failure_receipt.json',{'utc':now(),'stage':state['current_stage'],'error':str(exc),'type':type(exc).__name__,
                'resume':'same_total_runner_command','routine_continue_prompt_required':False})
            state['status']='holdout_round2_failed_resumable';write_json(state_path,state)
        raise


if __name__=='__main__':main()
