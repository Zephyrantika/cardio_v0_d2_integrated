"""Finish one bounded public-data repair cycle; completed runs verify read-only."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin','.venv/Scripts','.venv'])+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from cardio_mechanism_system.modular_pilot import digest_file,save_json

SCRIPTS=['audit_cardio_repair_sources.py','fit_cardio_repair_programs.py','recover_cardio_repair_genetics.py',
    'supplement_cardio_repair_genetics.py','run_cardio_repair_mechanism.py','evaluate_cardio_repair_programs.py',
    'finalize_cardio_repair_data.py','report_cardio_repair_programs.py','run_cardio_repair_release.py']
STAGES=[('source_audit','audit_cardio_repair_sources.py',False),('programs','fit_cardio_repair_programs.py',True),
    ('genetic_recovery','recover_cardio_repair_genetics.py',False),('genetic_quality_fallback','supplement_cardio_repair_genetics.py',False),
    ('explanations','run_cardio_repair_mechanism.py',False),('evaluation','evaluate_cardio_repair_programs.py',False),
    ('data_chain','finalize_cardio_repair_data.py',False)]
ACTIVE_PROTOCOLS=['program_fit_protocol_v2.json','mechanism_protocol_v2.json','evaluation_protocol_v2.json',
    'family_deletion_protocol.json','genetic_recovery_protocol.json','genetic_quality_fallback_protocol.json']


def verify(path: Path) -> dict:
    data=json.loads(path.read_text(encoding='utf8'))
    for section in ['inputs','outputs','raw_files']:
        for name,sha in data.get(section,{}).items():
            if not Path(name).is_file() or digest_file(Path(name))!=sha:raise ValueError('Registered file changed: '+name)
    return data


class Release:
    def __init__(self) -> None:
        self.config=ROOT/'configs/cardio_repair_program.json'
        self.c=json.loads(self.config.read_text(encoding='utf8'))
        self.p,self.o=ROOT/self.c['processed'],ROOT/self.c['output']
        self.o.mkdir(parents=True,exist_ok=True)

    def command(self,name: str,isolated: bool=False) -> None:
        python=ROOT/('.external_envs/cardio_programs/Scripts/python.exe' if isolated else '.venv/python.exe')
        with (self.o/(Path(name).stem+'_release.log')).open('w',encoding='utf8') as stream:
            run=subprocess.run([str(python),'-X','utf8',str(ROOT/'scripts'/name)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                timeout=28800 if isolated else 10800,env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
        if run.returncode:raise RuntimeError('Stage failed; read release log for '+name)

    def scientific_checks(self) -> None:
        receipt=self.o/'scientific_checks_complete.json'
        if receipt.exists():verify(receipt);return
        import numpy as np
        import pandas as pd
        from threadpoolctl import threadpool_limits
        from run_cardio_repair_mechanism import Repair
        with threadpool_limits(limits=2):
            r=Repair();base=pd.read_parquet(self.p/'base_modules.parquet');differences=[]
            for q in r.queries:
                rebuilt=r.found(r.potentials[q['name']],r.original,'M1_program_connected')
                before=base.loc[base['query'].eq(q['name'])&base.method.eq('M1_program_connected')]
                old=before.set_index('module_signature').module_statistic.sort_index()
                new=rebuilt.set_index('module_signature').module_statistic.sort_index()
                if old.index.tolist()!=new.index.tolist() or not np.allclose(old,new,rtol=0,atol=1e-12):raise ValueError('Selector changed after speed correction')
                differences.append({'query':q['name'],'candidate_signatures_equal':True,'max_statistic_error':float(np.abs(old-new).max())})
            projection=[]
            for ct in self.c['programs']['cell_types']:
                key=ct.replace(' ','_');folder=self.p/'programs'/key
                z=np.load(folder/'official/cnmf_tmp/official.usages.k_10.dt_0_5.consensus.df.npz',allow_pickle=True)
                u=pd.DataFrame(z['data'],index=z['index'],columns=z['columns']);u.index=u.index.astype(str)
                u=u.div(u.sum(axis=1),axis=0);u.columns=[key+':K10:P'+str(c) for c in u.columns]
                cells=pd.read_parquet(folder/'projected_cell_usage.parquet')
                own=cells.loc[cells.reference_role.eq('development')].pivot(index='cell_id',columns='program_id',values='usage')
                error=float(np.abs(u.loc[own.index,own.columns].to_numpy()-own.to_numpy()).max())
                if error>1e-5:raise ValueError('Frozen projection does not match official train usage')
                projection.append({'cell_type':ct,'max_absolute_usage_fraction_error':error,'tolerance':1e-5,
                    'dtype_limitation':'official_single_precision_TPM_vs_float64_projection'})
        controls=pd.read_parquet(self.p/'HPO_nulls.parquet')
        if not controls.groupby(['query','method']).size().eq(199).all() or len(controls)!=1592:raise ValueError('Missing null comparisons')
        frequencies=pd.read_parquet(self.p/'stability_matches.parquet')
        counts=frequencies.groupby(['query','method','module_id','mode']).size()
        if set(counts.index.get_level_values('mode'))!={'edge_noise','network_subsample','algorithm_seed'}:raise ValueError('Missing stability modes')
        for mode,repeats in [('edge_noise',20),('network_subsample',20),('algorithm_seed',10)]:
            if not counts.xs(mode,level='mode').eq(repeats).all():raise ValueError('Incomplete paired stability trials')
        notes=self.o/'technical_execution_notes.json'
        save_json(notes,{'cNMF_repair':'Official1.7.0 returns K statistics rather than saving stats file. Original protocol preserved; active v2 uses returned stats and official TPM sample standard deviation. No outcome or hyperparameter changed.',
            'selector_repair':'Pandas Arrow isin repeatedly scanned full65k index. Replace with same canonical-ID index mapping; verify all four frozen candidate sets and statistics unchanged.',
            'evaluation_repair':'Fixed program-supported LDL-depleted domain contains zero measured hits. Preserve domain, mark AP/difference unevaluable, continue all other outcomes.',
            'API_repair':'GraphQL HTTP400 explicitly reports query too expensive. Reduce nested page size, preserve raw requests and complete pagination. Then one metadata-quality fallback per LDL/CRP.',
            'superseded_protocols':['program_fit_protocol.json','mechanism_protocol.json','evaluation_protocol.json'],
            'superseded_input_hashes_are_historical_not_active_integrity_contracts':True,
            'fit_iteration_warning':'500-iteration convergence warnings retained; no performance tuning',
            'archive':{str(p.resolve()):digest_file(p) for p in (ROOT/'data/interim/cardio_repair_technical').glob('*') if p.is_file()}})
        save_json(receipt,{'status':'complete','outputs':{str(notes.resolve()):digest_file(notes)},
            'four_query_selector_equivalence':differences,'official_projection_equivalence':projection,
            'matched_HPO_runs':len(controls),'shared_stability_match_rows':len(frequencies)})

    def tests(self) -> None:
        files=[p for folder in ['src','tests'] for p in (ROOT/folder).rglob('*.py')]
        files += [ROOT/'scripts'/s for s in SCRIPTS]+[self.config]
        sources={str(p.resolve()):digest_file(p) for p in sorted(files)}
        receipt,log=self.o/'full_test_receipt.json',self.o/'pytest_full.log'
        if receipt.exists():
            previous=json.loads(receipt.read_text(encoding='utf8'))
            if previous['sources']==sources and log.exists() and digest_file(log)==previous['log_sha256'] and previous['exit_code']==0:return
        with log.open('w',encoding='utf8') as stream:
            run=subprocess.run([str(ROOT/'.venv/python.exe'),'-m','pytest','-q'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=1800,
                env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
        if run.returncode:raise RuntimeError('Full pytest failed; inspect pytest_full.log')
        match=re.search(r'(\d+) passed',log.read_text(encoding='utf8',errors='replace'))
        if match is None:raise ValueError('No completed full-test count')
        save_json(receipt,{'exit_code':0,'sources':sources,'tests_passed':int(match.group(1)),'command':'.venv/python.exe -m pytest -q',
            'log_sha256':digest_file(log),'cache_warning_is_not_test_failure':True})

    def publish(self) -> Path:
        audit=json.loads((self.o/'scientific_audit.json').read_text(encoding='utf8'))
        tests=json.loads((self.o/'full_test_receipt.json').read_text(encoding='utf8'))
        path=ROOT/'CARDIO_REPAIR_PROGRAM_ENTRY.md';out=self.o.as_posix()
        text='\n'.join(['# 心血管项目：细胞程序与数据来源修复','',
            '2026-11-02；状态：完整有限周期已完成。', '',
            f'[易懂结果]({out}/summary_easy_zh.md) · [完整报告]({out}/report_zh.md) · [完整方案]({(ROOT/self.c["plan"]).as_posix()})', '',
            f'官方cNMF学到{audit["fitted_programs"]}套程序，形成{audit["M1_unique_components"]}个不同PPI连通候选；'
            f'{audit["HPO_profile_hypotheses"]}组表型针对性主检验均未通过；6项总体功能比较中没有正向区间收益。默认算法保留。', '',
            'LDL/CRP/尿酸来源和位点证据已补齐并组织，原始QC、映射缺失和来源重叠均保留。完整扰动响应矩阵缺失，因此没有训练State或小样本预测模型。', '',
            f'全项目pytest：{tests["tests_passed"]}项通过。没有临床准确率、IVUS或因果结论。', '',
            '运行`.venv/python.exe scripts/run_cardio_repair_release.py`；本轮封存后该命令仅只读核验。`--stage verify`显式核验。', '',
            f'[数据组织]({out}/data_organization_zh.md) · [算法对照表]({out}/algorithm_comparison.md) · '
            '[私有入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)', ''])
        path.write_text(text,encoding='utf8')
        current=ROOT/'CARDIO_CURRENT_ENTRY.md';content=current.read_text(encoding='utf8')
        prefix=('2026-11-02 [细胞程序与数据来源修复已完成](D:/projects/phenotype-network-v0/CARDIO_REPAIR_PROGRAM_ENTRY.md)：'
            'cNMF、位点来源补齐、199次匹配HPO、稳定性、实际家族删除、功能/队列比较已落表。没有整体收益，保留原默认算法。\n\n')
        if prefix not in content:
            content=content.replace('# 心血管项目：当前接续入口\n\n','# 心血管项目：当前接续入口\n\n'+prefix,1)
            current.write_text(content,encoding='utf8')
        return path

    def run(self,stage: str) -> None:
        manifest=self.o/'completion_manifest.json'
        if manifest.exists():
            verify(manifest);verify(ROOT/self.c['parent_seal']);logging.info('repair_release_verified_read_only');return
        if stage=='verify':raise ValueError('This cycle has not yet been sealed')
        verify(ROOT/self.c['parent_seal'])
        for name,script,isolated in STAGES:
            receipt=self.o/(name+'_complete.json')
            if not receipt.exists():self.command(script,isolated)
            verify(receipt)
        for name in ['candidates','HPO_null','stability','conditional_learning']:
            verify(self.o/(name+'_complete.json'))
        self.scientific_checks()
        self.command('report_cardio_repair_programs.py')
        self.tests()
        entry=self.publish()
        inputs={}
        for name in ACTIVE_PROTOCOLS:
            protocol=self.o/name;verify(protocol)
            inputs.update(json.loads(protocol.read_text(encoding='utf8')).get('inputs',{}))
        files=[self.config,ROOT/self.c['plan'],ROOT/self.c['parent_seal'],ROOT/'docs/cardio_cohort_gateway.md',
            Path('C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx')]
        files += [ROOT/'scripts'/s for s in SCRIPTS]
        files += [p for folder in ['src','tests'] for p in (ROOT/folder).rglob('*.py')]
        inputs.update({str(p.resolve()):digest_file(p) for p in files})
        save_json(self.o/'runtime_versions.json',{'python':sys.version,'primary':{name:version(name) for name in ['numpy','pandas','scipy','scikit-learn','igraph','leidenalg']},
            'cnmf_environment':'.external_envs/cardio_programs','cnmf_runtime_receipt':'cnmf_runtime.json','default_algorithm_replaced':False})
        outputs={str(p.resolve()):digest_file(p) for folder in [self.p,self.o,ROOT/self.c['raw']] for p in folder.rglob('*')
            if p.is_file() and p.name!='completion_manifest.json' and p.suffix not in ['.log','.pid']}
        outputs[str(entry.resolve())]=digest_file(entry)
        save_json(manifest,{'release_id':self.c['release_id'],'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
            'inputs':inputs,'outputs':outputs,'all_finite_stages_handled':True,'conditional_learning':'skipped_missing_complete_response_matrix',
            'clinical_accuracy_or_causal_claim':False,'default_algorithm_replaced':False,'background_automation_created':False})
        verify(manifest);verify(ROOT/self.c['parent_seal'])
        logging.info('repair_release_complete files=%d',len(outputs))


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['run','verify'],default='run')
    args=parser.parse_args();Release().run(args.stage)


if __name__=='__main__':main()
