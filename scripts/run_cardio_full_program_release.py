"""Complete or resume one finite public-data cycle; sealed runs verify read-only."""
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

SCRIPTS=['acquire_cardio_full_program.py','run_cardio_full_program.py','evaluate_cardio_full_program.py',
    'learn_cardio_full_program.py','finalize_cardio_full_program.py','report_cardio_full_program.py','run_cardio_full_program_release.py']
PROTOCOLS=['scientific_protocol_v2.json','evaluation_protocol.json','aggregate_learning_protocol.json']


def verify(path: Path) -> dict:
    data=json.loads(path.read_text(encoding='utf8'))
    for role in ['inputs','outputs','raw_files']:
        for name,sha in data.get(role,{}).items():
            p=Path(name)
            if not p.is_file() or digest_file(p)!=sha:raise ValueError('Registered file changed: '+name)
    return data


class Release:
    def __init__(self) -> None:
        self.config=ROOT/'configs/cardio_full_program.json';self.c=json.loads(self.config.read_text(encoding='utf8'))
        self.p,self.o,self.r=[ROOT/self.c[k] for k in ['processed','output','raw']]
        self.o.mkdir(parents=True,exist_ok=True)

    def command(self,script: str) -> None:
        with (self.o/(Path(script).stem+'_release.log')).open('w',encoding='utf8') as stream:
            run=subprocess.run([str(ROOT/'.venv/python.exe'),'-X','utf8',str(ROOT/'scripts'/script)],cwd=ROOT,
                stdout=stream,stderr=subprocess.STDOUT,timeout=7200,env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
        if run.returncode:raise RuntimeError('Stage failed: '+script+'; read release log')

    def acquire(self) -> None:
        self.command('acquire_cardio_full_program.py')
        from acquire_cardio_full_program import acquire
        assets=[('GSE210681_Table.S2.X.AllMASTStatisticalTestResults_cache.txt.gz',
            self.c['public_perturbation']['official_base']+'GSE210681_Table.S2.X.AllMASTStatisticalTestResults.txt.gz?download=1',150000000),
            ('author_cNMF_pipeline_zenodo_10357455.zip','https://zenodo.org/api/records/10357455/files/EngreitzLab/cNMF_pipeline-v1.0.zip/content',20000000)]
        for asset in assets:
            if acquire(*asset) is None:raise RuntimeError('Bounded official fallback exhausted: '+asset[0])

    def checks(self) -> None:
        receipt=self.o/'scientific_checks_complete.json'
        if receipt.exists():verify(receipt);return
        import numpy as np
        import pandas as pd
        from threadpoolctl import threadpool_limits
        from run_cardio_full_program import FullProgram,METHODS
        with threadpool_limits(limits=2):
            r=FullProgram();base=pd.read_parquet(self.p/'base_modules.parquet');rank=pd.read_parquet(self.p/'gene_rankings.parquet');checks=[]
            for q in r.queries:
                query=q['name'];v=r.potentials[query];enhanced,_,_=r.support.apply(v)
                frozen=rank.loc[rank['query'].eq(query)]
                if not np.array_equal(frozen.N1_full_program_addition.to_numpy(),enhanced[r.p.gix]):raise ValueError('Frozen additional ranking changed')
                unsupported=~r.support.supported
                if not np.array_equal(enhanced[r.p.gix][unsupported],v[r.p.gix][unsupported]):raise ValueError('No-support fallback changed')
                for method in METHODS:
                    found=r.found(v,r.original,method)
                    previous=base.loc[base['query'].eq(query)&base.method.eq(method)]
                    old=previous.set_index('module_signature').module_statistic.sort_index();new=found.set_index('module_signature').module_statistic.sort_index()
                    if old.index.tolist()!=new.index.tolist() or not np.allclose(old,new,rtol=0,atol=1e-12):raise ValueError('Frozen module selector changed')
                    checks.append({'query':query,'method':method,'signatures_equal':True,'maximum_statistic_error':float(np.abs(old-new).max())})
            paths=pd.read_parquet(self.p/'actual_paths.parquet');edges=0
            for row in paths.itertuples():
                indices=list(row.node_indices)
                if r.nodes.iloc[indices].node_id.astype(str).tolist()!=list(row.node_ids):raise ValueError('Path node-ID mismatch')
                for i,j in zip(indices[:-1],indices[1:]):
                    if not any(float(m[i,j])+float(m[j,i])>0 for m in r.original.values()):raise ValueError('Path includes nonexistent original edge')
                    edges+=1
        null=pd.read_parquet(self.p/'HPO_nulls.parquet')
        if len(null)!=1592 or not null.groupby(['query','method']).size().eq(199).all() or not null.complete_selection_and_scaling_rerun.all():raise ValueError('Incomplete selection null family')
        stability=pd.read_parquet(self.p/'stability_matches.parquet').groupby(['query','method','module_id','mode']).size()
        for mode,n in [('edge_noise',20),('network_subsample',20),('algorithm_seed',10)]:
            if not stability.xs(mode,level='mode').eq(n).all():raise ValueError('Incomplete stability comparison')
        folds=pd.read_parquet(self.p/'learning/target_folds.parquet')
        pred=pd.read_parquet(self.p/'learning/out_of_fold_predictions.parquet')
        y=pd.read_parquet(self.p/'learning/target_responses.parquet').set_index('gene_id')
        if folds.gene_id.duplicated().any() or not pred.groupby('gene_id').fold.nunique().eq(1).all():raise ValueError('Target fold leakage')
        for fold,g in folds.groupby('fold'):
            train=folds.loc[folds.fold.ne(fold),'gene_id'];mean=y.loc[train].mean()
            actual=pred.loc[pred.fold.eq(fold)&pred.method.eq('training_target_mean')]
            if not np.allclose(actual.predicted,actual.program_id.map(mean),rtol=0,atol=1e-12):raise ValueError('Mean baseline used held-out targets')
        old=json.loads((self.o/'scientific_protocol.json').read_text(encoding='utf8'))
        archive=ROOT/'data/interim/cardio_full_program_technical'
        preserved={str(archive/'full_program_v1.py'):old['inputs'][str((ROOT/'src/cardio_mechanism_system/full_program.py').resolve())],
            str(archive/'run_cardio_full_program_v1.py'):old['inputs'][str((ROOT/'scripts/run_cardio_full_program.py').resolve())]}
        for name,sha in preserved.items():
            if digest_file(Path(name))!=sha:raise ValueError('Original implementation archive changed')
        note=self.o/'technical_execution_notes.json'
        save_json(note,{'technical_repair':'sklearn single-output Ridge predicts 1D; reshape to [test_targets,outputs]. Only one-output fixture affected; actual 60-output calculation unchanged.',
            'original_code_hashes':preserved,'original_protocol':'scientific_protocol.json','active_protocol':'scientific_protocol_v2.json',
            'frozen_ranks_and_selectors_reproduced':checks,'original_paths_verified_edges':edges,
            'matched_HPO_selection_runs':len(null),'learning_canonical_targets':len(folds),
            'MAST_fallback':'Same official FTP file with download=1 query overcame repeated403; all failure receipts retained',
            'metadata_receipt_schema_repair':'Two preflight metadata receipts have SHA256 and a source-plan note, without exact request URL. Preserve receipts, report missing URL rather than invent it; original organizer archived.',
            'protocol_status':'v1 hashes historical; preserved code archives verify them; v2 hashes current executable code',
            'no_outcome_or_hyperparameter_changed_by_repair':True})
        save_json(receipt,{'status':'complete','outputs':{str(note.resolve()):digest_file(note)},
            'checks':checks,'real_path_edges_verified':edges,'group_overlap':0})

    def tests(self) -> None:
        sources=[p for folder in ['src','tests'] for p in (ROOT/folder).rglob('*.py')]
        sources += [ROOT/'scripts'/s for s in SCRIPTS]+[self.config,ROOT/'configs/cardio_full_program_aggregate_learning.json']
        hashes={str(p.resolve()):digest_file(p) for p in sorted(sources)}
        receipt,log=self.o/'full_test_receipt.json',self.o/'pytest_full.log'
        if receipt.exists():
            old=json.loads(receipt.read_text(encoding='utf8'))
            if old['sources']==hashes and old['exit_code']==0 and log.exists() and digest_file(log)==old['log_sha256']:return
        with log.open('w',encoding='utf8') as stream:
            run=subprocess.run([str(ROOT/'.venv/python.exe'),'-m','pytest','-q'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                timeout=1800,env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
        if run.returncode:raise RuntimeError('Full pytest failed; inspect pytest_full.log')
        match=re.search(r'(\d+) passed',log.read_text(encoding='utf8',errors='replace'))
        if not match:raise ValueError('Full-test completion count missing')
        save_json(receipt,{'exit_code':0,'tests_passed':int(match.group(1)),'sources':hashes,'log_sha256':digest_file(log),
            'command':'.venv/python.exe -m pytest -q'})

    def publish(self) -> Path:
        tests=json.loads((self.o/'full_test_receipt.json').read_text(encoding='utf8'))
        out=self.o.as_posix();entry=ROOT/'CARDIO_FULL_PROGRAM_ENTRY.md'
        lines=['# 心血管项目：完整程序与公开扰动结果','',
            '2026-11-02；状态：完整有限周期已执行。原始数据、历史封存保留。', '',
            f'[易懂结果]({out}/summary_easy_zh.md) · [完整报告]({out}/report_zh.md) · [算法性能表]({out}/algorithm_comparison.md)', '',
            f'[完整方案]({(ROOT/self.c["plan"]).as_posix()}) · [目标级学习补充方案]({(ROOT/"docs/cardio_full_program_aggregate_plan_20261102.md").as_posix()})','',
            '程序支持1547→14247基因；6项脂质AP小幅上升，Top100无提升；8组表型检验均未通过。2113目标×60效应的Ridge误差比均值高0.85%。默认算法保持，未声称临床精度或机制验证。','',
            f'全项目pytest：{tests["tests_passed"]}项通过。', '',
            '运行`.venv/python.exe scripts/run_cardio_full_program_release.py`；封存完成后只读核验。显式核验加`--stage verify`。','',
            f'[科学摘要]({out}/scientific_audit.json) · [数据用途]({out}/data_role_ledger.json) · [扰动模型结果]({out}/aggregate_learning_results.json)', '',
            '[私有数据入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)。未创建无限后台任务。','']
        entry.write_text('\n'.join(lines),encoding='utf8')
        current=ROOT/'CARDIO_CURRENT_ENTRY.md';content=current.read_text(encoding='utf8')
        update=('2026-11-02 [完整程序与公开扰动周期已完成](D:/projects/phenotype-network-v0/CARDIO_FULL_PROGRAM_ENTRY.md)：'
            '覆盖修复、同域功能比较、1592次HPO选择对照、稳定性、2113目标Ridge留出测试及全项目测试均已完成；不升级默认算法。\n\n')
        if update not in content:current.write_text(content.replace('# 心血管项目：当前接续入口\n\n','# 心血管项目：当前接续入口\n\n'+update,1),encoding='utf8')
        return entry

    def run(self,stage: str) -> None:
        seal=self.o/'completion_manifest.json'
        if seal.exists():
            data=verify(seal);verify(ROOT/self.c['parent_seal']);logging.info('full_program_verified_read_only outputs=%d',len(data['outputs']));return
        if stage=='verify':raise ValueError('Cycle is not sealed yet')
        verify(ROOT/self.c['parent_seal'])
        self.acquire()
        for script,receipt in [('run_cardio_full_program.py','family_sensitivity'),('evaluate_cardio_full_program.py','evaluation'),
            ('learn_cardio_full_program.py','conditional_learning'),('finalize_cardio_full_program.py','data_chain')]:
            if not (self.o/(receipt+'_complete.json')).exists():self.command(script)
            verify(self.o/(receipt+'_complete.json'))
        for name in ['weights','candidates','HPO_null','stability','explanations']:
            verify(self.o/(name+'_complete.json'))
        for name in PROTOCOLS:verify(self.o/name)
        self.checks();self.tests();self.command('report_cardio_full_program.py');entry=self.publish()
        inputs={}
        for name in PROTOCOLS:inputs.update(json.loads((self.o/name).read_text(encoding='utf8'))['inputs'])
        files=[self.config,ROOT/'configs/cardio_full_program_aggregate_learning.json',ROOT/self.c['plan'],
            ROOT/'docs/cardio_full_program_aggregate_plan_20261102.md',ROOT/self.c['parent_seal'],ROOT/self.c['policy']['private_gateway'],
            Path(self.c['policy']['draft'])]+[ROOT/'scripts'/s for s in SCRIPTS]
        files += [f for folder in ['src','tests'] for f in (ROOT/folder).rglob('*.py')]
        files += list((ROOT/'data/interim/cardio_full_program_technical').glob('*.py'))
        inputs.update({str(f.resolve()):digest_file(f) for f in files})
        save_json(self.o/'runtime_versions.json',{'python':sys.version,'packages':{n:version(n) for n in ['numpy','pandas','scipy','scikit-learn','igraph','leidenalg']},
            'cnmf_refitted':False,'default_algorithm_replaced':False})
        outputs={str(f.resolve()):digest_file(f) for folder in [self.p,self.o,self.r] for f in folder.rglob('*')
            if f.is_file() and f.name!='completion_manifest.json' and f.suffix not in ['.log','.pid']}
        outputs[str((self.o/'pytest_full.log').resolve())]=digest_file(self.o/'pytest_full.log');outputs[str(entry.resolve())]=digest_file(entry)
        save_json(seal,{'release_id':self.c['release_id'],'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
            'inputs':inputs,'outputs':outputs,'all_finite_stages_handled':True,'default_algorithm_replaced':False,
            'cell_lane_branch':'not_evaluable_identity_not_guessed','aggregate_MAST_learning':'executed_negative_result',
            'State':'not_run_input_incompatible','clinical_or_causal_validation_claim':False,'background_automation_created':False})
        verify(seal);verify(ROOT/self.c['parent_seal']);logging.info('full_program_release_complete outputs=%d inputs=%d',len(outputs),len(inputs))


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['run','verify'],default='run')
    Release().run(parser.parse_args().stage)


if __name__=='__main__':main()
