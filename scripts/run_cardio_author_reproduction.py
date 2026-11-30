"""Finite resumable author-program cycle, actual R MAST, and read-only sealing."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin','.venv/Scripts','.venv'])+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'))
from cardio_mechanism_system.modular_pilot import digest_file,save_json

SCRIPTS=['prepare_cardio_author_annotations.py','prepare_cardio_author_reproduction.py','cardio_author_mast_helpers.R','test_cardio_author_mast.R','fit_cardio_author_mast.R','evaluate_cardio_author_reproduction.py','report_cardio_author_reproduction.py','run_cardio_author_reproduction.py']


def verify(path: Path) -> dict:
    record=json.loads(path.read_text(encoding='utf8'))
    for role in ['inputs','outputs']:
        for name,sha in record.get(role,{}).items():
            if not Path(name).is_file() or digest_file(Path(name))!=sha:raise ValueError('Registered file changed: '+name)
    return record


class Release:
    def __init__(self) -> None:
        self.config=ROOT/'configs/cardio_author_reproduction.json';self.c=json.loads(self.config.read_text(encoding='utf8'))
        self.p,self.o,self.r=[ROOT/self.c[k] for k in ['processed','output','raw']]
        self.o.mkdir(parents=True,exist_ok=True)

    def freeze(self) -> None:
        dest=self.o/'frozen_protocol.json'
        if dest.exists():verify(dest);return
        files=[self.config,ROOT/self.c['plan'],ROOT/'src/cardio_mechanism_system/author_reproduction.py',ROOT/'tests/test_author_reproduction.py']+[ROOT/'scripts'/s for s in SCRIPTS]
        # Inputs are frozen before calculating a new projection or any effect.
        files += [ROOT/self.c['parent_seal'],ROOT/self.c['private_gateway'],Path(self.c['draft'])]
        files += [ROOT/'scripts/setup_cardio_author_R.R']
        files += [p for p in (ROOT/'data/interim/cardio_author_reproduction_technical').rglob('*') if p.is_file()]
        files += [p for p in self.r.glob('*') if p.is_file() and not p.name.endswith('.part')]
        named=ROOT/self.c['named_processed']
        files += [named/'cell_identity_audit.parquet',named/'counts/gene_names.parquet',named/'counts/indptr.npy',named/'counts/counts.float32',named/'counts/indices.int32']
        prior=ROOT/self.c['prior_raw']
        files += [prior/n for n in ['author_cNMF_pipeline_zenodo_10357455.zip','GSE210681_2kG.library.usages.k_60.dt_0_2.consensus.txt.gz','GSE210681_Table.S2.X.AllMASTStatisticalTestResults_cache.txt.gz']]
        parent=ROOT/self.c['parent_processed']
        files += [parent/n for n in ['all_modules.parquet','node_cards.parquet','actual_paths.parquet']]
        save_json(dest,{'created_utc':datetime.now(timezone.utc).isoformat(),'status':'frozen_before_projection_and_MAST',
            'inputs':{str(f.resolve()):digest_file(f) for f in files},'predeclared_positive_control':self.c['positive_control']})

    def command(self,name: str) -> None:
        with (self.o/(Path(name).stem+'.log')).open('a',encoding='utf8') as log:
            run=subprocess.run([str(ROOT/'.venv/python.exe'),'-X','utf8',str(ROOT/'scripts'/name)],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,timeout=5400,env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'))
        if run.returncode:raise RuntimeError('Stage failed; inspect log: '+name)

    def mast(self) -> None:
        receipt=self.o/'mast_complete.json'
        if receipt.exists():verify(receipt);return
        rscript=ROOT/'.external_envs/cardio_author_R/bin/Rscript.exe'
        if not rscript.exists():raise RuntimeError('Isolated R is missing; install official checked runtime')
        with (self.o/'R_MAST_smoke_test.log').open('w',encoding='utf8') as stream:
            check=subprocess.run([str(rscript),'--vanilla',str(ROOT/'scripts/test_cardio_author_mast.R')],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=180)
        if check.returncode:raise RuntimeError('R MAST synthetic contrast test failed')
        processes=[];streams=[]
        try:
            for worker in range(self.c['mast_workers']):
                stream=(self.o/f'MAST_worker_{worker}.log').open('a',encoding='utf8');streams.append(stream)
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LANGUAGE='en')
                processes.append(subprocess.Popen([str(rscript),'--vanilla',str(ROOT/'scripts/fit_cardio_author_mast.R'),str(self.p),str(self.o),str(worker),str(self.c['mast_workers'])],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env))
            started=time.monotonic()
            while any(v.poll() is None for v in processes):
                if time.monotonic()-started>5400:raise TimeoutError('MAST phase exceeded90min; chunks retained for resume')
                time.sleep(10)
            if any(v.returncode for v in processes):raise RuntimeError('R MAST worker failed; inspect logs')
        finally:
            for v in processes:
                if v.poll() is None:v.terminate()
            for s in streams:s.close()
        chunks=list((self.o/'mast_chunks').glob('*.tsv'))
        import pandas as pd
        if len(chunks)!=len(pd.read_csv(self.p/'mast_targets.tsv',sep='\t')):raise ValueError('MAST did not finish all targets')
        files=chunks+[self.o/'control_null.tsv',self.o/'R_sessionInfo.txt']
        save_json(receipt,{'status':'complete','actual_package':'R MAST','outputs':{str(f.resolve()):digest_file(f) for f in files}})

    def tests(self) -> None:
        receipt=self.o/'full_test_receipt.json';log=self.o/'pytest_full.log'
        if receipt.exists():verify(receipt);return
        with log.open('w',encoding='utf8') as stream:
            run=subprocess.run([str(ROOT/'.venv/python.exe'),'-m','pytest','-q'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
        if run.returncode:raise RuntimeError('Full pytest failed')
        count=re.search(r'(\d+) passed',log.read_text(encoding='utf8',errors='replace'))
        if count is None:raise ValueError('Missing pytest result')
        sources=[p for folder in ['src','tests'] for p in (ROOT/folder).rglob('*.py')]
        save_json(receipt,{'status':'complete','tests_passed':int(count.group(1)),'inputs':{str(f.resolve()):digest_file(f) for f in sources},'outputs':{str(log.resolve()):digest_file(log)}})

    def run(self,stage: str) -> None:
        seal=self.o/'completion_manifest.json'
        if seal.exists():
            m=verify(seal);verify(ROOT/self.c['parent_seal']);logging.info('Author cycle verified read-only: %d outputs',len(m['outputs']));return
        if stage=='verify':raise ValueError('Cycle not sealed')
        verify(ROOT/self.c['parent_seal']);self.freeze()
        if not (self.o/'program_annotation_audit.json').exists():self.command('prepare_cardio_author_annotations.py')
        if not (self.o/'prepare_complete.json').exists():self.command('prepare_cardio_author_reproduction.py')
        verify(self.o/'prepare_complete.json')
        if stage=='prepare':return
        self.mast()
        if not (self.o/'evaluation_complete.json').exists():self.command('evaluate_cardio_author_reproduction.py')
        verify(self.o/'evaluation_complete.json');self.tests();self.command('report_cardio_author_reproduction.py')
        entry=ROOT/'CARDIO_AUTHOR_REPRODUCTION_ENTRY.md'
        tests=json.loads((self.o/'full_test_receipt.json').read_text(encoding='utf8'))
        entry.write_text('# 心血管项目：原论文程序与MAST复核\n\n2026-11-03，完整有限周期已执行。\n\n'
            f'[通俗结果]({(self.o/"summary_easy_zh.md").as_posix()}) · [完整报告]({(self.o/"report_zh.md").as_posix()}) · [执行方案]({(ROOT/self.c["plan"]).as_posix()})\n\n'
            f'全项目pytest：{tests["tests_passed"]}项通过。默认算法保留；没有临床/因果或IVUS验证结论。\n\n'
            '运行`.venv/python.exe scripts/run_cardio_author_reproduction.py`，中断可续跑，完成后只读核验。\n',encoding='utf8')
        current=ROOT/'CARDIO_CURRENT_ENTRY.md';content=current.read_text(encoding='utf8')
        update='2026-11-03 [原论文60程序与MAST复核完成](D:/projects/phenotype-network-v0/CARDIO_AUTHOR_REPRODUCTION_ENTRY.md)：有名计数重投影、真实MAST批次调整、阳性/空比较与lane复现、候选模块功能连接已落表；默认保持。\n\n'
        if update not in content:current.write_text(content.replace('# 心血管项目：当前接续入口\n\n','# 心血管项目：当前接续入口\n\n'+update,1),encoding='utf8')
        inputs=verify(self.o/'frozen_protocol.json')['inputs']
        inputs.update(json.loads((self.o/'full_test_receipt.json').read_text(encoding='utf8'))['inputs'])
        outputs={str(f.resolve()):digest_file(f) for folder in [self.p,self.o,self.r] for f in folder.rglob('*') if f.is_file() and f.name!='completion_manifest.json' and not f.name.endswith(('.log','.part'))}
        outputs[str(entry.resolve())]=digest_file(entry);outputs[str((self.o/'pytest_full.log').resolve())]=digest_file(self.o/'pytest_full.log')
        save_json(seal,{'release_id':self.c['release_id'],'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'inputs':inputs,'outputs':outputs,
            'default_replaced':False,'private_data_used':False,'clinical_or_causal_claim':False,'background_automation_created':False})
        verify(seal);verify(ROOT/self.c['parent_seal']);logging.info('Author reproduction cycle completed and sealed')

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['run','prepare','verify'],default='run')
    Release().run(parser.parse_args().stage)
