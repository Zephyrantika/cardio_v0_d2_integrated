"""Resume and seal the finite named-cell cycle; completed cycles verify read-only."""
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
SCRIPTS=['acquire_cardio_cell_identity.py','parse_cardio_named_counts.py','prepare_cardio_named_response.py',
    'evaluate_cardio_named_response.py','report_cardio_cell_identity.py','run_cardio_cell_identity_release.py']


def verify(path: Path) -> dict:
    data=json.loads(path.read_text(encoding='utf8'))
    for role in ['inputs','outputs']:
        for name,sha in data.get(role,{}).items():
            if not Path(name).is_file() or digest_file(Path(name))!=sha:raise ValueError('Registered file changed: '+name)
    return data


class Release:
    def __init__(self) -> None:
        self.config=ROOT/'configs/cardio_cell_identity.json';self.c=json.loads(self.config.read_text(encoding='utf8'))
        self.p,self.o,self.r=[ROOT/self.c[k] for k in ['processed','output','raw']];self.o.mkdir(parents=True,exist_ok=True)

    def command(self,script: str,isolated: bool=False) -> None:
        python=ROOT/('.external_envs/cardio_programs/Scripts/python.exe' if isolated else '.venv/python.exe')
        with (self.o/(Path(script).stem+'_release.log')).open('w',encoding='utf8') as stream:
            run=subprocess.run([str(python),'-X','utf8',str(ROOT/'scripts'/script)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                timeout=5400,env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
        if run.returncode:raise RuntimeError('Stage failed; inspect log: '+script)

    def scientific_checks(self) -> None:
        receipt=self.o/'scientific_checks_complete.json'
        if receipt.exists():verify(receipt);return
        import numpy as np
        import pandas as pd
        cells=pd.read_parquet(self.p/'cell_identity_audit.parquet');lanes=pd.read_parquet(self.p/'lane_target_responses.parquet')
        eligible=cells.loc[cells.included_identity]
        if not eligible.identity_matches_guide_target.all() or eligible.guide_CBC.duplicated().any():raise ValueError('Identity conflict entered analysis')
        if not eligible.max_umi_ct.ge(4).all() or not eligible.X2nd_place_umi_ct.le(eligible.max_umi_ct*.25).all():raise ValueError('Non-singlet entered analysis')
        controls=pd.read_parquet(self.p/'control_feature_cells.parquet')
        if not controls.is_control.all() or not set(controls.cell_id)<=set(cells.loc[cells.included&cells.is_control,'cell_id']):raise ValueError('Control representation used perturbation cells')
        weights=pd.read_parquet(ROOT/self.c['parent_processed']/'full_gene_weights.parquet')
        scores=weights.pivot(index='gene_id',columns='program_id',values='weight').fillna(0)
        programs=sorted(c for c in lanes if ':K10:P' in c and not c.startswith('unremoved_'))
        before=lanes[['unremoved_'+p for p in programs]].to_numpy()
        own=lanes.target_own_mean.to_numpy()-lanes.control_own_mean.to_numpy()
        expected=before-own[:,None]*scores.reindex(lanes.gene_id).fillna(0)[programs].to_numpy()
        if not np.allclose(lanes[programs],expected,atol=1e-12,rtol=0):raise ValueError('Own-transcript contribution removal failed')
        if not lanes.groupby(['collection','gene_id']).lane.nunique().ge(self.c['minimum_lanes_per_target']).all():raise ValueError('Insufficient target lanes entered analysis')
        if not lanes.groupby(['collection','gene_id']).n_cells.sum().ge(self.c['minimum_total_cells_per_target_collection']).all():raise ValueError('Insufficient total target cells')
        if not lanes.n_cells.ge(self.c['minimum_target_cells_per_lane']).all():raise ValueError('Insufficient target cells per lane')
        guide=pd.read_csv(ROOT/self.c['prior_raw']/'GSE210681_Dialout_guides_per_CBC.txt.gz',sep='\t')
        guide['source_row']=np.arange(len(guide))+2
        guide['guide_singlet']=guide.max_umi_ct.ge(4)&guide.X2nd_place_umi_ct.le(guide.max_umi_ct*.25)
        guide['in_named_RDS']=guide.X10x_cbc.isin(cells.guide_CBC)
        guide['join_reason']=np.where(guide.in_named_RDS,'named_RDS_identity_confirmed',np.where(~guide.guide_singlet,'not_author_guide_singlet','singlet_CBC_absent_from_author_aggregated_counts_reason_unavailable'))
        guidefile=self.p/'guide_reverse_join_audit.parquet';guide.to_parquet(guidefile,index=False)
        qc=self.o/'response_measurement_QC.json'
        save_json(qc,{'raw_guide_rows':len(guide),'guide_singlets':int(guide.guide_singlet.sum()),
            'singlet_guide_CBCs_not_in_named_RDS':int((guide.guide_singlet&~guide.in_named_RDS).sum()),
            'all_source_guide_rows_retained_in_reverse_audit':True,'guide_exclusion_counts':guide.join_reason.value_counts().to_dict(),
            'lane_target_own_transcript_mean_change_median':float((lanes.target_own_mean-lanes.control_own_mean).median()),
            'lane_target_own_transcript_decreases_fraction':float(lanes.target_own_mean.lt(lanes.control_own_mean).mean()),
            'lane_target_to_control_total_UMI_ratio_median':float((lanes.target_mean_total_UMI/lanes.control_mean_total_UMI).median()),
            'normalization_does_not_remove_all_depth_dropout_or_compositional_confounding':True})
        checks={'confirmed_named_cells':len(eligible),'response_lane_rows':len(lanes),'controls_only_feature_cells':len(controls),
            'own_transcript_max_error':float(np.abs(lanes[programs].to_numpy()-expected).max()),'positional_usage_join':False}
        status=json.loads((self.o/'learning_eligibility.json').read_text(encoding='utf8'))
        if status['status']=='executed':
            pred=pd.read_parquet(self.p/'out_of_fold_predictions.parquet');folds=pd.read_parquet(self.p/'target_folds.parquet')
            if folds.gene_id.duplicated().any() or not pred.groupby('gene_id').fold.nunique().eq(1).all():raise ValueError('Target leakage')
            primary=lanes.loc[lanes.collection.eq('11AMDox')].groupby('gene_id')[programs].mean()
            for fold,g in folds.groupby('fold'):
                mean=primary.loc[folds.loc[folds.fold.ne(fold),'gene_id']].mean()
                actual=pred.loc[pred.fold.eq(fold)&pred.method.eq('training_target_mean')]
                if not np.allclose(actual.predicted,actual.program_id.map(mean),atol=1e-12,rtol=0):raise ValueError('Baseline used held-out or late collection outcomes')
            same=pred.pivot(index=['gene_id','program_id','method'],columns='collection',values='predicted')
            for late in ['2PMDox1','2PMDox2']:
                valid=same['11AMDox'].notna()&same[late].notna()
                if not np.allclose(same.loc[valid,'11AMDox'],same.loc[valid,late],atol=1e-12,rtol=0):raise ValueError('Late response labels affected predictions')
            checks.update({'target_groups':len(folds),'target_overlap':0,'late_labels_fit':False})
        notes=self.o/'execution_notes.json'
        archive=ROOT/'data/interim/cardio_cell_identity_technical'
        save_json(notes,{'counts_storage':'Official file is double gzip long dense REAL, not sparse; streaming nonzero conversion avoided full62.8GB materialization',
            'strict20_failure':'Guide metadata-only preflight found zero targets meeting20 cells/lane and3 lanes. Before expression outcomes fixed exploratory5 cells/lane,3 lanes,total20; original configuration and plan preserved.',
            'exploratory_quality_not_high_reliability':True,'historical_input_outcomes_previously_exposed':True,
            'archive':{str(p.resolve()):digest_file(p) for p in archive.glob('*') if p.is_file()},
            'algorithm_fit_alpha':10,'hyperparameter_search':False,'default_replaced':False})
        save_json(receipt,{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in [notes,qc,guidefile]},'checks':checks})

    def tests(self) -> None:
        sources=[f for folder in ['src','tests'] for f in (ROOT/folder).rglob('*.py')]+[ROOT/'scripts'/s for s in SCRIPTS]+[self.config]
        hashes={str(f.resolve()):digest_file(f) for f in sorted(sources)}
        receipt,log=self.o/'full_test_receipt.json',self.o/'pytest_full.log'
        if receipt.exists():
            old=json.loads(receipt.read_text(encoding='utf8'))
            if old['sources']==hashes and old['exit_code']==0 and digest_file(log)==old['log_sha256']:return
        with log.open('w',encoding='utf8') as stream:
            run=subprocess.run([str(ROOT/'.venv/python.exe'),'-m','pytest','-q'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                timeout=1800,env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
        if run.returncode:raise RuntimeError('Full tests failed; inspect pytest_full.log')
        match=re.search(r'(\d+) passed',log.read_text(encoding='utf8',errors='replace'))
        if match is None:raise ValueError('Full-test completion not found')
        save_json(receipt,{'exit_code':0,'tests_passed':int(match.group(1)),'sources':hashes,'log_sha256':digest_file(log),'command':'.venv/python.exe -m pytest -q'})

    def publish(self) -> Path:
        out=self.o.as_posix();entry=ROOT/'CARDIO_CELL_IDENTITY_ENTRY.md'
        tests=json.loads((self.o/'full_test_receipt.json').read_text(encoding='utf8'))
        text=['# 心血管项目：真实细胞身份与同环境扰动','',
            '2026-11-03；有限周期已执行完成。', '',
            f'[易懂结果]({out}/summary_easy_zh.md) · [完整报告与性能表]({out}/report_zh.md) · [完整方案]({(ROOT/self.c["plan"]).as_posix()})','',
            '读取官方带名称计数，从真实CBC核对目标、guide和lane；去掉目标自身表达贡献，使用同lane显式对照；完成响应复现和固定目标留出模型比较。严格20细胞/lane门槛无可用目标，采用事先明确的5细胞/lane探索分支，质量限制见报告。默认算法保留。','',
            f'全项目pytest：{tests["tests_passed"]}项通过。', '',
            '运行`.venv/python.exe scripts/run_cardio_cell_identity_release.py`；完成封存后仅只读核验，显式核验加`--stage verify`。','',
            f'[科学摘要]({out}/scientific_audit.json) · [响应审计]({out}/named_response_audit.json) · [私有入口]({(ROOT/self.c["private_gateway"]).as_posix()})','',
            '上一轮表型针对性及单表型幅度问题仍未解决；没有临床精度、因果或IVUS验证结论。','']
        entry.write_text('\n'.join(text),encoding='utf8')
        current=ROOT/'CARDIO_CURRENT_ENTRY.md';content=current.read_text(encoding='utf8')
        update='2026-11-03 [真实细胞身份与同环境扰动周期已完成](D:/projects/phenotype-network-v0/CARDIO_CELL_IDENTITY_ENTRY.md)：官方完整计数、真实CBC核对、同lane对照、去自身表达、响应复现及固定目标留出比较已落表，严格质量门槛不足单列；默认保持。\n\n'
        if update not in content:current.write_text(content.replace('# 心血管项目：当前接续入口\n\n','# 心血管项目：当前接续入口\n\n'+update,1),encoding='utf8')
        return entry

    def run(self,stage: str) -> None:
        seal=self.o/'completion_manifest.json'
        if seal.exists():
            m=verify(seal);verify(ROOT/self.c['parent_seal']);logging.info('named_cell_verified_read_only outputs=%d',len(m['outputs']));return
        if stage=='verify':raise ValueError('Cycle is not sealed yet')
        verify(ROOT/self.c['parent_seal'])
        stages=[('acquisition','acquire_cardio_cell_identity.py',False),('count_parse','parse_cardio_named_counts.py',True),
            ('response_preparation','prepare_cardio_named_response.py',False),('evaluation','evaluate_cardio_named_response.py',False)]
        for name,script,isolated in stages:
            receipt=self.o/(name+'_complete.json')
            if not receipt.exists():self.command(script,isolated)
            verify(receipt)
        self.scientific_checks();self.tests();self.command('report_cardio_cell_identity.py');entry=self.publish()
        files=[self.config,ROOT/self.c['plan'],ROOT/self.c['parent_seal'],ROOT/self.c['private_gateway'],Path(self.c['draft'])]+[ROOT/'scripts'/s for s in SCRIPTS]
        files += [f for folder in ['src','tests'] for f in (ROOT/folder).rglob('*.py')]
        files += [p for p in (ROOT/'data/interim/cardio_cell_identity_technical').glob('*') if p.is_file()]
        inputs={str(f.resolve()):digest_file(f) for f in files}
        for protocol in ['response_protocol.json','evaluation_protocol.json']:
            record=verify(self.o/protocol);inputs.update(record['inputs'])
        env=ROOT/'.external_envs/cardio_programs/Scripts/python.exe'
        runtime=subprocess.check_output([str(env),'-c','import json;from importlib.metadata import version;print(json.dumps({n:version(n) for n in ["rdata","numpy","xarray"]}))'],cwd=ROOT,text=True)
        save_json(self.o/'runtime_versions.json',{'python':sys.version,'packages':{n:version(n) for n in ['numpy','pandas','scipy','scikit-learn']},'isolated_R_parser':json.loads(runtime)})
        outputs={str(f.resolve()):digest_file(f) for folder in [self.p,self.o,self.r] for f in folder.rglob('*') if f.is_file() and f.name!='completion_manifest.json' and f.suffix not in ['.log','.pid']}
        outputs[str((self.o/'pytest_full.log').resolve())]=digest_file(self.o/'pytest_full.log');outputs[str(entry.resolve())]=digest_file(entry)
        save_json(seal,{'release_id':self.c['release_id'],'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
            'inputs':inputs,'outputs':outputs,'all_finite_stages_handled':True,'default_replaced':False,'private_data_used':False,
            'quality':'exploratory_low_cells_per_lane_strict20_failed','clinical_or_causal_claim':False,'background_automation_created':False})
        verify(seal);verify(ROOT/self.c['parent_seal']);logging.info('named_cell_release_complete outputs=%d inputs=%d',len(outputs),len(inputs))


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['run','verify'],default='run')
    Release().run(parser.parse_args().stage)


if __name__=='__main__':main()
