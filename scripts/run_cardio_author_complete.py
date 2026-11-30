"""One command: primary reproduction, conservative evidence report, both seals."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin','.venv/Scripts','.venv'])+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from run_cardio_author_reproduction import verify


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-already-complete',action='store_true')
    args=parser.parse_args()
    o=ROOT/'outputs/cardio_author_reproduction/author_reproduction_20261103_v1'
    p=ROOT/'data/processed/cardio_author_reproduction/author_reproduction_20261103_v1'
    seal=o/'functional_evidence_completion_manifest.json'
    if seal.exists():
        m=verify(seal);verify(o/'completion_manifest.json');logging.info('Both cycles verified read-only: %d evidence outputs',len(m['outputs']));return
    if not args.primary_already_complete:
        subprocess.run([str(ROOT/'.venv/python.exe'),'-X','utf8',str(ROOT/'scripts/run_cardio_author_reproduction.py')],cwd=ROOT,check=True)
    verify(o/'completion_manifest.json');protocol=verify(o/'internal_split_support_protocol.json')
    subprocess.run([str(ROOT/'.venv/python.exe'),'-X','utf8',str(ROOT/'scripts/summarize_cardio_author_evidence.py')],cwd=ROOT,check=True)
    subprocess.run([str(ROOT/'.venv/python.exe'),'-X','utf8',str(ROOT/'scripts/validate_cardio_author_delivery.py')],cwd=ROOT,check=True)
    entry=ROOT/'CARDIO_AUTHOR_FUNCTIONAL_EVIDENCE_ENTRY.md'
    entry.write_text('# 心血管项目：原论文复核与候选功能证据\n\n2026-11-04，公开数据完整周期已完成。\n\n'
        f'[通俗结果]({(o/"summary_easy_zh.md").as_posix()}) · [主分析报告]({(o/"report_zh.md").as_posix()}) · [哪些候选有稳定支持]({(o/"candidate_evidence_zh.md").as_posix()})\n\n'
        f'[方法比较]({(o/"method_comparison.csv").as_posix()}) · [模块证据表]({(o/"module_evidence_summary.csv").as_posix()}) · [稳定支持候选]({(o/"candidates_with_internal_split_support.csv").as_posix()})\n\n'
        '一条命令`.venv/python.exe scripts/run_cardio_author_complete.py`可从中断处运行主分析、报告和两份封存；完成后只读核验。没有创建定时后台任务。\n\n'
        '已有细胞功能证据不等于通过全部疾病机制验收；此前表型针对性问题仍保留。默认算法与私有数据入口按原方案继续使用。\n',encoding='utf8')
    current=ROOT/'CARDIO_CURRENT_ENTRY.md';content=current.read_text(encoding='utf8')
    update='2026-11-04 [原论文方法复核与候选功能证据已完成](D:/projects/phenotype-network-v0/CARDIO_AUTHOR_FUNCTIONAL_EVIDENCE_ENTRY.md)：真实MAST、阳性/空对照、内部重复性、99模块的实测及拆分支持完整落表并双封存；默认保持。\n\n'
    if update not in content:current.write_text(content.replace('# 心血管项目：当前接续入口\n\n','# 心血管项目：当前接续入口\n\n'+update,1),encoding='utf8')
    outputs=[p/'module_internal_split_support.parquet',p/'module_evidence_summary.parquet',p/'all_target_evidence_role_audit.parquet',o/'delivery_validation.json',o/'candidates_with_internal_split_support.csv',o/'module_evidence_summary.csv',o/'internal_split_support_audit.json',o/'candidate_evidence_zh.md',entry]
    inputs=dict(protocol['inputs'])
    for f in [o/'completion_manifest.json',o/'internal_split_support_protocol.json',ROOT/'scripts/validate_cardio_author_delivery.py',Path(__file__)]:inputs[str(f.resolve())]=digest_file(f)
    save_json(seal,{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'inputs':inputs,'outputs':{str(f.resolve()):digest_file(f) for f in outputs},
        'independent_validation':False,'validated_mechanisms':0,'scientific_default_replaced':False})
    verify(seal);verify(o/'completion_manifest.json');logging.info('Primary and functional-evidence cycles complete')

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s');main()
