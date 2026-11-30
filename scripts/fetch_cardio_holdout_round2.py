"""Freeze the second bounded public-source round and fetch only methods first."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import quote,urlencode
import xml.etree.ElementTree as ET
from cardio_mechanism_system.io import file_hash,write_json,configure_logger
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/cardio_holdout_round2.json'

def acquire(path: Path,url: str,*,timeout: int=45) -> dict:
    """Preserve successful bytes once; one bounded legal HTTP attempt per route."""
    receipt_path=path.with_name(path.name+'.receipt.json')
    if path.exists():
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
        if file_hash(path)!=receipt['sha256']:raise ValueError('Raw hash mismatch')
        return receipt
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cardio_round2_') as tmp:
        staged=Path(tmp)/'download'
        r=subprocess.run(['curl.exe','--fail','--location','--silent','--show-error','--connect-timeout','10','--max-time',str(timeout),
            '--output',str(staged),'--write-out','%{json}',url],capture_output=True,text=True,timeout=timeout+5)
        if r.returncode:raise RuntimeError(r.stderr[-600:])
        metadata=json.loads(r.stdout);content=staged.read_bytes()
    with path.open('xb') as s:s.write(content)
    receipt={'url':url,'final_url':metadata['url_effective'],'http_status':metadata['http_code'],'utc':datetime.now(timezone.utc).isoformat(),
        'sha256':file_hash(path),'bytes':len(content)}
    write_json(receipt_path,receipt);return receipt

def freeze() -> dict:
    """Seal exact predictions and modules before any new source gene outcomes."""
    c=json.loads(CONFIG.read_text(encoding='utf-8'));out=ROOT/c['output'];out.mkdir(parents=True,exist_ok=True)
    protocol=out/'protocol.json'
    if protocol.exists():
        p=json.loads(protocol.read_text(encoding='utf-8'))
        for i in p['inputs']:
            if file_hash(ROOT/i['path'])!=i['sha256']:raise ValueError('Frozen input changed: '+i['path'])
        return c
    parent=json.loads((ROOT/c['parent_protocol']).read_text(encoding='utf-8'))
    paths=[CONFIG,ROOT/'CARDIO_HOLDOUT_ROUND2_PLAN.md',ROOT/c['parent_protocol'],ROOT/c['parent_completion_manifest'],ROOT/parent['candidates'],
        *[ROOT/v for v in parent['rankings'].values()]]
    write_json(protocol,{'utc':datetime.now(timezone.utc).isoformat(),'config':c,'rankings':parent['rankings'],'candidates':parent['candidates'],
        'module_gene_ids':parent['module_gene_ids'],'inputs':[{'path':p.relative_to(ROOT).as_posix(),'sha256':file_hash(p)} for p in paths],
        'source_methods_and_abstracts_seen':True,'new_gene_level_outcomes_read_before_freeze':False,'prior_functional_results_exposed':True,
        'prospectively_blind_or_preregistered':False,'private_patient_data_available':False,'HiPhive_training_source_disjointness':'unknown',
        'no_new_training_graph_or_parameter_tuning':True})
    write_json(out/'execution_status.json',{'phase':'prediction_frozen','completed':['R0'],'routine_continue_prompt_required':False})
    return c

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--freeze-only',action='store_true');args=parser.parse_args()
    c=freeze()
    if args.freeze_only:return
    raw,out=ROOT/c['raw'],ROOT/c['output'];rows=[]
    for source in c['candidate_studies']:
        key=source['key'];record=dict(source)
        # Independent Crossref DOI metadata and EuropePMC records; only descriptive data.
        targets=[('crossref.json','https://api.crossref.org/works/'+quote(source['doi'],safe='')),
            ('metadata.json','https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urlencode({'query':'DOI:'+source['doi'],'format':'json'}))]
        for suffix,url in targets:
            try:acquire(raw/(key+'_'+suffix),url)
            except Exception as e:record[suffix+'_error']=str(e)
        pmcid=source.get('pmcid')
        if not pmcid and (raw/(key+'_metadata.json')).exists():
            m=json.loads((raw/(key+'_metadata.json')).read_text(encoding='utf-8'))
            match=[r for r in m.get('resultList',{}).get('result',[]) if r.get('doi','').lower()==source['doi'].lower() and r.get('pmcid')]
            if match:pmcid=match[0]['pmcid']
        if pmcid:
            record['pmcid']=pmcid
            try:acquire(raw/(key+'_fulltext.xml'),'https://www.ebi.ac.uk/europepmc/webservices/rest/'+pmcid+'/fullTextXML')
            except Exception as e:record['fulltext_error']=str(e)
        path=raw/(key+'_fulltext.xml')
        if path.exists():
            t=ET.parse(path).getroot()
            record['ids']=[{'type':n.get('pub-id-type'),'value':n.text} for n in t.findall('.//article-id')]
            record['supplements']=[{'text':' '.join(n.itertext()),'hrefs':[x.get('{http://www.w3.org/1999/xlink}href') for x in n.iter() if x.get('{http://www.w3.org/1999/xlink}href')]} for n in t.findall('.//supplementary-material')]
            (out/(key+'_methods.txt')).write_text('\n'.join(' '.join(n.itertext()) for n in t.findall('.//body//p')),encoding='utf-8')
        rows.append(record);configure_logger().info('stage=round2_methods study=%s complete',key)
    try:acquire(raw/'pubchem_1671195_description.json','https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1671195/description/JSON')
    except Exception as e:rows.append({'key':'pubchem_description','error':str(e)})
    write_json(out/'candidate_methods_audit.json',rows)

if __name__=='__main__':main()
