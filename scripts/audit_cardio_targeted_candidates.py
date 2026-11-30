"""Bounded metadata-only review of three public expression accessions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
RUN='targeted_optimization_20261031_v1'


def fetch(accession:str)->dict:
    """Read series metadata only; never select a cohort from prediction scores."""
    folder=ROOT/'data/raw/cardio_targeted'/RUN/'candidate_metadata'
    folder.mkdir(parents=True,exist_ok=True)
    url=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}&targ=self&form=text&view=full'
    target=folder/(accession+'.soft.txt');receipt=folder/(accession+'.receipt.json')
    if target.exists():
        blob=target.read_bytes()
        old=json.loads(receipt.read_text(encoding='utf8'))
        if old['sha256']!=hashlib.sha256(blob).hexdigest():raise ValueError('Raw candidate metadata changed')
    else:
        errors=[];blob=None
        for proxy in ['http://127.0.0.1:17890',None]:
            try:
                op=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy} if proxy else {}))
                with op.open(url,timeout=25) as response:content=response.read(5_000_001)
                if len(content)>5_000_000 or b'!Series_title' not in content:raise ValueError('Not valid bounded series SOFT metadata')
                blob=content;break
            except Exception as exc:errors.append(repr(exc))
        if blob is None:return {'accession':accession,'status':'metadata_acquisition_failed','errors':errors,'eligible_current_four_class_task':False}
        with target.open('xb') as stream:stream.write(blob)
        receipt.write_text(json.dumps({'url':url,'sha256':hashlib.sha256(blob).hexdigest(),'bytes':len(blob),
            'acquired_utc':datetime.now(timezone.utc).isoformat(),'content':'series_metadata_only_no_expression_or_new_model_scores'},indent=2),encoding='utf8')
    text=blob.decode('utf8')
    def values(key:str)->list[str]:return [s.strip() for s in re.findall(r'^!Series_'+key+r' = (.*)$',text,re.M)]
    sample_ids=values('sample_id')
    return {'accession':accession,'status':'metadata_reviewed','title':values('title'),
        'published_sample_records':len(sample_ids),'sample_ids':sample_ids,'platform':values('platform_id'),
        'summary':values('summary'),'overall_design':values('overall_design'),'supplementary_files':values('supplementary_file'),
        'relations':values('relation'),'pubmed':values('pubmed_id'),
        'eligible_current_four_class_task':False,'exclusion':'CAD_binary_or_stenosis_endpoint_not_PESA_No_Focal_Intermediate_Generalized',
        'potential_role':'future_frozen_module_association_after_sample_platform_covariate_and_overlap_audit',
        'independence_proven':False,'pretraining_overlap_resolved':False,
        'same_study_group':'GSE180083' if accession.startswith('GSE18008') else 'GSE202625'}


def main()->None:
    out=ROOT/'outputs/cardio_targeted'/RUN;out.mkdir(parents=True,exist_ok=True)
    protocol=out/'candidate_review_protocol.json'
    if not protocol.exists():protocol.write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),
        'maximum_candidates':3,'accessions':['GSE202625','GSE180081','GSE180082'],
        'selection':'whole_blood_human_RNAseq_CAD_public_metadata',
        'required_for_same_task_validation':'PESA_compatible_four_extent_categories_same_input_contract_and_sample_overlap_audit',
        'expression_download_or_model_evaluation_this_review':False},indent=2),encoding='utf8')
    with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(fetch,['GSE202625','GSE180081','GSE180082']))
    (out/'public_candidate_review.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    for row in rows:print(row['accession'],row['status'],row.get('published_sample_records'))


if __name__=='__main__':main()
