"""Retrieve all SIDs in bounded POST pages under PubChem's 10,000 SID limit."""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
import pandas as pd
from cardio_mechanism_system.io import write_json,file_hash,configure_logger
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    raw=ROOT/'data/raw/cardio_holdout_round2/holdout_round2_20261027_v1';out=ROOT/'outputs/cardio_holdout_round2/holdout_round2_20261027_v1'
    if not (out/'linear_comparator_protocol.json').exists():raise ValueError('Freeze comparator before full test outcomes')
    ids=json.loads((raw/'pubchem_all_sids.json').read_text(encoding='utf-8'))['InformationList']['Information'][0]['SID']
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate SIDs in requested primary universe')
    url='https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1671195/CSV';rows=[]
    for offset in range(0,len(ids),5000):
        group=ids[offset:offset+5000];path=raw/f'pubchem_1671195_page_{offset//5000:02d}.csv';receipt=path.with_name(path.name+'.receipt.json')
        if not path.exists():
            request=Request(url,data=urlencode({'sid':','.join(map(str,group))}).encode('ascii'),headers={'User-Agent':'CardioResearch/1.0','Content-Type':'application/x-www-form-urlencoded'})
            with urlopen(request,timeout=50) as response:body=response.read();final=response.url
            with path.open('xb') as stream:stream.write(body)
            write_json(receipt,{'url':url,'final_url':final,'method':'POST','requested_sids':group,'requested_sid_count':len(group),'http_status':200,'bytes':len(body),
                'sha256':file_hash(path),'utc':datetime.now(timezone.utc).isoformat(),'transport':'Python_OpenSSL_verified_certificates'})
        stored=json.loads(receipt.read_text(encoding='utf-8'))
        if stored['sha256']!=file_hash(path) or stored['requested_sids']!=group:raise ValueError('Raw page or SID request changed')
        d=pd.read_csv(path,dtype=str,keep_default_na=False);d=d.loc[d.PUBCHEM_RESULT_TAG.ne('RESULT_TYPE')]
        received=d.PUBCHEM_SID.astype(int).tolist()
        if set(received)!=set(group) or len(received)!=len(set(received)):raise ValueError('Partial or duplicate PubChem response')
        rows.append({'filename':path.name,'requested':len(group),'received':len(d),'sid_set_exact':True,'sha256':file_hash(path)})
        configure_logger().info('stage=PubChem_pagination page=%s verified_rows=%s',offset//5000,len(d))
    write_json(out/'pubchem_complete_universe_receipt.json',{'all_source_sids':len(ids),'received_rows':sum(r['received'] for r in rows),'pages':rows,'all_sids_retrieved':True,
        'direct_request_failure':'10000_SID_API_limit_not_missing_data','transport_fallback':'Windows_revocation_server_unavailable;Python_OpenSSL_default_certificate_verification_retained'})

if __name__=='__main__':main()
