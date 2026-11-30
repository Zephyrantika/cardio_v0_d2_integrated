"""Bounded resumable immutable download of official named-cell sparse counts."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
import logging
from pathlib import Path
import sys
import time
from urllib.request import build_opener,ProxyHandler,Request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cardio_mechanism_system.modular_pilot import digest_file,save_json
C=json.loads((ROOT/'configs/cardio_cell_identity.json').read_text(encoding='utf8'))
LOGGER=logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    raw=ROOT/C['raw'];out=ROOT/C['output'];temp=ROOT/'data/interim/cardio_cell_identity/chunks'
    for p in [raw,out,temp]:p.mkdir(parents=True,exist_ok=True)
    dest=raw/C['source_file'];receipt=raw/(C['source_file']+'.receipt.json')
    if dest.exists():
        if not receipt.exists() or digest_file(dest)!=json.loads(receipt.read_text(encoding='utf8'))['sha256']:raise ValueError('Raw receipt mismatch')
        return
    if C['expected_bytes']>C['maximum_asset_bytes']:raise ValueError('Asset exceeds budget')
    start=time.monotonic();total=C['expected_bytes'];chunk=C['chunk_bytes']
    def get(index: int) -> Path:
        first=index*chunk;last=min(total,first+chunk)-1;p=temp/f'{index:04d}.part';r=temp/f'{index:04d}.json'
        if p.exists() and r.exists() and p.stat().st_size==last-first+1 and digest_file(p)==json.loads(r.read_text())['sha256']:return p
        for attempt in range(C['maximum_attempts_per_chunk']):
            if time.monotonic()-start>C['maximum_download_seconds']:raise TimeoutError('Fixed cycle download time exhausted')
            try:
                proxy={} if attempt<2 else {'https':C['proxy_fallback']}
                op=build_opener(ProxyHandler(proxy));url=C['source_url']
                if attempt==1:url+='&cardio_identity=20261103'
                with op.open(Request(url,headers={'User-Agent':'CardioPublicResearch/1.0','Range':f'bytes={first}-{last}'}),timeout=60) as response,p.open('wb') as stream:
                    expected=f'bytes {first}-{last}/{total}'
                    if response.status!=206 or response.headers.get('Content-Range')!=expected:raise ValueError('Server ignored exact Range '+str(response.headers.get('Content-Range')))
                    size=0
                    while block:=response.read(1024*1024):
                        size+=len(block)
                        if size>last-first+1 or time.monotonic()-start>C['maximum_download_seconds']:raise ValueError('Download resource bound exceeded')
                        stream.write(block)
                if size!=last-first+1:raise ValueError('Truncated range')
                save_json(r,{'index':index,'first':first,'last':last,'bytes':size,'sha256':digest_file(p),'url':url,'range_verified':True})
                LOGGER.info('chunk_complete index=%d bytes=%d',index,size);return p
            except Exception as exc:
                save_json(temp/f'{index:04d}_attempt{attempt}_{int(time.time())}.json',{'error':type(exc).__name__,'detail':str(exc),'first':first,'last':last})
                LOGGER.warning('chunk_failed index=%d attempt=%d %s',index,attempt+1,str(exc))
        raise RuntimeError('Finite retries exhausted for chunk '+str(index))
    n=(total+chunk-1)//chunk
    with ThreadPoolExecutor(max_workers=C['download_workers']) as executor:
        futures=[executor.submit(get,i) for i in range(n)]
        for future in as_completed(futures):future.result()
    assembled=ROOT/'data/interim/cardio_cell_identity/assembled.RDS.gz'
    with assembled.open('wb') as stream:
        for i in range(n):
            with (temp/f'{i:04d}.part').open('rb') as part:
                while block:=part.read(4*1024*1024):stream.write(block)
    if assembled.stat().st_size!=total:raise ValueError('Assembled length mismatch')
    sha=digest_file(assembled);assembled.rename(dest)
    save_json(receipt,{'url':C['source_url'],'bytes':total,'sha256':sha,'source':'official_GEO','author_checksum_available':False,
        'range_chunks':n,'utc':datetime.now(timezone.utc).isoformat(),'download_seconds':time.monotonic()-start})
    save_json(out/'acquisition_complete.json',{'status':'complete','outputs':{str(dest.resolve()):sha,str(receipt.resolve()):digest_file(receipt)}})
    LOGGER.info('complete official_RDS_bytes=%d',total)


if __name__=='__main__':main()
