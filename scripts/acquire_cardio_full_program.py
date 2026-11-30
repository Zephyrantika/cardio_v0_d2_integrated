"""Acquire bounded official processed perturbation files with immutable receipts."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from urllib.request import Request, ProxyHandler, build_opener

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cardio_mechanism_system.modular_pilot import digest_file,save_json

LOGGER=logging.getLogger(__name__)
C=json.loads((ROOT/'configs/cardio_full_program.json').read_text(encoding='utf8'))
R,O=ROOT/C['raw'],ROOT/C['output']


def acquire(name: str,url: str,maximum: int) -> Path | None:
    destination=R/name;receipt=R/(name+'.receipt.json')
    if destination.exists():
        if not receipt.exists() or json.loads(receipt.read_text(encoding='utf8'))['sha256']!=digest_file(destination):
            raise ValueError('Existing raw asset missing valid receipt: '+name)
        return destination
    failures=[]
    op=build_opener(ProxyHandler({'https':C['public_perturbation']['proxy'],'http':C['public_perturbation']['proxy']}))
    for attempt in range(C['public_perturbation']['maximum_attempts']):
        flag=R/(name+f'.attempt{attempt}.json')
        if flag.exists():failures.append(json.loads(flag.read_text(encoding='utf8')));continue
        interim=ROOT/'data/interim/cardio_full_program'/name
        interim.parent.mkdir(parents=True,exist_ok=True)
        start=time.monotonic()
        try:
            with op.open(Request(url,headers={'User-Agent':'CardioPublicResearch/1.0'}),timeout=30) as response,interim.open('wb') as stream:
                size=0;last=start
                while block:=response.read(256*1024):
                    size+=len(block)
                    if size>maximum or time.monotonic()-start>C['public_perturbation']['maximum_download_seconds_per_asset']:
                        raise ValueError('Fixed asset resource limit exceeded')
                    stream.write(block)
                    if time.monotonic()-last>20:
                        LOGGER.info('download %s bytes=%d',name,size);last=time.monotonic()
                length=response.headers.get('Content-Length')
                if length is not None and size!=int(length):raise ValueError('Truncated official response')
                if size==0:raise ValueError('Empty official response')
                if name.endswith('.gz'):
                    with interim.open('rb') as check:
                        if check.read(2)!=b'\x1f\x8b':raise ValueError('Expected gzip, received different content')
            interim.rename(destination)
            save_json(receipt,{'url':url,'bytes':size,'sha256':digest_file(destination),
                'utc':datetime.now(timezone.utc).isoformat(),'earlier_attempts':failures,
                'official_author_checksum_available':False})
            LOGGER.info('download complete %s bytes=%d',name,size)
            return destination
        except Exception as exc:
            failure={'attempt':attempt+1,'url':url,'error':type(exc).__name__,'detail':str(exc)}
            save_json(flag,failure);failures.append(failure);LOGGER.warning('download failed %s %s',name,str(exc))
    return None


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    R.mkdir(parents=True,exist_ok=True);O.mkdir(parents=True,exist_ok=True)
    complete=O/'acquisition_complete.json'
    if complete.exists():
        for name,sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name))!=sha:raise ValueError('Completed acquisition changed')
        return
    assets=[('geo_filelist.txt',C['public_perturbation']['official_base']+'filelist.txt',1000000),
        ('geo_series_family.soft.gz','https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210681/soft/GSE210681_family.soft.gz',10000000)]
    assets +=[(name,C['public_perturbation']['official_base']+name,C['public_perturbation']['maximum_bytes_per_asset']) for name in C['public_perturbation']['files']]
    paths=[]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(acquire,*asset) for asset in assets]
        for future in futures:
            result=future.result()
            if result is not None:paths.append(result)
    size=sum(p.stat().st_size for p in paths)
    if size>C['public_perturbation']['maximum_total_bytes']:raise ValueError('Total download budget exceeded')
    save_json(complete,{'status':'complete','all_requested_acquired':len(paths)==len(assets),
        'missing':[name for name,_,_ in assets if not (R/name).exists()],
        'outputs':{str(p.resolve()):digest_file(p) for p in paths},'total_bytes':size})


if __name__=='__main__':main()
