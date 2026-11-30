"""Archive bounded public full texts and a frozen acquisition protocol."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.request import Request, build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cardio_mechanism_system.io import configure_logger, file_hash, write_json

LOGGER = configure_logger()
CONFIG = ROOT/'configs/cardio_hepatic_gapfill.json'
C = json.loads(CONFIG.read_text(encoding='utf-8'))
OUT = ROOT/'outputs/cardio_hepatic_gapfill'/C['run_id']
RAW = ROOT/'data/raw/cardio_hepatic_gapfill'/C['run_id']


def fetch(source: dict[str, str]) -> dict:
    """Never overwrite raw; retain URL, content hash and failed attempts."""
    for extension in ['xml', 'html']:
        path = RAW/(source['name']+'.'+extension)
        receipt = Path(str(path)+'.receipt.json')
        if path.exists():
            record = json.loads(receipt.read_text(encoding='utf-8'))
            if file_hash(path) != record['sha256']:
                raise ValueError('Raw hash mismatch: '+str(path))
            return record
    attempts = []
    routes = [(source['url'], None, 'xml'),
              (source['url'], 'http://127.0.0.1:17890', 'xml'),
              ('https://pmc.ncbi.nlm.nih.gov/articles/'+source['pmcid']+'/',
               'http://127.0.0.1:17890', 'html')]
    for url, proxy, extension in routes:
        try:
            request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}))
            with opener.open(request, timeout=15) as response:
                body = response.read(8_000_001)
                final_url = response.url
            if len(body) > 8_000_000:
                raise ValueError('Article size cap exceeded')
            if extension == 'xml' and b'<article' not in body[:2000]:
                raise ValueError('Not JATS article XML')
            if extension == 'html' and (b'citation_doi' not in body or source['pmcid'].encode() not in body):
                raise ValueError('Not PMC full article HTML')
            path = RAW/(source['name']+'.'+extension)
            receipt = Path(str(path)+'.receipt.json')
            with path.open('xb') as stream:
                stream.write(body)
            record = {'url': url, 'final_url': final_url, 'bytes': len(body),
                      'sha256': file_hash(path), 'utc': datetime.now(timezone.utc).isoformat(),
                      'pmcid': source['pmcid'], 'prior_attempts': attempts}
            write_json(receipt, record)
            LOGGER.info('hepatic supplement downloaded source=%s bytes=%s', source['name'], len(body))
            return record
        except Exception as error:
            attempts.append({'url': url, 'proxy': bool(proxy), 'error': repr(error)})
    write_json(OUT/(source['name']+'_download_failed.json'), {'attempts': attempts})
    raise RuntimeError('Unavailable source: '+source['name'])


def main() -> None:
    """Freeze existing inputs before accessing new source files."""
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    paths = [CONFIG, ROOT/C['candidate_cards'], ROOT/C['catalog'], ROOT/C['genetics'],
             ROOT/C['parent']/'completion_manifest.json', ROOT/'AGENTS.md',
             ROOT/'docs/cardio_hepatic_gapfill_plan_20261106.md', ROOT/'docs/cardio_cohort_gateway.md',
             Path('C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx')]
    inputs = {str(path.resolve()): file_hash(path) for path in paths}
    protocol = OUT/'acquisition_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf-8'))['inputs'] != inputs:
            raise ValueError('Frozen inputs changed')
    else:
        write_json(protocol, {'inputs': inputs, 'configuration': C,
                             'created_utc': datetime.now(timezone.utc).isoformat(),
                             'source_discovery_outcomes_already_seen': True})
    with ThreadPoolExecutor(max_workers=3) as executor:
        for record in executor.map(fetch, C['sources']):
            LOGGER.info('hepatic supplement available PMCID=%s', record['pmcid'])


if __name__ == '__main__':
    main()
