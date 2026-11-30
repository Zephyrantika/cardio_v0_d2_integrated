"""Bounded public downloads; acquisition failure does not stop the public cycle."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import urllib.request
import zipfile
import io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.io import configure_logger


def run() -> None:
    """Use official hg38 processed expression and actual sample SOFT metadata."""
    c = json.loads((ROOT / 'configs/cardio_public_background.json').read_text(encoding='utf8'))
    raw, out = ROOT / c['raw'], ROOT / c['output']
    raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    sources = []
    for acc, matrix in [('GSE180081', 'GSE180081_CathDx_HG38_realign_RPKMs.xlsx'),
                        ('GSE180082', 'GSE180082_TruCAD_SeqLL_RPKMs.xlsx')]:
        base = f'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE180nnn/{acc}/'
        sources.extend([(acc, acc + '_family.soft.gz', base + 'soft/' + acc + '_family.soft.gz'),
                        (acc, matrix, base + 'suppl/' + matrix)])
    save_json(out / 'public_acquisition_protocol.json', {'sources': sources, 'hg19_used': False,
        'maximum_bytes_per_file': 100_000_000, 'proxy_then_direct': True,
        'selection_from_association_results': False, 'same_research_group': 'GSE180083'})

    def fetch(item: tuple[str, str, str]) -> dict:
        acc, name, url = item
        target = raw / name; receipt = raw / (name + '.receipt.json')
        if target.exists():
            prior = json.loads(receipt.read_text(encoding='utf8'))
            if digest_file(target) != prior['sha256']: raise ValueError('Immutable raw download changed')
            return prior
        errors = []
        for proxy in ['http://127.0.0.1:17890', None]:
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler(
                    {'http': proxy, 'https': proxy} if proxy else {}))
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (public research data)'})
                with opener.open(req, timeout=35) as response:
                    blob = response.read(100_000_001)
                if len(blob) > 100_000_000: raise ValueError('Download exceeds declared size')
                if name.endswith('.gz'):
                    payload = gzip.decompress(blob)
                    if b'^SAMPLE = GSM' not in payload: raise ValueError('SOFT sample records missing')
                else:
                    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                        if 'xl/workbook.xml' not in archive.namelist(): raise ValueError('Invalid XLSX')
                with target.open('xb') as stream: stream.write(blob)
                result = {'accession': acc, 'name': name, 'url': url, 'status': 'acquired',
                    'bytes': len(blob), 'sha256': digest_file(target), 'TLS_verification': True,
                    'acquired_utc': datetime.now(timezone.utc).isoformat(), 'access': 'public_no_credentials'}
                save_json(receipt, result)
                return result
            except Exception as exc:
                errors.append({'route': 'local_proxy' if proxy else 'direct', 'error': repr(exc)})
        return {'accession': acc, 'name': name, 'url': url, 'status': 'acquisition_failed',
                'errors': errors, 'sample_count': None, 'overlap_proven_absent': False}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, sources))
    save_json(out / 'public_acquisition_complete.json', {'status': 'attempts_complete', 'files': results,
        'all_acquired': all(r['status'] == 'acquired' for r in results),
        'failure_does_not_imply_zero_samples': True})
    configure_logger().info('public_background_acquisition_attempts_complete')


if __name__ == '__main__': run()
