"""Acquire one registered public cohort with immutable raw files and receipts."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.io import configure_logger


def run() -> None:
    """Download source bytes without selecting samples by their expression results."""
    c = json.loads((ROOT / 'configs/cardio_focused_improvement.json').read_text(encoding='utf8'))
    raw, out = [ROOT / c[k] for k in ['raw', 'output']]
    raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    sources = {
        'GSE202625_family.soft.gz': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE202nnn/GSE202625/soft/GSE202625_family.soft.gz',
        'GSE202625_Count_Matrix.txt.gz': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE202nnn/GSE202625/suppl/GSE202625_Count_Matrix.txt.gz'}
    protocol = out / 'new_cohort_acquisition_protocol.json'
    record = {'sources': sources, 'accession': 'GSE202625', 'sample_selection_by_scores': False,
              'planned_primary_module': c['external']['new_primary_fixed_module'],
              'same_four_class_endpoint': False}
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8')) != record: raise ValueError('Acquisition rules changed')
    else: save_json(protocol, record)
    logger = configure_logger()
    receipts = []
    for name, url in sources.items():
        target = raw / name; receipt = raw / (name + '.receipt.json')
        if target.exists():
            prior = json.loads(receipt.read_text(encoding='utf8'))
            if digest_file(target) != prior['sha256']: raise ValueError('Raw public data changed')
            receipts.append(prior); continue
        errors = []
        for proxy in ['http://127.0.0.1:17890', None]:
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler(
                    {'http': proxy, 'https': proxy} if proxy else {}))
                with opener.open(url, timeout=40) as response:
                    blob = response.read(30_000_001)
                if len(blob) > 30_000_000: raise ValueError('Public cohort exceeded bounded download size')
                payload = gzip.decompress(blob)
                if name.endswith('soft.gz') and b'^SAMPLE = GSM' not in payload:
                    raise ValueError('Not a GEO family SOFT')
                if name.endswith('Matrix.txt.gz') and not payload.startswith(b'Geneid' + bytes([9])):
                    raise ValueError('Not a tabular count matrix')
                with target.open('xb') as stream: stream.write(blob)
                save_json(receipt, {'url': url, 'sha256': digest_file(target), 'bytes': len(blob),
                    'decompressed_bytes': len(payload), 'acquired_utc': datetime.now(timezone.utc).isoformat(),
                    'TLS_verification': True, 'access': 'public_no_credentials'})
                receipts.append(json.loads(receipt.read_text(encoding='utf8')))
                logger.info('focused_public_acquired_' + name)
                break
            except Exception as exc:
                errors.append(repr(exc))
        else:
            save_json(out / 'new_cohort_acquisition_failure.json', {'source': url, 'errors': errors})
            raise RuntimeError('Public cohort acquisition failed after proxy and direct attempts')
    save_json(out / 'new_cohort_acquisition_complete.json', {'status': 'complete', 'receipts': receipts})


if __name__ == '__main__': run()
