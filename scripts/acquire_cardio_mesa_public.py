"""Acquire one public GEO matrix without changing any existing raw asset."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
from pathlib import Path
import urllib.request

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Download the public GSE56045 normalized matrix and validate its gzip."""
    logger = configure_logger()
    raw = ROOT / 'data/raw/public_cohort_review/cohort_review_20261030_v1'
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / 'GSE56045_series_matrix.txt.gz'
    receipt = target.with_suffix(target.suffix+'.receipt.json')
    if target.exists():
        if not receipt.exists(): raise ValueError('Existing raw data lacks a receipt')
        import json
        if json.loads(receipt.read_text(encoding='utf-8'))['sha256'] != file_hash(target):
            raise ValueError('Existing raw matrix changed')
        logger.info('mesa_public_matrix_already_verified')
        return
    interim = ROOT / 'data/interim/public_cohort_review'
    interim.mkdir(parents=True, exist_ok=True)
    partial = interim / 'GSE56045_series_matrix.txt.gz.partial'
    if partial.exists(): raise ValueError('Partial download exists; inspect before retry')
    url = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE56nnn/GSE56045/matrix/GSE56045_series_matrix.txt.gz'
    total = 0
    with urllib.request.urlopen(url, timeout=45) as response, partial.open('xb') as stream:
        expected = response.headers.get('Content-Length')
        while chunk := response.read(1024*1024):
            stream.write(chunk); total += len(chunk)
            if total > 600*1024*1024: raise ValueError('Unexpected matrix size')
            if total % (50*1024*1024) == 0: logger.info(f'mesa_public_matrix_bytes={total}')
    if expected and total != int(expected): raise ValueError('Truncated GEO download')
    with gzip.open(partial, 'rb') as stream:
        first = stream.readline()
        if not first.startswith(b'!Series_'): raise ValueError('Not a GEO series matrix')
        while stream.read(8*1024*1024): pass  # Validate the gzip CRC through EOF.
    partial.rename(target)
    write_json(receipt, {'url':url,'sha256':file_hash(target),'bytes':total,
                        'acquired_utc':datetime.now(timezone.utc).isoformat(),
                        'scope':'complete_public_normalized_GEO_series_matrix',
                        'individual_clinical_biomarkers_not_assumed_available':True})
    logger.info('mesa_public_matrix_acquired_and_gzip_verified')


if __name__ == '__main__': main()
