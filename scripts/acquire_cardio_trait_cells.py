"""Acquire versioned public trait and plaque references without changing raw assets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.modular_pilot import digest_file, save_json

RUN = 'trait_cells_20261102_v1'
RAW = ROOT / 'data/raw/cardio_trait_cells' / RUN
INTERIM = ROOT / 'data/interim/cardio_trait_cells' / RUN
LOGGER = logging.getLogger(__name__)


def acquire(url: str, name: str, *, proxy: bool = False,
            expected_bytes: int | None = None, md5: str | None = None) -> Path:
    """Resume in interim; check length and provider checksum before raw publication."""
    dest = RAW / name
    receipt = dest.with_name(dest.name + '.receipt.json')
    if dest.exists():
        info = json.loads(receipt.read_text(encoding='utf8'))
        if digest_file(dest) != info['sha256']:
            raise ValueError('Raw reference changed: ' + name)
        if expected_bytes is not None and dest.stat().st_size != expected_bytes:
            raise ValueError('Reference size changed: ' + name)
        if md5 and digest_file(dest, 'md5') != md5:
            raise ValueError('Reference checksum changed: ' + name)
        return dest
    partial = INTERIM / (name + '.part')
    partial.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(ProxyHandler({'http': 'http://127.0.0.1:17890',
                                      'https': 'http://127.0.0.1:17890'} if proxy else {}))
    errors = []
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if expected_bytes is not None and offset == expected_bytes:
            break
        headers = {'User-Agent': 'CardioTraitCellsResearch/1.0'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            with opener.open(Request(url, headers=headers), timeout=45) as response:
                if offset and (response.status != 206 or not response.headers.get(
                        'Content-Range', '').startswith(f'bytes {offset}-')):
                    raise ValueError('Server did not honor resume range')
                if response.status not in (200, 206):
                    raise ValueError('Unexpected HTTP status: ' + str(response.status))
                advertised = int(response.headers.get('Content-Length', '0'))
                received = 0
                last = time.monotonic()
                with partial.open('ab' if offset else 'wb') as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                        received += len(chunk)
                        if time.monotonic() - last > 20:
                            LOGGER.info('%s downloaded %.1f MB', name, (offset + received) / 1e6)
                            last = time.monotonic()
                if advertised and received != advertised:
                    raise ValueError('Truncated HTTP response')
                if expected_bytes is not None and partial.stat().st_size != expected_bytes:
                    raise ValueError('Provider length mismatch')
            break
        except Exception as exc:
            errors.append(str(exc))
            LOGGER.warning('%s attempt %d: %s', name, attempt + 1, exc)
    else:
        raise RuntimeError('Acquisition failed: ' + name + ': ' + repr(errors))
    if md5 and digest_file(partial, 'md5') != md5:
        raise ValueError('Provider MD5 mismatch: ' + name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial.rename(dest)
    save_json(receipt, {'url': url, 'bytes': dest.stat().st_size, 'sha256': digest_file(dest),
                        'provider_md5': md5, 'proxy_used': proxy, 'previous_errors': errors,
                        'acquired_utc': datetime.now(timezone.utc).isoformat()})
    LOGGER.info('%s verified and published', name)
    return dest


def main() -> None:
    """Pin current atlas ID and fetch only needed author reference archives."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    metadata = acquire('https://api.cellxgene.cziscience.com/curation/v1/collections/'
                       'db70986c-7d91-49fe-a399-a4730be394ac', 'plaque_collection.json')
    atlas = json.loads(metadata.read_text(encoding='utf8'))['datasets'][0]
    if atlas['dataset_version_id'] != 'ad9f52c0-054b-4dc5-944c-46c376a544cf':
        raise ValueError('Atlas changed; review the version before acquisition')
    fig = acquire('https://api.figshare.com/v2/articles/19312583', 'scdrs_figshare.json', proxy=True)
    assets = json.loads(fig.read_text(encoding='utf8'))['files']
    jobs = [(a['download_url'], a['name'], True, a['size'], a['computed_md5'])
            for a in assets if a['name'] in {'gene_annotation.zip', 'gs_file.zip', 'supp_table.zip'}]
    asset = next(a for a in atlas['assets'] if a['filetype'] == 'H5AD')
    jobs.append((asset['url'] + '?release=trait_cells_20261102_v1', 'plaque_atlas.h5ad',
                 False, asset['filesize'], None))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(acquire, url, name, proxy=proxy, expected_bytes=size, md5=md5)
                   for url, name, proxy, size, md5 in jobs]
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()
