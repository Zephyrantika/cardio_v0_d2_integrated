"""Resume the one fixed public GenePT archive and verify the author's checksum."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    logger = configure_logger()
    c = json.loads((ROOT / 'configs/cardio_genept_pilot.json').read_text(encoding='utf-8'))
    raw = ROOT / c['raw']
    raw.mkdir(parents=True, exist_ok=True)
    source = c['embedding_source']
    record = raw / 'zenodo_record.json'
    if not record.exists():
        request = Request(source['record_api'], headers={'User-Agent': 'CardioPublicResearch/1.0'})
        with urlopen(request, timeout=45) as response:
            payload = response.read()
        record.write_bytes(payload)
    metadata = json.loads(record.read_bytes())
    item = next(f for f in metadata['files'] if f['key'] == source['filename'])
    if item['size'] != source['bytes'] or item['checksum'] != 'md5:' + source['md5']:
        raise ValueError('Published source identity changed')
    target = raw / source['filename']
    partial = raw / (source['filename'] + '.partial')
    if not target.exists():
        for attempt in range(4):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == source['bytes']:
                break
            headers = {'User-Agent': 'CardioPublicResearch/1.0'}
            if offset:
                headers['Range'] = f'bytes={offset}-'
            try:
                with urlopen(Request(item['links']['self'], headers=headers), timeout=50) as response:
                    if offset and (response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')):
                        raise ValueError('Server did not honor exact resume offset')
                    with partial.open('ab' if offset else 'xb') as handle:
                        last = time.monotonic()
                        while block := response.read(1024 * 1024):
                            handle.write(block)
                            offset += len(block)
                            if time.monotonic() - last > 15:
                                logger.info('stage=genept_download bytes=%s expected=%s', offset, source['bytes'])
                                last = time.monotonic()
                if partial.stat().st_size == source['bytes']:
                    break
            except (OSError, TimeoutError) as exc:
                logger.warning('stage=genept_download attempt=%s error_type=%s', attempt + 1, type(exc).__name__)
        if not partial.exists() or partial.stat().st_size != source['bytes']:
            raise ValueError('Incomplete source; rerun resumes the same file')
        checksum = hashlib.md5()
        with partial.open('rb') as handle:
            while block := handle.read(4 * 1024 * 1024):
                checksum.update(block)
        if checksum.hexdigest() != source['md5']:
            raise ValueError('Published MD5 mismatch; partial retained')
        partial.rename(target)
    checksum = hashlib.md5()
    with target.open('rb') as handle:
        while block := handle.read(4 * 1024 * 1024):
            checksum.update(block)
    if target.stat().st_size != source['bytes'] or checksum.hexdigest() != source['md5']:
        raise ValueError('Existing archive differs from frozen source')
    receipt = raw / 'download_receipt.json'
    if not receipt.exists():
        write_json(receipt, {'source_url': item['links']['self'], 'bytes': target.stat().st_size,
                            'published_md5': checksum.hexdigest(), 'sha256': file_hash(target),
                            'record_sha256': file_hash(record), 'license': metadata['metadata'].get('license'),
                            'credentials_sent': False, 'private_data_sent': False})
    logger.info('stage=genept_download status=verified bytes=%s', target.stat().st_size)


if __name__ == '__main__':
    main()
