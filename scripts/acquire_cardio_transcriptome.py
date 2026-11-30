"""Bounded immutable public downloads for the current transcriptome search."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.request import Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cardio_mechanism_system.io import file_hash, write_json, configure_logger

C = json.loads((ROOT/'configs/cardio_perturbation_transcriptome.json').read_text(encoding='utf-8'))
RAW = ROOT/'data/raw/cardio_perturbation_transcriptome'/C['run_id']
OUT = ROOT/'outputs/cardio_perturbation_transcriptome'/C['run_id']
LOGGER = configure_logger()


def acquire(name: str, url: str, *, maximum_bytes: int = 60_000_000, body: bytes | None = None) -> Path:
    """Archive source bytes exclusively, rejecting error pages for expected formats."""
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if Path(name).name != name:
        raise ValueError('Raw name must not contain directories')
    path = RAW/name
    receipt = Path(str(path)+'.receipt.json')
    if path.exists():
        old = json.loads(receipt.read_text(encoding='utf-8'))
        if old['sha256'] != file_hash(path) or old['url'] != url:
            raise ValueError('Raw changed or reused for different URL')
        return path
    errors = []
    for proxy in ['http://127.0.0.1:17890', None]:
        try:
            opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}))
            request = Request(url, data=body, headers={'User-Agent': 'Mozilla/5.0', 'Content-Type': 'application/json'})
            with opener.open(request, timeout=25) as response:
                data = response.read(maximum_bytes+1)
                final_url = response.url
            if len(data) > maximum_bytes or not data:
                raise ValueError('Empty or oversized download')
            if name.endswith('.gz') and data[:2] != b'\x1f\x8b':
                raise ValueError('Not gzip')
            if name.endswith('.json'):
                json.loads(data)
            if name.endswith('.xml'):
                import xml.etree.ElementTree as ET
                ET.fromstring(data)
            with path.open('xb') as stream:
                stream.write(data)
            write_json(receipt, {'url': url, 'final_url': final_url, 'bytes': len(data),
                        'sha256': file_hash(path), 'utc': datetime.now(timezone.utc).isoformat(),
                        'request_body': body.decode() if body else None, 'prior_attempts': errors})
            LOGGER.info('transcriptome source=%s bytes=%s', name, len(data))
            return path
        except Exception as error:
            errors.append({'proxy': bool(proxy), 'error': repr(error)})
    write_json(OUT/(name+'.download_failed.json'), {'url': url, 'attempts': errors})
    raise RuntimeError('Source unavailable: '+name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('url')
    args = parser.parse_args()
    acquire(args.name, args.url)
