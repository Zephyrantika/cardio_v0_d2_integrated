"""Download the six matched official assets via the authorized local proxy."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json


def main() -> None:
    """Reuse verified files; retain partial downloads outside raw for resume."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--proxy', default='http://127.0.0.1:17890')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    logger = configure_logger()
    c = json.loads((ROOT / 'configs/cardio_bulkformer_recovery.json').read_text(encoding='utf-8'))
    if (ROOT / c['output'] / 'completion_manifest.json').exists():
        args.verify_only = True
    m = json.loads((ROOT / c['official_manifest']).read_text(encoding='utf-8'))
    destination = ROOT / c['bundle']
    interim = ROOT / 'data/interim/cardio_modular' / c['release_id']
    destination.mkdir(parents=True, exist_ok=True)
    interim.mkdir(parents=True, exist_ok=True)

    def fetch(item: tuple[str, dict]) -> dict:
        name, meta = item
        path = destination / name
        if not path.exists() and not args.verify_only:
            import gdown
            partial = interim / name
            result = gdown.download(url=meta['google_drive_url'], output=str(partial), proxy=args.proxy,
                                   quiet=True, resume=True, use_cookies=False, verify=True, timeout=(10, 45))
            if result is None or not partial.exists():
                raise RuntimeError('Official download incomplete: ' + name)
            if partial.stat().st_size != meta['bytes'] or digest_file(partial) != meta['sha256']:
                raise ValueError('Author size/SHA256 mismatch: ' + name)
            partial.rename(path)
        if not path.is_file() or path.stat().st_size != meta['bytes'] or digest_file(path) != meta['sha256']:
            raise ValueError('Required official asset missing or changed: ' + name)
        receipt = path.with_name(name + '.receipt.json')
        if not receipt.exists() and not args.verify_only:
            save_json(receipt, {'url': meta['google_drive_url'], 'bytes': meta['bytes'], 'sha256': meta['sha256'],
                               'author_sha256': meta['sha256'], 'checkpoint_id': m['checkpoint_id'],
                               'acquired_utc': datetime.now(timezone.utc).isoformat()})
        return {'name': name, 'status': 'downloaded_author_checksum_verified', 'sha256': meta['sha256']}

    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(fetch, item): item[0] for item in m['files'].items()}
        for future in as_completed(pending):
            try:
                record = future.result()
            except Exception as exc:
                record = {'name': pending[future], 'status': 'failed', 'error': str(exc)}
            results.append(record)
            logger.info(json.dumps(record))
    valid = len(results) == 6 and all(row['status'] == 'downloaded_author_checksum_verified' for row in results)
    if not args.verify_only:
        save_json(ROOT / c['output'] / 'acquisition_status.json', {'release_id': c['release_id'],
            'checkpoint_id': m['checkpoint_id'], 'files': results, 'all_six_verified': valid})
    if not valid:
        raise RuntimeError('Official model bundle is not ready; see per-file failures')


if __name__ == '__main__':
    main()
