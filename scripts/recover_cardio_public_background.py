"""Second bounded acquisition after official XLSX size exceeded first budget."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.io import configure_logger


def run() -> None:
    """Stream official files to an interim location and validate before raw save."""
    c = json.loads((ROOT / 'configs/cardio_public_background.json').read_text(encoding='utf8'))
    raw, out = ROOT / c['raw'], ROOT / c['output']
    temp = ROOT / 'data/interim/cardio_public_background' / c['release_id']
    temp.mkdir(parents=True, exist_ok=True)
    sources = [
        ('GSE180081_CathDx_HG38_realign_RPKMs.xlsx', 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE180nnn/GSE180081/suppl/GSE180081_CathDx_HG38_realign_RPKMs.xlsx'),
        ('GSE180082_TruCAD_SeqLL_RPKMs.xlsx', 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE180nnn/GSE180082/suppl/GSE180082_TruCAD_SeqLL_RPKMs.xlsx'),
        ('GSE180082_family_query.soft.txt', 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180082&targ=all&form=text&view=full'),
    ]
    save_json(out / 'public_acquisition_recovery_protocol.json', {'sources': sources,
        'reason': 'official_listing_GSE180082_XLSX_131MiB_exceeds_first_100MB_cap',
        'maximum_bytes': 256_000_000, 'attempts': 'one_proxy_and_one_direct_per_file',
        'raw_files_overwritten': False, 'results_based_source_selection': False})

    def fetch(item: tuple[str, str]) -> dict:
        name, url = item; target = raw / name
        if target.exists(): return {'name': name, 'status': 'already_acquired', 'sha256': digest_file(target)}
        errors = []
        for proxy in ['http://127.0.0.1:17890', None]:
            pending = temp / (name + '.part')
            try:
                op = urllib.request.build_opener(urllib.request.ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}))
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (public research)'})
                with op.open(req, timeout=35) as response, pending.open('wb') as stream:
                    total = 0
                    while True:
                        blob = response.read(1_048_576)
                        if not blob: break
                        total += len(blob)
                        if total > 256_000_000: raise ValueError('Recovery size budget exceeded')
                        stream.write(blob)
                if name.endswith('.xlsx'):
                    with zipfile.ZipFile(pending) as archive:
                        if 'xl/workbook.xml' not in archive.namelist(): raise ValueError('Not XLSX')
                        bad = archive.testzip()
                        if bad: raise ValueError('Corrupt ZIP member ' + bad)
                elif b'^SAMPLE = GSM' not in pending.read_bytes():
                    raise ValueError('Family response lacks sample records')
                with pending.open('rb') as source, target.open('xb') as destination:
                    while chunk := source.read(1_048_576): destination.write(chunk)
                receipt = {'name': name, 'url': url, 'bytes': total, 'status': 'acquired',
                    'sha256': digest_file(target), 'acquired_utc': datetime.now(timezone.utc).isoformat(),
                    'TLS_verification': True, 'access': 'public_no_credentials'}
                save_json(raw / (name + '.receipt.json'), receipt)
                return receipt
            except Exception as exc:
                errors.append({'route': 'proxy' if proxy else 'direct', 'error': repr(exc)})
        return {'name': name, 'status': 'acquisition_failed', 'errors': errors,
                'sample_metadata_verified': False, 'sample_count': None}

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(fetch, sources))
    save_json(out / 'public_acquisition_recovery_complete.json', {'status': 'attempts_complete', 'files': rows})
    configure_logger().info('public_background_bounded_recovery_complete')


if __name__ == '__main__': run()
