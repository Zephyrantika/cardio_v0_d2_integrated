"""Bounded native TLS/range fallback for the public official TabPFN-v2 checkpoint."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json


def main() -> None:
    """Assemble finite byte ranges, then verify the full official GCS object MD5."""
    logger = configure_logger()
    url = 'https://storage.googleapis.com/tabpfn-v2-model-files/05152025/tabpfn-v2-classifier.ckpt'
    total, md5 = 29016968, '16bdb6b7041d4cbbe81f7d9153b00422'
    raw = ROOT / 'data/raw/cardio_modular/modular_pilot_20261031_v1/tabpfn-v2-classifier.ckpt'
    if raw.exists():
        if digest_file(raw, 'md5') != md5:
            raise ValueError('Existing official checkpoint checksum mismatch')
        return
    interim = ROOT / 'data/interim/cardio_tabpfn_ranges_20261031'
    interim.mkdir(exist_ok=True)
    # Preserve already completed HTTPS bytes; final checksum authenticates assembly.
    prefix = ROOT / 'data/interim/tabpfn_v2_native.partial'
    offset = prefix.stat().st_size if prefix.exists() else 0
    if not 0 <= offset < total:
        raise ValueError('Invalid retained checkpoint prefix')
    width = 2_000_000
    jobs = [(start, min(start+width, total)-1) for start in range(offset, total, width)]

    def fetch(bounds: tuple[int, int]) -> Path:
        start, end = bounds
        path = interim / f'{start}_{end}.part'
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        for attempt in range(2):
            existing = path.stat().st_size if path.exists() else 0
            if existing > end-start+1:
                raise ValueError('Server ignored requested range')
            tail = path.with_suffix('.tail')
            result = subprocess.run(['curl.exe', '--silent', '--show-error', '--fail', '--location',
                '--connect-timeout', '10', '--max-time', '90', '--speed-time', '20', '--speed-limit', '1024',
                '--range', f'{start+existing}-{end}', '--output', str(tail), url], capture_output=True, text=True)
            if tail.exists():
                if tail.stat().st_size > end-start-existing+1:
                    raise ValueError('Range response exceeds requested bytes')
                with path.open('ab') as output, tail.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1_048_576), b''):
                        output.write(chunk)
                tail.unlink()
            if path.exists() and path.stat().st_size == end-start+1:
                return path
            logger.warning('range_retry %s %s %s', start, attempt, result.stderr[-120:])
        raise RuntimeError('Range unavailable: ' + str(bounds))

    complete = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch, bounds): bounds for bounds in jobs}
        failures = []
        for future in as_completed(futures):
            try:
                path = future.result()
                complete.append(path)
                logger.info('verified_range_size %s', path.name)
            except Exception as exc:
                failures.append(str(exc))
    if failures:
        save_json(interim / 'failure.json', {'errors': failures})
        raise RuntimeError('Finite range budget exhausted; retained completed bytes')
    assembled = interim / 'assembled.ckpt'
    with assembled.open('wb') as output:
        for path in ([prefix] if offset else []) + [interim / f'{a}_{b}.part' for a, b in jobs]:
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1_048_576), b''):
                    output.write(chunk)
    if assembled.stat().st_size != total or digest_file(assembled, 'md5') != md5:
        raise ValueError('Full checkpoint differs from official GCS size/MD5')
    assembled.rename(raw)
    save_json(raw.with_name(raw.name+'.receipt.json'), {'url': url, 'bytes': total, 'sha256': digest_file(raw),
        'official_GCS_object_md5': md5, 'method': 'native_TLS_ranges_then_full_MD5',
        'acquired_utc': datetime.now(timezone.utc).isoformat()})


if __name__ == '__main__':
    main()
