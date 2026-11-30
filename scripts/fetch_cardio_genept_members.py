"""Fetch only required ZIP members by exact ranges, with ZIP CRC validation.

The complete archive is slow in this environment. This alternative preserves
the author record and ZIP directory; it does not claim whole-archive MD5.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
import zlib

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://zenodo.org/records/10833191/files/GenePT_emebdding_v2.zip'
API_URL = 'https://zenodo.org/api/records/10833191/files/GenePT_emebdding_v2.zip/content'
TOTAL = 574395233


def read_range(start: int, end: int, attempts: int = 5) -> bytes:
    for attempt in range(attempts):
        try:
            transport = API_URL if attempt % 2 else URL
            req = Request(transport + f'?range={start}-{end}',
                          headers={'Range': f'bytes={start}-{end}', 'User-Agent': 'CardioPublicResearch/1.0'})
            with urlopen(req, timeout=15) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{TOTAL}':
                    raise ValueError('Incorrect range response')
                data = response.read(end-start+2)
            if len(data) != end-start+1:
                raise ValueError('Incomplete range')
            return data
        except (OSError, ValueError):
            if attempt+1 == attempts:
                raise
    raise RuntimeError('Unreachable')


def directory(data: bytes) -> list[dict]:
    position = data.rfind(b'PK\x05\x06')
    if position < 0:
        raise ValueError('Missing ZIP end record')
    end = struct.unpack('<4s4H2IH', data[position:position+22])
    offset = len(data)-(TOTAL-end[6])
    result = []
    while len(result) < end[4]:
        fields = struct.unpack('<4s6H3I5H2I', data[offset:offset+46])
        if fields[0] != b'PK\x01\x02':
            raise ValueError('Invalid ZIP directory')
        name = data[offset+46:offset+46+fields[10]].decode('utf-8')
        result.append({'name': name, 'method': fields[4], 'crc32': fields[7], 'compressed': fields[8],
                       'uncompressed': fields[9], 'offset': fields[16]})
        offset += 46+fields[10]+fields[11]+fields[12]
    return result


def main() -> None:
    c = json.loads((ROOT/'configs/cardio_genept_pilot.json').read_text(encoding='utf-8'))
    raw = ROOT/c['raw']; raw.mkdir(parents=True, exist_ok=True)
    logger = configure_logger()
    tail = raw/'archive_tail.bin'
    if not tail.exists():
        tail.write_bytes(read_range(TOTAL-65536, TOTAL-1))
    members = directory(tail.read_bytes())
    directory_file = raw/'archive_directory.json'
    if not directory_file.exists():
        write_json(directory_file, members)
    needed = [m for m in members if Path(m['name']).name in {
        'GenePT_gene_embedding_ada_text.pickle', 'NCBI_summary_of_genes.json'}]
    if len(needed) != 2:
        raise ValueError('Missing required archive members')
    addendum = ROOT/c['output']/'acquisition_addendum.json'
    if not addendum.exists():
        write_json(addendum, {'reason': 'full sequential archive transfer approximately 16KB/s;download required members only',
                             'same_frozen_embedding_selected': True, 'whole_archive_md5_verified': False,
                             'integrity': 'exact HTTP Content-Range,size,ZIP member CRC32 plus local SHA256',
                             'source_archive': URL, 'range_workers': 24, 'selection_uses_outcomes': False})
    for m in needed:
        target = raw/Path(m['name']).name
        if target.exists():
            if target.stat().st_size != m['uncompressed'] or zlib.crc32(target.read_bytes()) != m['crc32']:
                raise ValueError('Existing member failed CRC')
            continue
        header_file = raw/(target.name+'.local_header.bin')
        if not header_file.exists():
            header_file.write_bytes(read_range(m['offset'], m['offset']+511))
        header = struct.unpack('<4s5H3I2H', header_file.read_bytes()[:30])
        if header[0] != b'PK\x03\x04' or header[3] != m['method']:
            raise ValueError('Local ZIP header mismatch')
        data_start = m['offset']+30+header[9]+header[10]
        chunks = raw/(target.name+'.chunks'); chunks.mkdir(exist_ok=True)
        pieces = raw/(target.name+'.pieces'); pieces.mkdir(exist_ok=True)
        chunk_size = 1024*1024
        ranges = [(start, min(start+chunk_size, m['compressed'])) for start in range(0,m['compressed'],chunk_size)]

        def fetch(pair: tuple[int, int]) -> int:
            begin, finish = pair
            file = chunks/f'{begin:010d}.bin'
            if file.exists() and file.stat().st_size == finish-begin:
                return finish-begin
            # Smaller HTTP ranges avoid truncated large responses on this route;
            # keep the existing immutable 1MiB cache block layout on disk.
            piece_size = 64*1024
            blocks = []
            for part in range(begin, finish, piece_size):
                part_end = min(part+piece_size, finish)
                piece = pieces/f'{part:010d}.bin'
                if piece.exists():
                    if piece.stat().st_size != part_end-part:
                        raise ValueError('Invalid existing small-piece cache')
                    block = piece.read_bytes()
                else:
                    block = read_range(data_start+part, data_start+part_end-1)
                    temporary_piece = piece.with_suffix('.partial')
                    temporary_piece.write_bytes(block); temporary_piece.rename(piece)
                blocks.append(block)
            content = b''.join(blocks)
            temp = file.with_suffix('.partial'); temp.write_bytes(content); temp.replace(file)
            return len(content)

        complete = 0; last = time.monotonic(); failures = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch, pair) for pair in ranges]
            for future in as_completed(futures):
                try:
                    complete += future.result()
                except (OSError, ValueError) as error:
                    failures.append(type(error).__name__)
                    logger.warning('stage=genept_ranges retry_required=%s', type(error).__name__)
                if time.monotonic()-last > 12:
                    logger.info('stage=genept_ranges member=%s complete=%s total=%s', target.name, complete, m['compressed'])
                    last = time.monotonic()
        if failures:
            # Successful chunks remain immutable and are reused on resumption.
            raise ValueError(f'{len(failures)} ranges incomplete; rerun resumes cached chunks')
        dec = zlib.decompressobj(-15); crc = 0; size = 0
        partial = target.with_suffix(target.suffix+'.partial')
        with partial.open('wb') as stream:
            for begin, finish in ranges:
                block = dec.decompress((chunks/f'{begin:010d}.bin').read_bytes())
                stream.write(block); crc = zlib.crc32(block,crc); size += len(block)
            block = dec.flush(); stream.write(block);crc=zlib.crc32(block,crc);size+=len(block)
        if not dec.eof or size != m['uncompressed'] or crc != m['crc32']:
            raise ValueError('Member size or author ZIP CRC mismatch')
        partial.rename(target)
        write_json(raw/(target.name+'.receipt.json'), {'source_url': URL, 'archive_member': m['name'],
                    'archive_compressed_bytes': m['compressed'], 'uncompressed_bytes': size, 'zip_crc32': crc,
                    'crc_verified': True, 'sha256': file_hash(target), 'whole_archive_md5_verified': False,
                    'allowed_transport_urls': [URL, API_URL], 'range_request_bytes': 65536, 'range_workers': 4,
                    'private_data_sent': False, 'credentials_sent': False})
        logger.info('stage=genept_ranges status=verified member=%s bytes=%s',target.name,size)


if __name__ == '__main__':
    main()
