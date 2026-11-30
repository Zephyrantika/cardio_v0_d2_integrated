"""Acquire full author-retained gene counts only for fixed targets and controls."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from email.parser import BytesParser
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT/'.venv/Library/bin')+os.pathsep+os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy import sparse
from cardio_mechanism_system.io import write_json, file_hash, configure_logger
from cardio_mechanism_system.range_archive import RangeArchive
from run_cardio_candidate_specificity import verify_record

C = json.loads((ROOT/'configs/cardio_hepg2_followup.json').read_text())
RAW = ROOT/'data/raw/cardio_hepg2_followup'/C['run_id']
OUT = ROOT/'outputs/cardio_hepg2_followup'/C['run_id']
LOGGER = configure_logger()


def decode(values: np.ndarray) -> np.ndarray:
    return np.array([value.decode() if isinstance(value, bytes) else str(value) for value in values])


def metadata() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read source labels and batch identities before any count outcomes."""
    import h5py
    handle = RangeArchive(C['url'], RAW/'source_ranges', C['source_bytes'], C['last_modified'],
                          maximum_bytes=C['maximum_archived_bytes'])
    with h5py.File(handle, 'r') as source:
        def categorical(path: str, key: str) -> np.ndarray:
            codes = source[f'{path}/{key}'][:]
            cats = decode(source[f'{path}/__categories/{key}'][:])
            result = np.full(len(codes), '', dtype=object)
            valid = codes >= 0
            result[valid] = cats[codes[valid]]
            return result
        cells = pd.DataFrame({'source_cell_index': np.arange(source['X'].shape[0]),
            'target': categorical('obs', 'gene'), 'gem_group': source['obs/gem_group'][:],
            'guide_construct': categorical('obs', 'gene_transcript'),
            'source_barcode': decode(source['obs/cell_barcode'][:]),
            'source_UMI_count': source['obs/UMI_count'][:],
            'source_mitopercent': source['obs/mitopercent'][:]})
        genes = pd.DataFrame({'source_gene_index': np.arange(source['X'].shape[1]),
            'source_ensembl': decode(source['var/gene_id'][:]), 'source_symbol': categorical('var', 'gene_name'),
            'source_in_matrix': source['var/in_matrix'][:]})
        info = {'shape': list(source['X'].shape), 'dtype': str(source['X'].dtype),
            'offset': source['X'].id.get_offset(), 'chunks': source['X'].chunks,
            'compression': source['X'].compression, 'h5py_version': h5py.__version__}
        if info['shape'] != [145473, 9624] or info['dtype'] != 'float32' or info['offset'] != 2048 or info['chunks'] is not None:
            raise ValueError('Expected uncompressed contiguous author count array')
    return cells, genes, info


def acquire_range(begin: int, end: int) -> dict:
    """Fetch an exact row span, checking remote identity and preserving receipts."""
    folder = RAW/'count_ranges'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'rows_{begin}_{end}.bin'
    receipt = path.with_suffix('.json')
    if path.exists():
        record = json.loads(receipt.read_text())
        if file_hash(path) != record['sha256'] or path.stat().st_size != end-begin+1:
            raise ValueError('Archived count range changed')
        return record
    errors = []
    for proxy in [None, None, 'http://127.0.0.1:17890']:
        try:
            opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}))
            request = Request(C['url'], headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={begin}-{end}',
                                                 'If-Range': C['last_modified']})
            with opener.open(request, timeout=25) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {begin}-{end}/{C["source_bytes"]}' or response.headers.get('Last-Modified') != C['last_modified']:
                    raise ValueError('Incorrect range or changed source')
                data = response.read(end-begin+2)
            if len(data) != end-begin+1:
                raise ValueError('Truncated row range')
            record = {'begin': begin, 'end': end, 'sha256': hashlib.sha256(data).hexdigest(),
                'url': C['url'], 'source_size': C['source_bytes'], 'last_modified': C['last_modified'],
                'prior_errors': errors, 'path': str(path.resolve())}
            with path.open('xb') as stream:
                stream.write(data)
            with receipt.open('x', encoding='utf-8') as stream:
                json.dump(record, stream, indent=2)
            return record
        except Exception as error:
            errors.append(repr(error))
    raise RuntimeError(f'Row range unavailable {begin}-{end}: {errors}')


def acquire_multi_range(ranges: list[tuple[int, int]]) -> list[dict]:
    """Use the source's RFC multipart ranges, retaining original response bodies."""
    if len(ranges) == 1:
        return [acquire_range(*ranges[0])]
    key = hashlib.sha256(json.dumps(ranges).encode()).hexdigest()
    folder = RAW/'multipart_responses'
    folder.mkdir(parents=True, exist_ok=True)
    body_file, receipt = folder/(key+'.bin'), folder/(key+'.json')
    if body_file.exists():
        record = json.loads(receipt.read_text())
        body = body_file.read_bytes()
        if hashlib.sha256(body).hexdigest() != record['sha256']:
            raise ValueError('Multipart response changed')
        content_type = record['content_type']
    else:
        errors = []
        for proxy in [None, 'http://127.0.0.1:17890']:
            try:
                opener = build_opener(ProxyHandler({'http': proxy, 'https': proxy} if proxy else {}))
                request = Request(C['url'], headers={'User-Agent': 'Mozilla/5.0',
                    'Range': 'bytes='+','.join(f'{begin}-{end}' for begin, end in ranges),
                    'If-Range': C['last_modified']})
                limit = sum(end-begin+1 for begin, end in ranges)+1000*len(ranges)
                with opener.open(request, timeout=40) as response:
                    content_type = response.headers.get('Content-Type', '')
                    if response.status != 206 or not content_type.startswith('multipart/byteranges') or response.headers.get('Last-Modified') != C['last_modified']:
                        raise ValueError('Server did not honor pinned multipart ranges')
                    body = response.read(limit+1)
                if len(body) > limit:
                    raise ValueError('Oversized multipart response')
                # Parse and validate every part before archiving anything.
                parse_multipart(body, content_type, ranges)
                with body_file.open('xb') as stream:
                    stream.write(body)
                record = {'url': C['url'], 'ranges': ranges, 'content_type': content_type,
                    'sha256': hashlib.sha256(body).hexdigest(), 'source_size': C['source_bytes'],
                    'last_modified': C['last_modified'], 'prior_errors': errors}
                with receipt.open('x', encoding='utf-8') as stream:
                    json.dump(record, stream, indent=2)
                break
            except Exception as error:
                errors.append(repr(error))
        else:
            raise RuntimeError('Multipart ranges unavailable: '+str(errors))
    records = []
    (RAW/'count_ranges').mkdir(parents=True, exist_ok=True)
    for begin, end, data in parse_multipart(body, content_type, ranges):
        path = RAW/'count_ranges'/f'rows_{begin}_{end}.bin'
        item = {'begin': begin, 'end': end, 'sha256': hashlib.sha256(data).hexdigest(),
            'url': C['url'], 'source_size': C['source_bytes'], 'last_modified': C['last_modified'],
            'path': str(path.resolve()), 'multipart_response': str(body_file.resolve()),
            'multipart_sha256': hashlib.sha256(body).hexdigest()}
        if path.exists():
            if file_hash(path) != item['sha256']:
                raise ValueError('Multipart and previous single-range bytes disagree')
        else:
            with path.open('xb') as stream:
                stream.write(data)
            with path.with_suffix('.json').open('x', encoding='utf-8') as stream:
                json.dump(item, stream, indent=2)
        records.append(item)
    return records


def parse_multipart(body: bytes, content_type: str, requested: list[tuple[int, int]]) -> list[tuple[int, int, bytes]]:
    """Reject truncated, duplicated or unrequested parts without changing binary payloads."""
    message = BytesParser().parsebytes(('Content-Type: '+content_type+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+body)
    if not message.is_multipart():
        raise ValueError('Not multipart')
    parts = []
    for part in message.get_payload():
        value = part.get('Content-Range', '')
        import re
        match = re.fullmatch(r'bytes (\d+)-(\d+)/'+str(C['source_bytes']), value)
        if not match:
            raise ValueError('Invalid multipart Content-Range')
        begin, end = int(match[1]), int(match[2])
        data = part.get_payload(decode=True)
        if len(data) != end-begin+1:
            raise ValueError('Truncated multipart payload')
        parts.append((begin, end, data))
    if len(parts) != len(requested) or {(x[0], x[1]) for x in parts} != set(requested):
        raise ValueError('Missing duplicate or extra multipart ranges')
    return parts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = OUT/'acquisition_complete.json'
    if done.exists():
        verify_record(done)
        LOGGER.info('HepG2 selected counts already archived')
        return
    verify_record(OUT/'acquisition_protocol.json')
    design = ROOT/'configs/cardio_hepg2_analysis.json'
    freeze = OUT/'analysis_design_freeze.json'
    if not freeze.exists():
        spec = json.loads(design.read_text())
        files = [design, ROOT/spec['original_spectrum'], ROOT/spec['old_TARS2_result']]
        write_json(freeze, {'inputs': {str(p.resolve()): file_hash(p) for p in files},
            'source_metadata_seen': True, 'count_outcomes_not_seen': True,
            'strict_gate_not_relaxed': True, 'exploratory_sparse_batches_separate': True})
    else:
        verify_record(freeze)
    cells, genes, info = metadata()
    batches = set(cells.loc[cells.target.isin(C['targets']), 'gem_group'])
    selected = cells.target.isin(C['targets']) | (cells.target.eq('non-targeting') & cells.gem_group.isin(batches))
    cells['selected'] = selected
    cells['selection_reason'] = np.where(cells.target.isin(C['targets']), 'fixed_candidate_target',
        np.where(selected, 'same_batch_nontargeting_control', 'outside_fixed_target_subset'))
    cells.to_parquet(OUT/'source_cell_selection.parquet', index=False)
    genes.to_parquet(OUT/'source_feature_axis.parquet', index=False)
    chosen = cells.loc[selected].copy().reset_index(drop=True)
    rows = chosen.source_cell_index.to_numpy()
    # Merge only nearby selected rows; every included gap row remains solely in raw bytes.
    spans = []
    first = last = int(rows[0])
    for row in rows[1:]:
        if row-last <= 3:
            last = int(row)
        else:
            spans.append((first, last))
            first = last = int(row)
    spans.append((first, last))
    rowbytes = info['shape'][1]*4
    planned_bytes = sum((last-first+1)*rowbytes for first, last in spans)
    if planned_bytes > C['maximum_archived_bytes']:
        raise ValueError('Count row acquisition exceeds bound')
    write_json(OUT/'count_acquisition_plan.json', {'input_cells': len(cells), 'selected_cells': len(chosen),
        'selected_target_cells': int(chosen.target.isin(C['targets']).sum()), 'row_spans': len(spans),
        'planned_bytes': planned_bytes, 'metadata_only_selection': True, 'layout': info})
    LOGGER.info('HepG2 acquiring cells=%s gene_features=%s spans=%s bytes=%s', len(chosen), len(genes), len(spans), planned_bytes)
    receipts, pending = {}, []
    for first, last in spans:
        begin, end = info['offset']+first*rowbytes, info['offset']+(last+1)*rowbytes-1
        if (RAW/'count_ranges'/f'rows_{begin}_{end}.bin').exists():
            receipts[(first, last)] = acquire_range(begin, end)
        else:
            pending.append((begin, end))
    batches = [pending[start:start+32] for start in range(0, len(pending), 32)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(acquire_multi_range, batch) for batch in batches]
        for future in as_completed(tasks):
            for item in future.result():
                first = (item['begin']-info['offset'])//rowbytes
                last = (item['end']+1-info['offset'])//rowbytes-1
                receipts[(first, last)] = item
            LOGGER.info('HepG2 ranges completed=%s total=%s', len(receipts), len(spans))
    counts = np.empty((len(chosen), len(genes)), dtype=np.float32)
    for (first, last), record in receipts.items():
        data = np.fromfile(record['path'], dtype='<f4').reshape(last-first+1, len(genes))
        where = np.flatnonzero((rows >= first) & (rows <= last))
        counts[where] = data[rows[where]-first]
    if not np.isfinite(counts).all() or (counts < 0).any() or not np.equal(counts, np.round(counts)).all():
        raise ValueError('Source matrix is not finite nonnegative integer raw counts')
    chosen['retained_feature_UMI_sum'] = counts.sum(axis=1)
    if (chosen.retained_feature_UMI_sum <= 0).any():
        raise ValueError('Empty selected cell')
    count_path = RAW/'selected_counts.npz'
    if count_path.exists():
        raise ValueError('Partial derived raw archive exists; inspect rather than overwrite')
    sparse.save_npz(count_path, sparse.csr_matrix(counts), compressed=True)
    chosen.to_parquet(OUT/'selected_cell_metadata.parquet', index=False)
    sources = {str(p.resolve()): file_hash(p) for p in RAW.rglob('*') if p.is_file()}
    sources.update({str(p.resolve()): file_hash(p) for p in [OUT/'source_cell_selection.parquet',
        OUT/'source_feature_axis.parquet', OUT/'selected_cell_metadata.parquet', OUT/'count_acquisition_plan.json']})
    write_json(done, {'status': 'complete', 'outputs': sources, 'full_h5ad_downloaded': False,
        'full_author_retained_feature_axis': True, 'all_human_transcripts_measured': False,
        'subset_counts_shape': list(counts.shape), 'count_ranges_bytes': planned_bytes})
    LOGGER.info('HepG2 selected real counts archived shape=%s', counts.shape)


if __name__ == '__main__':
    main()
