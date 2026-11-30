"""Add every old candidate found in original labels, before effect analysis."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from acquire_cardio_hepg2_followup import C, ROOT, RAW, OUT, LOGGER, acquire_multi_range
from cardio_mechanism_system.io import file_hash, write_json
from run_cardio_candidate_specificity import verify_record


def main() -> None:
    done = OUT/'coverage_extension_complete.json'
    if done.exists():
        verify_record(done)
        return
    verify_record(OUT/'acquisition_complete.json')
    verify_record(OUT/'raw_coverage_extension_freeze.json')
    config = json.loads((ROOT/'configs/cardio_hepg2_raw_coverage_extension.json').read_text())
    all_cells = pd.read_parquet(OUT/'source_cell_selection.parquet')
    previous = pd.read_parquet(OUT/'selected_cell_metadata.parquet')
    source = sparse.load_npz(RAW/'selected_counts.npz')
    batch_set = set(all_cells.loc[all_cells.target.isin(config['targets']), 'gem_group'])
    mask = all_cells.target.isin(config['targets']) | (all_cells.target.eq('non-targeting') & all_cells.gem_group.isin(batch_set))
    extra = all_cells.loc[mask & ~all_cells.source_cell_index.isin(previous.source_cell_index)].copy()
    indices = extra.source_cell_index.to_numpy()
    rowbytes, offset = 9624*4, 2048
    spans = []
    first = last = int(indices[0])
    for row in indices[1:]:
        if row-last <= 3:
            last = int(row)
        else:
            spans.append((first, last))
            first = last = int(row)
    spans.append((first, last))
    # Apache can coalesce adjacent requested ranges, so request disjoint row spans.
    ranges = [(offset+first*rowbytes, offset+(last+1)*rowbytes-1) for first, last in spans]
    data = np.empty((len(extra), 9624), dtype=np.float32)
    locations = {int(row): i for i, row in enumerate(indices)}
    batches = [ranges[i:i+32] for i in range(0, len(ranges), 32)]
    LOGGER.info('raw coverage extension additional_cells=%s all_candidate_targets=%s', len(extra), len(config['targets']))
    receipt_paths = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for future in as_completed([pool.submit(acquire_multi_range, batch) for batch in batches]):
            for record in future.result():
                first = (record['begin']-offset)//rowbytes
                last = (record['end']+1-offset)//rowbytes-1
                block = np.fromfile(record['path'], dtype='<f4').reshape(last-first+1, 9624)
                for row in indices[(indices >= first) & (indices <= last)]:
                    data[locations[int(row)]] = block[int(row)-first]
                receipt_paths.extend([Path(record['path']), Path(record['path']).with_suffix('.json')])
                if 'multipart_response' in record:
                    receipt_paths.extend([Path(record['multipart_response']), Path(record['multipart_response']).with_suffix('.json')])
    if not np.isfinite(data).all() or (data < 0).any() or not np.equal(data, np.round(data)).all():
        raise ValueError('Invalid extra raw counts')
    extra['retained_feature_UMI_sum'] = data.sum(axis=1)
    extra['selected'] = True
    extra['selection_reason'] = np.where(extra.target.eq('non-targeting'), 'same_batch_nontargeting_control', 'all_raw_candidate_overlap')
    combined = pd.concat([previous, extra], ignore_index=True)
    order = np.argsort(combined.source_cell_index.to_numpy())
    combined = combined.iloc[order].reset_index(drop=True)
    matrix = sparse.vstack([source, sparse.csr_matrix(data)], format='csr')[order]
    path = RAW/'all_candidate_counts.npz'
    if path.exists():
        raise ValueError('Derived raw subset already exists; inspect before overwriting')
    sparse.save_npz(path, matrix, compressed=True)
    meta_path = OUT/'all_candidate_cell_metadata.parquet'
    combined.to_parquet(meta_path, index=False)
    paths = set(receipt_paths+[path, meta_path])
    write_json(done, {'status': 'complete',
        'inputs': {str(p.resolve()): file_hash(p) for p in [OUT/'acquisition_complete.json', OUT/'raw_coverage_extension_freeze.json']},
        'outputs': {str(p.resolve()): file_hash(p) for p in paths},
        'selected_cells': len(combined), 'candidate_target_cells': int(combined.target.ne('non-targeting').sum()),
        'author_retained_gene_features': matrix.shape[1], 'target_counts': combined.groupby('target').size().to_dict(),
        'selection': 'all_existing_candidate_overlap_in_raw_labels_before_program_effects'})
    LOGGER.info('raw candidate coverage extended cells=%s targets=%s', len(combined), len(config['targets']))


if __name__ == '__main__':
    main()
