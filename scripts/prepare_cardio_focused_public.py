"""Audit GSE202625 sample linkage, exact symbol mapping and count normalization."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.io import configure_logger


def run() -> None:
    """Keep all mapping and sample exclusions, without any endpoint-based gene filter."""
    config = ROOT / 'configs/cardio_focused_improvement.json'
    c = json.loads(config.read_text(encoding='utf8'))
    raw, proc, out = [ROOT / c[k] for k in ['raw', 'processed', 'output']]
    folder = proc / 'new_cohort'; folder.mkdir(parents=True, exist_ok=True)
    paths = [config, Path(__file__), raw / 'GSE202625_family.soft.gz', raw / 'GSE202625_Count_Matrix.txt.gz',
        ROOT / c['candidate_catalog'], ROOT / c['pilot'] / 'folds.parquet']
    inputs = {str(p.resolve()): digest_file(p) for p in paths}
    protocol = out / 'new_cohort_preprocessing_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs: raise ValueError('New cohort input changed')
    else:
        save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
            'mapping': 'exact_current_NCBI_gene_symbol_unique_only_no_alias_rescue',
            'normalization': 'library_total_from_all_original_rows_then_log2_CPM_plus0.5',
            'gene_filter': 'CPM_ge1_in_at_least20pct_of_52_people_and_nonzero_variance_no_group_labels',
            'association_covariates': ['age', 'sex', 'sequencing_batch'],
            'new_endpoint': 'severe_CAD_vs_no_detectable_CAD_CCTA_not_PESA_extent'})
    complete = out / 'new_cohort_preprocessing_complete.json'
    if complete.exists():
        for name, sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name)) != sha: raise ValueError('New cohort output changed')
        return
    text = gzip.decompress((raw / 'GSE202625_family.soft.gz').read_bytes()).decode('utf8')
    records = []; fields = {}; accession = None
    for line in text.splitlines() + ['^SAMPLE = END']:
        if line.startswith('^SAMPLE = '):
            if accession:
                characteristics = {}
                for value in fields.get('characteristics_ch1', []):
                    key, val = value.split(':', 1)
                    if key.lower() in characteristics: raise ValueError('Duplicate sample characteristic')
                    characteristics[key.lower()] = val.strip()
                title = fields['title'][0]
                match = re.search(r'\[(EP\d+)\]', title)
                if not match: raise ValueError('Unresolved public expression column identity')
                group = characteristics['group']
                label_map = {'coronary artery disease (CAD)': 1, 'no coronary artery disease (CAD)': 0}
                if group not in label_map or characteristics['sex'] not in ['F', 'M']:
                    raise ValueError('Unknown group or sex coding')
                records.append({'sample_id': accession, 'published_code': match.group(1), 'title': title,
                    'subject_id': 'GSE202625:' + match.group(1), 'age': float(characteristics['age']),
                    'sex': characteristics['sex'], 'sequencing_batch': characteristics['sequencing batch'],
                    'group_original': group, 'label': label_map[group], 'tissue': characteristics['tissue']})
            accession = line.split(' = ', 1)[1]; fields = {}
        elif accession and line.startswith('!Sample_') and ' = ' in line:
            key, value = line[len('!Sample_'):].split(' = ', 1)
            fields.setdefault(key, []).append(value)
    samples = pd.DataFrame(records)
    if len(samples) != 52 or samples.sample_id.duplicated().any() or samples.published_code.duplicated().any():
        raise ValueError('Unexpected GSE202625 sample identity')
    counts = pd.read_csv(raw / 'GSE202625_Count_Matrix.txt.gz', sep='\t')
    if counts.Geneid.isna().any() or counts.Geneid.duplicated().any(): raise ValueError('Duplicate or missing published genes')
    if set(counts.columns[1:]) != set(samples.published_code): raise ValueError('Counts and metadata do not align exactly')
    values = counts[samples.published_code].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError('Malformed raw count values')
    library = values.sum(axis=0)
    if (library <= 0).any(): raise ValueError('Empty sample library')
    cpm = values / library * 1e6
    measured = (cpm >= 1).mean(axis=1) >= .2
    catalog = pd.read_parquet(ROOT / c['candidate_catalog'])
    lookup = catalog.groupby('gene_symbol').gene_id.agg(lambda x: sorted(set(x.astype(str)))).to_dict()
    mapping = pd.DataFrame({'published_symbol': counts.Geneid.astype(str),
        'candidate_gene_ids': [lookup.get(s, []) for s in counts.Geneid.astype(str)],
        'measurable_by_label_free_filter': measured, 'expression_sd': np.log2(cpm + .5).std(axis=1)})
    mapping['gene_id'] = mapping.candidate_gene_ids.map(lambda x: x[0] if len(x) == 1 else None)
    mapping['mapping_status'] = mapping.candidate_gene_ids.map(lambda x: 'exact_unique' if len(x) == 1 else 'ambiguous_symbol' if len(x) else 'unresolved_symbol')
    mapping['used'] = mapping.gene_id.notna() & mapping.measurable_by_label_free_filter & mapping.expression_sd.gt(1e-12)
    mapping['exclusion_reason'] = np.where(mapping.gene_id.isna(), mapping.mapping_status,
        np.where(~mapping.measurable_by_label_free_filter, 'below_expression_filter', np.where(mapping.expression_sd.le(1e-12), 'invariant', '')))
    used = np.flatnonzero(mapping.used)
    # Exact current symbols should map one-to-one. Reject an unexpected collision
    # rather than invent an aggregation rule after examining outcomes.
    if mapping.loc[mapping.used, 'gene_id'].duplicated().any(): raise ValueError('Multiple symbols mapped to one canonical gene')
    expression = pd.DataFrame(np.log2(cpm[used] + .5), columns=samples.sample_id.tolist())
    expression.insert(0, 'gene_id', mapping.gene_id.iloc[used].to_numpy())
    mapping.to_parquet(folder / 'gene_mapping_audit.parquet', index=False)
    expression.to_parquet(folder / 'expression_by_gene.parquet', index=False)
    samples.to_parquet(folder / 'samples.parquet', index=False)
    samples.assign(total_counts=library, nonzero_original_rows=(values > 0).sum(axis=0)).to_parquet(folder / 'sample_quality.parquet', index=False)
    samples.groupby(['sequencing_batch', 'label'], as_index=False).size().to_parquet(folder / 'batch_group_counts.parquet', index=False)
    prior_ids = set(pd.read_parquet(ROOT / c['pilot'] / 'folds.parquet').sample_id)
    overlaps = sorted(prior_ids & set(samples.sample_id))
    summary = {'accession': 'GSE202625', 'sample_records': len(samples), 'group_counts': samples.label.value_counts().sort_index().to_dict(),
        'raw_gene_rows': len(counts), 'mapped_unique_rows': int(mapping.gene_id.notna().sum()),
        'used_genes': len(expression), 'excluded_rows': int((~mapping.used).sum()),
        'unresolved_rows': int(mapping.mapping_status.eq('unresolved_symbol').sum()),
        'ambiguous_rows': int(mapping.mapping_status.eq('ambiguous_symbol').sum()),
        'sample_ids_overlap_PESA': overlaps, 'person_level_overlap_excluded': False,
        'person_level_overlap_limit': 'different_public_accessions_and_author_codes_no_global_person_identifiers',
        'same_tissue_as_PESA': True, 'same_PESA_four_class_endpoint': False,
        'covariates_available': ['age', 'sex', 'sequencing_batch'],
        'expression_used_to_train_network': False, 'private_data_used': False}
    save_json(out / 'new_cohort_audit.json', summary)
    save_json(complete, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in folder.rglob('*') if p.is_file()}})
    configure_logger().info('focused_new_cohort_prepared')


if __name__ == '__main__': run()
