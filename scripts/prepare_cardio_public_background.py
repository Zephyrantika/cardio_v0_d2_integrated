"""Audit GSE180082 hg38 transcript RPKM and aggregate without outcome fitting."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import yaml
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.public_cohort_stream import streamed_xlsx_rows, geo_samples


def run() -> None:
    """Keep the incomplete discovery cohort separate from the usable second center."""
    config = ROOT / 'configs/cardio_public_background.json'
    c = json.loads(config.read_text(encoding='utf8'))
    b = yaml.safe_load((ROOT / c['baseline_config']).read_text(encoding='utf8'))
    raw, proc, out = [ROOT / c[k] for k in ['raw', 'processed', 'output']]
    folder = proc / 'new_cohorts/GSE180082'; folder.mkdir(parents=True, exist_ok=True)
    matrix = raw / 'GSE180082_TruCAD_SeqLL_RPKMs.xlsx'
    meta = raw / 'GSE180082_family_query.soft.txt'
    complete = out / 'new_cohort_preprocessing_complete.json'
    if complete.exists():
        for name, sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name)) != sha: raise ValueError('Public preprocessing output changed')
        return
    if not matrix.exists() or not meta.exists():
        save_json(out / 'new_cohort_preprocessing_unavailable.json', {'status': 'files_not_acquired', 'sample_count': None})
        return
    files = [config, Path(__file__), ROOT / 'src/cardio_mechanism_system/public_cohort_stream.py',
        matrix, meta, ROOT / b['candidate_file']]
    fingerprints = {str(p.resolve()): digest_file(p) for p in files}
    protocol = out / 'new_cohort_preprocessing_protocol.json'
    frozen = {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': fingerprints,
        'matrix': 'author_hg38_RPKM_not_counts', 'mapping': 'exact_official_symbol_then_unique_synonym_ambiguous_rejected',
        'transcript_aggregation': 'arithmetic_mean_RPKM_per_gene_then_log2_mean_plus1',
        'transcript_duplicate_policy': 'exclude_repeated_transcript_ID_record_audit',
        'gene_filter': 'all_sample_finite_positive_variance_no_outcome_selection',
        'sample_column_match': 'title_exact_after_literal_raw_suffix_removed',
        'covariate_policy': 'age_sex_primary_if_public_otherwise_primary_not_evaluable_and_sex_only_sensitivity',
        'thresholds_selected_on_associations': False,
        'isoform_mean_is_approximation': True, 'original_author_zero_floor_preserved': .001}
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != fingerprints: raise ValueError('Preprocessing inputs changed')
    else: save_json(protocol, frozen)
    samples, sample_audit = geo_samples(meta.read_text(encoding='utf8'))
    samples.to_parquet(folder / 'samples.parquet', index=False)
    sample_audit.to_parquet(folder / 'sample_field_audit.parquet', index=False)
    candidates = pd.read_parquet(ROOT / b['candidate_file'])
    official, synonyms = defaultdict(set), defaultdict(set)
    for row in candidates.itertuples():
        official[str(row.gene_symbol)].add(str(row.gene_id))
        for symbol in str(row.Synonyms).split('|'):
            if symbol != '-': synonyms[symbol].add(str(row.gene_id))
    sample_by_title = samples.set_index('source_title').sample_id.to_dict()
    sums = {}; counts = defaultdict(int); rows = []; seen = set(); header = None; sample_cols = []
    logger = configure_logger()
    for number, values in streamed_xlsx_rows(matrix):
        if header is None:
            if 'Gene Name' not in values.values(): continue
            header = values
            gene_col = next(k for k, v in header.items() if v == 'Gene Name')
            transcript_col = 'A'
            for column, title in header.items():
                clean = title.removesuffix('(raw)')
                if clean in sample_by_title: sample_cols.append((column, sample_by_title[clean]))
            if len(sample_cols) != len(samples) or len(set(s for _, s in sample_cols)) != len(samples):
                raise ValueError('Expression column / sample title bijection failed')
            continue
        symbol = values.get(gene_col, '').strip(); transcript = values.get(transcript_col, '').strip()
        ids = official.get(symbol, set())
        status = 'exact_official_symbol'
        if not ids: ids = synonyms.get(symbol, set()); status = 'unique_synonym'
        gene = next(iter(ids)) if len(ids) == 1 else None
        reason = '' if gene else 'ambiguous_identifier' if len(ids) > 1 else 'unresolved_identifier'
        if not transcript: reason = 'missing_transcript_ID'
        elif transcript in seen: reason = 'duplicate_transcript_ID'
        seen.add(transcript)
        try:
            values_array = np.asarray([float(values.get(col, '')) for col, _ in sample_cols])
            if not np.isfinite(values_array).all() or (values_array < 0).any(): raise ValueError('Invalid RPKM')
        except ValueError:
            values_array = None; reason = 'missing_nonfinite_or_negative_RPKM'
        included = not reason
        if included:
            if gene not in sums: sums[gene] = values_array.copy()
            else: sums[gene] += values_array
            counts[gene] += 1
        rows.append({'source_excel_row': number, 'transcript_id': transcript, 'published_gene_symbol': symbol,
            'gene_id': gene, 'mapping_status': status if gene else reason, 'included_in_gene_mean': included,
            'exclusion_reason': reason})
        if len(rows) % 25000 == 0: logger.info(json.dumps({'event': 'public_RPKM_rows_parsed', 'rows': len(rows)}))
    ordered = sorted(sums, key=int)
    values = np.row_stack([np.log2(sums[g] / counts[g] + 1.) for g in ordered])
    used = np.isfinite(values).all(axis=1) & (values.std(axis=1) > 1e-12)
    expression = pd.DataFrame(values[used], columns=[sample for _, sample in sample_cols])
    expression.insert(0, 'gene_id', np.asarray(ordered)[used])
    expression.to_parquet(folder / 'expression_by_gene.parquet', index=False)
    mapping = pd.DataFrame(rows); mapping.to_parquet(folder / 'transcript_mapping_audit.parquet', index=False)
    genes = pd.DataFrame({'gene_id': ordered, 'mapped_transcript_rows': [counts[g] for g in ordered], 'used_expression_gene': used})
    genes.to_parquet(folder / 'gene_aggregation_audit.parquet', index=False)
    # Identity overlap can only be checked through identifiers actually provided.
    other = geo_samples(gzip.decompress((raw / 'GSE180081_family.soft.gz').read_bytes()).decode('utf8'))[0]
    overlap = set(samples.sample_id) & set(other.sample_id)
    qc = {'accession': 'GSE180082', 'samples': len(samples), 'label_counts': samples.cad_status_original.value_counts().to_dict(),
        'age_available': int(samples.age.notna().sum()), 'sex_available': int(samples.sex.notna().sum()),
        'input_transcript_rows': len(mapping), 'included_transcript_rows': int(mapping.included_in_gene_mean.sum()),
        'excluded_transcript_rows': int((~mapping.included_in_gene_mean).sum()),
        'exclusion_reasons': mapping.loc[~mapping.included_in_gene_mean, 'exclusion_reason'].value_counts().to_dict(),
        'mapped_unique_genes': len(genes), 'used_expression_genes': len(expression),
        'removed_invariant_genes': int((~used).sum()), 'counts_for_DESeq2_or_voom': False,
        'discovery_metadata_samples': len(other), 'shared_GSM_IDs_between_centers': len(overlap),
        'zero_shared_GSM_does_not_prove_zero_shared_people': True,
        'discovery_hg38_expression_available': (raw / 'GSE180081_CathDx_HG38_realign_RPKMs.xlsx').exists(),
        'same_parent_study': 'GSE180083', 'two_accessions_are_not_two_independent_studies': True,
        'row_accounting_passed': len(mapping) == int(mapping.included_in_gene_mean.sum()) + int((~mapping.included_in_gene_mean).sum())}
    save_json(out / 'new_cohort_audit.json', qc)
    save_json(complete, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in folder.rglob('*.parquet')}})
    logger.info('public_background_new_cohort_preprocessing_complete')


if __name__ == '__main__': run()
