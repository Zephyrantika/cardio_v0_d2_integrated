"""Run official decoupler and frozen-model interfaces in their isolated environment."""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import decoupler as dc
from threadpoolctl import threadpool_limits

from cardio_mechanism_system.modular_pilot import (
    digest_file, map_regulatory_targets, save_json, score_regulatory_ulm,
)


def load_verified(path: Path) -> Path | None:
    """Only consume raw objects with valid download receipts."""
    if not path.is_file():
        return None
    receipt = path.with_name(path.name + '.receipt.json')
    if not receipt.exists() or json.loads(receipt.read_text(encoding='utf-8'))['sha256'] != digest_file(path):
        raise ValueError('Raw receipt mismatch: ' + str(path))
    return path


def materialize_networks(c: dict) -> dict:
    """Parse author resources, recording every excluded or unresolved target."""
    raw, proc = ROOT / c['raw'], ROOT / c['processed']
    netdir = proc / 'networks'
    netdir.mkdir(exist_ok=True)
    auditdir = proc / 'audit'
    auditdir.mkdir(exist_ok=True)
    candidates = pd.read_parquet(ROOT / c['candidate_catalog'])
    status = {}
    networks = {}
    path = load_verified(raw / 'collectri_regulons.csv')
    if path:
        frame = pd.read_csv(path)
        if not {'source', 'target', 'weight'} <= set(frame):
            raise ValueError('Unexpected official CollecTRI schema: ' + str(frame.columns.tolist()))
        frame['source_row'] = np.arange(1, len(frame) + 1)
        frame['valid_required_fields'] = frame[['source', 'target', 'weight']].notna().all(axis=1)
        frame.to_parquet(auditdir / 'collectri_resource_rows.parquet', index=False)
        networks['collectri'] = frame.loc[frame.valid_required_fields, ['source', 'target', 'weight']]
    path = load_verified(raw / 'progeny_model_human_full.rda')
    if path:
        import pyreadr
        result = pyreadr.read_r(str(path))
        frame = result['model_human_full'].copy()
        frame['source_row'] = np.arange(1, len(frame) + 1)
        renamed = frame.rename(columns={'pathway': 'source', 'gene': 'target', 'genesymbol': 'target',
                                        'p_value': 'padj', 'p.value': 'padj'})
        if not {'source', 'target', 'weight', 'padj'} <= set(renamed):
            raise ValueError('Unexpected official PROGENy schema: ' + str(frame.columns.tolist()))
        chosen = renamed.sort_values(['source', 'padj'], kind='stable').groupby('source', sort=True).head(c['progeny_top'])
        chosen = chosen.loc[chosen.padj.lt(.05)]
        frame['selected_top100_significant'] = frame.source_row.isin(chosen.source_row)
        frame.to_parquet(auditdir / 'progeny_resource_rows.parquet', index=False)
        networks['progeny'] = chosen[['source', 'target', 'weight']]
    for name in ['collectri', 'progeny']:
        if name not in networks:
            status[name] = {'status': 'unavailable_resource_download', 'features_computed': False}
            continue
        mapped, audit = map_regulatory_targets(networks[name], candidates)
        mapped.to_parquet(netdir / (name + '_mapped.parquet'), index=False)
        audit.to_parquet(auditdir / (name + '_target_mapping.parquet'), index=False)
        status[name] = {'status': 'ready', 'resource_rows': len(networks[name]), 'mapped_edges': len(mapped),
                        'unresolved_or_ambiguous_rows': int(audit.gene_id.isna().sum()),
                        'conflicting_weight_rows': int(audit.conflicting_weight.sum()),
                        'scoring': 'ULM_tvalue_signed_targets_exact_symbol_to_NCBI'}
    return status


def verify_official_ulm() -> dict:
    """Numerically compare the sparse execution adapter with official decoupler."""
    rng = np.random.default_rng(20261031)
    expr = pd.DataFrame(rng.normal(size=(7, 15)), index=[f'S{i}' for i in range(7)],
                        columns=[str(i) for i in range(15)])
    net = pd.DataFrame({'source': ['A'] * 6 + ['B'] * 6, 'target': list(map(str, range(6))) + list(map(str, range(5, 11))),
                        'weight': [1, -1, .4, 1, -.5, 1, -1, 1, .6, 1, -1, .3]})
    ours, _ = score_regulatory_ulm(expr, net)
    official, _ = dc.mt.ulm(expr, net, tmin=5, empty=False)
    official = official.loc[ours.index, ours.columns]
    difference = float(np.max(np.abs(ours.to_numpy()-official.to_numpy())))
    if not np.allclose(ours, official, atol=1e-10, rtol=1e-10):
        raise ValueError('Sparse ULM differs from official decoupler')
    return {'official_package': version('decoupler'), 'maximum_absolute_error': difference, 'status': 'passed'}


def tutorial(c: dict) -> dict:
    """Check the known TGFb stimulus using the author's complete measured matrix."""
    raw, proc = ROOT / c['raw'], ROOT / c['processed']
    path, netpath = load_verified(raw / 'GSE151251_tutorial_counts.tsv.gz'), proc / 'networks/progeny_mapped.parquet'
    if not path or not netpath.exists():
        return {'status': 'unavailable_PROGENy_resource', 'cardiovascular_validation': False}
    frame = pd.read_csv(path, sep='\t')
    sample_cols = [col for col in frame if '_HSCs-' in col]
    if len(sample_cols) != 6:
        raise ValueError('Unexpected tutorial sample schema')
    # Exact original Ensembl IDs map to the same frozen NCBI catalogue.
    from cardio_mechanism_system.mechanism_cohorts import map_ensembl_genes
    from cardio_mechanism_system.modular_pilot import log_cpm_from_counts
    published = frame.rename(columns={'GeneID': 'ens_gene', 'GeneName': 'ext_gene'})
    mapping = map_ensembl_genes(published[['ens_gene', 'ext_gene']], pd.read_parquet(ROOT / c['candidate_catalog']))
    expression, audit = log_cpm_from_counts(published, mapping, sample_cols)
    net = pd.read_parquet(netpath)
    # Official method is actually executed on this independent stimulus example.
    score, _ = dc.mt.ulm(expression, net, tmin=5, empty=False)
    score.index.name = 'sample_id'
    score.reset_index().to_parquet(proc / 'tutorial_progeny_scores.parquet', index=False)
    mapping.to_parquet(proc / 'audit/tutorial_gene_mapping.parquet', index=False)
    audit.to_parquet(proc / 'audit/tutorial_normalization.parquet', index=False)
    contrast = score.loc[score.index.str.contains('TGFb')].mean() - score.loc[score.index.str.contains('Ctrl')].mean()
    return {'status': 'executed_official_decoupler', 'samples': 6, 'pathways': score.shape[1],
            'TGFb_stimulus_minus_control_ULM': float(contrast['TGFb']) if 'TGFb' in contrast else None,
            'TGFb_effect_expected_positive': True, 'cardiovascular_validation': False,
            'preprocessing': 'per_sample_logCPM_no_differential_fit;not_exact_DESeq2_tutorial_reproduction'}


def bulkformer(c: dict) -> dict:
    """Run frozen official extraction only when all six matching assets are present."""
    raw, proc = ROOT / c['raw'], ROOT / c['processed']
    manifest = json.loads((raw / 'bulkformer_latest_manifest.json').read_text(encoding='utf-8'))
    bundle = raw / 'bulkformer_bundle'
    missing = [name for name, meta in manifest['files'].items() if not (bundle / name).is_file()]
    if missing:
        return {'status': 'blocked_official_bundle_unavailable', 'missing_files': missing,
            'checkpoint_id': manifest['checkpoint_id'], 'features_computed': False,
            'reason': 'Google_Drive_config_connection_timed_out;no_random_weights_substituted',
            'author_cardiovascular_data': 'Zenodo_download_failed_no_label_or_pretraining_overlap_audit_possible'}
    for name, meta in manifest['files'].items():
        path = bundle / name
        if path.stat().st_size != meta['bytes'] or digest_file(path) != meta['sha256']:
            raise ValueError('BulkFormer author manifest mismatch: ' + name)
    source = ROOT / c['external'] / 'bulkformer-latest-main'
    sys.path.insert(0, str(source))
    from utils.latest import load_latest_model, normalize_data, main_gene_selection, extract_feature
    import torch
    torch.set_num_threads(4)
    model, vocab, _ = load_latest_model(bundle)
    from cardio_mechanism_system.mechanism_cohorts import align_pesa_expression
    parent = ROOT / c['parent_cohort']
    counts = pd.read_csv(ROOT / 'data/raw/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1/GSE221615_rsemCounts.tsv.gz', sep='\t')
    aligned = align_pesa_expression(counts, pd.read_parquet(parent / 'cohort/pesa_modality_links.parquet'))
    expression = aligned.set_index('ens_gene').drop(columns='ext_gene').T
    normalized = normalize_data(expression, vocab)
    selected, missing_genes, metadata = main_gene_selection(normalized, vocab.canonical_ensg.tolist())
    coverage = 1-len(missing_genes)/len(vocab)
    metadata.reset_index(names='ensembl_id').to_parquet(proc / 'audit/bulkformer_vocab_coverage.parquet', index=False)
    if coverage < c['bulkformer_minimum_coverage']:
        return {'status': 'blocked_below_prespecified_vocabulary_coverage', 'coverage': coverage, 'features_computed': False}
    features = extract_feature(model, selected.to_numpy(), batch_size=1, amp_dtype='fp32')
    output = pd.DataFrame(features, columns=[f'BF{i:03}' for i in range(features.shape[1])])
    output.insert(0, 'sample_id', selected.index)
    output.to_parquet(proc / 'bulkformer_features.parquet', index=False)
    return {'status': 'extracted_frozen_official_weights', 'coverage': coverage, 'samples': len(output),
            'dimensions': features.shape[1], 'device': str(next(model.parameters()).device), 'features_computed': True}


def main() -> None:
    """Prepare resources and official numerical checks without endpoint labels."""
    c = json.loads((ROOT / 'configs/cardio_modular_pilot.json').read_text(encoding='utf-8'))
    with threadpool_limits(limits=4):
        status = materialize_networks(c)
        status['ULM_adapter_check'] = verify_official_ulm()
        status['official_stimulus_example'] = tutorial(c)
        status['bulkformer'] = bulkformer(c)
    status['environment'] = {name: version(name) for name in ['decoupler', 'torch', 'tabpfn', 'numpy', 'pandas', 'scikit-learn']}
    save_json(ROOT / c['output'] / 'resource_status.json', status)


if __name__ == '__main__':
    main()
