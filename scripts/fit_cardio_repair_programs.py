"""Fit official cNMF using only development counts; project frozen spectra."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import anndata as ad
from cnmf import cNMF
from cnmf.cnmf import load_df_from_npz
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.modular_pilot import digest_file, save_json

LOGGER = logging.getLogger(__name__)
C = json.loads((ROOT / 'configs/cardio_repair_program.json').read_text(encoding='utf8'))
P, O = ROOT / C['processed'], ROOT / C['output']


def verified(path: Path) -> bool:
    if not path.exists(): return False
    for name, sha in json.loads(path.read_text(encoding='utf8'))['outputs'].items():
        if digest_file(Path(name)) != sha: raise ValueError('Frozen program output changed: ' + name)
    return True


def fit_cell(source: ad.AnnData, cell_type: str) -> list[Path]:
    key = cell_type.replace(' ', '_'); dest = P / 'programs' / key; dest.mkdir(parents=True, exist_ok=True)
    receipt = O / (key + '_fit_complete.json')
    if verified(receipt): return [Path(p) for p in json.loads(receipt.read_text(encoding='utf8'))['outputs']]
    cfg = C['programs']
    part = source[source.obs.cell_type.eq(cell_type)].copy()
    dev = part.obs.reference_role.eq(cfg['fit_role']).to_numpy()
    keep = np.asarray((part.X[dev] > 0).sum(axis=0)).ravel() >= cfg['minimum_cells_per_gene']
    gene_audit = pd.DataFrame({'gene_id': part.var_names.astype(str), 'training_detected_cells':
        np.asarray((part.X[dev] > 0).sum(axis=0)).ravel(), 'retained': keep})
    gene_audit.to_parquet(dest / 'gene_filter_audit.parquet', index=False)
    part = part[:, keep].copy(); train = part[dev].copy()
    if train.n_obs < 200 or train.obs.study.nunique() < 3 or train.n_vars < cfg['hvg_genes']:
        raise ValueError('Insufficient independent source coverage for ' + cell_type)
    train_file = dest / 'development_counts.h5ad'
    train.write_h5ad(train_file, compression='gzip')
    obj = cNMF(output_dir=str(dest), name='official')
    if not Path(obj.paths['nmf_run_parameters']).exists():
        obj.prepare(counts_fn=str(train_file), components=cfg['K'], n_iter=cfg['restarts'],
            seed=C['seed'], num_highvar_genes=cfg['hvg_genes'], max_NMF_iter=cfg['max_NMF_iter'])
    LOGGER.info('official cNMF factorize %s: %d cells, %d retained genes, K=%s x %d restarts',
                cell_type, train.n_obs, train.n_vars, cfg['K'], cfg['restarts'])
    # Official completed-job scan preserves the already fitted random starts.
    obj.update_nmf_iter_params()
    obj.factorize(worker_i=0, total_workers=1, skip_completed_runs=True)
    obj.combine()
    stats = []
    for k in cfg['K']:
        obj.consensus(k=k, density_threshold=cfg['density_threshold'], show_clustering=False,
                      build_ref=False, close_clustergram_fig=True)
        # v1.7 returns these statistics only through its K-selection API;
        # consensus_stats file writing is commented out in the official package.
        s = obj.consensus(k=k, show_clustering=False, build_ref=False,
            skip_density_and_return_after_stats=True)['stats'].to_dict()
        stats.append({'K': k, 'silhouette': float(s['silhouette']), 'prediction_error': float(s['prediction_error'])})
        LOGGER.info('official cNMF consensus %s K=%d stability=%.4f error=%.4f',
                    cell_type, k, s['silhouette'], s['prediction_error'])
    selection = pd.DataFrame(stats)
    eligible = selection.prediction_error <= selection.prediction_error.min() * 1.15
    best = selection.loc[eligible].sort_values(['silhouette', 'K'], ascending=[False, True]).iloc[0]
    chosen = int(best.K); selection['selected'] = selection.K.eq(chosen)
    selection['cell_type'] = cell_type
    selection.to_parquet(dest / 'K_selection.parquet', index=False)
    usage, score, tpm, _ = obj.load_results(K=chosen, density_threshold=cfg['density_threshold'])
    score.index = score.index.astype(str); tpm.index = tpm.index.astype(str)
    programs, gene_rows, spectra = [], [], []
    for program in score.columns:
        program_id = key + ':K' + str(chosen) + ':P' + str(program)
        weights = score[program].clip(lower=0)
        ordered = weights[weights > 0].sort_values(ascending=False, kind='stable').head(cfg['top_program_genes'])
        normalized = ordered / ordered.sum()
        programs.append({'program_id': program_id, 'cell_type': cell_type, 'K': chosen,
            'program_number': str(program), 'gene_count': len(ordered),
            'source': 'official_cNMF_1.7.0_development_studies', 'fit_uses_outcomes': False})
        gene_rows.extend({'program_id': program_id, 'cell_type': cell_type, 'gene_id': g,
            'positive_program_score': float(ordered[g]), 'weight': float(w), 'within_program_rank': i + 1}
            for i, (g, w) in enumerate(normalized.items()))
        spectra.append(pd.DataFrame({'program_id': program_id, 'gene_id': tpm.index,
                                     'tpm_spectrum': tpm[program].to_numpy(float)}))
    pd.DataFrame(programs).to_parquet(dest / 'programs.parquet', index=False)
    pd.DataFrame(gene_rows).to_parquet(dest / 'gene_weights.parquet', index=False)
    pd.concat(spectra, ignore_index=True).to_parquet(dest / 'spectra_tpm.parquet', index=False)
    hvgs = Path(obj.paths['nmf_genes_list']).read_text(encoding='utf8').splitlines()
    fit_tpm = ad.read_h5ad(obj.paths['tpm'])
    gene_index = fit_tpm.var_names.astype(str)
    # Fixed train-scale variance normalisation, matching the official final refit.
    training_tpm = fit_tpm.X.tocsr().astype(np.float64)
    mean = np.asarray(training_tpm.mean(axis=0)).ravel()
    var = np.asarray(training_tpm.power(2).mean(axis=0)).ravel() - mean ** 2
    sd = load_df_from_npz(obj.paths['tpm_stats']).loc[gene_index, '__std'].to_numpy(float)
    hix = gene_index.get_indexer(hvgs)
    if (hix < 0).any() or (sd[hix] <= 0).any(): raise ValueError('Invalid fitted HVG scale')
    # Projection uses a fixed basis. No heldout rows enter K selection or spectra fit.
    basis = tpm.loc[hvgs].to_numpy(float).T / sd[hix][None, :]
    order = part.var_names.get_indexer(gene_index)
    x = part.X[:, order].astype(np.float64).tocsr()
    totals = np.asarray(x.sum(axis=1)).ravel()
    if (totals <= 0).any(): raise ValueError('Zero retained-gene library in projection')
    normalized = (sparse.diags(1e6 / totals) @ x).tocsr()
    projected, summary = [], []
    for role in ['development', 'heldout']:
        ix = part.obs.reference_role.eq(role).to_numpy()
        data = normalized[ix][:, hix].multiply(1 / sd[hix]).tocsr()
        frozen_usage = obj.refit_usage(data, basis)
        if not np.isfinite(frozen_usage).all(): raise ValueError('Nonfinite frozen projection')
        reconstruction = frozen_usage @ basis
        dense = data.toarray()
        denom = float((dense ** 2).sum())
        program_error = float(((dense - reconstruction) ** 2).sum() / denom)
        reference = mean[hix] / sd[hix]
        mean_error = float(((dense - reference) ** 2).sum() / denom)
        row_sum = frozen_usage.sum(axis=1, keepdims=True)
        proportions = np.divide(frozen_usage, row_sum, out=np.zeros_like(frozen_usage), where=row_sum > 0)
        obs = part.obs.loc[ix, ['study', 'donor_id', 'cell_type', 'reference_role', 'library_size_all_atlas_genes']].copy()
        for j, program in enumerate(tpm.columns):
            program_id = key + ':K' + str(chosen) + ':P' + str(program)
            f = obs.copy(); f['program_id'] = program_id; f['usage'] = proportions[:, j]
            f.index.name = 'cell_id'; projected.append(f.reset_index())
            r = spearmanr(f.usage, f.library_size_all_atlas_genes)
            summary.append({'cell_type': cell_type, 'program_id': program_id, 'reference_role': role,
                'n_cells': len(f), 'n_donor_labels': int(f.donor_id.nunique()), 'n_studies': int(f.study.nunique()),
                'library_spearman': float(r.statistic) if np.isfinite(r.statistic) else None,
                'nonzero_usage_fraction': float(f.usage.gt(0).mean()),
                'mean_usage': float(f.usage.mean()), 'fixed_program_relative_reconstruction_error': program_error,
                'fixed_train_mean_relative_error': mean_error,
                'better_reconstruction_is_not_disease_prediction_gain': True})
        LOGGER.info('frozen projection %s %s error %.4f; train-mean baseline %.4f', cell_type, role, program_error, mean_error)
    cells = pd.concat(projected, ignore_index=True)
    cells.to_parquet(dest / 'projected_cell_usage.parquet', index=False)
    cells.groupby(['reference_role', 'study', 'donor_id', 'cell_type', 'program_id'], observed=True).usage.mean().reset_index().to_parquet(
        dest / 'donor_usage.parquet', index=False)
    pd.DataFrame(summary).to_parquet(dest / 'projection_summary.parquet', index=False)
    pd.DataFrame({'gene_id': gene_index, 'training_mean_TPM': mean, 'training_std_TPM': sd,
                  'HVG': gene_index.isin(hvgs)}).to_parquet(dest / 'training_scale.parquet', index=False)
    files = sorted(p for p in dest.rglob('*') if p.is_file())
    save_json(receipt, {'status': 'complete', 'selected_K': chosen, 'cell_type': cell_type,
        'outputs': {str(p.resolve()): digest_file(p) for p in files}})
    return files


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    O.mkdir(parents=True, exist_ok=True); P.mkdir(parents=True, exist_ok=True)
    if verified(O / 'programs_complete.json'): return
    if version('cnmf') != '1.7.0': raise ValueError('Unexpected official cNMF version')
    files = [ROOT / 'configs/cardio_repair_program.json', ROOT / C['plan'], Path(__file__),
        ROOT / C['trait_data'] / 'sampled_counts.h5ad', ROOT / C['parent_seal']]
    contract = {str(p.resolve()): digest_file(p) for p in files}
    protocol = O / 'program_fit_protocol_v2.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))['inputs'] != contract:
        raise ValueError('Frozen cNMF inputs changed')
    if not protocol.exists(): save_json(protocol, {'inputs': contract, 'settings': C['programs'],
        'created_utc': datetime.now(timezone.utc).isoformat(), 'fit_outcomes_used': False})
    source = ad.read_h5ad(ROOT / C['trait_data'] / 'sampled_counts.h5ad')
    outputs = []
    with threadpool_limits(limits=2):
        for cell_type in C['programs']['cell_types']: outputs += fit_cell(source, cell_type)
    package = Path(sys.prefix) / 'Lib/site-packages/cnmf'
    save_json(O / 'cnmf_runtime.json', {'versions': {p: version(p) for p in [
        'cnmf', 'numpy', 'pandas', 'scipy', 'scanpy', 'anndata', 'scikit-learn']},
        'official_sources': {str(p.resolve()): digest_file(p) for p in package.glob('*.py')}})
    outputs.append(O / 'cnmf_runtime.json')
    save_json(O / 'programs_complete.json', {'outputs': {str(p.resolve()): digest_file(p) for p in outputs}})


if __name__ == '__main__': main()
