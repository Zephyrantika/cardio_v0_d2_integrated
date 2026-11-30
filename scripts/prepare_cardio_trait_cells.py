"""Build the public reference and run official scDRS in an isolated environment."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scdrs
from scipy import sparse
from threadpoolctl import threadpool_limits

from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.trait_cells import sample_reference, select_magma, map_gene_table
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from phenotype_network_v0.evaluation.cardio_optimization import gene_lookups, resolve_published_gene

LOGGER = logging.getLogger(__name__)
C = json.loads((ROOT / 'configs/cardio_trait_cells.json').read_text(encoding='utf8'))
RAW, PROC, OUT = [ROOT / C[k] for k in ['raw', 'processed', 'output']]


def verify(path: Path) -> bool:
    """Only reuse complete byte-verified stage artifacts."""
    if not path.exists():
        return False
    receipt = json.loads(path.read_text(encoding='utf8'))
    for name, sha in receipt['outputs'].items():
        if digest_file(Path(name)) != sha:
            raise ValueError('Completed reference artifact changed: ' + name)
    return True


def complete(receipt: Path, files: list[Path], **kwargs) -> None:
    save_json(receipt, {'outputs': {str(p.resolve()): digest_file(p) for p in files}, **kwargs})


def prepare() -> None:
    """Sample counts and map complete source rows before examining functional outcomes."""
    receipt = OUT / 'reference_preparation_complete.json'
    if verify(receipt):
        return
    PROC.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_parquet(ROOT / C['candidate_catalog'])
    candidates = pd.read_parquet(ROOT / 'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
    genes = catalog[['gene_id', 'gene_symbol']].copy()
    genes['gene_id'] = genes.gene_id.astype(str)
    with ZipFile(RAW / 'gene_annotation.zip') as archive:
        frame = pd.read_csv(archive.open('gene_annotation/MAGMA-v108/MAGMA_v108_GENE_10_ZSTAT_for_scDRS.txt'),
                            sep='\t', index_col=0)
    mapping = map_gene_table(frame.index.astype(str).tolist(), genes)
    mapping.to_parquet(PROC / 'gwas_identifier_audit.parquet', index=False)
    rows, selected_rows, counts = [], [], []
    for q in C['queries'][:3]:
        trait = q['traits'][0]
        z = frame[trait].to_numpy(float)
        chosen = select_magma(z, top_genes=C['gwas']['top_genes'])
        table = mapping.copy()
        table['magma_z'] = z
        table['trait'] = trait
        table['hpo_id'] = q['hpo_ids'][0]
        table['query'] = q['name']
        table['source_top1000'] = table.source_row.isin(chosen)
        table['usable_z'] = table.included & np.isfinite(z)
        rows.append(table)
        selected_rows.append(table.loc[table.source_top1000 & table.usable_z].copy())
        counts.append({'query': q['name'], 'trait': trait, 'source_rows': len(table),
                       'finite_z': int(np.isfinite(z).sum()), 'mapped_finite_z': int(table.usable_z.sum()),
                       'selected_before_mapping': len(chosen),
                       'retained_selected': int((table.source_top1000 & table.usable_z).sum()),
                       'mapping_excluded': int((~table.included).sum()),
                       'missing_z': int((~np.isfinite(z)).sum()), 'signed_effects_available': False})
    pd.concat(rows, ignore_index=True).to_parquet(PROC / 'gwas_complete.parquet', index=False)
    selected = pd.concat(selected_rows, ignore_index=True)
    selected.to_parquet(PROC / 'gwas_selected.parquet', index=False)
    pd.DataFrame(counts).to_parquet(PROC / 'gwas_counts.parquet', index=False)
    atlas = ad.read_h5ad(RAW / 'plaque_atlas.h5ad', backed='r')
    if atlas.n_obs != C['atlas']['expected_cells'] or atlas.raw is None:
        raise ValueError('Unexpected atlas size or missing raw counts')
    obs = atlas.obs[['donor_id', 'dataset', 'cell_type', 'tissue', 'sex']].copy()
    for col in obs:
        obs[col] = obs[col].astype(str)
    selection, audit = sample_reference(obs, seed=C['seed'], cap=C['atlas']['maximum_cells_per_donor_celltype'],
                                        heldout=C['atlas']['heldout_study_count'])
    selection.index.name = 'cell_id'
    selection.reset_index().to_parquet(PROC / 'cell_selection_audit.parquet', index=False)
    audit.to_parquet(PROC / 'donor_celltype_counts.parquet', index=False)
    chosen_ix = np.flatnonzero(selection.selected.to_numpy())
    var = atlas.raw.var.copy()
    ensembl, symbols = gene_lookups(candidates)
    decisions = [resolve_published_gene(str(i), str(row['feature_name']), ensembl, symbols)
                 for i, row in var.iterrows()]
    var_audit = pd.DataFrame({'source_ensembl': var.index.astype(str),
                              'source_symbol': var.feature_name.astype(str).to_numpy(),
                              'gene_id': [d[0] for d in decisions], 'mapping_status': [d[1] for d in decisions]})
    duplicates = var_audit.gene_id.notna() & var_audit.gene_id.duplicated(keep=False)
    var_audit.loc[duplicates, 'mapping_status'] = 'duplicate_current_gene_excluded'
    var_audit['included'] = var_audit.gene_id.notna() & ~duplicates
    var_audit.to_parquet(PROC / 'atlas_gene_identifier_audit.parquet', index=False)
    LOGGER.info('reading sparse raw counts for %d sampled cells', len(chosen_ix))
    x = sparse.csr_matrix(atlas.raw.X[chosen_ix, :], dtype=np.float32)
    atlas.file.close()
    if not np.isfinite(x.data).all() or (x.data < 0).any() or not np.allclose(x.data, np.round(x.data)):
        raise ValueError('Atlas raw.X is not finite nonnegative integer counts')
    # Preserve total library counts before excluding unresolved features.
    sampled = selection.iloc[chosen_ix].copy()
    sampled['library_size_all_atlas_genes'] = np.asarray(x.sum(axis=1)).ravel()
    if sampled.library_size_all_atlas_genes.le(0).any():
        raise ValueError('Zero-library cells in sampled reference')
    x = x[:, var_audit.included.to_numpy()].tocsr()
    selected_var = var_audit.loc[var_audit.included, ['gene_id', 'source_symbol', 'source_ensembl']].copy()
    selected_var.set_index('gene_id', inplace=True)
    counts_data = ad.AnnData(x, obs=sampled, var=selected_var)
    counts_data.write_h5ad(PROC / 'sampled_counts.h5ad', compression='gzip')
    sampled.reset_index().to_parquet(PROC / 'sampled_cells.parquet', index=False)
    dev = sampled.reference_role.eq('development').to_numpy()
    norm = sparse.diags(10000 / sampled.library_size_all_atlas_genes.to_numpy(float)) @ x
    norm = norm.tocsr(); norm.data = np.log1p(norm.data)
    detection_rows = []
    for (role, study, donor, celltype), part in sampled.groupby(
            ['reference_role', 'study', 'donor_id', 'cell_type'], sort=True, observed=True):
        pos = sampled.index.get_indexer(part.index)
        rate = np.asarray((x[pos] > 0).mean(axis=0)).ravel()
        detection_rows.append(pd.DataFrame({'reference_role': role, 'study': study, 'donor_id': donor,
                                            'cell_type': celltype, 'n_cells': len(part),
                                            'gene_id': selected_var.index, 'detection_rate': rate}))
    detection = pd.concat(detection_rows, ignore_index=True)
    detection.to_parquet(PROC / 'donor_gene_detection.parquet', index=False)
    context = detection.loc[detection.reference_role.eq('development') &
                            detection.cell_type.isin(C['atlas']['reference_compartments']) &
                            detection.n_cells.ge(C['atlas']['minimum_cells_per_group'])]
    mean_context = context.groupby(['cell_type', 'gene_id'], observed=True).detection_rate.mean()
    if set(mean_context.index.get_level_values('cell_type')) != set(C['atlas']['reference_compartments']):
        raise ValueError('A prespecified context compartment is absent')
    activity = mean_context.unstack('cell_type')[C['atlas']['reference_compartments']].mean(axis=1)
    activity.rename('activity').reset_index().to_parquet(PROC / 'gene_context.parquet', index=False)
    pd.DataFrame({'gene_id': selected_var.index,
                  'development_mean_logexpression': np.asarray(norm[dev].mean(axis=0)).ravel()}
                 ).to_parquet(PROC / 'gene_mean.parquet', index=False)
    roles = sampled.groupby('reference_role', observed=True).agg(cells=('study', 'size'),
        donor_labels=('donor_id', 'nunique'), studies=('study', 'nunique')).reset_index()
    roles.to_parquet(PROC / 'reference_roles.parquet', index=False)
    save_json(OUT / 'reference_audit.json', {'atlas_cells': int(atlas.n_obs), 'sampled_cells': len(sampled),
        'source_genes': len(var_audit), 'mapped_genes': int(var_audit.included.sum()),
        'excluded_genes': int((~var_audit.included).sum()),
        'study_roles': sampled[['study', 'reference_role']].drop_duplicates().to_dict('records'),
        'pooled_or_aliased_donor_labels_possible': True, 'donor_labels_are_not_verified_unique_people': True,
        'known_duplicate_donor_labels_present': False, 'raw_counts_integer_gate': True,
        'gwas_archive_year': 2022, 'latest_gwas_used': False,
        'CRP_GWAS_is_not_hsCRP_assay_calibration': True,
        'reference_annotations_integrated_by_authors_using_all_studies': True,
        'private_data_used': False})
    files = sorted(PROC.glob('*.parquet')) + [PROC / 'sampled_counts.h5ad', OUT / 'reference_audit.json']
    complete(receipt, files)


def score() -> None:
    """Run official scDRS with independently fitted gene statistics per reference role."""
    if version('scdrs') != C['scdrs']['version']:
        raise ValueError('Unexpected scDRS version')
    source = ad.read_h5ad(PROC / 'sampled_counts.h5ad')
    gene_sets = pd.read_parquet(PROC / 'gwas_selected.parquet')
    all_stats, score_files, coverage = [], [], []
    for role in ['development', 'heldout']:
        a = source[source.obs.reference_role.eq(role)].copy()
        original_n = a.n_vars
        sc.pp.filter_genes(a, min_cells=C['atlas']['minimum_cells_per_group'])
        totals = a.obs.library_size_all_atlas_genes.to_numpy(float)
        a.X = (sparse.diags(10000 / totals) @ a.X).tocsr()
        a.X.data = np.log1p(a.X.data)
        cov = pd.get_dummies(a.obs[['donor_id']], drop_first=True, dtype=float)
        cov['log_library'] = np.log1p(totals)
        LOGGER.info('scDRS preprocessing %s: %d cells, %d genes', role, a.n_obs, a.n_vars)
        scdrs.preprocess(a, cov=cov, n_chunk=20)
        for q in C['queries'][:3]:
            dest = PROC / 'scdrs' / role / (q['name'] + '.parquet')
            dest.parent.mkdir(parents=True, exist_ok=True)
            receipt = dest.with_suffix('.receipt.json')
            subset = gene_sets.loc[gene_sets['query'].eq(q['name']) & gene_sets.gene_id.isin(a.var_names)]
            if len(subset) < C['scdrs']['minimum_trait_genes'] or len(subset) >= .2 * a.n_vars:
                raise ValueError('scDRS gene set is too small or too broad')
            coverage.append({'reference_role': role, 'query': q['name'], 'cells': a.n_obs,
                             'genes_input': original_n, 'genes_retained': a.n_vars,
                             'genes_filtered': original_n - a.n_vars,
                             'trait_genes': len(subset), 'source_top_genes': C['gwas']['top_genes']})
            if verify(receipt):
                result = pd.read_parquet(dest).set_index('cell_id')
            else:
                LOGGER.info('scDRS scoring %s %s (%d trait genes)', role, q['name'], len(subset))
                result = scdrs.score_cell(a, subset.gene_id.astype(str).tolist(),
                    gene_weight=subset.magma_z.to_numpy(float), n_ctrl=C['scdrs']['n_ctrl'],
                    weight_opt=C['scdrs']['weight_opt'], return_ctrl_norm_score=True,
                    random_seed=C['seed'], verbose=False)
                if not np.isfinite(result.to_numpy(float)).all():
                    raise ValueError('Nonfinite scDRS result')
                result.index.name = 'cell_id'
                result.reset_index().to_parquet(dest, index=False)
                complete(receipt, [dest])
            controls = [col for col in result if col.startswith('ctrl_norm_score_')]
            if len(controls) != C['scdrs']['n_ctrl']:
                raise ValueError('Missing scDRS matched control scores')
            # Equal donor means within study, then equal study means; cells are not participants.
            joined = a.obs[['study', 'donor_id', 'cell_type']].join(result[['norm_score'] + controls])
            donor_means = joined.groupby(['study', 'donor_id', 'cell_type'], observed=True).mean(numeric_only=True)
            study_means = donor_means.groupby(['study', 'cell_type'], observed=True).mean()
            target = study_means.groupby('cell_type', observed=True).mean()
            donor_dest = dest.with_name(q['name'] + '_donor_scores.parquet')
            donor_means[['norm_score']].reset_index().to_parquet(donor_dest, index=False)
            for celltype, values in target.iterrows():
                stat = float(values.norm_score)
                ctrl = values[controls].to_numpy(float)
                all_stats.append({'reference_role': role, 'query': q['name'], 'cell_type': celltype,
                                  'mean_norm_score': stat, 'matched_control_mean': float(ctrl.mean()),
                                  'excess_vs_matched_controls': stat - float(ctrl.mean()),
                                  'mc_p': float((1 + (ctrl >= stat).sum()) / (len(ctrl) + 1)),
                                  'n_studies': int(study_means.index.get_level_values('cell_type').tolist().count(celltype)),
                                  'reference_only_no_patient_case_control_inference': True})
            score_files += [dest, receipt, donor_dest]
    stats = pd.DataFrame(all_stats)
    stats['q_all_trait_cell_role_tests'] = benjamini_hochberg(stats.mc_p)
    stats.to_parquet(PROC / 'scdrs_celltype_summary.parquet', index=False)
    pd.DataFrame(coverage).to_parquet(PROC / 'scdrs_coverage.parquet', index=False)
    save_json(OUT / 'scdrs_runtime.json', {'versions': {p: version(p) for p in
        ['numpy', 'scipy', 'pandas', 'scdrs', 'scanpy', 'anndata', 'scikit-misc']},
        'scdrs_source_sha256': {str(p.relative_to(ROOT)): digest_file(p)
            for p in (ROOT / '.external_envs/cardio_trait_cells/Lib/site-packages/scdrs').glob('*.py')},
        'controls_per_trait': C['scdrs']['n_ctrl'], 'automatic_celltype_selection': False})
    complete(OUT / 'scdrs_complete.json', score_files + [PROC / 'scdrs_celltype_summary.parquet',
        PROC / 'scdrs_coverage.parquet', OUT / 'scdrs_runtime.json'])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    OUT.mkdir(parents=True, exist_ok=True)
    files = [ROOT / 'configs/cardio_trait_cells.json', ROOT / 'docs/cardio_trait_cells_plan_20261102.md',
             Path(C['draft']), ROOT / C['private_gateway'], ROOT / C['parent_seal']]
    for p in RAW.glob('*'):
        if p.is_file():
            files.append(p)
    inputs = {str(p.resolve()): digest_file(p) for p in files}
    protocol = OUT / 'scientific_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
            raise ValueError('Frozen reference inputs changed')
    else:
        save_json(protocol, {'inputs': inputs, 'config': C,
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'functional_outcomes_used_for_protocol': False})
    with threadpool_limits(limits=2):
        prepare()
        if not verify(OUT / 'scdrs_complete.json'):
            score()


if __name__ == '__main__':
    main()
