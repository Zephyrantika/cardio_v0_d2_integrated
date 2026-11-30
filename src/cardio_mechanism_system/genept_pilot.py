"""Audited fixed pretrained gene features and training-only low-dimensional fit."""
from __future__ import annotations

import pickle
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
from numpy._core.multiarray import _reconstruct
from numpy._core.numeric import _frombuffer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cardio_mechanism_system.translation_validation import map_functional_table
from cardio_mechanism_system.ranking import rank_scores


class NumericUnpickler(pickle.Unpickler):
    """Allow only numpy numeric array constructors from the checksummed source."""

    def find_class(self, module: str, name: str) -> Any:
        allowed = {
            ('numpy.core.multiarray', '_reconstruct'): _reconstruct,
            ('numpy._core.multiarray', '_reconstruct'): _reconstruct,
            ('numpy', 'ndarray'): np.ndarray,
            ('numpy', 'dtype'): np.dtype,
            ('numpy.core.numeric', '_frombuffer'): _frombuffer,
            ('numpy._core.numeric', '_frombuffer'): _frombuffer,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError('Non-numeric pickle global rejected')
        return allowed[(module, name)]


def load_numeric_embeddings(stream: BinaryIO) -> dict[str, np.ndarray]:
    """Read author vectors without permitting arbitrary pickle classes."""
    obj = NumericUnpickler(stream).load()
    if not isinstance(obj, dict) or not obj:
        raise ValueError('Expected nonempty symbol-to-vector dictionary')
    dims: set[int] = set()
    result: dict[str, np.ndarray] = {}
    for key, value in obj.items():
        if not isinstance(key, str) or not isinstance(value, (np.ndarray, list)):
            raise ValueError('Unexpected source embedding schema')
        vector = np.asarray(value)
        if vector.dtype.kind not in 'fi' or vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError('Source vectors must be finite numeric one-dimensional arrays')
        if np.linalg.norm(vector) == 0:
            raise ValueError('Source vectors cannot have zero norm')
        dims.add(len(vector))
        result[key] = vector.astype(np.float32)
    if len(dims) != 1:
        raise ValueError('Inconsistent embedding dimensions')
    return result


def map_embeddings(
    vectors: dict[str, np.ndarray], candidates: pd.DataFrame,
    *, canonical_precedence: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Reuse conflict-aware symbol mapping; preserve every excluded source row."""
    symbols = list(vectors)
    frame = pd.DataFrame({'source_row': np.arange(len(symbols)), 'source_symbol': symbols,
                          'numeric_valid': True})
    audit, selected, qc = map_functional_table(frame, candidates, symbol='source_symbol')
    if canonical_precedence:
        # The GenePT dictionary includes official symbols AND their aliases.
        # Select by identifier authority, never by vector contents or outcomes.
        official = audit.mapping_status.eq('official_symbol') & audit.gene_id.notna()
        if audit.loc[official, 'gene_id'].duplicated().any():
            raise ValueError('Multiple current official symbols for one candidate')
        shadowed = audit.gene_id.isin(set(audit.loc[official, 'gene_id'])) & ~official
        restored = official & audit.exclusion_reason.ne('')
        audit.loc[shadowed, 'exclusion_reason'] = 'alias_shadowed_by_unique_official_symbol'
        audit.loc[official, 'exclusion_reason'] = ''
        audit['eligible_assay'] = audit.exclusion_reason.eq('')
        selected = audit.loc[audit.eligible_assay].copy()
        qc.update(measured_rows=len(selected), excluded_rows=len(audit)-len(selected),
                  restored_unique_official_genes=int(restored.sum()),
                  shadowed_alias_rows=int(shadowed.sum()),
                  reason_counts={str(k): int(v) for k, v in audit.loc[~audit.eligible_assay, 'exclusion_reason'].value_counts().items()},
                  canonical_precedence=True)
    selected = selected.sort_values('gene_id', key=lambda s: s.astype('int64')).reset_index(drop=True)
    matrix = np.stack([vectors[s] for s in selected.source_symbol])
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    audit['matrix_row'] = audit.gene_id.map(dict(zip(selected.gene_id, range(len(selected)))))
    audit['used_embedding_source'] = audit.eligible_assay
    qc.update(candidate_genes=len(candidates), covered_candidates=len(selected),
              uncovered_candidates=len(candidates)-len(selected), dimensions=int(matrix.shape[1]),
              gene_order=selected.gene_id.tolist())
    return audit, matrix.astype(np.float32), qc


def fit_fixed_genept_models(
    genes: list[str], embeddings: np.ndarray, baseline: pd.DataFrame,
    training: pd.DataFrame, *, components: int = 32, seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Fit transformations and three classifiers only on covered legacy outcomes.

    New study tables cannot be supplied to this function. Uncovered genes get no
    invented vector or score. Non-hits refer only to assayed detection status.
    """
    names = ['hiphive', 'pops_cad2022', 'lipid_mechanism']
    if len(set(genes)) != len(genes) or len(embeddings) != len(genes):
        raise ValueError('One embedding per unique candidate required')
    if training.gene_id.duplicated().any() or baseline.gene_id.duplicated().any():
        raise ValueError('Unique training and baseline IDs required')
    if not np.isfinite(embeddings).all():
        raise ValueError('Nonfinite embedding')
    index = pd.DataFrame({'gene_id': genes, 'matrix_row': range(len(genes))})
    covered = index.merge(baseline[['gene_id', *names]], on='gene_id', how='left', validate='one_to_one')
    if not np.isfinite(covered[names].to_numpy(float)).all():
        raise ValueError('Every covered candidate requires frozen baseline features')
    audit = training[['gene_id', 'neg|fdr']].merge(index, on='gene_id', how='left', validate='one_to_one')
    audit['used_for_training'] = audit.matrix_row.notna()
    audit['exclusion_reason'] = np.where(audit.used_for_training, '', 'no_unique_mapped_embedding')
    selected = audit.loc[audit.used_for_training].copy()
    labels = pd.to_numeric(selected['neg|fdr'], errors='coerce')
    if not labels.between(0, 1).all():
        raise ValueError('Invalid author FDR in legacy training')
    positions = selected.matrix_row.to_numpy(int)
    y = labels.lt(.05).astype(int).to_numpy()
    if len(np.unique(y)) != 2 or not 1 <= components < min(len(positions), embeddings.shape[1]):
        raise ValueError('Need both classes and sufficient training rows for fixed PCA')
    pca = PCA(n_components=components, whiten=True, svd_solver='randomized', random_state=seed)
    pca.fit(embeddings[positions])
    transformed = pca.transform(embeddings)
    scaler = StandardScaler().fit(covered[names].to_numpy(float)[positions])
    ranks = scaler.transform(covered[names].to_numpy(float))
    features = {'ranks_same_coverage': ranks, 'genept_only': transformed,
                'ranks_plus_genept': np.column_stack([ranks, transformed])}
    parameters = {'pca_components': pca.components_, 'pca_mean': pca.mean_,
                  'pca_variance': pca.explained_variance_, 'rank_scaler_mean': scaler.mean_,
                  'rank_scaler_scale': scaler.scale_, 'gene_ids': np.asarray(genes)}
    rankings: dict[str, pd.DataFrame] = {}
    fits = {}
    for method, values in features.items():
        model = LogisticRegression(C=1., class_weight='balanced', solver='lbfgs', max_iter=3000, random_state=seed)
        model.fit(values[positions], y)
        if int(model.n_iter_[0]) >= 3000:
            raise ValueError('Fixed classifier did not converge')
        rankings[method] = rank_scores(genes, model.decision_function(values))
        parameters[method+'_coef'] = model.coef_
        parameters[method+'_intercept'] = model.intercept_
        fits[method] = {'features': int(values.shape[1]), 'iterations': int(model.n_iter_[0])}
    receipt = {'input_training_genes': len(training), 'covered_training_genes': len(selected),
               'excluded_training_genes': len(audit)-len(selected), 'training_positives': int(y.sum()),
               'uncovered_training_positives': int(pd.to_numeric(audit.loc[~audit.used_for_training, 'neg|fdr']).lt(.05).sum()),
               'pca_fit_gene_ids': selected.gene_id.tolist(), 'pca_variance_fraction': float(pca.explained_variance_ratio_.sum()),
               'evaluation_outcomes_used': False, 'hyperparameter_search': False, 'seed': seed,
               'classifier_fits': fits, 'clinical_probability': False,
               'query_scope': 'fixed_frozen_research_case;not_general_new_patient_inference'}
    return rankings, audit, parameters, receipt
