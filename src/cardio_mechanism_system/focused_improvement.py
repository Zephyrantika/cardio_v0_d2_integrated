"""Train-only feature selection and bounded expression-context graph weighting."""
from __future__ import annotations

from typing import Any
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, triu
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from cardio_mechanism_system.modular_pilot import training_expression_mask


def focused_features(expression: pd.DataFrame, covariates: np.ndarray, train: np.ndarray,
                     test: np.ndarray, *, seed: int, components: int = 32,
                     gene_count: int = 500) -> tuple[dict, dict, pd.DataFrame]:
    """Select variable genes without labels; fit PCA and scaling on train only."""
    if set(train) & set(test) or len(np.unique(train)) != len(train):
        raise ValueError('Overlapping or duplicated training indices')
    if expression.columns.duplicated().any() or len(expression) != len(covariates):
        raise ValueError('Expression/covariate axes invalid')
    mask = training_expression_mask(expression, train)
    variance = expression.to_numpy(float)[train].var(axis=0)
    eligible = np.flatnonzero(mask)
    order = [int(i) for i in sorted(eligible, key=lambda i: (-variance[i], str(expression.columns[i])))[:gene_count]]
    if len(order) < gene_count or int(mask.sum()) < components:
        raise ValueError('Too few training-measurable genes')
    pca = PCA(n_components=components, svd_solver='randomized', random_state=seed)
    ptrain = pca.fit_transform(expression.to_numpy(float)[train][:, mask])
    ptest = pca.transform(expression.to_numpy(float)[test][:, mask])
    raw = {'age_sex': (covariates[train], covariates[test]),
        'pca32': (np.column_stack([covariates[train], ptrain]), np.column_stack([covariates[test], ptest])),
        'genes500': (np.column_stack([covariates[train], expression.to_numpy(float)[train][:, order]]),
                     np.column_stack([covariates[test], expression.to_numpy(float)[test][:, order]]))}
    scalers = {name: StandardScaler().fit(a) for name, (a, b) in raw.items()}
    features = {name: (scalers[name].transform(a), scalers[name].transform(b)) for name, (a, b) in raw.items()}
    audit = pd.DataFrame({'gene_id': expression.columns.astype(str), 'training_measurable': mask,
        'training_variance': variance, 'selected_for_elasticnet': np.isin(np.arange(len(mask)), order)})
    audit['exclusion_reason'] = np.where(~mask, 'below_train_expression_or_variance',
                                        np.where(audit.selected_for_elasticnet, '', 'outside_train_top500_variance'))
    fitted = {'pca': pca, 'scalers': scalers, 'expression_mask': mask, 'gene_indices': order,
        'gene_ids': expression.columns[order].tolist(), 'train_indices': train.tolist(),
        'test_indices': test.tolist(), 'input_genes': len(mask), 'retained_genes': int(mask.sum()),
        'fit_uses_outcomes': False}
    return features, fitted, audit


def fit_focused(xtrain: np.ndarray, labels: np.ndarray, xtest: np.ndarray, *,
                C: float, balanced: bool, elasticnet: bool, seed: int) -> tuple[np.ndarray, Any, dict]:
    """Use class weights computed within this fitting subset, with strict convergence."""
    if not np.array_equal(np.unique(labels), np.arange(4)):
        raise ValueError('Training lacks one of four classes')
    model = LogisticRegression(C=C, solver='saga' if elasticnet else 'lbfgs',
        l1_ratio=.5 if elasticnet else 0., max_iter=10000 if elasticnet else 5000,
        tol=1e-4, class_weight='balanced' if balanced else None, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(xtrain, labels)
    probability = model.predict_proba(xtest)
    if probability.shape != (len(xtest), 4) or not np.isfinite(probability).all() or not np.allclose(probability.sum(1), 1):
        raise ValueError('Invalid four-class probabilities')
    counts = np.bincount(labels, minlength=4)
    return probability, model, {'converged': True, 'iterations': int(model.n_iter_.max()),
        'train_class_counts': counts.tolist(),
        'class_weights': (len(labels) / (4 * counts)).tolist() if balanced else [1.] * 4,
        'nonzero_features': int(np.any(abs(model.coef_) > 1e-10, axis=0).sum())}


def expression_context(ppi: csr_matrix, nodes: pd.DataFrame, expression: pd.DataFrame,
                       covariates: np.ndarray, train: np.ndarray) -> tuple[csr_matrix, pd.DataFrame, dict]:
    """Reweight existing PPI edges using train-only residual expression correlation."""
    if len(train) < 10 or not np.isfinite(covariates[train]).all():
        raise ValueError('Invalid expression-context training subset')
    mask = training_expression_mask(expression, train)
    values = expression.to_numpy(float)[train][:, mask]
    design = np.column_stack([np.ones(len(train)), covariates[train]])
    residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    norm = np.linalg.norm(residual, axis=0)
    valid = norm > 1e-10
    residual = residual[:, valid] / norm[valid]
    genes = expression.columns[mask][valid].astype(str)
    lookup = {g: i for i, g in enumerate(genes)}
    # Gene IDs are string NCBI identifiers throughout; HPO/pathway endpoints
    # cannot accidentally participate in the correlation matrix.
    node_ids = nodes.set_index('node_index').reindex(range(len(nodes))).node_id.astype(str).to_numpy()
    upper = triu(ppi, k=1).tocoo()
    left = np.array([lookup.get(node_ids[i], -1) for i in upper.row])
    right = np.array([lookup.get(node_ids[i], -1) for i in upper.col])
    measured = (left >= 0) & (right >= 0)
    correlation = np.full(len(upper.data), np.nan)
    chosen = np.flatnonzero(measured)
    for start in range(0, len(chosen), 10000):
        ix = chosen[start:start + 10000]
        correlation[ix] = np.einsum('ij,ij->j', residual[:, left[ix]], residual[:, right[ix]])
    correlation[measured] = np.clip(correlation[measured], -1., 1.)
    factor = 1 + np.nan_to_num(abs(correlation), nan=0.)
    weighted = csr_matrix((upper.data * factor, (upper.row, upper.col)), shape=ppi.shape)
    weighted = (weighted + weighted.T).tocsr()
    if (weighted.astype(bool) != ppi.astype(bool)).nnz:
        raise ValueError('Expression weighting unexpectedly changed graph topology')
    audit = pd.DataFrame({'gene_u': node_ids[upper.row], 'gene_v': node_ids[upper.col],
        'original_weight': upper.data, 'training_residual_r': correlation, 'factor': factor,
        'eligible_measured_pair': measured, 'reason': np.where(measured, '', 'one_or_both_genes_unmeasurable_in_train')})
    summary = {'training_people': len(train), 'input_expression_genes': expression.shape[1],
        'training_measurable_genes': int(mask.sum()), 'residual_variable_genes': len(genes),
        'unique_input_PPI_edges': len(audit), 'weighted_edges': int(measured.sum()),
        'unmeasured_edges_preserved': int((~measured).sum()), 'new_edges': 0,
        'design_rank': int(np.linalg.matrix_rank(design)), 'outcomes_used': False}
    return weighted, audit, summary
