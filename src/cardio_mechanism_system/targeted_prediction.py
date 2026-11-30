"""Training-only feature construction and bounded nested development comparison."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cardio_mechanism_system.modular_pilot import module_features_train_only, training_expression_mask


@dataclass(frozen=True)
class PredictionInputs:
    """Aligned samples; endpoint labels deliberately do not belong here."""

    expression: pd.DataFrame
    embedding: np.ndarray
    covariates: np.ndarray
    membership: pd.DataFrame


def training_features(
    data: PredictionInputs, train: np.ndarray, test: np.ndarray, *, components: int, seed: int,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Fit every filter, PCA and scale using only this exact training subset."""
    train, test = np.asarray(train, int), np.asarray(test, int)
    if set(train) & set(test) or len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError('Training and evaluation samples overlap or repeat')
    if components < 1 or components >= len(train):
        raise ValueError('PCA dimension incompatible with training size')
    if len(data.expression) != len(data.embedding) or len(data.expression) != len(data.covariates):
        raise ValueError('Feature sample axes differ')
    mask = training_expression_mask(data.expression, train)
    filtered = data.expression.loc[:, mask]
    epca = PCA(n_components=components, svd_solver='randomized', random_state=seed)
    etrain = epca.fit_transform(filtered.to_numpy()[train])
    etest = epca.transform(filtered.to_numpy()[test])
    bpca = PCA(n_components=components, svd_solver='randomized', random_state=seed)
    btrain = bpca.fit_transform(data.embedding[train])
    btest = bpca.transform(data.embedding[test])
    mtrain, mtest, names, coverage = module_features_train_only(filtered, data.membership, train, test)
    ctr, cte = data.covariates[train], data.covariates[test]
    raw = {
        'age_sex': (ctr, cte),
        'expression32': (np.column_stack([ctr, etrain]), np.column_stack([cte, etest])),
        'bulkformer32': (np.column_stack([ctr, btrain]), np.column_stack([cte, btest])),
        'expression32_modules': (np.column_stack([ctr, etrain, mtrain]), np.column_stack([cte, etest, mtest])),
    }
    arms = {}
    for name, (xtr, xte) in raw.items():
        scaler = StandardScaler().fit(xtr)
        arms[name] = (scaler.transform(xtr), scaler.transform(xte))
    return arms, {'n_train': len(train), 'n_test': len(test), 'genes_input': len(mask),
        'genes_retained': int(mask.sum()), 'genes_excluded': int((~mask).sum()),
        'module_names': names, 'module_count': len(names), 'train_indices': train.tolist(),
        'test_indices': test.tolist(), 'fit_uses_endpoint': False,
        'expression_explained_variance': float(epca.explained_variance_ratio_.sum()),
        'embedding_explained_variance': float(bpca.explained_variance_ratio_.sum()),
        'module_coverage': coverage.to_dict('records')}


def fit_probabilities(
    xtrain: np.ndarray, labels: np.ndarray, xtest: np.ndarray, *, head: str, parameter: float, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Use official estimators and require convergence and valid four-class output."""
    if not np.array_equal(np.unique(labels), np.arange(4)):
        raise ValueError('Training subset lacks a registered endpoint class')
    if head == 'L2':
        model = LogisticRegression(C=parameter, max_iter=5000, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(xtrain, labels)
        probability = model.predict_proba(xtest)
        audit = {'converged': True, 'iterations': int(model.n_iter_.max())}
    elif head == 'ordinal':
        import mord
        from mord import threshold_based
        from types import SimpleNamespace
        solutions = []
        original_optimize = threshold_based.optimize

        def checked_minimize(*args: Any, **kwargs: Any) -> Any:
            result = optimize.minimize(*args, **kwargs)
            solutions.append(result)
            if not result.success:
                raise ValueError('Official ordinal optimizer failed: ' + str(result.message))
            return result

        # Replace this module's handle only; other SciPy callers stay unchanged.
        threshold_based.optimize = SimpleNamespace(minimize=checked_minimize)
        try:
            model = mord.LogisticAT(alpha=parameter, max_iter=10000)
            model.fit(xtrain, labels)
            probability = model.predict_proba(xtest)
        finally:
            threshold_based.optimize = original_optimize
        if len(solutions) != 1 or np.any(np.diff(model.theta_) < -1e-10):
            raise ValueError('Invalid ordered classifier fit')
        audit = {'converged': True, 'iterations': int(solutions[0].nit),
                 'ordered_thresholds': model.theta_.tolist()}
    else:
        raise ValueError('Unregistered head')
    if probability.shape != (len(xtest), 4) or not np.isfinite(probability).all():
        raise ValueError('Invalid prediction shape or values')
    if np.any(probability < -1e-12) or not np.allclose(probability.sum(axis=1), 1, atol=1e-8):
        raise ValueError('Invalid class probabilities')
    return probability, audit


def select_parameter(scores: list[float]) -> int:
    """Use the first, strongest regularization in a predeclared exact tie."""
    if not scores or not np.isfinite(scores).all():
        raise ValueError('Invalid inner selection scores')
    return int(np.argmax(scores))
