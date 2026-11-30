"""Small synthetic checks of leakage boundaries and model-selection rules."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.targeted_prediction import (
    PredictionInputs, fit_probabilities, select_parameter, training_features,
)


def inputs() -> PredictionInputs:
    rng = np.random.default_rng(47)
    expression = pd.DataFrame(rng.normal(4, .3, (48, 8)), columns=[str(i) for i in range(1, 9)])
    membership = pd.DataFrame({'module_key': ['lipid:M001']*6, 'gene_id': [str(i) for i in range(1, 7)]})
    return PredictionInputs(expression, rng.normal(size=(48, 9)), rng.normal(size=(48, 2)), membership)


def test_heldout_values_cannot_change_training_preprocessing() -> None:
    data = inputs()
    train, test = np.arange(32), np.arange(32, 48)
    first, audit = training_features(data, train, test, components=3, seed=5)
    altered_expression = data.expression.copy()
    altered_expression.iloc[test] += 100
    altered_embedding, altered_covariates = data.embedding.copy(), data.covariates.copy()
    altered_embedding[test] *= 1000
    altered_covariates[test] += 999
    changed = replace(data, expression=altered_expression, embedding=altered_embedding, covariates=altered_covariates)
    second, _ = training_features(changed, train, test, components=3, seed=5)
    for name in first:
        np.testing.assert_allclose(first[name][0], second[name][0], atol=0, rtol=0)
        assert not np.allclose(first[name][1], second[name][1])
    assert audit['train_indices'] == train.tolist()
    assert audit['module_count'] == 1


def test_overlap_rejected_and_inner_tie_rule_is_frozen() -> None:
    with pytest.raises(ValueError, match='overlap'):
        training_features(inputs(), np.arange(32), np.arange(31, 48), components=3, seed=5)
    assert select_parameter([.3, .3, .29]) == 0
    with pytest.raises(ValueError):
        select_parameter([.3, np.nan])


def test_classifier_class_contract_and_probability_normalization() -> None:
    rng = np.random.default_rng(18)
    x = rng.normal(size=(40, 4))
    y = np.tile(np.arange(4), 10)
    prob, audit = fit_probabilities(x, y, x[:7], head='L2', parameter=.1, seed=3)
    assert prob.shape == (7, 4)
    np.testing.assert_allclose(prob.sum(axis=1), 1)
    assert audit['converged']
    with pytest.raises(ValueError, match='lacks'):
        fit_probabilities(x[y < 3], y[y < 3], x[:7], head='L2', parameter=.1, seed=3)
