"""Positive-only, study-isolated functional priors and sparse PPI transfer."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from cardio_mechanism_system.context_effect import centered_percentile

METHODS = ("C0_original", "C0_expression_fixed", "functional_lookup", "functional_PPI",
    "C0_lookup_fusion", "C0_functional_fusion", "C0_shuffled_functional_control")


def study_prior(
    training: pd.DataFrame, genes: pd.Series, *, heldout_study: str, allowed_studies: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average conditions within paper before averaging only measured papers.

    The caller must supply only training rows. Test study presence is rejected,
    not silently filtered. Undetected assays never become disease negatives.
    """
    if heldout_study in set(training.study_id) or set(training.study_id) - set(allowed_studies):
        raise ValueError("Heldout or unregistered source in functional training")
    if training.empty or training.duplicated(["assay_id", "gene_id"]).any() or genes.duplicated().any():
        raise ValueError("Empty/duplicate functional training identity")
    if not training.binary_defined.eq(True).all() or not training.gene_id.isin(genes).all():
        raise ValueError("Functional training requires canonical measured binary endpoints")
    if training.detected_increase.isna().any() or training.detected_decrease.isna().any():
        raise ValueError("Missing author endpoint states")
    frame = training.copy()
    frame["training_hit"] = (frame.detected_increase | frame.detected_decrease).astype(bool)
    ledger = frame.groupby(["study_id", "gene_id"], sort=True).agg(
        measured_conditions=("assay_id", "nunique"), detected_conditions=("training_hit", "sum"),
        source_assays=("assay_id", list)).reset_index()
    ledger["within_study_hit_fraction"] = ledger.detected_conditions / ledger.measured_conditions
    summary = ledger.groupby("gene_id", sort=True).agg(
        confidence=("within_study_hit_fraction", "mean"), measured_training_studies=("study_id", "nunique"),
        positive_training_studies=("detected_conditions", lambda x: int((x > 0).sum()))).reset_index()
    result = pd.DataFrame(dict(gene_id=genes.to_numpy())).merge(summary, on="gene_id", how="left", validate="one_to_one")
    result["training_measured"] = result.measured_training_studies.notna()
    result["positive_seed"] = result.confidence.fillna(0).gt(0)
    result["source_value"] = result.confidence.fillna(0)
    result["unmeasured_is_negative"] = False
    ledger["heldout_study"] = heldout_study
    ledger["role"] = "training_functional_prior"
    ledger["confirmed_disease_negative"] = False
    return result, ledger


def ppi_transition(adjacency: csr_matrix) -> csr_matrix:
    """Construct a row-normalized nonnegative sparse PPI operator."""
    matrix = csr_matrix(adjacency, dtype=float, copy=True)
    if matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Invalid PPI adjacency")
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.diagonal().any():
        raise ValueError("Self loops are not part of this frozen PPI contract")
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
    return (diags(inverse) @ matrix).tocsr()


def diffuse_positive_prior(
    transition: csr_matrix, source: np.ndarray, *, continuation: float, tolerance: float, max_iterations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve the positive functional prior fixed point without dense full graphs."""
    value = np.asarray(source, float)
    if (value.ndim != 1 or transition.shape != (len(value), len(value)) or not np.isfinite(value).all()
            or (value < 0).any() or value.sum() <= 0 or not 0 < continuation < 1
            or tolerance <= 0 or max_iterations < 1):
        raise ValueError("Invalid functional propagation input")
    row_sums = np.asarray(transition.sum(axis=1)).ravel()
    if not np.isfinite(transition.data).all() or (transition.data < 0).any() or (row_sums > 1 + 1e-12).any():
        raise ValueError("Functional kernel must be nonnegative substochastic")
    restart = value / value.sum()
    scores = restart.copy()
    for iteration in range(1, max_iterations + 1):
        updated = continuation * (transition @ scores) + (1 - continuation) * restart
        change = float(np.max(np.abs(updated - scores)))
        scores = updated
        if change <= tolerance:
            break
    else:
        raise ValueError("Functional PPI propagation failed to converge")
    residual = float(np.max(np.abs(scores - continuation * (transition @ scores) - (1 - continuation) * restart)))
    return scores, dict(iterations=iteration, converged=True, maximum_change=change,
        residual=residual, continuation=continuation, source_genes=int((value > 0).sum()),
        sparse_operator=True, labels_fitted=False, disease_probabilities=False)


def shuffled_prior(values: np.ndarray, strata: np.ndarray, *, seed: int) -> np.ndarray:
    """Shuffle whole source values, including zeros, within graph/type strata."""
    values, strata = np.asarray(values, float), np.asarray(strata)
    if len(values) != len(strata) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid matched functional source")
    rng = np.random.default_rng(seed)
    output = values.copy()
    for value in sorted(set(strata)):
        indices = np.flatnonzero(strata == value)
        output[indices] = values[rng.permutation(indices)]
    return output


def fuse_percentiles(phenotype: np.ndarray, functional: np.ndarray, *, phenotype_fraction: float) -> np.ndarray:
    """Fuse ranks on the entire frozen catalog, with average exact-score ties."""
    phenotype, functional = np.asarray(phenotype, float), np.asarray(functional, float)
    if phenotype.shape != functional.shape or phenotype.ndim != 1 or not 0 <= phenotype_fraction <= 1:
        raise ValueError("Invalid complete-catalog fusion")
    if not np.isfinite(phenotype).all() or not np.isfinite(functional).all():
        raise ValueError("Fusion cannot silently impute scores")
    left = centered_percentile(pd.Series(phenotype)).to_numpy()
    right = centered_percentile(pd.Series(functional)).to_numpy()
    return phenotype_fraction * left + (1 - phenotype_fraction) * right


def evaluation_scopes(prior: pd.DataFrame, target_genes: pd.Series) -> dict[str, np.ndarray]:
    """Expose direct-label reuse separately; full measured denominator stays primary."""
    if target_genes.duplicated().any() or prior.gene_id.duplicated().any() or not target_genes.isin(prior.gene_id).all():
        raise ValueError("Invalid complete evaluation universe")
    aligned = prior.set_index("gene_id").reindex(target_genes)
    return dict(all_measured=np.ones(len(target_genes), bool),
        no_borrowed_positive=~aligned.positive_seed.to_numpy(bool),
        never_measured_in_training=~aligned.training_measured.to_numpy(bool))
