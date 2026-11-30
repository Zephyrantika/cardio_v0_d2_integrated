"""Synthetic identity, mapping, endpoint isolation and association checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.mechanism_cohorts import (
    align_pesa_expression, benjamini_hochberg, fixed_module_scores,
    link_pesa_modalities, load_cohort_task, map_ensembl_genes,
    paired_tissue_test, partial_spearman, pesa_person_code, validate_subject_splits,
)


def metadata() -> pd.DataFrame:
    return pd.DataFrame({'sample_id': ['GSM1', 'GSM2'],
        'title': ['PESA participant SUAZ_001_v1', 'PESA participant SUAZ_002_v1'],
        'age': ['41', '52'], 'gender': ['Male', 'Female'], 'pesa score': ['No', 'Focal']})


def test_modality_link_uses_person_codes_even_when_rows_reordered() -> None:
    rna = metadata()
    methylation = rna.iloc[::-1].copy()
    methylation['sample_id'] = ['GSM4', 'GSM3']
    links = link_pesa_modalities(rna, methylation)
    assert links.methylation_sample_id.tolist() == ['GSM3', 'GSM4']
    assert not links.methylation_matrix_available.any()


def test_modality_link_rejects_unpaired_people_and_conflicting_characteristics() -> None:
    rna = metadata()
    with pytest.raises(ValueError, match='Unpaired'):
        link_pesa_modalities(rna, rna.iloc[:1])
    changed = rna.copy()
    changed.loc[0, 'age'] = '99'
    with pytest.raises(ValueError, match='conflict'):
        link_pesa_modalities(rna, changed)


def test_person_code_rejects_ambiguous_or_missing_identity() -> None:
    for title in ['no person', 'SUAZ_001_v1 SUAZ_002_v1']:
        with pytest.raises(ValueError):
            pesa_person_code(title)


def test_matrix_columns_are_joined_by_identity_instead_of_position() -> None:
    links = link_pesa_modalities(metadata(), metadata())
    frame = pd.DataFrame({'ens_gene': ['ENSG001'], 'ext_gene': ['G'],
                          'SUAZ_002_v1': [7.0], 'SUAZ_001_v1': [3.0]})
    result = align_pesa_expression(frame, links)
    assert result.GSM1.tolist() == [3.0] and result.GSM2.tolist() == [7.0]
    with pytest.raises(ValueError, match='match'):
        align_pesa_expression(frame.rename(columns={'SUAZ_002_v1': 'SUAZ_003_v1'}), links)


def test_ensembl_mapping_keeps_ambiguity_and_ignores_symbol_rescue() -> None:
    published = pd.DataFrame({'ens_gene': ['ENSG001.2', 'ENSG002', 'ENSG003'],
                              'ext_gene': ['SAME', 'SAME', 'SAME']})
    candidates = pd.DataFrame({'gene_id': ['1', '2', '3'],
        'dbXrefs': ['Ensembl:ENSG001', 'Ensembl:ENSG002', 'Ensembl:ENSG002']})
    out = map_ensembl_genes(published, candidates)
    assert out.gene_id.iloc[0] == '1' and out.gene_id.iloc[1:].isna().all()
    assert out.candidate_gene_ids.iloc[1] == ['2', '3']
    assert not out.symbol_used_to_override_id.any()


def test_tissues_or_visits_from_one_person_cannot_cross_split() -> None:
    d = pd.DataFrame({'cohort_id': ['A', 'A'], 'subject_id': ['p1', 'p1'],
                       'sample_id': ['s1', 's2'], 'split': ['train', 'test']})
    with pytest.raises(ValueError, match='crosses'):
        validate_subject_splits(d)
    d['split'] = 'support'
    validate_subject_splits(d)


def test_module_score_coverage_never_turns_missing_genes_into_zero() -> None:
    expression = pd.DataFrame({'gene_id': ['1', '2', '3'],
                              's1': [1., 3., 5.], 's2': [3., 1., 5.]})
    membership = pd.DataFrame({'branch': ['lipid'] * 4, 'module_id': ['M1'] * 4,
        'gene_id': ['1', '2', '3', '4'], 'passes_graph_and_seed_gate': [True] * 4})
    scores, audit = fixed_module_scores(expression, membership, cohort_id='X',
        allowed_genes={'1', '2', '3', '4'}, minimum_genes=2, minimum_fraction=.5)
    assert scores.score.tolist() == [0., 0.]
    assert audit.used_for_score.tolist() == [True, True, False, False]
    scores, audit = fixed_module_scores(expression, membership, cohort_id='X',
        allowed_genes={'1', '2'}, minimum_genes=2, minimum_fraction=.75)
    assert scores.empty and not audit.module_evaluable.any()


def test_partial_rank_correlation_uses_covariates_and_missingness() -> None:
    c = np.arange(30, dtype=float)
    x = c + np.tile([-.1, .1], 15)
    y = c + np.tile([.1, -.1], 15)
    raw = partial_spearman(x, y, np.empty((30, 0)))
    adjusted = partial_spearman(x, y, c[:, None])
    assert raw['effect'] > .99 and adjusted['effect'] is None
    x[-1] = np.nan
    assert partial_spearman(x, y, np.empty((30, 0)))['n'] == 29


def test_bh_preserves_undefined_tests_and_corrects_full_family() -> None:
    values = pd.Series([.01, .04, .03, np.nan])
    q = benjamini_hochberg(values)
    assert np.allclose(q.iloc[:3], [.03, .04, .04]) and pd.isna(q.iloc[3])


def test_paired_tissue_test_counts_people_and_preserves_pair_differences() -> None:
    samples = pd.DataFrame({'sample_id': ['a1', 'a2', 'b1', 'b2'],
        'subject_id': ['A', 'A', 'B', 'B'],
        'tissue_role': ['plaque', 'adjacent_early_lesion'] * 2})
    scores = pd.DataFrame({'sample_id': ['a2', 'b1', 'b2', 'a1'], 'score': [0., 4., 1., 2.]})
    result, pairs = paired_tissue_test(scores, samples)
    assert result['n'] == 2 and pairs.difference.tolist() == [2., 3.]
    with pytest.raises(ValueError):
        paired_tissue_test(scores.iloc[:3], samples)


def test_task_reader_rejects_endpoint_in_feature_table(tmp_path: Path) -> None:
    (tmp_path / 'analysis').mkdir()
    pd.DataFrame({'sample_id': ['s1'], 'pesa_burden': [3]}).to_parquet(
        tmp_path / 'analysis/pesa_module_scores.parquet', index=False)
    with pytest.raises(ValueError, match='outcome'):
        load_cohort_task(tmp_path, 'PESA')
