"""Synthetic checks of pretrained feature identity and training isolation."""
import io
import pickle

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.genept_pilot import (
    load_numeric_embeddings, map_embeddings, fit_fixed_genept_models,
)


def test_numeric_pickle_rejects_arbitrary_globals():
    with pytest.raises(pickle.UnpicklingError):
        load_numeric_embeddings(io.BytesIO(pickle.dumps({'x': set})))


def test_numeric_vectors_roundtrip_and_nonfinite_rejected():
    original = {'A': np.arange(1, 5, dtype=np.float64)}
    loaded = load_numeric_embeddings(io.BytesIO(pickle.dumps(original)))
    assert np.array_equal(loaded['A'], original['A'])
    with pytest.raises(ValueError):
        load_numeric_embeddings(io.BytesIO(pickle.dumps({'A': np.array([np.nan, 2.])})))


def test_mapping_ambiguity_duplicates_and_uncovered_not_imputed():
    candidates = pd.DataFrame({'gene_id': ['1', '2', '3', '4'],
                               'gene_symbol': ['A', 'B', 'C', 'D'], 'Synonyms': ['OLD|X', 'X', '-', '-']})
    vectors = {s: np.array([1., 2., 3.]) for s in ['A', 'OLD', 'B', 'X', 'Z']}
    audit, matrix, qc = map_embeddings(vectors, candidates)
    assert qc['gene_order'] == ['2']
    assert qc['covered_candidates'] == 1 and qc['uncovered_candidates'] == 3
    assert len(audit) == 5 and matrix.shape == (1, 3)
    assert int(audit.exclusion_reason.eq('duplicate_canonical_gene_all_excluded').sum()) == 2
    assert 'ambiguous_symbol' in audit.exclusion_reason.tolist()
    assert np.isclose(np.linalg.norm(matrix[0]), 1.)


def toy():
    rng = np.random.default_rng(42)
    genes = list(map(str, range(1, 31)))
    embeddings = rng.normal(size=(30, 6))
    baseline = pd.DataFrame({'gene_id': genes, **{n: rng.uniform(size=30) for n in ['hiphive', 'pops_cad2022', 'lipid_mechanism']}})
    training = pd.DataFrame({'gene_id': genes[:20] + ['900'], 'neg|fdr': [.001]*5 + [.9]*15 + [.001]})
    return genes, embeddings, baseline, training


def test_official_precedence_restores_gene_without_selecting_alias_vector():
    candidates = pd.DataFrame({'gene_id': ['1', '2', '3'], 'gene_symbol': ['A', 'B', 'C'],
                               'Synonyms': ['OLD', 'OTHER|MORE', 'X']})
    vectors = {'A': np.array([1., 0.]), 'OLD': np.array([0., 1.]),
               'OTHER': np.array([1., 1.]), 'MORE': np.array([1., -1.]), 'X': np.array([0., 1.])}
    audit, matrix, qc = map_embeddings(vectors, candidates, canonical_precedence=True)
    assert qc['gene_order'] == ['1', '3']
    assert np.array_equal(matrix[0], vectors['A'])
    assert qc['restored_unique_official_genes'] == 1
    assert audit.loc[audit.source_symbol.eq('OLD'), 'exclusion_reason'].iloc[0] == 'alias_shadowed_by_unique_official_symbol'
    assert not audit.loc[audit.source_symbol.isin(['OTHER', 'MORE', 'OLD']), 'used_embedding_source'].any()


def test_fit_does_not_use_outside_training_genes_and_is_deterministic():
    genes, embeddings, baseline, training = toy()
    a, audit, params, receipt = fit_fixed_genept_models(genes, embeddings, baseline, training, components=3)
    changed = embeddings.copy(); changed[20:] *= 1000
    b, _, other, again = fit_fixed_genept_models(genes, changed, baseline, training, components=3)
    assert receipt['pca_fit_gene_ids'] == genes[:20]
    assert receipt['uncovered_training_positives'] == 1
    assert audit.loc[audit.gene_id.eq('900'), 'used_for_training'].tolist() == [False]
    for name in params:
        assert np.array_equal(params[name], other[name]), name
    for name in a:
        first = a[name].set_index('gene_id').reindex(genes[:20]).score
        second = b[name].set_index('gene_id').reindex(genes[:20]).score
        assert np.allclose(first, second)
    c, _, repeated, _ = fit_fixed_genept_models(genes, embeddings, baseline, training, components=3)
    assert np.array_equal(params['genept_only_coef'], repeated['genept_only_coef'])
    assert a['genept_only'].equals(c['genept_only'])
