"""Synthetic tests for assay identity, probe ambiguity and culture-well inference."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.perturbation_transcriptome import (
    aggregate_expression, attach_transcriptome, gene_effects, map_probes, sample_design,
    summarize_programs,
)


def catalog():
    return pd.DataFrame({'gene_id': ['1', '2'], 'gene_symbol': ['AAA', 'BBB'],
        'Synonyms': ['OLD|SHARED', 'SHARED'], 'dbXrefs': ['HGNC:HGNC:10', 'HGNC:HGNC:20']})


def platform(descriptions, categories=None):
    return pd.DataFrame({'probe_id': ['p'+str(i) for i in range(len(descriptions))],
        'category': categories or ['main']*len(descriptions), 'transcript_assignment': descriptions})


def ref(symbol):
    return f'NM_1 // RefSeq // Homo sapiens test ({symbol}), mRNA.'


def test_mapping_rejects_multigene_and_unresolved_claims():
    source = platform([ref('AAA'), ref('AAA')+' /// '+ref('BBB'),
        ref('AAA')+' /// '+ref('UNKNOWN'), ref('OLD'), ref('SHARED'), 'control'])
    audit, claims = map_probes(source, catalog())
    assert audit.mapping_status.tolist() == ['mapped_unique_gene', 'ambiguous_multiple_genes',
        'unresolved_claim', 'mapped_unique_gene', 'unresolved_claim', 'no_explicit_gene_claim']
    assert audit.loc[3, 'gene_id'] == '1'
    assert claims.gene_id.isna().sum() == 2


def test_hgnc_conflicts_and_nonmain_are_preserved():
    audit, _ = map_probes(platform([ref('AAA')+' [Source:HGNC Symbol;Acc:HGNC:20]',
        '[Source:HGNC Symbol;Acc:HGNC:10]', ref('AAA')], ['main', 'main', 'control']), catalog())
    assert audit.mapping_status.tolist() == ['ambiguous_multiple_genes', 'mapped_unique_gene', 'control_or_nonmain']


def test_arbitrary_parentheses_are_not_gene_symbols():
    audit, _ = map_probes(platform(['BC001 // GenBank // mRNA (AAA), complete cds.']), catalog())
    assert audit.mapping_status.tolist() == ['no_explicit_gene_claim']


def test_aggregation_averages_log2_without_second_log():
    audit, _ = map_probes(platform([ref('AAA'), ref('AAA'), ref('BBB')]), catalog())
    matrix = pd.DataFrame({'c': [4., 8., 3.], 't': [8., 12., 4.]}, index=['p0', 'p1', 'p2'])
    expression, result = aggregate_expression(matrix, audit)
    assert expression.loc['1', 'c'] == 6
    assert expression.loc['1', 't'] == 10
    assert result.used_for_gene_expression.all()


def test_unknown_matrix_probe_requires_explicit_audit():
    audit, _ = map_probes(platform([ref('AAA')]), catalog())
    with pytest.raises(ValueError, match='absent'):
        aggregate_expression(pd.DataFrame({'s': [1.]}, index=['not_in_platform']), audit)


def design():
    return pd.DataFrame({'sample_id': ['c1', 'c2', 'c3', 't1', 't2', 't3'],
        'role': ['control']*3+['gene_KO']*3, 'target': ['Native']*3+['AAA']*3,
        'primary_analysis': [True]*6})


def test_program_excludes_target_and_uses_wells_not_member_p_values():
    expression = pd.DataFrame([[0, 0, 0, 100, 100, 100], [3, 4, 5, 5, 6, 7]],
        index=['1', '2'], columns=design().sample_id)
    membership = pd.DataFrame({'pathway_id': ['P', 'P'], 'gene_id': ['1', '2']})
    pathways = pd.DataFrame({'pathway_id': ['P'], 'pathway_name': ['program']})
    targets = pd.DataFrame({'source_symbol': ['AAA'], 'gene_id': ['1']})
    responses, members, scores, stability = summarize_programs(expression, design(), membership, pathways,
        targets, minimum_members=1)
    assert responses.iloc[0].delta_log2 == 2
    assert members.gene_id.tolist() == ['2']
    assert len(scores) == 6 and len(stability) == 9
    assert stability.delta_log2.min() == 1 and stability.delta_log2.max() == 3
    assert responses.same_direction_all_9.all()
    assert responses.statistically_significant.isna().all()
    assert not responses.independent_replication.any()


def test_program_low_coverage_is_missing_not_negative():
    expression = pd.DataFrame([[1]*6], index=['2'], columns=design().sample_id)
    membership = pd.DataFrame({'pathway_id': ['P']*4, 'gene_id': ['1', '2', '3', '4']})
    responses, members, _, stability = summarize_programs(expression, design(), membership,
        pd.DataFrame({'pathway_id': ['P'], 'pathway_name': ['program']}),
        pd.DataFrame({'source_symbol': ['AAA'], 'gene_id': ['1']}), minimum_members=1, minimum_coverage=.5)
    assert not responses.evaluable.any()
    assert responses.delta_log2.isna().all()
    assert len(members) == 3 and len(stability) == 0


def test_all_gene_effects_retained_and_scale_preserved():
    expression = pd.DataFrame([[2, 2, 2, 3, 3, 3], [3]*6], index=['1', '2'], columns=design().sample_id)
    effects = gene_effects(expression, design(), ['AAA'])
    assert effects.gene_id.tolist() == ['1', '2']
    assert effects.delta_log2.tolist() == [1, 0]
    assert effects.ratio_RMA_geometric_means.tolist() == [2, 1]


def test_response_feature_is_not_direct_perturbation_coverage():
    cards = pd.DataFrame({'gene_id': ['1', '2', '3'], 'symbol': ['AAA', 'BBB', 'CCC'],
        'validated_mechanism': [False]*3, 'rank': [2, 3, 4]})
    expression = pd.DataFrame({'s': [1, 2]}, index=['1', '2'])
    responses = pd.DataFrame({'target': ['AAA'], 'evaluable': [True]})
    result = attach_transcriptome(cards, design(), expression, responses,
        pd.DataFrame({'source_symbol': ['AAA'], 'gene_id': ['1']}))
    pd.testing.assert_frame_equal(cards, result[cards.columns])
    assert result.transcriptome_GSE221582_direct_target.tolist() == [True, False, False]
    assert result.transcriptome_GSE221582_response_gene_measured.tolist() == [True, True, False]
    assert not result.transcriptome_complete_mechanism.any()


def test_sample_design_recognizes_auxiliary_and_mismatched_treatment():
    ids = [f's{i}' for i in range(15)]
    groups = ['Native', 'CYP51', 'DHCR24', 'SC5D', 'HSD17B7']
    titles = [f'{g}{"_KO" if g != "Native" else ""}_rep{r}' for g in groups for r in [1, 2, 3]]
    treatments = [f'treatment: {"Control" if g == "Native" else g+" KO"}' for g in groups for _ in range(3)]
    metadata = {'!Sample_geo_accession': [ids], '!Sample_title': [titles],
        '!Sample_characteristics_ch1': [treatments], '!Sample_organism_ch1': [['Homo sapiens']*15],
        '!Sample_platform_id': [['GPL23159']*15], '!Sample_treatment_protocol_ch1': [['30 µg/ml cholesterol 48h']*15]}
    matrix = pd.DataFrame(np.zeros((1, 15)), columns=ids)
    result = sample_design(metadata, matrix)
    assert result.primary_analysis.sum() == 12
    assert result.loc[result.target.eq('CYP51A1')].shape[0] == 3
    treatments[3] = 'treatment: DHCR24 KO'
    with pytest.raises(ValueError, match='mismatch'):
        sample_design(metadata, matrix)
