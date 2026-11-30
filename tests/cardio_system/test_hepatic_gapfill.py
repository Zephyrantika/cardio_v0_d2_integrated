"""Small fixtures for source fidelity, intervention matching and retained gaps."""
from pathlib import Path

import pandas as pd
import pytest

from cardio_mechanism_system.hepatic_gapfill import (
    ArticleHTML, attach_candidate_support, extract_facts, read_article,
)


def catalog() -> pd.DataFrame:
    return pd.DataFrame({'gene_id': ['1', '2', '3'], 'gene_symbol': ['PLTP', 'LIPG', 'SORT1'],
                         'Synonyms': ['OLD|AMB', 'AMB', '-']})


def sources() -> pd.DataFrame:
    return pd.DataFrame([{'study_id': 'S', 'pmcid': 'PMC1', 'pmid': '7', 'doi': '10.x/one',
                          'publication_status': 'preprint', 'raw_source_sha256': 'abc'}])


def fact(symbol: str = 'PLTP', **kwargs) -> dict:
    return dict({'study_id': 'S', 'symbol': symbol, 'perturbation': 'shRNA_KD',
                 'context': 'HepG2_LDLR_intact', 'endpoint': 'LDL_uptake', 'condition': 'basal',
                 'author_result': 'detected', 'direction': 'increase', 'gene_id': '1',
                 'publication_status': 'preprint'}, **kwargs)


def test_html_preserves_signed_numbers_ignores_navigation_and_nested_caption_paragraph() -> None:
    parser = ArticleHTML()
    parser.feed('<html><head><meta name="citation_doi" content="10.x/one"></head>'
                '<p>navigation</p><main><section id="results"><p id="P1">change '
                '<i>−16%</i> and <sup>2</sup> genes</p><figure id="F1"><figcaption>'
                '<p>Three independent experiments.</p></figcaption></figure></section></main></html>')
    assert parser.metadata['citation_doi'] == '10.x/one'
    assert len(parser.rows) == 2
    assert parser.rows[0]['text'] == 'change −16% and 2 genes'
    assert parser.rows[0]['anchor'] == 'P1'
    assert parser.rows[1]['kind'] == 'figcaption'
    assert parser.rows[1]['anchor'] == 'F1'


def test_jats_reads_metadata_and_caption_without_duplicate_paragraph(tmp_path: Path) -> None:
    path = tmp_path/'study.xml'
    path.write_text('<article><front><article-meta><title-group><article-title>Trial</article-title>'
                    '</title-group><article-id pub-id-type="doi">10.x/one</article-id>'
                    '<article-id pub-id-type="pmid">7</article-id></article-meta></front><body>'
                    '<sec id="S1"><p id="P1">No change p=0.98.</p><fig id="F1"><caption>'
                    '<p>Unknown n, 10000 events.</p></caption></fig></sec></body></article>', encoding='utf-8')
    metadata, passages = read_article(path, 'S')
    assert metadata['doi'] == '10.x/one'
    assert len(passages) == 2
    assert passages.iloc[1].anchor == 'F1'


def test_numeric_extraction_keeps_negative_direction_and_mapping_audit() -> None:
    passages = pd.DataFrame([{'study_id': 'S', 'passage_id': 'P1', 'anchor': 'P1', 'kind': 'p',
                             'text': 'control change −16% with 10000 flow events, n unknown.'}])
    spec = fact('LIPG', fact_id='f', contains='control change', direction='decrease',
                extract={'effect_value': r'change (?P<value>−\d+)%'}, biological_repeats=None)
    facts, mapping = extract_facts([spec], passages, catalog(), sources())
    assert facts.iloc[0].effect_value == -16
    assert facts.iloc[0].gene_id == '2'
    assert pd.isna(facts.iloc[0].biological_repeats)
    assert not facts.iloc[0].causal_mediation_established
    assert mapping.iloc[0].mapping_status == 'official_symbol'


def test_ambiguous_symbol_cannot_create_gene_evidence() -> None:
    p = pd.DataFrame([{'study_id': 'S', 'passage_id': 'P1', 'anchor': 'P1', 'kind': 'p', 'text': 'value 2'}])
    with pytest.raises(ValueError, match='Unresolved'):
        extract_facts([fact('AMB', fact_id='f', contains='value')], p, catalog(), sources())


def test_changed_or_nonunique_source_passage_fails_closed() -> None:
    p = pd.DataFrame([{'study_id': 'S', 'passage_id': 'P1', 'anchor': 'P1', 'kind': 'p', 'text': 'value 2'}])
    with pytest.raises(ValueError, match='Expected one'):
        extract_facts([fact(fact_id='f', contains='value 3')], p, catalog(), sources())
    with pytest.raises(ValueError, match='Expected one'):
        extract_facts([fact(fact_id='f', contains='value')], pd.concat([p, p]), catalog(), sources())


def test_source_number_missing_or_ambiguous_is_not_imputed() -> None:
    p = pd.DataFrame([{'study_id': 'S', 'passage_id': 'P1', 'anchor': 'P1', 'kind': 'p', 'text': 'value 2 and value 3'}])
    with pytest.raises(ValueError, match='Numeric extraction'):
        extract_facts([fact(fact_id='f', contains='value', extract={'effect_value': r'value (?P<value>\d+)'})],
                      p, catalog(), sources())


def test_study_deduplication_program_gaps_and_trait_matching() -> None:
    cards = pd.DataFrame({'gene_id': ['1', '1', '1', '3'],
                          'query': ['lipid', 'lipid_inflammation', 'urate', 'lipid'],
                          'original_module_phenotype_gate': [False]*4,
                          'complete_mechanism_evidence': [False]*4,
                          'matched_genetic_max_l2g': [None, .87, None, .99]})
    facts = pd.DataFrame([
        fact(), fact(endpoint='LDLR_total_protein'), fact(endpoint='LDLR_mRNA'),
        fact('SORT1', gene_id='3', perturbation='regulatory_edit', endpoint='regulatory_edit_mRNA',
             context='primary_human_hepatocytes'),
    ])
    result = attach_candidate_support(cards, facts)
    assert len(result) == len(cards)
    assert result.iloc[0].supplement_study_count == 1
    assert result.iloc[0].supplement_intermediate_and_uptake_same_study
    assert result.iloc[0].supplement_supports_all_input_traits
    assert not result.iloc[1].supplement_supports_all_input_traits
    assert result.iloc[2].supplement_fact_count == 0
    assert result.iloc[3].supplement_regulatory_edit_expression
    assert not result.iloc[3].supplement_direct_gene_uptake
    assert not result.supplement_full_perturbation_transcriptome.any()
    assert not result.supplement_complete_mechanism.any()
    assert not result.complete_mechanism_evidence.any()
    pd.testing.assert_frame_equal(cards.assign(gene_id=cards.gene_id.astype(str)), result[cards.columns])


def test_OE_context_directions_are_not_inverted_or_pooled() -> None:
    cards = pd.DataFrame({'gene_id': ['2'], 'query': ['lipid']})
    facts = pd.DataFrame([
        fact('LIPG', gene_id='2', perturbation='LIPG_OE', direction='decrease'),
        fact('LIPG', gene_id='2', perturbation='LIPG_OE', direction='increase', context='HepG2_LDLR_KO'),
    ])
    result = attach_candidate_support(cards, facts)
    assert result.iloc[0].supplement_detected_directions == 'decrease|increase'
    assert result.iloc[0].supplement_study_count == 1
    assert not result.iloc[0].supplement_same_sample_program_uptake
    assert not result.iloc[0].supplement_causal_mediation


def test_secretion_or_reporter_RNA_cannot_be_counted_as_LDL_uptake_or_program() -> None:
    cards = pd.DataFrame({'gene_id': ['3'], 'query': ['lipid']})
    facts = pd.DataFrame([fact('SORT1', gene_id='3', endpoint='VLDL_secretion'),
                          fact('SORT1', gene_id='3', endpoint='reporter_RNA')])
    result = attach_candidate_support(cards, facts)
    assert not result.iloc[0].supplement_direct_gene_uptake
    assert not result.iloc[0].supplement_full_perturbation_transcriptome


def test_different_studies_do_not_prove_parallel_intermediate_chain() -> None:
    cards = pd.DataFrame({'gene_id': ['1'], 'query': ['lipid']})
    facts = pd.DataFrame([fact(), fact(study_id='other', endpoint='LDLR_total_protein')])
    result = attach_candidate_support(cards, facts)
    assert result.iloc[0].supplement_study_count == 2
    assert not result.iloc[0].supplement_intermediate_and_uptake_same_study
