"""Independent checks from archived raw text and frozen candidate inputs."""
from __future__ import annotations

from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
import pandas as pd
from cardio_mechanism_system.io import file_hash, write_json, configure_logger
from run_cardio_candidate_specificity import verify_record


class RawText(HTMLParser):
    """Independent full-text flattening; no production passage parser used."""
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def main() -> None:
    config = json.loads((ROOT/'configs/cardio_hepatic_gapfill.json').read_text(encoding='utf-8'))
    run = config['run_id']
    out = ROOT/'outputs/cardio_hepatic_gapfill'/run
    proc = ROOT/'data/processed/cardio_hepatic_gapfill'/run
    raw = ROOT/'data/raw/cardio_hepatic_gapfill'/run
    seal = out/'completion_manifest.json'
    if seal.exists():
        verify_record(seal)
        verify_record(out/'independent_review.json')
        configure_logger().info('hepatic gapfill independent verification read_only')
        return
    verify_record(out/'analysis_protocol.json')
    verify_record(out/'analysis_complete.json')
    original = pd.read_csv(ROOT/config['candidate_cards'], dtype={'gene_id': str})
    cards = pd.read_parquet(proc/'candidate_cards.parquet')
    facts = pd.read_parquet(proc/'functional_supplement.parquet')
    sources = pd.read_parquet(proc/'source_registry.parquet')
    mapping = pd.read_parquet(proc/'symbol_mapping.parquet')
    counts = json.loads((out/'transformation_counts.json').read_text(encoding='utf-8'))
    pd.testing.assert_frame_equal(original, cards[original.columns])
    assert len(cards) == 141 and cards.gene_id.nunique() == 104
    assert not cards.supplement_full_perturbation_transcriptome.any()
    assert not cards.supplement_complete_mechanism.any()
    assert not facts.used_to_change_graph.any()
    assert not facts.genetic_L2G_direction_inferred.any()
    assert len(facts) == 25 and facts.fact_id.nunique() == 25
    assert sources.doi.str.lower().nunique() == sources.pmcid.nunique() == 3
    catalog = pd.read_parquet(ROOT/config['catalog'])
    official = catalog.set_index('gene_symbol').gene_id.astype(str).to_dict()
    for row in mapping.itertuples(index=False):
        assert str(row.gene_id) == official[row.source_symbol]

    raw_text = {}
    for source in sources.itertuples(index=False):
        path = Path(source.source_path)
        assert file_hash(path) == source.raw_source_sha256
        if path.suffix == '.xml':
            text = ''.join(ET.parse(path).getroot().itertext())
        else:
            parser = RawText()
            parser.feed(path.read_text(encoding='utf-8'))
            text = ''.join(parser.parts)
        raw_text[source.study_id] = ' '.join(text.split())
    facts_by_id = facts.set_index('fact_id')
    for row in facts.itertuples(index=False):
        assert row.source_text in raw_text[row.study_id]
        if pd.notna(row.p_value):
            pattern = r'[pP](?: value)?\s*'+re.escape(row.p_operator)+r'\s*'+re.escape(str(row.p_value))+r'\b'
            assert re.search(pattern, row.source_text), row.fact_id+' p-value not in source'

    # Separate direct regexes check main reported outcomes without using curation expressions.
    pltp = raw_text['PLTP2016']
    uptake = re.search(r'PLTP \(shPLTP\) mRNA with a (\d+) ± (\d+)% increase', pltp)
    assert uptake
    assert facts_by_id.loc['PLTP2016_uptake', 'effect_value'] == float(uptake[1])
    assert facts_by_id.loc['PLTP2016_uptake', 'dispersion'] == float(uptake[2])
    assert facts_by_id.loc['PLTP2016_LDLR_mRNA', 'effect_value'] == float(re.search(r'LDLR mRNA by only (\d+)%', pltp)[1])
    assert facts_by_id.loc['PLTP2016_LDLR_protein', 'effect_value'] == float(re.search(r'1\.8- and ([\d.]+)-fold in GPC3 and PLTP', pltp)[1])
    assert facts_by_id.loc['PLTP2016_PCSK9_EC50', 'author_result'] == 'not_detected'
    assert facts_by_id.loc['PLTP2016_PCSK9_protein_null', 'biological_repeats'] == 2
    assert facts_by_id.loc['LIPG2025_WT_uptake', 'effect_value'] == -16
    assert pd.isna(facts_by_id.loc['LIPG2025_KO_uptake', 'effect_value'])  # approximate, no exact mean
    assert facts_by_id.loc['LIPG2025_KO_rate', 'effect_value'] == 7.6
    assert facts_by_id.loc['LIPG2025_KO_rate', 'reference_value'] == 2.6
    assert facts_by_id.loc['LIPG2025_WT_rate', 'author_result'] == 'not_detected'
    assert facts.loc[facts.study_id.eq('LIPG2025'), 'biological_repeats'].isna().all()
    assert facts.loc[facts.study_id.eq('LIPG2025'), 'publication_status'].eq('preprint').all()
    sort = raw_text['SORT12017']
    assert '19 pairs across six lots' in sort
    for gene, percent in [('SORT1', 11), ('PSRC1', 20)]:
        row = facts_by_id.loc[f'SORT12017_{gene}_edit']
        assert row.effect_value == percent and row.biological_repeats == 6 and row.paired_observations == 19
        assert row.perturbation == 'regulatory_edit'
    for card in cards.itertuples(index=False):
        subset = facts.loc[facts.gene_id.eq(card.gene_id)] if 'lipid' in card.query else facts.iloc[:0]
        assert card.supplement_fact_count == len(subset)
        assert card.supplement_study_count == subset.study_id.nunique()
        assert not card.supplement_supports_all_input_traits or card.query == 'lipid'
    focus = cards.loc[cards.supplement_fact_count.gt(0)]
    assert set(focus.symbol) == {'PLTP', 'LIPG', 'SORT1', 'PSRC1'}
    assert len(focus) == 8 and counts['new_support_distinct_genes'] == 4
    genetics = pd.read_parquet(proc/'focus_genetic_facts.parquet')
    assert genetics.loc[genetics.source_symbol.eq('PLTP'), 'trait'].eq('inflammation').all()
    assert not genetics.loc[genetics.source_symbol.eq('PLTP'), 'matches_lipid_trait'].any()
    assert genetics.loc[genetics.matches_lipid_trait, 'source_symbol'].tolist() == ['SORT1', 'PSRC1']
    inputs = {str(p.resolve()): file_hash(p) for folder in [proc, raw] for p in folder.glob('*') if p.is_file()}
    inputs.update({str(p.resolve()): file_hash(p) for p in [ROOT/config['candidate_cards'], out/'analysis_complete.json']})
    write_json(out/'independent_review.json', {'status': 'passed', 'inputs': inputs,
        'checks': ['raw_source_text_and_explicit_p_values', 'independent_primary_numeric_extraction',
                   'negative_and_unavailable_results_retained', 'canonical_official_gene_identifiers',
                   'six_donors_not_nineteen_people', 'preprint_and_OE_contexts_not_pooled',
                   'all_old_card_fields_unchanged', 'CRP_genetic_support_not_relabelled_LDL',
                   'same_study_deduplication', 'no_full_program_or_complete_mechanism_upgrade'],
        'fact_records': len(facts), 'candidate_cards': len(cards), 'source_studies': len(sources)})
    configure_logger().info('hepatic gapfill independent review passed facts=%s cards=%s', len(facts), len(cards))


if __name__ == '__main__':
    main()
