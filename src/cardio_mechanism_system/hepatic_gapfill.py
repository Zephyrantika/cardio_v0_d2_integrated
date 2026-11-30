"""Traceable targeted literature support, separate from screens and training."""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import pandas as pd

from .bridge_cycle import resolve_symbols


def normalise_text(text: str) -> str:
    """Preserve content and numeric signs while normalising source whitespace."""
    return ' '.join(text.split())


class ArticleHTML(HTMLParser):
    """Collect PMC body paragraphs and captions with source-order locators."""

    VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
            'link', 'meta', 'param', 'source', 'track', 'wbr'}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, str]] = []
        self.capture: dict[str, Any] | None = None
        self.metadata: dict[str, str] = {}
        self.rows: list[dict[str, str]] = []
        self.counts: dict[str, int] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == 'meta' and values.get('name'):
            self.metadata[str(values['name'])] = str(values.get('content', ''))
        if tag in self.VOID:
            return
        self.stack.append((tag, values.get('id') or ''))
        if self.capture is None and any(t == 'main' for t, _ in self.stack) and tag in {'p', 'figcaption', 'table'}:
            self.counts[tag] = self.counts.get(tag, 0) + 1
            locator = values.get('id') or f'html_{tag}_{self.counts[tag]:04d}'
            anchor = next((identity for _, identity in reversed(self.stack) if identity), '')
            self.capture = {'depth': len(self.stack), 'kind': tag, 'passage_id': locator,
                            'anchor': anchor, 'parts': []}

    def handle_endtag(self, tag: str) -> None:
        if tag in self.VOID:
            return
        position = next((i for i in range(len(self.stack)-1, -1, -1) if self.stack[i][0] == tag), None)
        if position is None:
            return
        if self.capture is not None and position < self.capture['depth']:
            row = self.capture
            self.rows.append({'kind': row['kind'], 'passage_id': row['passage_id'],
                              'anchor': row['anchor'], 'text': normalise_text(''.join(row['parts']))})
            self.capture = None
        self.stack = self.stack[:position]

    def handle_data(self, data: str) -> None:
        if self.capture is not None and not any(t in {'script', 'style'} for t, _ in self.stack):
            self.capture['parts'].append(data)


def read_article(path: Path, study: str) -> tuple[dict[str, str], pd.DataFrame]:
    """Read archived JATS or PMC HTML without network access or dependencies."""
    if path.suffix == '.html':
        parser = ArticleHTML()
        parser.feed(path.read_text(encoding='utf-8'))
        metadata = {key: parser.metadata.get('citation_'+key, '') for key in ['title', 'doi', 'pmid']}
        rows = parser.rows
    else:
        root = ET.parse(path).getroot()
        meta = root.find('front/article-meta')
        if meta is None:
            raise ValueError('Missing JATS article metadata')
        title = meta.find('title-group/article-title')
        metadata = {'title': ''.join(title.itertext()) if title is not None else ''}
        for key in ['doi', 'pmid']:
            element = meta.find(f'article-id[@pub-id-type="{key}"]')
            metadata[key] = element.text or '' if element is not None else ''
        rows = []
        body = root.find('body')
        if body is None:
            raise ValueError('Missing JATS body')
        parents = {child: parent for parent in body.iter() for child in parent}
        for i, element in enumerate(body.iter()):
            if element.tag not in {'p', 'caption', 'table'}:
                continue
            ancestor = parents.get(element)
            if element.tag == 'p' and ancestor is not None and ancestor.tag == 'caption':
                continue
            anchor = element.get('id', '')
            cursor = element
            while not anchor and cursor in parents:
                cursor = parents[cursor]
                anchor = cursor.get('id', '')
            rows.append({'kind': 'figcaption' if element.tag == 'caption' else element.tag,
                         'passage_id': element.get('id') or f'jats_{element.tag}_{i:04d}',
                         'anchor': anchor, 'text': normalise_text(''.join(element.itertext()))})
    frame = pd.DataFrame(rows, columns=['kind', 'passage_id', 'anchor', 'text'])
    if not metadata['doi'] or frame.empty or frame.passage_id.duplicated().any():
        raise ValueError('Article is incomplete or passage locators are not unique: '+study)
    frame.insert(0, 'study_id', study)
    return metadata, frame


def extract_facts(specs: list[dict], passages: pd.DataFrame, catalog: pd.DataFrame,
                  sources: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract only explicit source values; fail closed on missing/ambiguous anchors."""
    if len({spec['fact_id'] for spec in specs}) != len(specs):
        raise ValueError('Duplicate curated fact IDs')
    symbols = pd.Series(sorted({spec['symbol'] for spec in specs}), dtype=str)
    mapped = resolve_symbols(symbols, catalog)
    lookup = mapped.set_index('source_symbol')
    records = []
    for spec in specs:
        row = dict(spec)
        match = passages.loc[passages.study_id.eq(row['study_id']) & passages.kind.eq(row.get('source_kind', 'p'))
                             & passages.text.str.contains(row.pop('contains'), regex=False)]
        if len(match) != 1:
            raise ValueError(f'Expected one source passage for {row["fact_id"]}, found {len(match)}')
        source = match.iloc[0]
        identity = lookup.loc[row['symbol']]
        if isinstance(identity, pd.DataFrame):
            raise ValueError('Ambiguous symbol resolution')
        row['gene_id'] = str(identity.get('gene_id', ''))
        row['mapping_status'] = identity.get('mapping_status', identity.get('status', ''))
        if not row['gene_id'].isdigit():
            raise ValueError('Unresolved or ambiguous target: '+row['symbol'])
        row.update({'passage_id': source.passage_id, 'source_anchor': source.anchor,
                    'source_text': source.text, 'source_kind': source.kind})
        for field, pattern in row.pop('extract', {}).items():
            matches = list(re.finditer(pattern, source.text))
            if len(matches) != 1:
                raise ValueError(f'Numeric extraction not unique: {row["fact_id"]} {field}')
            row[field] = float(matches[0].group('value').replace('−', '-'))
        support_rows = []
        for support in row.pop('support', []):
            supporting = passages.loc[passages.study_id.eq(row['study_id'])
                                      & passages.text.str.contains(support, regex=False)]
            if supporting.empty:
                raise ValueError('Missing support for design or replicate interpretation')
            support_rows.extend(supporting[['passage_id', 'anchor', 'text']].to_dict(orient='records'))
        row['design_support_passages'] = json.dumps(support_rows, ensure_ascii=False)
        paper = sources.set_index('study_id').loc[row['study_id']]
        row.update({'pmcid': paper.pmcid, 'pmid': paper.pmid, 'doi': paper.doi,
                    'publication_status': paper.publication_status,
                    'source_url': f'https://pmc.ncbi.nlm.nih.gov/articles/{paper.pmcid}/#{source.anchor}',
                    'raw_source_sha256': paper.raw_source_sha256,
                    'source_role': 'targeted_literature_not_screen_denominator',
                    'new_blind_validation': False, 'used_to_change_graph': False,
                    'causal_mediation_established': False,
                    'genetic_L2G_direction_inferred': False})
        records.append(row)
    facts = pd.DataFrame(records)
    keys = ['study_id', 'symbol', 'perturbation', 'context', 'endpoint', 'condition']
    if facts.duplicated(keys).any():
        raise ValueError('Duplicated biological comparison')
    return facts, mapped


def attach_candidate_support(cards: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """Retain every frozen card and gate; add only trait-compatible support roles."""
    result = cards.copy()
    result['gene_id'] = result.gene_id.astype(str)
    facts = facts.copy()
    facts['gene_id'] = facts.gene_id.astype(str)
    if result.duplicated(['query', 'gene_id']).any():
        raise ValueError('Duplicate candidate cards')
    additions = []
    for row in result.itertuples(index=False):
        eligible = 'lipid' in row.query or row.query == 'combined'
        related = facts.loc[facts.gene_id.eq(row.gene_id)] if eligible else facts.iloc[:0]
        direct = related.loc[related.perturbation.isin(['shRNA_KD', 'LIPG_OE'])
                             & related.endpoint.eq('LDL_uptake')]
        intermediates = related.loc[related.perturbation.eq('shRNA_KD')
                                    & related.endpoint.isin(['LDLR_mRNA', 'LDLR_total_protein'])]
        edits = related.loc[related.perturbation.eq('regulatory_edit')
                           & related.context.eq('primary_human_hepatocytes')]
        positive = related.loc[related.author_result.eq('detected')]
        additions.append({
            'supplement_fact_count': len(related),
            'supplement_supported_traits': 'lipid' if not related.empty else '',
            'supplement_supports_all_input_traits': bool(not related.empty and row.query == 'lipid'),
            'supplement_studies': '|'.join(sorted(set(related.study_id))),
            'supplement_study_count': related.study_id.nunique(),
            'supplement_direct_gene_uptake': not direct.empty,
            'supplement_intermediate_and_uptake_same_study': bool(set(direct.study_id) & set(intermediates.study_id)),
            'supplement_regulatory_edit_expression': not edits.empty,
            'supplement_preprint_support': bool(related.publication_status.eq('preprint').any()),
            'supplement_detected_directions': '|'.join(sorted(set(positive.loc[positive.endpoint.eq('LDL_uptake'), 'direction']))),
            'supplement_full_perturbation_transcriptome': False,
            'supplement_same_sample_program_uptake': False,
            'supplement_causal_mediation': False,
            'supplement_independence_from_old_assays': 'not_established' if not related.empty else 'not_applicable',
            'supplement_status': 'targeted_partial_support' if not related.empty else 'not_covered_by_this_bounded_supplement',
            'supplement_complete_mechanism': False,
        })
    for column in additions[0]:
        result[column] = [row[column] for row in additions]
    return result
