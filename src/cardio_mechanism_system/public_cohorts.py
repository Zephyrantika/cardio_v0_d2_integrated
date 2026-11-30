"""Parse public cohort metadata without inventing paired clinical measurements."""
from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_geo_metadata(text: str, accession: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve every sample characteristic and join only by public GSM keys."""
    rows = [r for r in csv.reader(io.StringIO(text), delimiter='\t') if r]
    identifiers = [r[1:] for r in rows if r[0] == '!Sample_geo_accession']
    if len(identifiers) != 1 or len(set(identifiers[0])) != len(identifiers[0]):
        raise ValueError('Missing or duplicate GEO sample identifiers')
    ids = identifiers[0]
    audit = []
    data: dict[str, list[str]] = {'sample_id':ids, 'series_id':[accession]*len(ids)}
    for ordinal, row in enumerate(rows):
        if row[0] in {'!Sample_title','!Sample_source_name_ch1','!Sample_source_name_ch2'}:
            if len(row)-1 != len(ids): raise ValueError('GEO sample header width mismatch')
            data[row[0].removeprefix('!Sample_')] = row[1:]
        if row[0] not in {'!Sample_characteristics_ch1','!Sample_characteristics_ch2'}: continue
        if len(row)-1 != len(ids): raise ValueError('GEO characteristic width mismatch')
        keys = []
        for sample, cell in zip(ids,row[1:]):
            if ':' not in cell: raise ValueError('Malformed GEO characteristic')
            field, value = cell.split(':',1); field=field.strip().lower();value=value.strip()
            keys.append(field)
            audit.append({'series_id':accession,'sample_id':sample,'source_header_ordinal':ordinal,
                          'channel':row[0].rsplit('_',1)[1], 'field':field,'value_original':value})
        if len(set(keys)) != 1: raise ValueError('Conflicting GEO characteristic field')
        key=keys[0]
        if key in data: key=row[0].rsplit('_',1)[1]+'__'+key
        if key in data: raise ValueError('Repeated GEO characteristic in same channel')
        data[key] = [c.split(':',1)[1].strip() for c in row[1:]]
    return pd.DataFrame(data), pd.DataFrame(audit)


def read_nhanes_mortality(path: Path, cycle: str) -> pd.DataFrame:
    """Use fixed positions from CDC's May 2022 official NHANES R program."""
    columns = ['SEQN','ELIGSTAT','MORTSTAT','UCOD_LEADING','DIABETES','HYPERTEN','PERMTH_INT','PERMTH_EXM']
    specs = [(0,6),(14,15),(15,16),(16,19),(19,20),(20,21),(42,45),(45,48)]
    frame = pd.read_fwf(path, colspecs=specs, names=columns, na_values=['','.'], dtype='Int64')
    if frame.SEQN.isna().any() or frame.SEQN.duplicated().any(): raise ValueError('Mortality subject keys invalid')
    if not frame.ELIGSTAT.isin([1,2,3]).all(): raise ValueError('Mortality eligibility code invalid')
    eligible = frame.ELIGSTAT.eq(1)
    if not frame.loc[eligible,'MORTSTAT'].isin([0,1]).all(): raise ValueError('Eligible mortality status missing')
    if frame.loc[~eligible,'MORTSTAT'].notna().any(): raise ValueError('Ineligible subject has mortality label')
    frame['cycle'] = cycle
    frame['participant_id'] = cycle+':'+frame.SEQN.astype('string')
    frame['followup_end'] = '2019-12-31'
    frame['public_followup_time_or_cause_may_be_perturbed'] = True
    frame['outcome_role'] = 'registered_outcome_not_predictor_not_mechanism_ground_truth'
    return frame


def map_geo_probes(annotation: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Accept only a single published Gene ID present in the frozen catalogue."""
    if annotation.ID.duplicated().any(): raise ValueError('Duplicate platform probe')
    current = set(candidates.gene_id.astype(str))
    out = annotation[['ID','Gene ID','Gene symbol']].rename(columns={'ID':'probe_id','Gene ID':'published_gene_ids','Gene symbol':'published_symbols'}).copy()
    genes, statuses = [], []
    for value in out.published_gene_ids.fillna('').astype(str):
        tokens = [t.strip() for t in value.split('///') if t.strip()]
        if len(tokens) != 1 or not tokens[0].isdigit():
            genes.append(None);statuses.append('missing_or_multiple_published_Gene_ID')
        elif tokens[0] not in current:
            genes.append(None);statuses.append('published_Gene_ID_outside_current_catalogue')
        else:
            genes.append(tokens[0]);statuses.append('single_published_current_Gene_ID')
    out['gene_id'] = pd.Series(genes, dtype='string')
    out['mapping_status'] = statuses
    out['eligible_gene_mapping'] = out.gene_id.notna()
    out['symbol_used_to_override_published_id'] = False
    return out


def read_geo_expression(path: Path, expected_samples: list[str]) -> pd.DataFrame:
    """Read the public author-normalized matrix without a new normalization."""
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('!series_matrix_table_begin'): break
        else: raise ValueError('Missing GEO expression table')
        frame = pd.read_csv(stream, sep='\t', comment='!', dtype={'ID_REF':'string'}, float_precision='round_trip')
    if list(frame.columns[1:]) != expected_samples: raise ValueError('Expression and metadata sample order differs')
    frame = frame.rename(columns={'ID_REF':'probe_id'})
    if frame.probe_id.duplicated().any(): raise ValueError('Duplicate matrix probe')
    values = frame.iloc[:,1:].to_numpy(float)
    if np.isinf(values).any(): raise ValueError('Nonfinite expression matrix')
    return frame
