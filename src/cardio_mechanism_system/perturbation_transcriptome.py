"""Audited complete microarray matrices as external perturbation evidence."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
from io import StringIO
import itertools
from pathlib import Path
import re

import numpy as np
import pandas as pd

from cardio_mechanism_system.bridge_cycle import resolve_symbols


def read_series(path: Path) -> tuple[dict[str, list[list[str]]], pd.DataFrame]:
    """Retain repeated metadata fields and read the already log2 RMA matrix."""
    text = gzip.open(path, 'rt', encoding='utf-8').read()
    metadata: dict[str, list[list[str]]] = defaultdict(list)
    for line in text.splitlines():
        if line.startswith('!') and '\t' in line:
            values = next(csv.reader([line], delimiter='\t'))
            metadata[values[0]].append(values[1:])
    body = text.split('!series_matrix_table_begin\n')[1].split('!series_matrix_table_end')[0]
    matrix = pd.read_csv(StringIO(body), sep='\t', index_col=0).astype(float)
    matrix.index = matrix.index.astype(str)
    if matrix.index.duplicated().any() or matrix.columns.duplicated().any():
        raise ValueError('Nonunique probe/sample identifiers')
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('Nonfinite expression: audit source before proceeding')
    return dict(metadata), matrix


def read_platform(path: Path) -> pd.DataFrame:
    """Rename duplicate vendor SPOT_ID fields by their documented position."""
    text = gzip.open(path, 'rt', encoding='utf-8').read()
    body = text.split('!platform_table_begin\n')[1].split('!platform_table_end')[0]
    rows = list(csv.reader(StringIO(body), delimiter='\t'))
    if rows[0] != ['ID', 'probeset_id', 'seqname', 'strand', 'start', 'stop',
                   'total_probes', 'category', 'SPOT_ID', 'SPOT_ID']:
        raise ValueError('Unexpected GPL23159 annotation schema')
    if any(len(x) != 10 for x in rows[1:]):
        raise ValueError('Malformed platform row')
    return pd.DataFrame(rows[1:], columns=['probe_id', 'probeset_id', 'chromosome', 'strand',
        'start', 'stop', 'total_probes', 'category', 'biotype_annotation', 'transcript_assignment'])


def map_probes(platform: pd.DataFrame, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require every extracted RefSeq/HGNC claim to resolve to the same gene."""
    if platform.probe_id.duplicated().any():
        raise ValueError('Duplicate platform probe')
    hgnc: dict[str, set[str]] = defaultdict(set)
    for row in catalog.itertuples(index=False):
        for token in re.findall(r'(?:^|\|)HGNC:(HGNC:\d+)(?:\||$)', str(row.dbXrefs)):
            hgnc[token].add(str(row.gene_id))
    extracted = []
    for row in platform.itertuples(index=False):
        tokens = set()
        for segment in row.transcript_assignment.split(' /// '):
            parts = segment.split(' // ')
            if len(parts) >= 3 and parts[1] == 'RefSeq':
                tokens.update(('symbol', value) for value in
                    re.findall(r'\(([A-Za-z0-9_.-]+)\),', parts[2]))
        tokens.update(('hgnc', 'HGNC:'+value) for value in
            re.findall(r'Acc:HGNC:(\d+)', row.transcript_assignment))
        extracted.extend({'probe_id': row.probe_id, 'identifier_type': kind, 'source_identifier': token}
                         for kind, token in sorted(tokens))
    claims = pd.DataFrame(extracted, columns=['probe_id', 'identifier_type', 'source_identifier'])
    syms = claims.loc[claims.identifier_type.eq('symbol'), 'source_identifier'].drop_duplicates()
    mapped = (resolve_symbols(syms.reset_index(drop=True), catalog).set_index('source_symbol')
              if len(syms) else pd.DataFrame(columns=['gene_id', 'mapping_status']))
    records = []
    for row in claims.itertuples(index=False):
        if row.identifier_type == 'symbol':
            found = mapped.loc[row.source_identifier]
            gene, status = found.gene_id, found.mapping_status
        else:
            matches = hgnc.get(row.source_identifier, set())
            gene = next(iter(matches)) if len(matches) == 1 else None
            status = 'hgnc_accession' if len(matches) == 1 else 'ambiguous' if matches else 'unresolved'
        records.append(dict(probe_id=row.probe_id, identifier_type=row.identifier_type,
                            source_identifier=row.source_identifier, gene_id=gene, mapping_status=status))
    claims = pd.DataFrame(records, columns=[*claims.columns, 'gene_id', 'mapping_status'])
    groups = {key: group for key, group in claims.groupby('probe_id', sort=False)}
    audit = []
    for row in platform.itertuples(index=False):
        group = groups.get(row.probe_id)
        ids = sorted(set(group.gene_id.dropna())) if group is not None else []
        unresolved = int(group.gene_id.isna().sum()) if group is not None else 0
        status = ('control_or_nonmain' if row.category != 'main' else
                  'no_explicit_gene_claim' if group is None else
                  'ambiguous_multiple_genes' if len(ids) > 1 else
                  'unresolved_claim' if unresolved or not ids else 'mapped_unique_gene')
        audit.append({'probe_id': row.probe_id, 'category': row.category,
                      'claim_count': len(group) if group is not None else 0,
                      'resolved_gene_ids': '|'.join(ids), 'unresolved_claims': unresolved,
                      'mapping_status': status,
                      'gene_id': ids[0] if status == 'mapped_unique_gene' else None})
    return pd.DataFrame(audit), claims


def aggregate_expression(matrix: pd.DataFrame, audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean accepted log2 probes; preserve every probe exclusion in the audit."""
    result = audit.copy()
    result['present_in_matrix'] = result.probe_id.isin(matrix.index)
    missing = matrix.index.difference(result.probe_id)
    if len(missing):
        raise ValueError('Expression probes absent from archived platform: '+str(list(missing[:5])))
    result['used_for_gene_expression'] = result.mapping_status.eq('mapped_unique_gene') & result.present_in_matrix
    usable = result.loc[result.used_for_gene_expression, ['probe_id', 'gene_id']]
    expression = matrix.loc[usable.probe_id].copy()
    expression.index = usable.gene_id.to_numpy()
    expression = expression.groupby(level=0, sort=True).mean()
    expression.index.name = 'gene_id'
    return expression, result


def sample_design(metadata: dict, matrix: pd.DataFrame) -> pd.DataFrame:
    """Separate three wells from independent edited clones and donor repeats."""
    ids = metadata['!Sample_geo_accession'][0]
    if ids != matrix.columns.tolist() or len(ids) != len(set(ids)):
        raise ValueError('Sample columns differ from metadata')
    if set(metadata['!Sample_organism_ch1'][0]) != {'Homo sapiens'}:
        raise ValueError('Unexpected species')
    if set(metadata['!Sample_platform_id'][0]) != {'GPL23159'}:
        raise ValueError('Unexpected platform')
    titles = metadata['!Sample_title'][0]
    treatments = next(values for values in metadata['!Sample_characteristics_ch1']
                      if all(value.startswith('treatment: ') for value in values))
    protocols = metadata['!Sample_treatment_protocol_ch1'][0]
    rows = []
    for sample, title, treatment, protocol in zip(ids, titles, treatments, protocols, strict=True):
        title = title.replace(' ', '')
        match = re.fullmatch(r'(Native|CYP51_KO|DHCR24_KO|SC5D_KO|HSD17B7_KO)_rep([123])', title)
        if not match or '30 µg/ml' not in protocol or '48h' not in protocol:
            raise ValueError('Unexpected title or culture condition')
        original = match[1].replace('_KO', '')
        expected = 'Control' if original == 'Native' else original+' KO'
        if treatment.removeprefix('treatment: ') != expected:
            raise ValueError('Treatment/title mismatch')
        target = {'CYP51': 'CYP51A1'}.get(original, original)
        rows.append({'sample_id': sample, 'original_title': metadata['!Sample_title'][0][ids.index(sample)],
                     'original_target': original, 'target': target, 'well_repeat': int(match[2]),
                     'role': 'control' if target == 'Native' else 'gene_KO',
                     'primary_analysis': target != 'HSD17B7', 'cell_line': 'HepG2',
                     'repeat_unit': 'culture_well_not_independent_clone_or_donor',
                     'condition': '10pct_LDP_plus_30ug_ml_cholesterol_48h',
                     'platform': 'GPL23159', 'measurement': 'whole_transcriptome_microarray',
                     'scale': 'author_RMA_log2', 'original_treatment_protocol': protocol})
    result = pd.DataFrame(rows)
    if result.duplicated(['target', 'well_repeat']).any() or any(
            sorted(group.well_repeat) != [1, 2, 3] for _, group in result.groupby('target')):
        raise ValueError('Incomplete or duplicate well repeats')
    return result


def gene_effects(expression: pd.DataFrame, samples: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """All measured gene changes, with no significance or DEG-only filtering."""
    control = expression[samples.loc[samples.role.eq('control'), 'sample_id']]
    pieces = []
    for target in targets:
        group = expression[samples.loc[samples.target.eq(target), 'sample_id']]
        delta = group.mean(axis=1)-control.mean(axis=1)
        pieces.append(pd.DataFrame({'gene_id': expression.index, 'perturbed_target': target,
            'KO_mean_log2': group.mean(axis=1).to_numpy(), 'control_mean_log2': control.mean(axis=1).to_numpy(),
            'KO_SD_wells': group.std(axis=1, ddof=1).to_numpy(),
            'control_SD_wells': control.std(axis=1, ddof=1).to_numpy(),
            'delta_log2': delta.to_numpy(), 'ratio_RMA_geometric_means': np.exp2(delta.to_numpy()),
            'inference': 'descriptive_culture_wells_only'}))
    return pd.concat(pieces, ignore_index=True)


def summarize_programs(expression: pd.DataFrame, samples: pd.DataFrame, membership: pd.DataFrame,
                       pathways: pd.DataFrame, targets: pd.DataFrame, *, minimum_members: int = 5,
                       minimum_coverage: float = .5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fixed equal-gene scores and all nine two-well sensitivity comparisons."""
    if membership.duplicated(['pathway_id', 'gene_id']).any() or expression.index.duplicated().any():
        raise ValueError('Nonunique program/gene identity')
    control_ids = samples.loc[samples.role.eq('control'), 'sample_id'].tolist()
    records, members, scores, stability = [], [], [], []
    for target in targets.itertuples(index=False):
        group_ids = samples.loc[samples.target.eq(target.source_symbol), 'sample_id'].tolist()
        if len(group_ids) != 3 or len(control_ids) != 3:
            raise ValueError('Program design requires three wells per group')
        for program in pathways.itertuples(index=False):
            requested = set(membership.loc[membership.pathway_id.eq(program.pathway_id), 'gene_id'].astype(str))-{str(target.gene_id)}
            present = sorted(requested & set(expression.index))
            coverage = len(present)/len(requested) if requested else 0.
            usable = len(present) >= minimum_members and coverage >= minimum_coverage
            delta, lower, upper, same = np.nan, np.nan, np.nan, False
            if present:
                values = expression.loc[present, control_ids+group_ids].mean(axis=0)
                for sample_id, score in values.items():
                    scores.append({'target': target.source_symbol, 'pathway_id': program.pathway_id,
                        'sample_id': sample_id, 'role': 'control' if sample_id in control_ids else 'gene_KO',
                        'mean_RMA_log2': float(score), 'target_excluded': True, 'program_evaluable': usable})
                if usable:
                    delta = float(values[group_ids].mean()-values[control_ids].mean())
                    sensitivities = []
                    for dropped_KO, dropped_control in itertools.product(group_ids, control_ids):
                        value = float(values[[x for x in group_ids if x != dropped_KO]].mean()-
                                      values[[x for x in control_ids if x != dropped_control]].mean())
                        sensitivities.append(value)
                        stability.append({'target': target.source_symbol, 'pathway_id': program.pathway_id,
                            'dropped_KO_sample': dropped_KO, 'dropped_control_sample': dropped_control,
                            'delta_log2': value, 'independent_replication': False})
                    lower, upper = min(sensitivities), max(sensitivities)
                    same = bool(delta != 0 and all(np.sign(x) == np.sign(delta) for x in sensitivities))
            for gene_id in sorted(requested):
                members.append({'target': target.source_symbol, 'pathway_id': program.pathway_id,
                    'gene_id': gene_id, 'measured_unique_gene': gene_id in present,
                    'delta_log2': float(expression.loc[gene_id, group_ids].mean()-
                                        expression.loc[gene_id, control_ids].mean()) if gene_id in present else np.nan})
            records.append({'target': target.source_symbol, 'target_gene_id': str(target.gene_id),
                'pathway_id': program.pathway_id, 'pathway_name': program.pathway_name,
                'target_excluded': True, 'requested_genes': len(requested), 'measured_genes': len(present),
                'coverage': coverage, 'evaluable': usable,
                'status': 'descriptive_only' if usable else 'insufficient_unique_gene_coverage',
                'delta_log2': delta, 'drop_one_each_min': lower, 'drop_one_each_max': upper,
                'same_direction_all_9': same, 'independent_replication': False,
                'statistically_significant': None})
    return pd.DataFrame(records), pd.DataFrame(members), pd.DataFrame(scores), pd.DataFrame(stability)


def attach_transcriptome(cards: pd.DataFrame, samples: pd.DataFrame,
                         expression: pd.DataFrame, responses: pd.DataFrame,
                         targets: pd.DataFrame) -> pd.DataFrame:
    """Append coverage without treating a measured response gene as a KO target."""
    result = cards.copy()
    primary = samples.loc[samples.primary_analysis & samples.role.eq('gene_KO'), 'target'].unique()
    mapping = targets.set_index('source_symbol').gene_id.astype(str).to_dict()
    ids = {mapping[x] for x in primary}
    result['transcriptome_GSE221582_response_gene_measured'] = result.gene_id.astype(str).isin(expression.index)
    result['transcriptome_GSE221582_direct_target'] = result.gene_id.astype(str).isin(ids)
    result['transcriptome_new_assayed_complete_matrix'] = result.transcriptome_GSE221582_direct_target
    result['transcriptome_measurement'] = np.where(result.transcriptome_GSE221582_direct_target,
        'whole_transcriptome_microarray_not_RNAseq', 'no_new_direct_perturbation_matrix')
    evaluable = responses.loc[responses.evaluable].groupby('target').size().to_dict()
    result['transcriptome_evaluable_fixed_programs'] = [evaluable.get(str(s), 0) if covered else 0
        for s, covered in zip(result.symbol, result.transcriptome_GSE221582_direct_target, strict=True)]
    result['transcriptome_same_sample_LDL_uptake'] = False
    result['transcriptome_complete_mechanism'] = False
    result['transcriptome_evidence_role'] = 'external_retrospective_context_support_no_training_or_rank_tuning'
    return result
