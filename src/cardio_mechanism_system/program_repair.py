"""Frozen expression programs as an auditable, optional mechanism selector."""
from __future__ import annotations

from collections.abc import Iterator
import hashlib
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def member_signature(genes: list[str]) -> str:
    """Identify repeated gene sets independently of query or program name."""
    return hashlib.sha256('|'.join(sorted(set(map(str, genes)), key=int)).encode()).hexdigest()


def program_components(weights: pd.DataFrame, nodes: pd.DataFrame, molecular: csr_matrix,
                       scores: np.ndarray, *, minimum: int = 5, maximum: int = 150
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use actual gene-gene edges only, auditing all excluded program members.

    Programs and top genes are frozen in development cells. Edge weights may
    change in sensitivity analyses, but coexpression never creates PPI edges.
    """
    required = {'program_id', 'gene_id', 'weight'}
    if not required <= set(weights) or weights.duplicated(['program_id', 'gene_id']).any():
        raise ValueError('Invalid or repeated program member')
    if minimum < 2 or maximum < minimum or molecular.shape != (len(nodes), len(nodes)):
        raise ValueError('Invalid component contract')
    values = np.asarray(scores, float)
    if values.shape != (len(nodes),) or not np.isfinite(values).all():
        raise ValueError('Invalid node potential')
    gi = nodes.loc[nodes.node_type.eq('gene')].set_index('node_id').node_index
    accepted, audit = [], []
    for program, group in weights.groupby('program_id', sort=True):
        if (not np.isfinite(group.weight).all() or group.weight.le(0).any() or
                not np.isclose(group.weight.sum(), 1)):
            raise ValueError('Program weights must be positive and L1 normalized')
        # Avoid converting the entire 65k Arrow index for every 100-gene program.
        valid = group.gene_id.astype(str).map(gi).notna()
        for gene in group.loc[~valid, 'gene_id'].astype(str):
            audit.append({'program_id': program, 'gene_id': gene, 'component_size': 0,
                          'included': False, 'reason': 'outside_graph'})
        genes = sorted(group.loc[valid, 'gene_id'].astype(str), key=int)
        if not genes:
            continue
        ix = gi.loc[genes].to_numpy(int)
        graph = molecular[ix][:, ix].tocsr()
        graph.eliminate_zeros()
        _, labels = connected_components(graph, directed=False)
        for label in sorted(set(labels)):
            subset = np.flatnonzero(labels == label)
            members = [genes[i] for i in subset]
            included = minimum <= len(members) <= maximum
            reason = 'included' if included else 'below_minimum_component_size' if len(members) < minimum else 'above_maximum_component_size'
            audit.extend({'program_id': program, 'gene_id': gene, 'component_size': len(members),
                          'included': included, 'reason': reason} for gene in members)
            if included:
                indices = ix[subset].tolist()
                accepted.append({'module_id': program + ':C' + str(label), 'program_id': program,
                    'gene_ids': members, 'node_indices': indices, 'pathway_ids': [],
                    'gene_count': len(members), 'signal_mass': float(values[indices].sum()),
                    'uniform_occupancy_ratio': None, 'module_signature': member_signature(members)})
    columns = ['module_id', 'program_id', 'gene_ids', 'node_indices', 'pathway_ids', 'gene_count',
               'signal_mass', 'uniform_occupancy_ratio', 'module_signature']
    return pd.DataFrame(accepted, columns=columns), pd.DataFrame(audit, columns=[
        'program_id', 'gene_id', 'component_size', 'included', 'reason'])


def program_gene_scores(weights: pd.DataFrame, potentials: pd.Series) -> pd.DataFrame:
    """Project original potentials through frozen L1 program weights.

    Absent program support is explicitly zero support; original potential is
    retained separately and is never converted to a disease-negative label.
    """
    if not potentials.index.is_unique or not np.isfinite(potentials).all():
        raise ValueError('Invalid original gene potential')
    w = weights.copy()
    if w.duplicated(['program_id', 'gene_id']).any() or not set(w.gene_id) <= set(potentials.index):
        raise ValueError('Duplicate or unrecognized program gene')
    if w.weight.le(0).any() or not np.isfinite(w.weight).all():
        raise ValueError('Invalid positive program weights')
    if not np.allclose(w.groupby('program_id').weight.sum(), 1):
        raise ValueError('Program weights not L1 normalized')
    w['weighted_potential'] = w.weight * w.gene_id.map(potentials)
    activity = w.groupby('program_id').weighted_potential.sum()
    w['support'] = w.weight * w.program_id.map(activity)
    support = w.groupby('gene_id').support.sum()
    mean = w.groupby('program_id').gene_id.apply(lambda s: float(potentials.loc[s].mean()))
    # A simple reference uses equal within-program gene weights at both steps.
    w['mean_support'] = w.program_id.map(mean) / w.program_id.map(w.groupby('program_id').size())
    mean_support = w.groupby('gene_id').mean_support.sum()
    return pd.DataFrame({'gene_id': potentials.index, 'M0_Leiden': potentials.to_numpy(),
        'M1_program_connected': support.reindex(potentials.index).fillna(0).to_numpy(),
        'program_mean_reference': mean_support.reindex(potentials.index).fillna(0).to_numpy(),
        'program_supported': potentials.index.isin(support.index)})


def source_workbook(path: Path) -> Iterator[tuple[str, int, dict[str, str]]]:
    """Read cached author workbook cells with no optional Excel dependency."""
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read('xl/workbook.xml'))
        rels = {r.attrib['Id']: r.attrib['Target'] for r in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            with archive.open('xl/sharedStrings.xml') as stream:
                for _, element in ET.iterparse(stream, events=['end']):
                    if element.tag.endswith('}si'):
                        strings.append(''.join(t.text or '' for t in element.findall('.//m:t', ns)))
                        element.clear()
        for sheet in root.findall('m:sheets/m:sheet', ns):
            rid = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            target = rels[rid].lstrip('/')
            member = target if target.startswith('xl/') else 'xl/' + target
            if '..' in member.split('/'):
                raise ValueError('Unsafe worksheet target')
            with archive.open(member) as stream:
                for _, element in ET.iterparse(stream, events=['end']):
                    if not element.tag.endswith('}row'):
                        continue
                    row: dict[str, str] = {}
                    for cell in element.findall('m:c', ns):
                        cached = cell.find('m:v', ns)
                        if cell.find('m:f', ns) is not None and cached is None:
                            raise ValueError('Author workbook has an uncached formula')
                        value = cached.text if cached is not None else ''.join(t.text or '' for t in cell.findall('.//m:t', ns))
                        value = value or ''
                        row[cell.attrib['r']] = strings[int(value)] if value and cell.attrib.get('t') == 's' else value
                    yield sheet.attrib['name'], int(element.attrib['r']), row
                    element.clear()


def score_fixed_members(expression: pd.DataFrame, membership: pd.DataFrame, *,
                        train_samples: list[str] | None = None, minimum: int = 5,
                        fraction: float = .5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed unweighted module means with train-only scale when specified."""
    x = expression.set_index('gene_id')
    if not x.index.is_unique or membership.duplicated(['module_key', 'gene_id']).any():
        raise ValueError('Repeated gene identifier')
    train = x if train_samples is None else x[train_samples]
    means, sd = train.mean(axis=1), train.std(axis=1, ddof=0)
    valid = set(x.index[np.isfinite(x.to_numpy()).all(axis=1) & sd.gt(1e-12)])
    records, audits = [], []
    for key, group in membership.groupby('module_key', sort=True):
        genes = sorted(set(group.gene_id) & valid, key=int)
        eligible = len(genes) >= minimum and len(genes) / len(group) >= fraction
        audits.extend({'module_key': key, 'gene_id': g, 'used': eligible and g in genes,
            'measured_genes': len(genes), 'measured_fraction': len(genes) / len(group),
            'evaluable': eligible, 'reason': 'included' if eligible else 'insufficient_coverage'} for g in group.gene_id)
        if eligible:
            z = x.loc[genes].sub(means.loc[genes], axis=0).div(sd.loc[genes], axis=0).mean(axis=0)
            records.extend({'module_key': key, 'sample_id': s, 'score': float(v)} for s, v in z.items())
    return pd.DataFrame(records, columns=['module_key', 'sample_id', 'score']), pd.DataFrame(audits)
