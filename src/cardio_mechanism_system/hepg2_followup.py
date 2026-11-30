"""Context-specific CRISPRi RNA summaries without cell pseudoreplication claims."""
from __future__ import annotations

from collections import defaultdict
import re

import numpy as np
import pandas as pd
from scipy import sparse

from cardio_mechanism_system.bridge_cycle import resolve_symbols


def map_features(features: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Resolve stable Ensembl identifiers with a crosscheck against source symbols."""
    ens: dict[str, set[str]] = defaultdict(set)
    for row in catalog.itertuples(index=False):
        for identifier in re.findall(r'(?:^|\|)Ensembl:(ENSG\d+)', str(row.dbXrefs)):
            ens[identifier].add(str(row.gene_id))
    mapped = resolve_symbols(features.source_symbol, catalog)
    rows = []
    for feature, symbol in zip(features.itertuples(index=False), mapped.itertuples(index=False), strict=True):
        identifier = feature.source_ensembl.split('.')[0]
        matches = ens.get(identifier, set())
        gene = None
        if len(matches) > 1:
            status = 'ambiguous_ensembl'
        elif len(matches) == 1:
            candidate = next(iter(matches))
            if pd.notna(symbol.gene_id) and str(symbol.gene_id) != candidate:
                status = 'ensembl_symbol_conflict'
            else:
                gene, status = candidate, 'ensembl_and_symbol_agree' if pd.notna(symbol.gene_id) else 'unique_ensembl_symbol_unresolved'
        elif pd.notna(symbol.gene_id):
            gene, status = str(symbol.gene_id), 'unique_symbol_ensembl_unresolved'
        else:
            status = 'unresolved'
        rows.append({'source_gene_index': feature.source_gene_index, 'source_ensembl': feature.source_ensembl,
            'source_symbol': feature.source_symbol, 'gene_id': gene, 'mapping_status': status,
            'symbol_mapping_status': symbol.mapping_status})
    return pd.DataFrame(rows)


def aggregate_genes(counts: sparse.csr_matrix, mapping: pd.DataFrame) -> tuple[sparse.csr_matrix, list[str]]:
    """Sum duplicate gene features; preserve full feature totals as CPM denominators elsewhere."""
    if counts.shape[1] != len(mapping) or mapping.source_gene_index.tolist() != list(range(counts.shape[1])):
        raise ValueError('Feature-axis identity mismatch')
    genes = sorted(set(mapping.gene_id.dropna().astype(str)))
    locations = {value: i for i, value in enumerate(genes)}
    keep = mapping.gene_id.notna()
    projection = sparse.csr_matrix((np.ones(keep.sum()),
        (mapping.loc[keep, 'source_gene_index'], [locations[str(x)] for x in mapping.loc[keep, 'gene_id']])),
        shape=(len(mapping), len(genes)))
    return (counts @ projection).tocsr(), genes


def batch_profiles(counts: sparse.csr_matrix, metadata: pd.DataFrame, gene_ids: list[str],
                   full_feature_totals: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute batch pseudobulk and cell-average sensitivity with original-axis denominators."""
    full_feature_totals = np.asarray(full_feature_totals, dtype=np.float64)
    if counts.shape != (len(metadata), len(gene_ids)) or len(full_feature_totals) != len(metadata):
        raise ValueError('Count/identity dimensions differ')
    if (np.asarray(full_feature_totals) <= 0).any() or not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError('Invalid source counts or denominators')
    metadata = metadata.reset_index(drop=True)
    if metadata.source_cell_index.duplicated().any():
        raise ValueError('Repeated physical cell')
    profiles, sensitivity, groups = [], [], []
    cell_logged = counts.astype(float).multiply(1e6/np.asarray(full_feature_totals)[:, None]).tocsr()
    cell_logged.data = np.log2(1+cell_logged.data)
    for (target, batch), group in metadata.groupby(['target', 'gem_group'], sort=True):
        indices = group.index.to_numpy()
        total = float(full_feature_totals[indices].sum())
        raw = np.asarray(counts[indices].sum(axis=0)).ravel()
        profile = np.log2(1+raw/total*1e6)
        alternative = np.asarray(cell_logged[indices].mean(axis=0)).ravel()
        key = f'{target}|{int(batch)}'
        profiles.append(pd.Series(profile, index=gene_ids, name=key))
        sensitivity.append(pd.Series(alternative, index=gene_ids, name=key))
        groups.append({'group_id': key, 'target': target, 'gem_group': int(batch), 'cell_count': len(group),
            'full_feature_UMI': total, 'mapped_gene_UMI': float(raw.sum()),
            'guide_construct_count': group.guide_construct.nunique(),
            'role': 'control' if target == 'non-targeting' else 'gene_CRISPRi',
            'independent_biological_replicate': False})
    return pd.DataFrame(profiles), pd.DataFrame(sensitivity), pd.DataFrame(groups)


def program_responses(profiles: pd.DataFrame, cell_average: pd.DataFrame, groups: pd.DataFrame,
                       membership: pd.DataFrame, pathways: pd.DataFrame, target_mapping: pd.DataFrame,
                       *, strict_minimum_cells: int = 20, minimum_control_cells: int = 20,
                       minimum_members: int = 5, minimum_coverage: float = .5
                       ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separate strict acceptance from sparse, matched-batch exploratory summaries."""
    if membership.duplicated(['pathway_id', 'gene_id']).any():
        raise ValueError('Duplicate program gene')
    results, details, eligibility = [], [], []
    indexed = groups.set_index(['target', 'gem_group'])
    for target in target_mapping.itertuples(index=False):
        rows = groups.loc[groups.target.eq(target.source_symbol)]
        valid_groups, strict_groups = [], []
        for row in rows.itertuples(index=False):
            key = ('non-targeting', row.gem_group)
            control = indexed.loc[key] if key in indexed.index else None
            controls = int(control.cell_count) if control is not None else 0
            exploratory = row.cell_count >= 1 and controls >= minimum_control_cells
            strict = row.cell_count >= strict_minimum_cells and controls >= strict_minimum_cells
            entry = {'target': target.source_symbol, 'gem_group': row.gem_group, 'target_cells': row.cell_count,
                'control_cells': controls, 'strict_eligible': strict, 'sparse_exploratory_eligible': exploratory,
                'group_id': row.group_id, 'control_group_id': control.group_id if control is not None else None,
                'exclusion_reason': '' if exploratory else 'missing_or_fewer_than20_controls'}
            eligibility.append(entry)
            if exploratory:
                valid_groups.append(entry)
            if strict:
                strict_groups.append(entry)
        for program in pathways.itertuples(index=False):
            canonical_members = set(membership.loc[membership.pathway_id.eq(program.pathway_id), 'gene_id'].astype(str))
            requested = canonical_members-{str(target.gene_id)}
            declared = getattr(program, 'source_requested_members', np.nan)
            requested_count = (int(declared)-int(str(target.gene_id) in canonical_members)
                               if pd.notna(declared) else len(requested))
            present = sorted(requested & set(profiles.columns))
            covered = len(present) >= minimum_members and requested_count > 0 and len(present)/requested_count >= minimum_coverage
            values, cell_values, weights, nonsingleton = [], [], [], []
            if covered:
                for entry in valid_groups:
                    difference = profiles.loc[entry['group_id'], present]-profiles.loc[entry['control_group_id'], present]
                    value = float(difference.mean())
                    alternative = float((cell_average.loc[entry['group_id'], present]-cell_average.loc[entry['control_group_id'], present]).mean())
                    values.append(value)
                    cell_values.append(alternative)
                    weights.append(entry['target_cells'])
                    if entry['target_cells'] >= 2:
                        nonsingleton.append(value)
                    details.append(dict(entry, pathway_id=program.pathway_id,
                        pseudobulk_delta_log2_CPMplus1=value, cell_average_delta_log2_CPMplus1=alternative,
                        target_excluded=True, evidence_role='sparse_descriptive_not_independent_replication'))
            results.append({'target': target.source_symbol, 'gene_id': str(target.gene_id),
                'pathway_id': program.pathway_id, 'pathway_name': program.pathway_name,
                'requested_members': requested_count, 'canonical_requested_members': len(requested),
                'unresolved_program_members': requested_count-len(requested), 'measured_members': len(present),
                'coverage': len(present)/requested_count if requested_count else 0., 'evaluable_gene_coverage': covered,
                'strict_eligible_batches': len(strict_groups), 'sparse_exploratory_batches': len(valid_groups),
                'sparse_target_cells_included': sum(weights), 'target_excluded': True,
                'equal_batch_pseudobulk_delta': float(np.mean(values)) if values else np.nan,
                'target_cell_weighted_pseudobulk_delta': float(np.average(values, weights=weights)) if values else np.nan,
                'equal_batch_cell_average_delta': float(np.mean(cell_values)) if cell_values else np.nan,
                'non_singleton_batch_pseudobulk_delta': float(np.mean(nonsingleton)) if nonsingleton else np.nan,
                'non_singleton_batches': len(nonsingleton),
                'fraction_batches_positive': float(np.mean(np.array(values)>0)) if values else np.nan,
                'summary_methods_same_direction': bool(values and np.sign(np.mean(values)) == np.sign(np.mean(cell_values))),
                'status': 'missing_program_membership_annotation' if not requested_count else
                    'insufficient_gene_coverage' if not covered else
                    'sparse_exploration_only_no_strict_batch_support' if not strict_groups else 'descriptive_batch_support',
                'same_sample_function_measured': False, 'independent_biological_replication': False,
                'new_validated_mechanism': False})
    return pd.DataFrame(results), pd.DataFrame(details), pd.DataFrame(eligibility)
