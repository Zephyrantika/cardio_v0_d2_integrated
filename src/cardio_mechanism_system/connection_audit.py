"""Trait-matched genetic evidence and disease-lineage graph interventions."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def curate_genetic_facts(
    facts: pd.DataFrame, studies: pd.DataFrame, candidate_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Retain source facts, audit exclusions, and deduplicate without score sums."""
    if facts.fact_id.duplicated().any() or studies.duplicated(['trait', 'id']).any():
        raise ValueError('Duplicate fact identity or trait-study metadata')
    table = facts.merge(studies[['trait', 'id', 'exact_mapped_id_verified', 'studyType']],
        left_on=['trait', 'study_id'], right_on=['trait', 'id'], how='left', validate='many_to_one')
    score = pd.to_numeric(table.l2g_score, errors='coerce')
    complete = table.study_complete.fillna(False).astype(bool) | table.source_complete.fillna(False).astype(bool)
    table['exclusion_reason'] = np.select([
        ~table.exact_mapped_id_verified.eq(True), ~table.studyType.eq('gwas'), ~complete,
        ~table.mapping_status.eq('unique_current_ensembl') | ~table.gene_id.isin(candidate_ids),
        ~np.isfinite(score) | score.lt(0) | score.gt(1),
        table.canonical_locus_id.isna() | table.canonical_locus_id.astype(str).eq(''),
    ], ['unverified_exact_trait', 'not_GWAS', 'incomplete_source', 'unresolved_or_outside_gene',
        'invalid_score', 'missing_locus'], default='')
    table['l2g_score'] = score
    table['missing_summary_statistics'] = table.study_QC.map(
        lambda xs: any('summary statistics are not available' in str(x).lower() for x in xs))
    table['prioritization_eligible_source'] = ~table.missing_summary_statistics
    keys = ['trait', 'study_id', 'canonical_locus_id', 'gene_id']
    good = table.loc[table.exclusion_reason.eq('')].copy()
    conflict_keys = good.groupby(keys).l2g_score.agg(['min', 'max'])
    conflict_keys = conflict_keys.loc[~np.isclose(conflict_keys['min'], conflict_keys['max'], atol=1e-12, rtol=0)].index
    conflict = pd.MultiIndex.from_frame(table[keys]).isin(conflict_keys)
    table.loc[conflict & table.exclusion_reason.eq(''), 'exclusion_reason'] = 'conflicting_duplicate_score'
    good = table.loc[table.exclusion_reason.eq('')].sort_values('fact_id').copy()
    links = good.groupby(keys, as_index=False).agg(source_fact_ids=('fact_id', list))
    unique = good.drop_duplicates(keys).merge(links, on=keys, validate='one_to_one')
    table.loc[table.fact_id.isin(good.loc[good.duplicated(keys), 'fact_id']), 'exclusion_reason'] = 'duplicate_same_fact'
    audit = table.loc[~table.exclusion_reason.eq('')].copy()
    unique = unique.drop(columns=['exclusion_reason', 'id', 'studyType'])
    unique['independent_validation'] = False
    unique['gene_association_study_independence'] = 'unknown'
    unique['used_to_change_graph'] = False
    qc = {'input_rows':len(facts), 'output_unique_facts':len(unique), 'removed_or_merged_rows':len(audit),
        'unresolved_ids':int(table.exclusion_reason.eq('unresolved_or_outside_gene').sum()),
        'reason_counts':{str(k):int(v) for k,v in audit.exclusion_reason.value_counts().items()},
        'row_accounting_passed':len(facts)==len(unique)+len(audit)}
    if not qc['row_accounting_passed']:
        raise ValueError('Genetic row accounting failed')
    return unique, audit, qc


def link_candidates(
    candidates: pd.DataFrame, facts: pd.DataFrame, query_traits: dict[str, list[str]], *, threshold: float = .5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep missing support unknown and every input trait separate in mixtures."""
    if (candidates.duplicated(['query', 'gene_id']).any() or not 0 < threshold < 1
            or not set(candidates['query']) <= set(query_traits)):
        raise ValueError('Invalid candidate identity or trait registry')
    records = []
    for row in candidates.itertuples(index=False):
        for trait in query_traits[row.query]:
            matched = facts.loc[facts.trait.eq(trait) & facts.gene_id.eq(row.gene_id)]
            eligible = matched.loc[matched.prioritization_eligible_source]
            records.append({'query':row.query, 'gene_id':row.gene_id, 'trait':trait,
                'available_fact_count':len(matched), 'eligible_fact_count':len(eligible),
                'max_available_l2g':float(matched.l2g_score.max()) if len(matched) else None,
                'max_eligible_l2g':float(eligible.l2g_score.max()) if len(eligible) else None,
                'study_ids':sorted(set(matched.study_id)),
                'publication_ids':sorted(set(matched.pmid.dropna().astype(str))),
                'qualifying_support':bool(len(eligible) and eligible.l2g_score.ge(threshold).any()),
                'coverage_status':'available_model_evidence' if len(matched) else 'not_reported_in_available_sources',
                'is_confirmed_negative':False, 'independent_validation':False})
    links = pd.DataFrame(records)
    summary = links.groupby(['query','gene_id'], as_index=False).agg(
        input_trait_count=('trait','size'), matched_traits_with_records=('available_fact_count',lambda x:int(x.gt(0).sum())),
        qualifying_trait_count=('qualifying_support','sum'), matched_genetic_max_l2g=('max_eligible_l2g','max'))
    result = candidates.merge(summary, on=['query','gene_id'], validate='one_to_one')
    result['all_input_traits_have_qualifying_genetics'] = result.qualifying_trait_count.eq(result.input_trait_count)
    result['genetic_function_review_priority'] = result.internally_supported_programs.gt(0) & result.qualifying_trait_count.gt(0)
    result['connection_review_status'] = np.select([
        result.genetic_function_review_priority, result.internally_supported_programs.gt(0),
        result.qualifying_trait_count.gt(0), result.matched_traits_with_records.gt(0),
    ], ['matched_genetic_and_internal_function_review', 'internal_function_without_qualifying_matched_genetics',
        'matched_genetic_model_support_only', 'available_low_score_or_limited_source'],
        default='no_record_in_available_genetic_sources')
    result['validated_mechanism'] = False
    result['independent_validation'] = False
    result['global_module_gate_overridden'] = False
    return result, links


def intervene_contributions(
    contributions: pd.DataFrame, *, disease_id: str | None = None,
    edge: tuple[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove a specified lineage or edge; never infer a biological effect."""
    if (disease_id is None) == (edge is None):
        raise ValueError('Specify exactly one disease or projected edge')
    mask = contributions.disease_id.eq(disease_id) if disease_id is not None else (
        contributions.hpo_id.eq(edge[0]) & contributions.gene_id.eq(edge[1]))
    if not mask.any():
        raise ValueError('Requested source intervention has no contributions')
    return contributions.loc[~mask].copy(), contributions.loc[mask].copy()
