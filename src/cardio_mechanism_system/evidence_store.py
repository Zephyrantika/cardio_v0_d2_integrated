"""Evidence-first organization with explicit table keys and safe task readers."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FEATURE_COLUMNS = ('gene_id', 'gene_type', 'lipid_support_score', 'lipid_support_rank', 'lipid_support_scored')


def stable_id(prefix: str, *parts: Any) -> str:
    """Identify a versioned source record independently of dataframe order."""
    body = json.dumps(parts, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return prefix+':'+hashlib.sha256(body.encode('utf-8')).hexdigest()[:32]


def gene_entity(gene_id: str) -> str:
    """Keep the project's NCBI Gene key and add an explicit namespace."""
    if not isinstance(gene_id, str) or not gene_id.isdigit():
        raise ValueError('Expected a canonical NCBI Gene identifier')
    return 'NCBIGene:'+gene_id


def validate_tables(tables: dict[str, pd.DataFrame], contracts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject duplicate keys, orphan foreign keys and silently missing records."""
    checks = []
    if set(tables) != set(contracts): raise ValueError('Table catalogue membership differs')
    for name, frame in tables.items():
        contract = contracts[name]
        primary = contract['primary_key']
        if frame[primary].isna().any().any() or frame.duplicated(primary).any():
            raise ValueError('Invalid primary key: '+name)
        for fk in contract.get('foreign_keys', []):
            columns, reference = fk['columns'], fk['table']
            values = frame[columns]
            if fk.get('nullable', False): values = values.dropna()
            elif values.isna().any().any(): raise ValueError('Null foreign key: '+name)
            target_cols = fk.get('target_columns', columns)
            target = tables[reference][target_cols]
            if target.duplicated(target_cols).any(): raise ValueError('Foreign key target is not unique')
            if not set(values.itertuples(index=False, name=None)).issubset(set(target.itertuples(index=False, name=None))):
                raise ValueError('Orphan foreign key: '+name+' -> '+reference)
        checks.append({'table':name, 'rows':len(frame), 'primary_key_valid':True,
                       'foreign_keys_checked':len(contract.get('foreign_keys', []))})
    return checks


def make_assertions(ledger: pd.DataFrame) -> pd.DataFrame:
    """Separate database assertions from graph aggregation and model predictions.

    Phenotype-publication references never become gene-association references.
    Unknown original study metadata stays unknown.
    """
    if ledger.record_id.duplicated().any(): raise ValueError('Duplicate ledger record')
    out = ledger.copy()
    out['evidence_id'] = [stable_id('EVIDENCE', r.processed_sha256, r.record_id) for r in out.itertuples()]
    phenotype = out.relation_kind.eq('phenotype')
    if (~out.relation_kind.isin(['phenotype','gene'])).any(): raise ValueError('Unknown assertion kind')
    out['subject_id'] = out.disease_id.astype('string')
    out.loc[~phenotype, 'subject_id'] = out.loc[~phenotype,'gene_id'].map(gene_entity)
    out['object_id'] = out.hpo_id.where(phenotype, out.disease_id)
    out['predicate'] = np.where(phenotype, 'disease_has_phenotype', 'gene_associated_with_disease')
    out['knowledge_level'] = 'source_database_assertion_not_new_causal_claim'
    out['primary_knowledge_source'] = out.source_database.fillna(out.source)
    out['aggregator_knowledge_source'] = 'HPO_annotation_release'
    out['gene_association_study_verified'] = False
    out['publication_ids'] = [
        ['PMID:'+str(p) for p in refs] if is_phenotype else []
        for is_phenotype, refs in zip(phenotype, out.explicit_phenotype_pmids)]
    return out


def validate_screen_roles(screens: pd.DataFrame, assignments: pd.DataFrame) -> None:
    """Group conditions by study and reject exposed material as untouched tests."""
    if screens.screen_id.duplicated().any(): raise ValueError('Duplicate screen')
    joined = assignments.merge(screens[['screen_id','study_id','previously_exposed']],
                                on='screen_id', validate='many_to_one')
    if len(joined) != len(assignments): raise ValueError('Unregistered screen assignment')
    if joined.groupby(['protocol_id','study_id']).split_role.nunique().gt(1).any():
        raise ValueError('One study crosses split boundaries')
    if (joined.split_role.eq('untouched_final') & joined.previously_exposed).any():
        raise ValueError('Exposed study cannot be an untouched final test')


@dataclass(frozen=True)
class TaskData:
    """Features and outcomes returned in separate, identically ordered tables."""

    features: pd.DataFrame
    outcomes: pd.DataFrame
    metadata: dict[str, Any]


def load_ldl_task(store: Path, screen_id: str, *, universe: str = 'common',
                  outcome: str = 'decreases') -> TaskData:
    """Read one predeclared endpoint without pooling screens or inventing labels.

    The returned features contain fixed phenotype-network support and gene type.
    Shared knowledge remains unresolved; retrospective comparisons cannot become
    independent generalization claims merely by using this reader.
    """
    store = Path(store)
    screens = pd.read_parquet(store / 'catalog/screens.parquet').set_index('screen_id')
    if screen_id not in screens.index or not bool(screens.loc[screen_id, 'primary_LDL_task']):
        raise ValueError('Not a primary hepatic LDL uptake screen')
    if universe not in {'common','measured'}: raise ValueError('Unknown evaluation universe')
    columns = {'decreases':'hit_decreases_readout', 'increases':'hit_increases_readout',
               'either':'assay_hit', 'native_effect':'effect_signed'}
    if outcome not in columns: raise ValueError('Unknown outcome definition')
    features = pd.read_parquet(store / 'benchmark/candidate_features.parquet')
    if set(features.columns) != set(FEATURE_COLUMNS):
        raise ValueError('Feature contract changed or contains outcome fields')
    observed = pd.read_parquet(store / 'benchmark/ldl_outcomes.parquet')
    observed = observed.loc[observed.screen_id.eq(screen_id)].copy()
    if universe == 'common':
        genes = pd.read_parquet(store / 'benchmark/common_gene_universe.parquet').gene_id
        observed = observed.loc[observed.gene_id.isin(genes)]
        if set(observed.gene_id) != set(genes): raise ValueError('Incomplete common background')
    column = columns[outcome]
    if observed.empty or observed[column].isna().any():
        raise ValueError('Requested outcome is undefined; preserve missing labels')
    observed['outcome'] = observed[column]
    observed = observed.sort_values('gene_id', kind='stable').reset_index(drop=True)
    selected = observed[['gene_id']].merge(features, on='gene_id', validate='one_to_one')
    if len(selected) != len(observed): raise ValueError('Missing candidate features')
    return TaskData(features=selected, outcomes=observed[['gene_id','observation_id','screen_id','outcome']],
        metadata={'screen_id':screen_id,'study_id':screens.loc[screen_id,'study_id'],
                  'universe':universe,'outcome':outcome,'rows':len(observed),
                  'effect_scale':screens.loc[screen_id,'effect_scale'],
                  'retrospective_only':True,'knowledge_overlap_status':'unresolved',
                  'untouched_final_test':False,'clinical_validity_asserted':False})
