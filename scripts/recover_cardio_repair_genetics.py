"""Recover exact-trait acquisition after documented API complexity limits."""
from __future__ import annotations
from collections import defaultdict
import json
import logging
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import pandas as pd
from audit_cardio_repair_sources import api, C, P, O
from run_cardio_trait_cells_mechanism import check_receipt
from cardio_mechanism_system.modular_pilot import digest_file, save_json


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if check_receipt(O / 'genetic_recovery_complete.json'): return
    save_json(O / 'genetic_recovery_protocol.json', {'reason': 'API HTTP400 explicitly reports query response too expensive; reduce nested page from1000 to100 and loci page from100 to25; retrieve any nested overflow separately. Preserve original source audit.',
        'study_selection': 'largest_nSamples_then_study_id_with_exact_trait_id', 'maximum_loci_per_study': 2000,
        'scientific_rankings_or_graph_changed': False, 'source_hyperparameter_tuning_on_outcomes': False,
        'inflammation_search_repair': 'Use exact hyphenated CRP name, verify official returned ID/name'})
    inventory = pd.read_parquet(P / 'genetic/exact_trait_study_inventory.parquet')
    search_query = '''query($q:String!){search(queryString:$q,entityNames:["disease"],page:{index:0,size:100}){hits{id name entity}}}'''
    response = api('CRP_exact_search_v2', search_query, {'q': 'C-reactive protein measurement'})
    hits = [] if response is None else response['search']['hits']
    matches = [h for h in hits if h['name'].lower() in ['c-reactive protein measurement', 'c reactive protein measurement']]
    additional = []
    if matches:
        ids = [h['id'] for h in matches]
        study_query = '''query($ids:[String!]!,$page:Pagination!){studies(diseaseIds:$ids,enableIndirect:false,page:$page){count rows{id pubmedId publicationDate traitFromSource traitFromSourceMappedIds cohorts nSamples qualityControls studyType}}}'''
        expected = None
        for page in range(10):
            d = api(f'CRP_studies_v2_{page}', study_query, {'ids': ids, 'page': {'index': page, 'size': 100}})
            if d is None: break
            expected = d['studies']['count']; additional += d['studies']['rows']
            if len(additional) >= expected: break
        if expected != len(additional): additional = []
        for s in additional:
            s.update(trait='inflammation', exact_trait_ids=ids,
                exact_mapped_id_verified=bool(set(s.get('traitFromSourceMappedIds') or []) & set(ids)))
        if additional: inventory = pd.concat([inventory, pd.DataFrame(additional)], ignore_index=True)
    query = '''query($ids:[String!]!,$page:Pagination!){credibleSets(studyIds:$ids,studyTypes:[gwas],page:$page){count rows{studyLocusId studyId chromosome position region finemappingMethod confidence qualityControls variant{id} l2GPredictions(page:{index:0,size:100}){count rows{score target{id approvedSymbol}}}}}}'''
    overflow = '''query($id:String!,$page:Pagination!){credibleSet(studyLocusId:$id){l2GPredictions(page:$page){count rows{score target{id approvedSymbol}}}}}'''
    records, statuses, loci = [], [], []
    for trait in ['lipid', 'inflammation', 'urate']:
        selected = inventory.loc[inventory.trait.eq(trait) & inventory.exact_mapped_id_verified & inventory.studyType.eq('gwas')].sort_values(['nSamples', 'id'], ascending=[False, True])
        if not len(selected): statuses.append({'trait': trait, 'status': 'no_exact_trait_study_verified', 'complete_study': False}); continue
        best = selected.iloc[0]; collected = []; expected = None
        for page in range(80):
            data = api(f'{trait}_credible_small_v2_{page}', query, {'ids': [best.id], 'page': {'index': page, 'size': 25}})
            if data is None: break
            expected = data['credibleSets']['count']
            if expected > 2000: break
            collected += data['credibleSets']['rows']
            if len(collected) >= expected: break
        complete = expected is not None and expected <= 2000 and len(collected) == expected
        for row in collected if complete else []:
            group = row['l2GPredictions']; count = group['count']; predictions = group['rows']
            for offset in range(1, (count + 99) // 100):
                extra = api(f'{trait}_overflow_v2_{row["studyLocusId"]}_{offset}', overflow,
                    {'id': row['studyLocusId'], 'page': {'index': offset, 'size': 100}})
                if extra is None: complete = False; break
                predictions += extra['credibleSet']['l2GPredictions']['rows']
            complete &= len(predictions) == count
            loci.append({'trait': trait, 'study_id': best.id, 'study_locus_id': row['studyLocusId'],
                'variant': row['variant']['id'] if row['variant'] else None, 'chromosome': row['chromosome'],
                'position': row['position'], 'region': row['region'], 'finemapping_method': row['finemappingMethod'],
                'QC': row['qualityControls'], 'L2G_predictions': count})
            for prediction in predictions:
                records.append({'trait': trait, 'study_id': best.id, 'pmid': best.pubmedId, 'cohorts': best.cohorts,
                    'source_trait': best.traitFromSource, 'study_locus_id': row['studyLocusId'],
                    'ensembl_id': prediction['target']['id'], 'source_symbol': prediction['target']['approvedSymbol'],
                    'l2g_score': prediction['score'], 'finemapping_method': row['finemappingMethod'],
                    'locus_QC': row['qualityControls'], 'study_QC': best.qualityControls})
        statuses.append({'trait': trait, 'status': 'complete_exact_trait_study' if complete else 'unavailable_or_incomplete_not_promoted',
            'study_id': best.id, 'credible_sets': expected, 'received_loci': len(collected), 'complete_study': complete,
            'quality_flags': list(best.qualityControls), 'independent_validation': False})
    emap = defaultdict(set)
    catalog = pd.read_parquet(ROOT / 'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
    for row in catalog.itertuples():
        for ens in re.findall(r'Ensembl:(ENSG\d+)', str(row.dbXrefs)): emap[ens].add(str(row.gene_id))
    frame = pd.DataFrame(records)
    if len(frame):
        frame['gene_id'] = frame.ensembl_id.map(lambda e: next(iter(emap[e])) if len(emap[e]) == 1 else None)
        frame['mapping_status'] = frame.ensembl_id.map(lambda e: 'unique_current_ensembl' if len(emap[e]) == 1 else 'ambiguous_or_unresolved')
        ok = {r['trait'] for r in statuses if r['complete_study']}
        frame['study_complete'] = frame.trait.isin(ok)
        frame['used_to_change_graph'] = False; frame['independent_validation'] = False
    files = []
    for name, f in [('exact_trait_l2g_v2', frame), ('exact_trait_loci_v2', pd.DataFrame(loci)),
        ('acquisition_status_v2', pd.DataFrame(statuses)), ('exact_trait_study_inventory_v2', inventory),
        ('CRP_name_audit_v2', pd.DataFrame(hits))]:
        path = P / 'genetic' / (name + '.parquet'); f.to_parquet(path, index=False); files.append(path)
    save_json(O / 'genetic_recovery_complete.json', {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in files},
        'exact_trait_results': statuses, 'full_LD_or_all_variant_posteriors_acquired': False,
        'not_claimed_new_independent_validation': True})


if __name__ == '__main__': main()
