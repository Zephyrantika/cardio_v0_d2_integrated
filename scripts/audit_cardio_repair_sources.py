"""Audit graph attrition, source roles and exact-trait public genetics."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT / '.venv/Library/bin') + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.program_repair import source_workbook
from cardio_mechanism_system.trait_cells import map_gene_table
from cardio_mechanism_system.simplified import partition_potentials
from run_cardio_trait_cells_mechanism import Pilot, check_receipt

C = json.loads((ROOT / 'configs/cardio_repair_program.json').read_text(encoding='utf8'))
P, O, R = [ROOT / C[k] for k in ['processed', 'output', 'raw']]
LOGGER = logging.getLogger(__name__)


def save(name: str, frame: pd.DataFrame) -> Path:
    path = P / (name + '.parquet'); path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def api(name: str, query: str, variables: dict) -> dict | None:
    folder = R / 'open_targets'; folder.mkdir(parents=True, exist_ok=True)
    opener = build_opener(ProxyHandler({'https': 'http://127.0.0.1:17890', 'http': 'http://127.0.0.1:17890'}))
    for attempt in range(C['data_access']['maximum_attempts']):
        prefix = folder / (name + f'_{attempt:02d}')
        response_file = prefix.with_suffix('.response.json')
        receipt = prefix.with_suffix('.receipt.json')
        if receipt.exists():
            meta = json.loads(receipt.read_text(encoding='utf8'))
            if meta.get('success'):
                if digest_file(response_file) != meta['sha256']: raise ValueError('Raw response changed')
                return json.loads(response_file.read_text(encoding='utf8'))['data']
            continue
        payload = {'query': query, 'variables': variables}
        with prefix.with_suffix('.request.json').open('x', encoding='utf8') as stream:
            json.dump(payload, stream)
        error = None
        try:
            request = Request(C['data_access']['api'], data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with opener.open(request, timeout=C['data_access']['timeout_seconds']) as response:
                body = response.read()
            with response_file.open('xb') as stream: stream.write(body)
            doc = json.loads(body)
            if doc.get('errors') or 'data' not in doc: raise ValueError(str(doc.get('errors'))[:1500])
        except Exception as exc:
            error = str(exc)
        save_json(receipt, {'success': error is None, 'error': error,
            'utc': datetime.now(timezone.utc).isoformat(), 'endpoint': C['data_access']['api'],
            'sha256': digest_file(response_file) if response_file.exists() else None})
        if error is None: return doc['data']
        LOGGER.info('exact trait API %s attempt %d failed: %s', name, attempt + 1, error[:120])
    return None


def genetics(candidates: pd.DataFrame) -> list[Path]:
    files = []
    lineage = pd.read_parquet(ROOT / C['genetic_data'] / 'l2g_record_lineage.parquet')
    roles = pd.read_parquet(ROOT / C['genetic_data'] / 'l2g_source_roles.parquet')
    dedup = lineage.drop_duplicates(['study_id', 'study_locus_id', 'gene_id']).copy()
    dedup['evidence_role'] = 'CAD_auxiliary_not_LDL_CRP_urate_validation'
    dedup['source_family_id'] = dedup.pmid.fillna(dedup.study_id)
    files += [save('genetic/existing_CAD_locus_gene_evidence', dedup), save('genetic/existing_source_overlap', roles)]
    trait_rules = {
        'lipid': ('LDL cholesterol', {'ldl cholesterol measurement', 'low density lipoprotein cholesterol measurement', 'direct ldl cholesterol measurement'}),
        'inflammation': ('C reactive protein', {'c-reactive protein measurement', 'c reactive protein measurement', 'c-reactive protein levels'}),
        'urate': ('urate measurement', {'urate measurement', 'uric acid measurement'})}
    query = '''query($q:String!){search(queryString:$q,entityNames:["disease"],page:{index:0,size:30}){hits{id name entity}}}'''
    studies_query = '''query($ids:[String!]!,$page:Pagination!){studies(diseaseIds:$ids,enableIndirect:false,page:$page){count rows{id pubmedId publicationDate traitFromSource traitFromSourceMappedIds cohorts nSamples qualityControls studyType}}}'''
    credible_query = '''query($ids:[String!]!,$page:Pagination!){credibleSets(studyIds:$ids,studyTypes:[gwas],page:$page){count rows{studyLocusId studyId chromosome position region finemappingMethod confidence qualityControls variant{id} l2GPredictions(page:{index:0,size:1000}){count rows{score target{id approvedSymbol}}}}}}'''
    match_rows, inventories, predictions, statuses = [], [], [], []
    for trait, (text, exact) in trait_rules.items():
        data = api(trait + '_search', query, {'q': text})
        hits = [] if data is None else data['search']['hits']
        selected = [h for h in hits if h['name'].strip().lower() in exact]
        match_rows.extend({'trait': trait, **h, 'included_exact_name': h in selected,
            'reason': 'exact_trait_name' if h in selected else 'not_exact_target_measurement'} for h in hits)
        if not selected:
            statuses.append({'trait': trait, 'status': 'exact_trait_API_unavailable_or_unresolved', 'complete_study': False})
            continue
        ids = [h['id'] for h in selected]; all_studies = []; expected = None
        for page in range(10):
            data = api(trait + f'_studies_{page}', studies_query, {'ids': ids, 'page': {'index': page, 'size': 100}})
            if data is None: break
            response = data['studies']; expected = int(response['count']); all_studies += response['rows']
            if len(all_studies) >= expected: break
        if expected is None or len(all_studies) != expected:
            statuses.append({'trait': trait, 'status': 'incomplete_study_inventory_not_promoted', 'complete_study': False}); continue
        for s in all_studies:
            s['trait'] = trait; s['exact_trait_ids'] = ids
            # A returned study must explicitly include the precise queried trait ID.
            s['exact_mapped_id_verified'] = bool(set(s.get('traitFromSourceMappedIds') or []) & set(ids))
        inventories += all_studies
        eligible = [s for s in all_studies if s['studyType'] == 'gwas' and s['exact_mapped_id_verified']]
        if not eligible:
            statuses.append({'trait': trait, 'status': 'no_eligible_exact_trait_GWAS', 'complete_study': False}); continue
        best = sorted(eligible, key=lambda s: (-int(s.get('nSamples') or 0), s['id']))[0]
        collected = []; count = None; nested_ok = True
        for page in range(20):
            data = api(trait + f'_credible_{page}', credible_query, {'ids': [best['id']], 'page': {'index': page, 'size': 100}})
            if data is None: break
            cs = data['credibleSets']; count = int(cs['count'])
            if count > 2000: break
            collected += cs['rows']
            if len(collected) >= count: break
        if count is None or count > 2000 or len(collected) != count:
            statuses.append({'trait': trait, 'status': 'credible_set_download_incomplete_or_budget_limit', 'study_id': best['id'], 'complete_study': False}); continue
        for row in collected:
            group = row['l2GPredictions']
            nested_ok &= group['count'] == len(group['rows'])
            for pred in group['rows']:
                predictions.append({'trait': trait, 'study_id': best['id'], 'pmid': best.get('pubmedId'),
                    'study_locus_id': row['studyLocusId'], 'chromosome': row['chromosome'], 'position': row['position'],
                    'region': row['region'], 'finemapping_method': row['finemappingMethod'],
                    'locus_QC': row['qualityControls'], 'study_QC': best['qualityControls'],
                    'ensembl_id': pred['target']['id'], 'source_symbol': pred['target']['approvedSymbol'],
                    'l2g_score': pred['score'], 'cohorts': best.get('cohorts'),
                    'used_as_independent_validation': False, 'complete_nested_predictions': group['count'] == len(group['rows'])})
        statuses.append({'trait': trait, 'status': 'download_complete' if nested_ok else 'nested_prediction_truncated_not_promoted',
            'study_id': best['id'], 'credible_sets': count, 'complete_study': nested_ok,
            'selection_rule': 'largest_sample_size_then_study_id_among_exact_mapped_GWAS',
            'full_LD_and_variant_posterior_downloaded': False})
        LOGGER.info('exact trait %s: %d studies, %d loci in selected %s', trait, len(all_studies), count, best['id'])
    if predictions:
        frame = pd.DataFrame(predictions)
        # Ensembl canonical mapping; symbol is retained as a cross-check only.
        emap = defaultdict(set)
        for row in candidates.itertuples():
            for ens in re.findall(r'Ensembl:(ENSG\d+)', str(row.dbXrefs)): emap[ens].add(str(row.gene_id))
        frame['gene_id'] = frame.ensembl_id.map(lambda x: next(iter(emap[x])) if len(emap[x]) == 1 else None)
        frame['mapping_status'] = frame.ensembl_id.map(lambda x: 'unique_current_ensembl' if len(emap[x]) == 1 else 'ambiguous_or_unresolved')
        files.append(save('genetic/new_exact_trait_l2g', frame))
    files += [save('genetic/trait_name_audit', pd.DataFrame(match_rows)),
              save('genetic/exact_trait_study_inventory', pd.DataFrame(inventories)),
              save('genetic/acquisition_status', pd.DataFrame(statuses))]
    save_json(O / 'genetic_limitations.json', {'existing_CAD_input_rows': len(lineage), 'deduplicated_locus_gene_rows': len(dedup),
        'existing_CAD_not_exact_three_traits': True, 'ancestry_matched_LD_downloaded': False,
        'full_trait_specific_variant_posteriors_available': False,
        'family_locus_matched_null': 'not_evaluable_no_verified_LD_exchangeability',
        'official_fallback': 'https://platform-docs.opentargets.org/gentropy/locus-to-gene-l2g',
        'CRP_not_calibrated_hsCRP_assay': True, 'outcomes_used_to_modify_graph': False})
    files.append(O / 'genetic_limitations.json')
    return files


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    P.mkdir(parents=True, exist_ok=True); O.mkdir(parents=True, exist_ok=True)
    if check_receipt(O / 'source_audit_complete.json'): return
    catalog = pd.read_parquet(ROOT / 'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
    p = Pilot(); files = []; audits = []; summaries = []
    geneinfo = catalog.set_index('gene_id'); ranks = pd.read_parquet(ROOT / C['trait_data'] / 'gene_rankings.parquet')
    expression = pd.read_parquet(ROOT / C['trait_data'] / 'gene_mean.parquet').set_index('gene_id').development_mean_logexpression
    all_degree = p.original['gene_gene'].getnnz(axis=1) + p.original['gene_pathway'].getnnz(axis=1)
    for (query, arm), group in ranks.groupby(['query', 'arm'], sort=True):
        scores = pd.read_parquet(ROOT / C['trait_data'] / f'potentials/{query}/{arm}.parquet').potential.to_numpy()
        settings = dict(p.b['modules'], minimum_genes=1, maximum_genes=100000)
        full = partition_potentials(scores, p.arms[arm], p.nodes, settings, seed=C['seed'])
        sizes = {str(g): int(r.gene_count) for r in full.itertuples() for g in r.gene_ids}
        selected = group.sort_values(['rank', 'gene_id']).head(300).copy()
        ix = selected.node_index.to_numpy(int)
        selected['query'] = query; selected['arm'] = arm
        selected['full_molecular_degree'] = all_degree[ix]
        selected['selected_gene_PPI_degree'] = p.original['gene_gene'][ix][:, ix].getnnz(axis=1)
        selected['pathway_count'] = p.original['gene_pathway'].getnnz(axis=1)[ix]
        selected['community_gene_count_before_size_filter'] = selected.gene_id.map(sizes).fillna(0).astype(int)
        selected['retained_by_size_filter'] = selected.community_gene_count_before_size_filter.between(5, 150)
        selected['chromosome'] = selected.gene_id.map(geneinfo.chromosome)
        selected['symbol'] = selected.gene_id.map(geneinfo.gene_symbol)
        selected['olfactory_receptor'] = selected.symbol.str.match(r'^OR\d', na=False)
        selected['development_mean_expression'] = selected.gene_id.map(expression)
        selected['reachable_from_active_HPO'] = selected.potential.gt(0)
        selected['reason'] = np.where(selected.retained_by_size_filter, 'included',
            np.where(selected.full_molecular_degree.eq(0), 'no_molecular_edge', 'fragmented_selected_subgraph'))
        audits.append(selected)
        summaries.append({'query': query, 'arm': arm, 'top_genes': len(selected),
            'retained_genes': int(selected.retained_by_size_filter.sum()),
            'no_molecular_edge': int(selected.full_molecular_degree.eq(0).sum()),
            'undersize_community_genes': int(selected.community_gene_count_before_size_filter.lt(5).sum()),
            'oversize_community_genes': int(selected.community_gene_count_before_size_filter.gt(150).sum()),
            'olfactory_receptor_genes': int(selected.olfactory_receptor.sum())})
    files += [save('root_cause_gene_audit', pd.concat(audits, ignore_index=True)), save('root_cause_summary', pd.DataFrame(summaries))]
    magma = pd.read_parquet(ROOT / C['trait_data'] / 'gwas_complete.parquet')
    magma = magma.merge(catalog[['gene_id', 'chromosome', 'gene_symbol']], on='gene_id', how='left', validate='many_to_one')
    magma['olfactory_receptor'] = magma.gene_symbol.str.match(r'^OR\d', na=False)
    magma['molecular_degree'] = magma.gene_id.map(pd.Series(all_degree[p.gix], index=p.nodes.iloc[p.gix].node_id))
    files.append(save('genetic/MAGMA_gene_source_audit', magma))
    # Read every sheet, preserve real data rows and distinguish formatting-only rows.
    workbook = ROOT / 'data/raw/cardio_evidence_review/review_20261027_v1/endothelial_perturbseq_2024.xlsx'
    counts = defaultdict(lambda: {'xml_rows': 0, 'nonempty_rows': 0, 'columns': []})
    heads = {}; kept = defaultdict(list); legends = []
    for sheet, row, values in source_workbook(workbook):
        counts[sheet]['xml_rows'] += 1
        if not any(str(v).strip() for v in values.values()): continue
        counts[sheet]['nonempty_rows'] += 1
        if sheet == 'Legends_n_descriptions': legends.append({'row': row, 'text': ' | '.join(values.values())})
        if row == 1:
            heads[sheet] = {re.sub(r'\d+$', '', col): v for col, v in values.items()}
            counts[sheet]['columns'] = list(values.values())
        elif sheet in ['Suppl.Table.11', 'Suppl.Table.13', 'Suppl.Table.14']:
            record = {heads[sheet].get(re.sub(r'\d+$', '', col), col): v for col, v in values.items()}
            record['source_excel_row'] = row
            if record.get('ProgramID'): kept[sheet].append(record)
    files.append(save('author_workbook_inventory', pd.DataFrame([{'sheet': s, **v} for s, v in counts.items()])))
    files.append(save('author_workbook_legends', pd.DataFrame(legends)))
    for sheet, records in kept.items(): files.append(save('author/' + sheet.replace('.', '_'), pd.DataFrame(records)))
    genes = pd.DataFrame(kept['Suppl.Table.14'])
    mapping = map_gene_table(sorted(genes.Gene.unique()), catalog)
    genes = genes.merge(mapping, left_on='Gene', right_on='source_symbol', how='left', validate='many_to_one')
    files.append(save('author/program_gene_mapping_audit', genes))
    conditional = {'status': 'skipped_ineligible_input_contract', 'model_fitted': False,
        'reason': 'Workbook table12 lists significant perturbation-program pairs only; table10 is selected DE records; table11 is 60 programs by sequencing batch, not perturbation-by-program-by-replicate response. No complete response matrix with compatible perturbation and replicate labels exists locally.',
        'author_programs': int(genes.ProgramID.nunique()), 'author_top_gene_rows': len(genes),
        'State_run': False, 'ridge_run': False, 'absent_pairs_treated_as_zero': False}
    save_json(O / 'conditional_learning_complete.json', conditional); files.append(O / 'conditional_learning_complete.json')
    roles = [
        ('MAGMA_2022', 'input_audit', 'trait/study/source_row/gene', str(ROOT / C['trait_data'] / 'gwas_complete.parquet'), 'not_signed_effect_no_variant_LD'),
        ('CAD_L2G_PoPS', 'supplementary', 'study/PMID/locus/gene', str(ROOT / C['genetic_data']), 'CAD_not_equivalent_to_LDL_CRP_urate'),
        ('plaque_atlas', 'fit_and_fit_holdout', 'study/donor_label/cell_id/gene', str(ROOT / C['trait_data'] / 'sampled_counts.h5ad'), 'all_studies_integrated_previously_not_blind_people'),
        ('endothelial_Perturbseq', 'development_evaluation', 'study/perturbation/program/gene', str(workbook), 'previously_exposed_significant_response_only'),
        ('lipid_screens', 'development_evaluation', 'assay/gene', str(ROOT / C['functional_data']), 'measured_functional_hits_not_disease_truth'),
        ('PESA_MESA_GSE43292', 'development_evaluation', 'cohort/local_subject/sample/gene', str(ROOT / C['cohort_data']), 'different_people_tissues_and_endpoints'),
        ('private_gateway', 'unavailable', 'center/subject/visit/time/assay', str(ROOT / 'docs/cardio_cohort_gateway.md'), 'no_private_patients_used')]
    files.append(save('data_role_registry', pd.DataFrame(roles, columns=['dataset', 'role', 'join_key', 'local_path', 'limits'])))
    files += genetics(catalog)
    technical = {'reason': 'Official cNMF 1.7.0 no longer saves consensus_stats; use official returned K-selection statistics. Match official training TPM sample standard deviation and scan completed starts. No outcome or scientific hyperparameter changed.',
        'original_worker_sha256': digest_file(ROOT / 'data/interim/cardio_repair_technical/fit_programs_original.py'),
        'repaired_worker_sha256': digest_file(ROOT / 'scripts/fit_cardio_repair_programs.py'),
        'original_protocol': 'program_fit_protocol.json', 'active_protocol': 'program_fit_protocol_v2.json',
        'first_launch_issue': 'Windows numerical runtime requires primary Library/bin on PATH',
        'convergence_warnings': '500 iteration ceiling retained; warnings retained in logs'}
    save_json(O / 'technical_repair_ledger.json', technical); files.append(O / 'technical_repair_ledger.json')
    save_json(O / 'source_audit_complete.json', {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in files},
        'raw_files': {str(p.resolve()): digest_file(p) for p in R.rglob('*') if p.is_file()}})
    LOGGER.info('source/root cause audit complete')


if __name__ == '__main__':
    with threadpool_limits(limits=2): main()
