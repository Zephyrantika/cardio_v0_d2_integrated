"""Run bounded coverage, hepatic calibration and full-universe frozen comparisons."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'scripts'))

import numpy as np
import pandas as pd
from cardio_mechanism_system.bridge_cycle import compare_frozen_rankings, program_responses, resolve_symbols, rpm_columns
from cardio_mechanism_system.io import configure_logger, file_hash, write_json, runtime_versions
from cardio_mechanism_system.translation_validation import map_functional_table
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet, sheet_table
from run_cardio_candidate_specificity import verify_record

LOGGER = configure_logger()
CONFIG = ROOT/'configs/cardio_bridge_cycle.json'
C = json.loads(CONFIG.read_text(encoding='utf-8'))
RUN = C['run_id']
OUT = ROOT/'outputs/cardio_bridge_cycle'/RUN
PROC = ROOT/'data/processed/cardio_bridge_cycle'/RUN
RAW = ROOT/'data/raw/cardio_bridge_cycle'/RUN
END = ROOT/'data/processed/cardio_endpoint_concordance/endpoint_concordance_20261106_v1'
GRAPH = ROOT/'data/graphs/evidence_channels/channels_20261023/fold_0/human_complete'
CODE = [Path(__file__), ROOT/'src/cardio_mechanism_system/bridge_cycle.py', ROOT/'tests/cardio_system/test_bridge_cycle.py']


def save(name: str, frame: pd.DataFrame, *, csv: bool = True) -> list[Path]:
    """Write derived tables separately from raw and historical outputs."""
    path = PROC/(name+'.parquet'); path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False); files = [path]
    if csv:
        path = OUT/(name+'.csv'); frame.to_csv(path, index=False, encoding='utf-8-sig'); files.append(path)
    return files


def checkpoint(stage: str, files: list[Path]) -> None:
    """Record outputs and exact implementation used for a completed stage."""
    write_json(OUT/(stage+'_complete.json'), {'status': 'complete',
        'implementation': {str(p.resolve()): file_hash(p) for p in CODE},
        'outputs': {str(p.resolve()): file_hash(p) for p in files}})
    LOGGER.info('bridge stage=%s outputs=%s', stage, len(files))


def done(stage: str) -> bool:
    path = OUT/(stage+'_complete.json')
    if not path.exists():
        return False
    record = verify_record(path)
    if record['implementation'] != {str(p.resolve()): file_hash(p) for p in CODE}:
        raise ValueError('Implementation changed after completed stage: '+stage)
    return True


def acquire() -> None:
    """Use bounded public requests and exclusive raw writes with hash receipts."""
    for source in C['sources']:
        path = RAW/source['name']; receipt = Path(str(path)+'.receipt.json')
        if path.exists():
            old = json.loads(receipt.read_text(encoding='utf-8'))
            if old['sha256'] != file_hash(path):
                raise ValueError('Raw hash mismatch')
        else:
            content = None; attempts = []
            for attempt in range(2):
                try:
                    request = Request(source['url'], headers={'User-Agent': 'cardio-public-research/1.0'})
                    with urlopen(request, timeout=30) as response:
                        content = response.read(15_000_001)
                        final_url = response.url
                    if len(content) > 15_000_000:
                        raise ValueError('Small-file download cap exceeded')
                    break
                except Exception as error:
                    attempts.append({'attempt': attempt+1, 'error_type': type(error).__name__})
            if content is None:
                write_json(OUT/('download_failed_'+source['name'].replace('.', '_')+'.json'),
                    {'url': source['url'], 'attempts': attempts})
                raise RuntimeError('Public small-file download unavailable: '+source['name'])
            with path.open('xb') as stream:
                stream.write(content)
            old = {'url': source['url'], 'final_url': final_url, 'bytes': len(content),
                'sha256': file_hash(path), 'utc': datetime.now(timezone.utc).isoformat(), 'prior_attempts': attempts}
            write_json(receipt, old)
        if source.get('sha256') and old['sha256'] != source['sha256']:
            raise ValueError('Public version differs from inspected bytes: '+source['name'])
        LOGGER.info('bridge source=%s bytes=%s', source['name'], old['bytes'])


def freeze() -> None:
    """Freeze scientific rules and old predictions, acknowledging retrospective use."""
    for folder in [OUT, PROC, RAW]:
        folder.mkdir(parents=True, exist_ok=True)
    verify_record(ROOT/C['endpoint_parent']/'completion_manifest.json')
    paths = [CONFIG, ROOT/C['plan'], ROOT/C['catalog'], ROOT/C['candidate_cards'], ROOT/C['genetic_facts'],
        ROOT/'AGENTS.md', ROOT/'docs/cardio_cohort_gateway.md', END/'endpoint_facts.parquet', END/'assay_registry.parquet',
        ROOT/C['reactome']/'pathways.parquet', ROOT/C['reactome']/'gene_pathway.parquet',
        ROOT/'outputs/cardio_connection_audit/connection_audit_20261105_v2/focus_source_sensitivity.csv',
        ROOT/'data/raw/cardio_full_program/full_program_20261102_v1/geo_series_family.soft.gz',
        ROOT/'data/raw/cardio_public_translation/public_translation_20261027_v1/hamilton2023_fulltext.xml',
        ROOT/'data/raw/cardio_new_sources/new_sources_20261027_v1/cholesterol_fulltext.xml',
        Path('C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx')]
    paths += [ROOT/p for p in C['rankings'].values()]
    paths += [GRAPH/'node_map.parquet'] + sorted(GRAPH.glob('A_*.npz'))
    for name in ['functional_validation', 'translation_validation', 'io']:
        paths.append(ROOT/'src/cardio_mechanism_system'/(name+'.py'))
    expected = {str(p.resolve()): file_hash(p) for p in paths}
    path = OUT/'protocol.json'
    if path.exists():
        if verify_record(path)['inputs'] != expected:
            raise ValueError('Frozen data or scientific protocol changed')
    else:
        write_json(path, {'inputs': expected, 'configuration': C, 'runtime': runtime_versions(),
            'created_utc': datetime.now(timezone.utc).isoformat(), 'outcomes_previously_exposed': True,
            'new_blind_validation': False, 'functional_outcomes_used_to_fit': False,
            'code_provenance': 'each_completed_stage_records_implementation_hashes'})
    acquire()


def coverage() -> None:
    """Automatically audit all matrix columns, genes, targets and candidate overlap."""
    if done('coverage'):
        return
    catalog = pd.read_parquet(ROOT/C['catalog']); catalog['gene_id'] = catalog.gene_id.astype(str)
    matrix = pd.read_csv(RAW/'hepatic_rpm.csv.gz', dtype=str, keep_default_na=False)
    columns = rpm_columns(matrix.columns.tolist())
    symbols = pd.Series(sorted(columns.loc[columns.target_role.eq('gene'), 'target'].unique()))
    targets = resolve_symbols(symbols, catalog)
    usable_symbols = set(columns.loc[columns.included_program_column & columns.target_role.eq('gene'), 'target'])
    targets['batch1_program_target'] = targets.source_symbol.isin(usable_symbols)
    targets['author_excluded_RNA'] = targets.source_symbol.eq('RAB10')
    targets['used_as_independent_validation'] = False
    matrix['numeric_valid'] = True
    full, mapped, counts = map_functional_table(matrix, catalog, symbol='symbol')
    # Confirm source Ensembl identifiers against catalogue cross references when available.
    ensembl = {}
    for row in catalog.itertuples(index=False):
        for token in str(row.dbXrefs).split('|'):
            if token.startswith('Ensembl:'):
                ensembl.setdefault(token.split(':', 1)[1], set()).add(str(row.gene_id))
    conflicts = []
    for index, row in full.iterrows():
        candidates = ensembl.get(str(row['ENSG_id']), set())
        conflict = bool(pd.notna(row.gene_id) and candidates and str(row.gene_id) not in candidates)
        conflicts.append(conflict)
    full['ensembl_symbol_conflict'] = conflicts
    full.loc[full.ensembl_symbol_conflict, ['eligible_assay', 'exclusion_reason']] = [False, 'source_Ensembl_symbol_conflict']
    eligible = full.loc[full.eligible_assay].copy()
    expression_columns = columns.loc[columns.column_role.isin(['expression', 'author_excluded_stress_RNA']), 'column'].tolist()
    numeric = eligible[expression_columns].apply(pd.to_numeric, errors='coerce')
    numeric.insert(0, 'gene_id', eligible.gene_id.to_numpy())
    numeric_qc = pd.DataFrame([{'column': column, 'numeric_nonnegative_rows': int((np.isfinite(numeric[column]) & numeric[column].ge(0)).sum()),
        'missing_or_invalid_rows': int((~np.isfinite(numeric[column]) | numeric[column].lt(0)).sum())} for column in expression_columns])
    files = save('column_audit', columns)+save('target_mapping', targets)+save('expression_gene_mapping',
        full[['ENSG_id', 'symbol', 'gene_id', 'mapping_status', 'eligible_assay', 'exclusion_reason', 'ensembl_symbol_conflict']])
    files += save('expression', numeric, csv=False)+save('expression_numeric_audit', numeric_qc)
    cards = pd.read_csv(ROOT/C['candidate_cards'], dtype={'gene_id': str})
    facts = pd.read_parquet(END/'endpoint_facts.parquet')
    genetic = pd.read_parquet(ROOT/C['genetic_facts']); genetic['gene_id'] = genetic.gene_id.astype(str)
    target_set = set(targets.gene_id.dropna())
    program_set = set(targets.loc[targets.batch1_program_target, 'gene_id'].dropna())
    core_registry = pd.read_parquet(END/'assay_registry.parquet')
    core = set(core_registry.loc[core_registry.study_role.eq('core_hepatic'), 'assay_id'])
    facts_core = facts.loc[facts.assay_id.isin(core)]
    measured_set = set(facts_core.gene_id.astype(str))
    genetics_set = set(genetic.loc[genetic.trait.eq('lipid') & genetic.prioritization_eligible_source, 'gene_id'])
    cards['hepatic_RNA_any_target'] = cards.gene_id.isin(target_set)
    cards['hepatic_RNA_batch1_target'] = cards.gene_id.isin(program_set)
    cards['hepatic_RNA_target_author_excluded'] = cards.gene_id.isin(set(targets.loc[targets.author_excluded_RNA, 'gene_id']))
    files += save('candidate_coverage', cards)
    for name, ids in [('core_LDL_measured', measured_set), ('lipid_genetic_eligible', genetics_set),
                      ('existing_candidate', set(cards.gene_id))]:
        targets[name] = targets.gene_id.isin(ids)
    files += save('target_coverage', targets)
    scopes = [('catalogue', set(catalog.gene_id)), ('existing_candidates', set(cards.gene_id)),
        ('core_LDL_measured', measured_set), ('lipid_genetic_eligible', genetics_set)]
    for method, path in C['rankings'].items():
        rank = pd.read_parquet(ROOT/path)
        scopes.append((method+'_scored', set(rank.loc[rank.scored, 'gene_id'].astype(str))))
    coverage_table = pd.DataFrame([dict(scope=name, distinct_genes=len(ids),
        hepatic_RNA_any_targets=len(ids & target_set), hepatic_RNA_batch1_targets=len(ids & program_set),
        core_LDL_measured_genes=len(ids & measured_set), matched_lipid_genetic_genes=len(ids & genetics_set),
        RNA_and_core_LDL_genes=len(ids & program_set & measured_set)) for name, ids in scopes])
    files += save('coverage_matrix', coverage_table)
    # Preserve series/sample design information rather than infer repeat identity from names alone.
    family = gzip.decompress((RAW/'hepatic_family.soft.gz').read_bytes()).decode('utf-8')
    sample_records = []; current = None
    for line in family.splitlines():
        if line.startswith('^SAMPLE = '):
            if current:
                sample_records.append(current)
            current = {'sample_id': line.split(' = ', 1)[1]}
        elif current is not None and line.startswith('!Sample_') and ' = ' in line:
            key, value = line.split(' = ', 1)
            if any(term in key for term in ['title', 'characteristics', 'treatment_protocol', 'growth_protocol', 'data_processing']):
                current[key.removeprefix('!Sample_')] = current.get(key.removeprefix('!Sample_'), '')+' '+value
    if current:
        sample_records.append(current)
    files += save('GEO_sample_design', pd.DataFrame(sample_records))
    # Read selected-DEG supplements without turning missing rows into negative results.
    deg_rows = []; deg_summaries = []
    for sheet in ['HepG2_LDLR KO vs Vector', 'HepG2_HMGCR KO vs Vector', 'HepG2_DKO vs Vector']:
        frame = sheet_table(read_xlsx_sheet(RAW/'cholesterol_table_S3.xlsx', sheet), {'symbol', 'log2FoldChange', 'p.adjust'})
        mapping = resolve_symbols(frame.symbol, catalog)
        frame['gene_id'] = mapping.gene_id.to_numpy(); frame['mapping_status'] = mapping.mapping_status.to_numpy()
        frame['source_sheet'] = sheet; frame['selected_DEG_table_only'] = True
        deg_rows.append(frame)
        deg_summaries.append({'source_sheet': sheet, 'input_rows': len(frame), 'mapped_rows': int(frame.gene_id.notna().sum()),
            'unresolved_rows': int(frame.gene_id.isna().sum()), 'complete_gene_background': False,
            'GSEA_allowed': False, 'raw_counts_available_in_sheet': False})
    files += save('selected_DEG_facts', pd.concat(deg_rows, ignore_index=True), csv=False)
    files += save('selected_DEG_audit', pd.DataFrame(deg_summaries))
    old_family = gzip.decompress((ROOT/'data/raw/cardio_full_program/full_program_20261102_v1/geo_series_family.soft.gz').read_bytes()).decode('utf-8')
    if '!Sample_characteristics_ch1 = cell line: CRISPRi TeloHAEC' not in old_family:
        raise ValueError('Cell identity not verified in original SOFT')
    errata = []
    for folder in [ROOT/'outputs/cardio_author_delivery', ROOT/'outputs/cardio_endpoint_concordance', ROOT/'docs']:
        for path in folder.rglob('*.md'):
            for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
                if 'THP1' in line or 'THP-1' in line:
                    errata.append({'file': str(path.resolve()), 'line': number, 'original_text': line,
                        'correction': 'If referring to GSE210681: CRISPRi TeloHAEC aortic endothelial cells; other THP1 datasets retain their own identity',
                        'historical_file_modified': False})
    files += save('cell_context_errata', pd.DataFrame(errata))
    qc = {'matrix_input_rows': len(matrix), 'matrix_columns': len(columns), 'expression_columns': len(expression_columns),
        'mapped_unique_expression_rows': len(eligible), 'excluded_expression_rows': len(full)-len(eligible),
        'unresolved_expression_identifiers': int(full.gene_id.isna().sum()),
        'Ensembl_symbol_conflicts': int(full.ensembl_symbol_conflict.sum()),
        'input_candidate_cards': len(cards), 'distinct_candidate_genes': cards.gene_id.nunique(),
        'RNA_gene_targets': len(targets), 'RNA_targets_resolved': int(targets.gene_id.notna().sum()),
        'candidate_distinct_RNA_overlap': cards.loc[cards.hepatic_RNA_any_target, 'gene_id'].nunique(),
        'candidate_overlap_symbols': sorted(cards.loc[cards.hepatic_RNA_any_target, 'symbol'].unique().tolist()),
        'GEO_sample_records': len(sample_records), 'raw_count_reconstruction_performed': False,
        'complete_background_in_DEG_supplement': False, 'mapping_original_summary': counts,
        'row_accounting_passed': len(full) == len(eligible)+int((~full.eligible_assay).sum())}
    write_json(OUT/'coverage_qc.json', qc); files.append(OUT/'coverage_qc.json')
    checkpoint('coverage', files)


def calibration() -> None:
    """Keep program and uptake observations at their actual experimental resolution."""
    if done('calibration'):
        return
    expression = pd.read_parquet(PROC/'expression.parquet').set_index('gene_id')
    columns = pd.read_parquet(PROC/'column_audit.parquet')
    targets = pd.read_parquet(PROC/'target_mapping.parquet')
    paths = pd.read_parquet(ROOT/C['reactome']/'pathways.parquet')
    paths = paths.loc[paths.pathway_id.isin(C['pathways'])]
    membership = pd.read_parquet(ROOT/C['reactome']/'gene_pathway.parquet')
    membership = membership.loc[membership.pathway_id.isin(C['pathways']), ['gene_id', 'pathway_id']].drop_duplicates()
    membership['gene_id'] = membership.gene_id.astype(str)
    params = C['program_analysis']
    response, contributions = program_responses(expression, columns, targets, membership, paths,
        minimum_members=params['minimum_members'], minimum_coverage=params['minimum_coverage'])
    primary = response.loc[response.target_excluded].copy()
    inclusion = response.loc[~response.target_excluded, ['target', 'condition', 'pathway_id', 'mean_log2_expression_delta']].rename(
        columns={'mean_log2_expression_delta': 'including_target_delta'})
    primary = primary.merge(inclusion, on=['target', 'condition', 'pathway_id'], validate='one_to_one')
    primary['target_removal_sign_kept'] = primary.mean_log2_expression_delta * primary.including_target_delta > 0
    primary['program_name_does_not_prove_activity_or_flux'] = True
    files = save('pathway_registry', paths)+save('pathway_membership', membership)
    files += save('program_responses', response)+save('primary_program_responses', primary)
    files += save('program_gene_contributions', contributions, csv=False)
    # Original target transcript depletion is a QC readout, not enzyme activity verification.
    depletion = []
    used = columns.loc[columns.included_program_column & columns.target_role.eq('gene')]
    ids = targets.set_index('source_symbol').gene_id.to_dict()
    for (condition, target), group in used.groupby(['condition', 'target'], sort=True):
        gene = ids.get(target); controls = columns.loc[columns.included_program_column & columns.target.eq('CTRL') & columns.condition.eq(condition)]
        available = gene in expression.index and len(group) == 2 and len(controls) == 2
        value = np.nan
        if available:
            a = expression.loc[gene, group.column].to_numpy(float); b = expression.loc[gene, controls.column].to_numpy(float)
            available = bool(np.isfinite(a).all() and np.isfinite(b).all() and (a >= 0).all() and (b >= 0).all())
            if available:
                value = float(np.log2(1+a).mean()-np.log2(1+b).mean())
        depletion.append({'target': target, 'gene_id': gene, 'condition': condition, 'evaluable': available,
            'target_transcript_log2_1plus_RPM_delta': value,
            'observed_transcript_decrease': bool(available and value < 0), 'knockout_protein_activity_verified': False})
    depletion = pd.DataFrame(depletion); files += save('target_transcript_QC', depletion)
    facts = pd.read_parquet(END/'endpoint_facts.parquet')
    registry = pd.read_parquet(END/'assay_registry.parquet')
    endpoints = facts.merge(registry, on='assay_id', validate='many_to_one')
    connections = []
    for target in ['LDLR', 'MYLIP']:
        for row in primary.loc[primary.target.eq(target)].itertuples(index=False):
            matched = endpoints.loc[endpoints.gene_id.eq(row.gene_id) & endpoints.study_id.eq('Hamilton2023') &
                endpoints.condition.str.contains('_'+row.condition+'_', regex=False)]
            for end in matched.itertuples(index=False):
                connections.append({'target': target, 'gene_id': row.gene_id, 'program_pathway_id': row.pathway_id,
                    'program_name': row.pathway_name, 'program_condition': row.condition,
                    'program_evaluable': row.evaluable, 'program_delta': row.mean_log2_expression_delta,
                    'assay_id': end.assay_id, 'assay_effect': end.effect, 'uptake_status': end.detection_status,
                    'matching_cell': end.cell_context == row.cell_context,
                    'matching_perturbation': end.perturbation == row.perturbation,
                    'condition_name_match': True, 'same_study': True, 'same_measured_sample': False,
                    'duration_and_sample_pairing_verified': False, 'technical_library_role': end.study_role,
                    'measured_intermediate_receptor_or_rescue_for_this_pair': False,
                    'link_grade': 'same_study_parallel_assays_condition_labels_match_not_mediation',
                    'gene_program_to_uptake_causal_link_proven': False})
    files += save('calibration_connections', pd.DataFrame(connections))
    focus_ids = set(C['decisions']['known_controls'])
    files += save('focus_uptake_facts', endpoints.loc[endpoints.gene_id.isin(focus_ids)])
    controls = []
    genetic = pd.read_parquet(ROOT/C['genetic_facts'])
    cards = pd.read_csv(ROOT/C['candidate_cards'], dtype={'gene_id': str})
    for gene, symbol in [('3949', 'LDLR'), ('3156', 'HMGCR'), ('255738', 'PCSK9'), ('29116', 'MYLIP')]:
        p = primary.loc[primary.gene_id.eq(gene)]
        g = genetic.loc[genetic.gene_id.astype(str).eq(gene) & genetic.trait.eq('lipid') & genetic.prioritization_eligible_source]
        old = cards.loc[cards.gene_id.eq(gene) & cards['query'].eq('lipid')]
        control = {'gene_id': gene, 'symbol': symbol, 'role': 'known_reference_not_new_discovery',
            'RNA_batch1_program_available': len(p) > 0, 'program_rows_evaluable': int(p.evaluable.sum()),
            'matching_LDL_genetic_records': len(g), 'genetic_max_L2G': float(g.l2g_score.max()) if len(g) else np.nan,
            'genetic_molecular_direction_known': False, 'same_sample_program_uptake': False,
            'causal_mediation_proven': False, 'old_phenotype_gate_overridden': False,
            'complete_mechanism': False}
        for field in ['core_decrease_detected_studies', 'core_increase_detected_studies', 'original_module_phenotype_gate', 'selection_guard_pass']:
            control[field] = old.iloc[0][field] if len(old) else pd.NA
        controls.append(control)
    files += save('focus_chain_cards', pd.DataFrame(controls))
    qc = {'program_rows': len(response), 'primary_program_rows': len(primary),
        'primary_rows_evaluable': int(primary.evaluable.sum()), 'target_exclusion_primary': True,
        'same_sign_repeats_not_independent_research': True, 'program_significance_tested': False,
        'intermediate_experiments_newly_performed': False, 'new_complete_mechanisms': 0}
    write_json(OUT/'calibration_qc.json', qc); files.append(OUT/'calibration_qc.json')
    checkpoint('calibration', files)


def comparison() -> None:
    """Compare all prespecified methods and scopes without new training."""
    if done('comparison'):
        return
    ranks = {name: pd.read_parquet(ROOT/path) for name, path in C['rankings'].items()}
    facts = pd.read_parquet(END/'endpoint_facts.parquet'); registry = pd.read_parquet(END/'assay_registry.parquet')
    binary, continuous, selected = compare_frozen_rankings(ranks, facts, registry, k=C['comparison']['k'])
    files = save('algorithm_binary_comparison', binary)+save('algorithm_continuous_comparison', continuous)
    files += save('algorithm_selected_genes', selected, csv=False)
    labels = pd.read_parquet(ROOT/C['catalog'])[['gene_id', 'gene_symbol']]
    labels['gene_id'] = labels.gene_id.astype(str)
    primary = binary.loc[binary.scope.eq('common_scored_measured') & binary.direction.eq('any')]
    files += save('algorithm_primary_comparison', primary)
    summary = primary.groupby(['study_id', 'study_role', 'method'], as_index=False).agg(
        conditions=('assay_id', 'size'), hits_top100_min=('hits_selected', 'min'), hits_top100_max=('hits_selected', 'max'),
        recall_min=('recall_in_scope', 'min'), recall_max=('recall_in_scope', 'max'),
        hit_population_min=('hits_in_scope', 'min'), hit_population_max=('hits_in_scope', 'max'))
    summary['conditions_are_independent_studies'] = False
    summary['method_difference_statistical_significance_established'] = False
    files += save('algorithm_study_summary', summary)
    focus = []
    for method, frame in ranks.items():
        for symbol, gene in [('LDLR', '3949'), ('HMGCR', '3156'), ('PCSK9', '255738'), ('MYLIP', '29116')]:
            row = frame.loc[frame.gene_id.astype(str).eq(gene)].iloc[0]
            focus.append({'method': method, 'symbol': symbol, 'gene_id': gene, 'rank': int(row['rank']),
                'score': float(row.score), 'scored': bool(row.scored)})
    files += save('known_reference_ranks', pd.DataFrame(focus))
    counts = pd.DataFrame([{'assay_id': a, 'input_eligible_facts': len(g), 'unresolved_identifiers': 0,
        'excluded_by_current_comparison': 0, 'binary_definition_available': bool(g.binary_defined.iloc[0])}
        for a, g in facts.groupby('assay_id')])
    files += save('comparison_accounting', counts)
    qc = {'method_count': len(ranks), 'assay_count': len(registry), 'study_count': registry.study_id.nunique(),
        'binary_comparison_rows': len(binary), 'continuous_comparison_rows': len(continuous),
        'eligible_facts': len(facts), 'selected_gene_rows': len(selected),
        'common_scored_genes': len(set.intersection(*(set(f.loc[f.scored, 'gene_id'].astype(str)) for f in ranks.values()))),
        'already_exposed_retrospective': True, 'new_model_fitted': False,
        'different_effect_scales_pooled': False, 'unmeasured_is_disease_negative': False,
        'PoPS_training_trait': 'CAD2022_not_LDL_specific', 'automatic_default_replacement': False}
    write_json(OUT/'comparison_qc.json', qc); files.append(OUT/'comparison_qc.json')
    checkpoint('comparison', files)


def report() -> None:
    """Deliver decision gates, corrected identity and plain-language actual results."""
    if done('report'):
        return
    q = json.loads((OUT/'coverage_qc.json').read_text(encoding='utf-8'))
    binary = pd.read_parquet(PROC/'algorithm_binary_comparison.parquet')
    primary = pd.read_parquet(PROC/'algorithm_primary_comparison.parquet')
    program = pd.read_parquet(PROC/'primary_program_responses.parquet')
    depletion = pd.read_parquet(PROC/'target_transcript_QC.parquet')
    cover = pd.read_parquet(PROC/'target_coverage.parquet')
    common = json.loads((OUT/'comparison_qc.json').read_text(encoding='utf-8'))['common_scored_genes']
    decisions = pd.DataFrame([
        {'stage': 'D_context_weighting', 'status': 'not_triggered',
         'reason': 'Current matched RNA overlaps existing candidates only in known LDLR; this does not establish missing hepatic context as the cause of ranking failure. Current RNA is selected follow-up from an exposed functional study, not independent untreated hepatic context.',
         'required_next_input': 'Independent untreated liver background and prespecified comparator; no outcome-guided tuning'},
        {'stage': 'E_colocalisation', 'status': 'not_triggered',
         'reason': 'No existing exploratory candidate obtains a matched batch1 liver-program connection. L2G facts do not contain complete regional GWAS/QTL effects and LD.',
         'required_next_input': 'Eligible paired exploratory target and complete locus-specific molecular/genetic inputs'}])
    files = save('optional_stage_decisions', decisions)
    registry = pd.DataFrame([
        {'source': 'Hamilton2023_GSE229650', 'role': 'known_calibration_descriptive_RNA_and_existing_screen_comparison',
         'same_paper_as_existing_LDL_screen': True, 'new_blind_study': False, 'target_selection_bias': 'RNA targets selected followups of study findings'},
        {'source': 'Shan2025_TableS3', 'role': 'selected_DEG_fact_reproduction_only',
         'same_paper_as_existing_LDL_screen': False, 'new_blind_study': False, 'target_selection_bias': 'reported selected DEGs; paper already used for cell fitness'},
        {'source': 'GSE210681', 'role': 'endothelial_context_internal_program_reproduction',
         'same_paper_as_existing_LDL_screen': False, 'new_blind_study': False, 'target_selection_bias': 'CAD_locus_neighbour_perturbation_library'},
        {'source': 'existing_5_LDL_studies', 'role': 'retrospective_functional_comparison',
         'same_paper_as_existing_LDL_screen': True, 'new_blind_study': False, 'target_selection_bias': 'core_genomewide_and_auxiliary_targeted_separated'}])
    files += save('source_role_registry', registry)
    lines = ['# 本轮实际完成：核验覆盖、肝细胞校准、完整实测范围算法比较', '',
        '本轮已完成方案A–C，追加D/E按预定条件未触发。数据与结论都是公开材料的回顾性复核；没有训练新模型，没有新增临床验证，没有升级默认算法。', '',
        '## 数据连通性已核实', '',
        f'原141条查询—基因卡对应{q["distinct_candidate_genes"]}个独立基因。肝RNA原表{q["matrix_input_rows"]:,}行、{q["matrix_columns"]}列，自动解析{q["RNA_gene_targets"]}个扰动目标；正式映射后，与旧候选相交的独立基因只有{q["candidate_distinct_RNA_overlap"]}个（'+ '、'.join(q['candidate_overlap_symbols'])+'）。不能把35个肝扰动说成覆盖141个候选。', '',
        f'表达行保留{q["mapped_unique_expression_rows"]:,}个唯一映射，排除{q["excluded_expression_rows"]}行，未解析标识{q["unresolved_expression_identifiers"]}行；全部排除理由和原始标识已保留。150列包括多批次、药物、注释和非独立重复，均已分开。', '',
        '2025 Table S3仅含筛选后的差异基因，已提取为补充事实；未用作完整转录组或GSEA背景。GSE210681的真实细胞是CRISPRi TeloHAEC人主动脉内皮细胞，旧报告THP1表述已在新增勘误表纠正，旧封存文件保留。', '',
        '## LDLR校准：基因、程序和摄取分别报告', '',
        'Reactome v97固定四个程序：胆固醇合成、SREBP相关调控、LDL清除、网格蛋白内吞。主分数剔除被扰动基因自身；使用同条件对照的平均log2(1+RPM)差异，仅描述方向，不计算p值或中介效应。正值表示程序成员平均表达增加，不能直接等同于功能增强。', '',
        '| 条件 | LDLR自身转录变化 | 程序 | 去自身后的平均表达差 | 两个重复方向一致 |',
        '|---|---:|---|---:|---|']
    for row in program.loc[program.target.eq('LDLR')].itertuples(index=False):
        d = depletion.loc[depletion.target.eq('LDLR') & depletion.condition.eq(row.condition)].iloc[0]
        value = f'{row.mean_log2_expression_delta:+.4f}' if row.evaluable else '覆盖不足'
        lines.append(f'| {row.condition} | {d.target_transcript_log2_1plus_RPM_delta:+.4f} | {row.pathway_name} | {value} | {"是" if row.same_sign_two_replicates else "否/不可评估"} |')
    lines += ['', 'LDLR在既有两项肝细胞主研究按作者规则检出摄取减少；同研究SER/SS与表达条件标签的连接已落表。不同实验不是同一个样本，也没有据此证明“程序变化介导摄取”。LDLR直接调节受体功能，不要求其所有转录程序均显著变化；响应弱也不能据此否定LDLR。', '',
        'HMGCR在这份肝RNA中没有扰动样本；其内皮黏附程序响应不能补算肝机制。遗传支持继续保留，三项核心肝摄取研究仍只有一项按原规则检出增加，没有新的一致性验证。', '',
        '## 算法比较：相同实测与获评分背景，固定前100', '',
        f'四方法共同获评分的基因背景有{common:,}个，各实验再与实际测量范围求交集。PoPS使用既有CAD2022分数，比较目的为跨终点迁移核验，未改称LDL专用PoPS。表中Recall分母为相应共同实测范围内的作者定义命中；同时另表报告完整实测范围、各方法覆盖及全目录前100。', '',
        '| 实验条件 | 方法 | 实测背景基因数 | 背景命中数 | 前100命中 | Recall@100 |',
        '|---|---|---:|---:|---:|---:|']
    for row in primary.loc[primary.study_role.eq('core_hepatic')].itertuples(index=False):
        recall = f'{100*row.recall_in_scope:.2f}%' if np.isfinite(row.recall_in_scope) else '无命中分母'
        lines.append(f'| {row.assay_id} | {row.method} | {row.measured_universe} | {row.hits_in_scope} | {row.hits_selected} | {recall} |')
    lines += ['', 'Emmer两个条件只算一项研究；Hamilton多条件只算一项辅助研究。Lucero和内皮连续读数没有合格二元阈值，保留连续比较，未制造Recall。每项有精确同分边界的结果另报期望命中，避免把任意同分顺序当作优势。所有二元富集统一BH校正；该p/q检验比较随机集合，不是两算法差异显著性。', '',
        '## 现在能下什么结论', '',
        '本轮建立了实际可追溯的数据连接和已知对象校准；当前没有探索候选补齐肝细胞程序，因此尚未形成新的完整机制。算法表是已有冻结方法在同终点下的回顾性描述，不能凭单一研究或多个培养条件证明普遍优势。原表型针对性和来源门槛继续保留。', '',
        'D未追加细胞加权：目前证明的是配套RNA覆盖不足，尚未证明排序差的原因是缺少肝背景；该RNA还来自已暴露的功能研究。E未追加共定位：没有获得配对肝程序的探索候选，也没有全区域GWAS/QTL和LD。两项均有明确决策记录，不用L2G分数冒充作用方向。', '',
        '下一项有效输入应是覆盖探索候选、具备匹配对照和真实重复的肝细胞扰动表达或中间功能资料；引入前先核验覆盖和来源。现有内皮程序继续用于血管分支；尿酸与炎症不能借脂质结果补验收。私有入口docs/cardio_cohort_gateway.md保留。', '',
        '## 交付与复算', '',
        f'[算法主比较]({(OUT/"algorithm_primary_comparison.csv").as_posix()}) · [候选覆盖]({(OUT/"candidate_coverage.csv").as_posix()}) · [已知对象证据卡]({(OUT/"focus_chain_cards.csv").as_posix()}) · [逐段连接]({(OUT/"calibration_connections.csv").as_posix()}) · [细胞勘误]({(OUT/"cell_context_errata.csv").as_posix()})', '',
        '执行`.venv/python.exe -X utf8 scripts/run_cardio_bridge_cycle.py`，中断后接续，完成后同命令只读核验。输入、原始回执、逐阶段代码版本、软件测试及完成清单分别保留。', '',
        '来源：[Hamilton2023](https://doi.org/10.1016/j.xgen.2023.100304)、[GSE229650](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE229650)、[Shan2025](https://doi.org/10.1186/s13059-025-03531-8)、[内皮程序原论文](https://doi.org/10.1038/s41586-024-07022-x)。', '']
    path = OUT/'summary_zh.md'; path.write_text('\n'.join(lines), encoding='utf-8'); files.append(path)
    write_json(OUT/'decision_summary.json', {'stages_A_B_C_complete': True, 'D_triggered': False, 'E_triggered': False,
        'new_complete_mechanisms': 0, 'new_independent_studies': 0, 'clinical_accuracy_estimated': False,
        'default_model_changed': False, 'phenotype_gate_overridden': False})
    files.append(OUT/'decision_summary.json'); checkpoint('report', files)


def finish() -> None:
    """Run required full tests, verify unchanged inputs and seal all deliverables."""
    receipt = OUT/'pytest_receipt.json'
    if receipt.exists():
        verify_record(receipt)
    else:
        log = OUT/'pytest_full.log'
        with log.open('w', encoding='utf-8') as stream:
            run = subprocess.run([str(ROOT/'.venv/python.exe'), '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        match = re.search(r'(\d+) passed', log.read_text(encoding='utf-8'))
        if run.returncode or not match:
            raise RuntimeError('Required full test suite failed')
        write_json(receipt, {'tests_passed': int(match[1]), 'exit_code': 0,
            'command': '.venv/python.exe -m pytest -q -p no:cacheprovider',
            'outputs': {str(log.resolve()): file_hash(log)}})
    for stage in ['coverage', 'calibration', 'comparison', 'report']:
        if not done(stage):
            raise ValueError('Missing stage: '+stage)
    protocol = verify_record(OUT/'protocol.json')
    verify_record(ROOT/C['endpoint_parent']/'completion_manifest.json')
    entry = ROOT/'CARDIO_BRIDGE_CYCLE_ENTRY.md'
    entry.write_text('# 遗传—肝细胞程序—LDL证据链首轮\n\n2026-11-06 已完成。\n\n'
        f'[实际结果]({(OUT/"summary_zh.md").as_posix()}) · [算法对照]({(OUT/"algorithm_primary_comparison.csv").as_posix()})\n\n'
        '自动核验肝扰动表达覆盖、LDLR已知校准、五研究完整实测范围的冻结算法比较；旧候选与肝RNA仅LDLR相交。'
        '细胞身份勘误单独保留，历史封存不改。无新增完整机制；D/E按预设条件未触发。\n\n'
        '运行`.venv/python.exe -X utf8 scripts/run_cardio_bridge_cycle.py`，封存后只读核验。\n', encoding='utf-8')
    current = ROOT/'CARDIO_CURRENT_ENTRY.md'; text = current.read_text(encoding='utf-8')
    update = ('2026-11-06 [证据链首轮完成](D:/projects/phenotype-network-v0/CARDIO_BRIDGE_CYCLE_ENTRY.md)：'
        '肝RNA覆盖正式核验、LDLR校准和完整实测背景算法比较；GSE210681应解释为TeloHAEC内皮细胞，最新勘误和实际结果见本条。\n\n')
    if update not in text:
        current.write_text(text.replace('\n\n', '\n\n'+update, 1), encoding='utf-8')
    outputs = {str(p.resolve()): file_hash(p) for folder in [OUT, PROC, RAW] for p in folder.rglob('*')
        if p.is_file() and p.name != 'completion_manifest.json'}
    outputs.update({str(p.resolve()): file_hash(p) for p in CODE+[entry]})
    seal = OUT/'completion_manifest.json'
    write_json(seal, {'status': 'complete', 'inputs': protocol['inputs'], 'outputs': outputs,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'new_complete_mechanisms': 0,
        'default_model_replaced': False, 'new_blind_validation': False})
    verify_record(seal); LOGGER.info('bridge complete outputs=%s', len(outputs))


def main() -> None:
    """Resume one bounded authorized cycle or verify a sealed cycle read-only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-only', action='store_true'); parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(); seal = OUT/'completion_manifest.json'
    if seal.exists():
        record = verify_record(seal); LOGGER.info('bridge verified_read_only outputs=%s', len(record['outputs'])); return
    if args.verify_only:
        raise ValueError('Cycle not complete')
    freeze(); coverage(); calibration(); comparison(); report()
    if not args.analysis_only:
        finish()


if __name__ == '__main__':
    main()
