"""Independently reconstruct numeric results from GEO sample VALUE tables."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT/'.venv/Library/bin')+os.pathsep+os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from cardio_mechanism_system.io import file_hash, write_json, configure_logger
from run_cardio_candidate_specificity import verify_record


def main() -> None:
    c = json.loads((ROOT/'configs/cardio_perturbation_transcriptome.json').read_text(encoding='utf-8'))
    raw = ROOT/'data/raw/cardio_perturbation_transcriptome'/c['run_id']
    proc = ROOT/'data/processed/cardio_perturbation_transcriptome'/c['run_id']
    out = ROOT/'outputs/cardio_perturbation_transcriptome'/c['run_id']
    verify_record(out/'analysis_protocol.json')
    verify_record(out/'analysis_complete.json')
    # Independent SOFT parser, not the production series-matrix parser.
    values, current, active = {}, None, False
    with gzip.open(raw/'GSE221582_family.soft.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            line = line.rstrip('\r\n')
            if line.startswith('^SAMPLE = '):
                current = line.split(' = ')[1]
                values[current] = {}
            elif line == '!sample_table_begin':
                active = True
            elif line == '!sample_table_end':
                active = False
            elif active and not line.startswith('ID_REF'):
                parts = line.split('\t')
                assert len(parts) == 3 and parts[0] not in values[current]
                values[current][parts[0]] = float(parts[1])
    source = pd.DataFrame(values)
    probe = pd.read_parquet(proc/'probe_expression_author_RMA.parquet').set_index('probe_id')
    np.testing.assert_allclose(source.loc[probe.index, probe.columns], probe, rtol=0, atol=1e-10)
    assert source.shape == probe.shape == (24351, 15)
    audit = pd.read_parquet(proc/'probe_mapping_audit.parquet')
    accepted = audit.loc[audit.used_for_gene_expression]
    by_gene = {}
    for gene_id, group in accepted.groupby('gene_id'):
        by_gene[gene_id] = source.loc[group.probe_id].to_numpy().mean(axis=0)
    independent = pd.DataFrame.from_dict(by_gene, orient='index', columns=source.columns)
    expression = pd.read_parquet(proc/'gene_expression_author_RMA.parquet').set_index('gene_id')
    np.testing.assert_allclose(independent.loc[expression.index, expression.columns], expression, rtol=0, atol=1e-12)
    assert expression.shape == (18288, 15)
    # Important single/multigene probe identities are checked directly from source annotation.
    text = gzip.decompress((raw/'GSE221582_family.soft.gz').read_bytes()).decode('utf-8')
    dhcr_line = next(line for line in text.splitlines() if line.startswith('TC0100014276.hg.1\t'))
    assert '(DHCR24), mRNA.' in dhcr_line and 'Acc:HGNC:2859' in dhcr_line
    assert accepted.loc[accepted.gene_id.eq('1718'), 'probe_id'].tolist() == ['TC0100014276.hg.1']
    ldlr = audit.loc[audit.probe_id.eq('TC1900007012.hg.1')].iloc[0]
    assert ldlr.mapping_status == 'ambiguous_multiple_genes' and not ldlr.used_for_gene_expression
    samples = pd.read_parquet(proc/'sample_design.parquet')
    assert samples.primary_analysis.sum() == 12
    assert not samples.loc[samples.target.eq('HSD17B7'), 'primary_analysis'].any()
    control = samples.loc[samples.role.eq('control'), 'sample_id'].tolist()
    responses = pd.read_parquet(proc/'program_responses.parquet')
    membership = pd.read_parquet(ROOT/c['reactome']/'gene_pathway.parquet')
    members = pd.read_parquet(proc/'program_member_audit.parquet')
    for row in responses.itertuples(index=False):
        target = samples.loc[samples.target.eq(row.target), 'sample_id'].tolist()
        requested = set(membership.loc[membership.pathway_id.eq(row.pathway_id), 'gene_id'].astype(str))-{row.target_gene_id}
        actual = members.loc[members.target.eq(row.target) & members.pathway_id.eq(row.pathway_id)]
        assert set(actual.gene_id) == requested and row.target_gene_id not in set(actual.gene_id)
        present = sorted(requested & set(independent.index))
        assert row.measured_genes == len(present)
        if row.evaluable:
            means = independent.loc[present, control+target].to_numpy().mean(axis=0)
            expected = means[3:].mean()-means[:3].mean()
            assert np.isclose(row.delta_log2, expected, atol=1e-12)
            sensitivities = [np.delete(means[3:], a).mean()-np.delete(means[:3], b).mean() for a in range(3) for b in range(3)]
            assert np.isclose(row.drop_one_each_min, min(sensitivities), atol=1e-12)
            assert np.isclose(row.drop_one_each_max, max(sensitivities), atol=1e-12)
    effects = pd.read_parquet(proc/'gene_effects.parquet')
    for target, group in effects.groupby('perturbed_target'):
        ids = samples.loc[samples.target.eq(target), 'sample_id'].tolist()
        expected = independent.loc[group.gene_id, ids].mean(axis=1).to_numpy()-independent.loc[group.gene_id, control].mean(axis=1).to_numpy()
        np.testing.assert_allclose(group.delta_log2, expected, rtol=0, atol=1e-12)
    original = pd.read_csv(ROOT/c['candidates'], dtype={'gene_id': str})
    cards = pd.read_parquet(proc/'candidate_cards.parquet')
    pd.testing.assert_frame_equal(original, cards[original.columns])
    assert cards.loc[cards.transcriptome_GSE221582_direct_target, 'symbol'].tolist() == ['DHCR24']
    assert len(cards) == 141 and cards.gene_id.nunique() == 104
    assert not cards.transcriptome_complete_mechanism.any() and not cards.transcriptome_same_sample_LDL_uptake.any()
    assert not responses.independent_replication.any() and responses.statistically_significant.isna().all()
    genetics = pd.read_parquet(proc/'focus_genetic_facts.parquet')
    assert len(genetics) == 0
    old = pd.read_parquet(proc/'existing_uptake_crosscheck.parquet')
    core = old.loc[old.study_role.eq('core_hepatic')]
    assert core.study_id.nunique() == 3
    assert core.loc[core.binary_defined, 'study_id'].nunique() == 2
    assert not (core.detected_increase.fillna(False) | core.detected_decrease.fillna(False)).any()
    meta = json.loads((raw/'PIE_meta_pinned.json').read_text(encoding='utf-8'))
    ctx = np.load(raw/'PIE_ctx_ids.npy', allow_pickle=False)
    perts = np.load(raw/'PIE_pert_ids.npy', allow_pickle=False)
    subset = set(perts[ctx == meta['context_to_id']['hepg2']])
    covered = {key for key, value in meta['pert_to_id'].items() if value in subset}
    coverage = pd.read_parquet(proc/'PIE_target_coverage.parquet')
    assert set(coverage.loc[coverage.PIE_joint_HepG2_target_index, 'symbol']) == set(coverage.symbol) & covered
    assert not set(c['priority_genes']) & covered
    assert not coverage.expression_downloaded_this_cycle.any()
    inputs = {str(p.resolve()): file_hash(p) for folder in [proc, raw] for p in folder.glob('*') if p.is_file()}
    inputs[str((out/'analysis_complete.json').resolve())] = file_hash(out/'analysis_complete.json')
    write_json(out/'independent_review.json', {'status': 'passed', 'inputs': inputs,
        'checks': ['SOFT_VALUE_vs_series_full_probe_matrix', 'all_gene_mean_aggregation',
            'DHCR24_identity_and_LDLR_multigene_ambiguity', 'all_gene_effects_from_SOFT',
            'fixed_target_excluded_program_means_and_9_sensitivities', 'cultures_not_independent_clones',
            'all_old_candidate_fields_preserved', 'no_genetic_or_uptake_upgrade',
            'HepG2_joint_target_coverage_not_feature_axis'], 'probe_values_checked': int(probe.size)})
    configure_logger().info('independent transcriptome numeric review passed values=%s', probe.size)


if __name__ == '__main__':
    main()
