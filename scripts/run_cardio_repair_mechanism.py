"""Compare frozen cNMF connected components with the original Leiden selector."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT / '.venv/Library/bin') + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.program_repair import member_signature, program_components, program_gene_scores
from cardio_mechanism_system.trait_cells import module_statistic, paired_perturbations
from cardio_mechanism_system.branch_modules import match_trials, summarize_stability
from cardio_mechanism_system.source_compare import harmonic_kernel, batched_clamped
from cardio_mechanism_system.simplified import clamped_diffusion, current_paths, clamped_node_contributions
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from run_cardio_trait_cells_mechanism import Pilot, check_receipt

LOGGER = logging.getLogger(__name__)
METHODS = ['M0_Leiden', 'M1_program_connected']


class Repair:
    def __init__(self) -> None:
        self.c = json.loads((ROOT / 'configs/cardio_repair_program.json').read_text(encoding='utf8'))
        self.p = Pilot(); self.proc, self.out = ROOT / self.c['processed'], ROOT / self.c['output']
        if not check_receipt(self.out / 'programs_complete.json'): raise ValueError('Finish frozen program fit first')
        self.weights = pd.concat([pd.read_parquet(self.proc / 'programs' / ct.replace(' ', '_') / 'gene_weights.parquet')
                                  for ct in self.c['programs']['cell_types']], ignore_index=True)
        self.original = self.p.original; self.kernel = self.p.kernels['A_original']
        self.nodes = self.p.nodes; self.queries = self.p.c['queries']
        self.potentials = {q['name']: self.p.solve(self.kernel, q) for q in self.queries}
        inputs = [ROOT / 'configs/cardio_repair_program.json', ROOT / self.c['plan'], Path(__file__),
            ROOT / 'src/cardio_mechanism_system/program_repair.py', self.out / 'programs_complete.json',
            self.out / 'program_fit_protocol_v2.json', ROOT / self.c['parent_seal']]
        inputs += [self.proc / 'programs' / ct.replace(' ', '_') / 'gene_weights.parquet' for ct in self.c['programs']['cell_types']]
        inputs += [ROOT / f'data/processed/cardio_public_background/public_background_20261101_v1/pools/{q["name"]}.parquet' for q in self.queries]
        record = {'inputs': {str(p.resolve()): digest_file(p) for p in inputs},
            'settings': self.c['mechanism'], 'M1_connectivity': 'induced_gene_gene_actual_edges_only_no_pathway_bridging',
            'M1_all_frozen_program_components_retained_before_score_ranking': True,
            'no_external_outcomes_used_in_selection': True, 'program_mean_reference': 'equal_member_weights_projection_of_original_potential',
            'matched_HPO_draws': 199, 'family': '4_queries_x2_methods_BH_plus_module_maximum_statistic_null',
            'negative_or_non_specific_components_retained_in_results': True}
        protocol = self.out / 'mechanism_protocol_v2.json'
        if protocol.exists():
            if json.loads(protocol.read_text(encoding='utf8')) != record: raise ValueError('Frozen repair inputs changed')
        else: save_json(protocol, record)

    def save(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.proc / (name + '.parquet'); path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False); return path

    def complete(self, stage: str, paths: list[Path]) -> None:
        save_json(self.out / (stage + '_complete.json'), {'status': 'complete',
            'outputs': {str(p.resolve()): digest_file(p) for p in paths}})

    def found(self, scores: np.ndarray, graph: dict, method: str, seed: int | None = None) -> pd.DataFrame:
        if method == METHODS[0]:
            frame = self.p.found(scores, graph, seed)
            frame['program_id'] = None
            frame['module_signature'] = frame.gene_ids.map(lambda v: member_signature(list(v)))
        else:
            frame, _ = program_components(self.weights, self.nodes, graph['gene_gene'], scores)
        frame['module_statistic'] = module_statistic(frame, scores, self.nodes)
        return frame.sort_values(['module_statistic', 'module_id'], ascending=[False, True]).reset_index(drop=True)

    def candidates(self) -> None:
        if check_receipt(self.out / 'candidates_complete.json'): return
        rows, ranks, reproduction, components = [], [], [], []
        for q in self.queries:
            query = q['name']; scores = self.potentials[query]
            old = pd.read_parquet(ROOT / self.c['trait_data'] / f'potentials/{query}/A_original.parquet').potential.to_numpy()
            error = float(np.abs(old - scores).max())
            if error > 1e-12: raise ValueError('Baseline failed exact reproduction')
            reproduction.append({'query': query, 'baseline_potential_max_error': error})
            for method in METHODS:
                frame = self.found(scores, self.original, method)
                frame['query'] = query; frame['method'] = method
                frame['module_key'] = query + '|' + method + '|' + frame.module_id
                rows.append(frame)
            _, audit = program_components(self.weights, self.nodes, self.original['gene_gene'], scores)
            audit['query'] = query; components.append(audit)
            g = self.nodes.iloc[self.p.gix].node_id.astype(str)
            f = program_gene_scores(self.weights, pd.Series(scores[self.p.gix], index=g))
            f['query'] = query; ranks.append(f)
        self.complete('candidates', [self.save('base_modules', pd.concat(rows, ignore_index=True)),
            self.save('gene_rankings', pd.concat(ranks, ignore_index=True)),
            self.save('program_component_membership_audit', pd.concat(components, ignore_index=True)),
            self.save('baseline_reproduction', pd.DataFrame(reproduction))])
        LOGGER.info('M0/M1 candidates frozen')

    def nulls(self) -> None:
        if check_receipt(self.out / 'HPO_null_complete.json'): return
        base = pd.read_parquet(self.proc / 'base_modules.parquet'); files = []; all_rows = []
        for q in self.queries:
            query = q['name']
            pool = pd.read_parquet(ROOT / f'data/processed/cardio_public_background/public_background_20261101_v1/pools/{query}.parquet')
            pool = pool.loc[pool.role.eq('evaluation')].reset_index(drop=True)
            if len(pool) != 199: raise ValueError('Expected 199 frozen evaluation HPO queries')
            for offset in range(0, len(pool), 16):
                name = f'HPO_null/{query}_{offset:03d}'; path = self.proc / (name + '.parquet')
                if path.exists(): frame = pd.read_parquet(path)
                else:
                    batch = pool.iloc[offset:offset + 16]
                    seeds = np.column_stack([self.p.vector({'hpo_ids': row.hpo_ids, 'weights': row.weights}) for row in batch.itertuples()])
                    scores, diagnostics = batched_clamped(self.kernel, seeds, **self.p.b['diffusion'])
                    result = []
                    for j, row in enumerate(batch.itertuples()):
                        for method in METHODS:
                            found = self.found(scores[:, j], self.original, method)
                            result.append({'query': query, 'method': method, 'draw': int(row.draw),
                                'hpo_ids': list(row.hpo_ids), 'module_count': len(found),
                                'maximum_statistic': float(found.module_statistic.max()) if len(found) else 0.,
                                'complete_new_selection_rerun': True, 'free_equation_residual': diagnostics['free_equation_max_residual']})
                    frame = pd.DataFrame(result); self.save(name, frame)
                files.append(path); all_rows.append(frame)
                if offset % 64 == 0: LOGGER.info('matched HPO complete selection %s %d/199', query, min(offset + 16, 199))
        controls = pd.concat(all_rows, ignore_index=True); tests, registries = [], []
        for (query, method), group in base.groupby(['query', 'method'], sort=True):
            values = controls.loc[controls['query'].eq(query) & controls.method.eq(method), 'maximum_statistic'].to_numpy()
            if len(values) != 199: raise ValueError('Missing full selection null runs')
            g = group.copy()
            g['HPO_maximum_FWER_p'] = g.module_statistic.map(lambda v: (1 + int((values >= v).sum())) / 200)
            registries.append(g)
            tests.append({'query': query, 'method': method, 'observed_maximum': float(group.module_statistic.max()),
                'p_value': float(g.HPO_maximum_FWER_p.min()), 'null_draws': len(values), 'matched_pool_role': 'evaluation'})
        test = pd.DataFrame(tests)
        if len(test) != 8: raise ValueError('Missing major comparison hypothesis')
        test['q_value'] = benjamini_hochberg(test.p_value)
        registry = pd.concat(registries, ignore_index=True)
        registry['HPO_module_q'] = benjamini_hochberg(registry.HPO_maximum_FWER_p)
        registry = registry.merge(test[['query', 'method', 'q_value']].rename(columns={'q_value': 'HPO_profile_q'}), on=['query', 'method'], validate='many_to_one')
        registry['passes_phenotype_gate'] = registry.HPO_profile_q.le(.05) & registry.HPO_module_q.le(.05)
        self.complete('HPO_null', files + [self.save('HPO_nulls', controls), self.save('HPO_tests', test), self.save('tested_modules', registry)])

    def stability(self) -> None:
        if check_receipt(self.out / 'stability_complete.json'): return
        base = pd.read_parquet(self.proc / 'tested_modules.parquet'); files, matches = [], []
        settings = {'graph_modes': ['edge_noise', 'network_subsample'], 'runs_per_mode': 20, 'random_seed_runs': 10,
            'threshold_mode_mean_jaccard': .6, 'core_frequency': .8, 'minimum_core_genes': 5}
        for mode, repeats, start in [('edge_noise', 20, 2000), ('network_subsample', 20, 3000), ('algorithm_seed', 10, 4000)]:
            for run in range(repeats):
                name = f'stability/{mode}_{run:02d}'; path = self.proc / (name + '.parquet')
                if path.exists(): found_all = pd.read_parquet(path)
                else:
                    if mode == 'algorithm_seed': graph, kernel = self.original, self.kernel
                    else:
                        graph = paired_perturbations({'same_graph': self.original}, np.random.default_rng(self.c['seed'] + start + run),
                            mode=mode, drop_fraction=self.p.b['stability']['drop_fraction'], noise_sigma=self.p.b['stability']['edge_noise_sigma'])['same_graph']
                        kernel = harmonic_kernel(compose_transition_matrix(graph, self.p.b['relation_budget']))
                    parts = []
                    for q in self.queries:
                        scores = self.potentials[q['name']] if mode == 'algorithm_seed' else self.p.solve(kernel, q)
                        for method in METHODS:
                            found = self.found(scores, graph, method, self.c['seed'] + run + 1 if mode == 'algorithm_seed' else None)
                            found['query'] = q['name']; found['method'] = method; parts.append(found)
                    found_all = pd.concat(parts, ignore_index=True); self.save(name, found_all)
                files.append(path)
                for (query, method), group in base.groupby(['query', 'method'], sort=True):
                    trial = found_all.loc[found_all['query'].eq(query) & found_all.method.eq(method)]
                    matches.extend({**r, 'query': query, 'method': method, 'run': run, 'mode': mode, 'effective_perturbation': True} for r in match_trials(group, trial))
                if (run + 1) % 5 == 0: LOGGER.info('shared graph stability %s %d/%d', mode, run + 1, repeats)
        match = pd.DataFrame(matches); summaries, frequencies = [], []
        for (query, method), group in base.groupby(['query', 'method'], sort=True):
            m = match.loc[match['query'].eq(query) & match.method.eq(method)]
            summary, freq = summarize_stability(group, m, settings, method='weighted_leiden')
            summary['algorithm_seed_is_determinism_only'] = method == METHODS[1]
            summary['passes_computational_gates'] = summary.passes_graph_and_seed_gate & summary.passes_phenotype_gate
            summary['validated_mechanism'] = False
            summary['hpo_dropout_status'] = 'not_evaluable_single_HPO' if query != 'lipid_inflammation' else 'not_an_interaction_test'
            freq['query'] = query; freq['method'] = method
            summaries.append(summary); frequencies.append(freq)
        self.complete('stability', files + [self.save('stability_matches', match), self.save('all_modules', pd.concat(summaries, ignore_index=True)),
            self.save('module_membership_frequency', pd.concat(frequencies, ignore_index=True))])

    def explanations(self) -> None:
        if check_receipt(self.out / 'explanations_complete.json'): return
        registry = pd.read_parquet(self.proc / 'all_modules.parquet')
        hip = pd.read_parquet(ROOT / self.c['trait_data'] / 'hiphive_rankings.parquet')
        catalog = pd.read_parquet(ROOT / 'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet').set_index('gene_id')
        l2g = pd.read_parquet(ROOT / self.c['genetic_data'] / 'l2g_record_lineage.parquet')
        genetics = l2g.groupby('gene_id').agg(CAD_l2g_max=('evidence_score', 'max'), CAD_source_studies=('study_id', 'nunique'), CAD_source_loci=('study_locus_id', 'nunique'))
        cards, paths, audits, deletion, sensitivity = [], [], [], [], []
        for q in self.queries:
            query = q['name']; result = clamped_diffusion(self.original, self.p.vector(q), self.p.b['relation_budget'], **self.p.b['diffusion'])
            groups = registry.loc[registry['query'].eq(query) & registry.passes_graph_and_seed_gate]
            target = []; lookup = hip.loc[hip['query'].eq(query)].set_index('gene_id')
            for row in groups.itertuples():
                ordered = sorted(map(str, row.gene_ids), key=lambda g: (-result.scores[int(self.nodes.loc[self.nodes.node_id.eq(g) & self.nodes.node_type.eq('gene'), 'node_index'].iloc[0])], int(g)))[:10]
                for gene in ordered:
                    ni = int(self.nodes.loc[self.nodes.node_type.eq('gene') & self.nodes.node_id.eq(gene), 'node_index'].iloc[0])
                    cards.append({'module_key': row.module_key, 'query': query, 'method': row.method, 'gene_id': gene,
                        'symbol': catalog.loc[gene, 'gene_symbol'], 'original_potential': float(result.scores[ni]),
                        'current_HiPhive': float(lookup.loc[gene, 'score']) if gene in lookup.index else None,
                        'HiPhive_scored': bool(lookup.loc[gene, 'scored']) if gene in lookup.index else False,
                        'CAD_l2g_max': float(genetics.loc[gene, 'CAD_l2g_max']) if gene in genetics.index else None,
                        'CAD_source_studies': int(genetics.loc[gene, 'CAD_source_studies']) if gene in genetics.index else 0,
                        'passes_phenotype_gate': row.passes_phenotype_gate, 'validated_mechanism': False})
                target += ordered
            path, audit = current_paths(result, self.nodes, self.p.vector(q), sorted(set(target), key=int), maximum_edges=6)
            for f in [path, audit]: f['query'] = query
            paths.append(path); audits.append(audit)
            for method in METHODS:
                selected = groups.loc[groups.method.eq(method)]
                if len(selected):
                    d = clamped_node_contributions(result, self.original, self.nodes, self.p.vector(q), selected, self.p.b['relation_budget'], self.p.b['diffusion'], maximum_nodes=3)
                    d['query'] = query; d['method'] = method; deletion.append(d)
            for method, group in registry.loc[registry['query'].eq(query)].groupby('method'):
                top = group.sort_values('module_statistic', ascending=False).iloc[0]
                symbols = catalog.loc[list(top.gene_ids), 'gene_symbol'].astype(str)
                chroms = catalog.loc[list(top.gene_ids), 'chromosome'].astype(str)
                sensitivity.append({'query': query, 'method': method, 'module_key': top.module_key,
                    'sensitivity': 'dominant_chromosome_membership_not_LD_block', 'fraction': float(chroms.value_counts(normalize=True).iloc[0]),
                    'label': str(chroms.value_counts().index[0]), 'valid_random_null': False})
                sensitivity.append({'query': query, 'method': method, 'module_key': top.module_key,
                    'sensitivity': 'olfactory_family_fraction', 'fraction': float(symbols.str.match(r'^OR\d').mean()),
                    'label': 'olfactory_receptors', 'valid_random_null': False})
                if method == METHODS[1]:
                    remaining = group.loc[group.program_id.ne(top.program_id)]
                    sensitivity.append({'query': query, 'method': method, 'module_key': top.module_key,
                        'sensitivity': 'remove_top_program_change_maximum_statistic',
                        'fraction': float(remaining.module_statistic.max() / top.module_statistic) if len(remaining) and top.module_statistic > 0 else 0.,
                        'label': str(top.program_id), 'valid_random_null': False})
        self.complete('explanations', [self.save('node_cards', pd.DataFrame(cards)), self.save('actual_paths', pd.concat(paths, ignore_index=True)),
            self.save('path_exclusions', pd.concat(audits, ignore_index=True)),
            self.save('node_deletion_sensitivity', pd.concat(deletion, ignore_index=True) if deletion else pd.DataFrame()),
            self.save('family_program_sensitivity', pd.DataFrame(sensitivity))])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    with threadpool_limits(limits=2):
        r = Repair(); r.candidates(); r.nulls(); r.stability(); r.explanations()


if __name__ == '__main__': main()
