"""Resume S0-S3 of the public-data phenotype-background experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, eye
from scipy.sparse.linalg import gmres
from threadpoolctl import threadpool_limits
import yaml

from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.source_compare import (
    harmonic_kernel, batched_clamped, ontology_closure, association_relations,
)
from cardio_mechanism_system.targeted_mechanism import matched_phenotype_pool, source_dependency
from cardio_mechanism_system.public_background import (
    fit_background, relative_support, calibrated_partition, module_support,
    maximum_module_support, empirical_upper_p, assert_pool_separation,
)
from cardio_mechanism_system.mechanism import perturb_relations, delete_node
from cardio_mechanism_system.branch_modules import match_trials, summarize_stability
from cardio_mechanism_system.simplified import clamped_diffusion, current_paths
from cardio_mechanism_system.source_repair import aggregate_contributions
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix

RELATIONS = ['hpo_hpo', 'hpo_gene', 'gene_hpo', 'gene_gene', 'gene_pathway', 'pathway_gene', 'pathway_pathway']
METHODS = ['raw', 'background']


def verify_receipt(path: Path) -> None:
    """Reject incomplete or modified registered stage bytes."""
    value = json.loads(path.read_text(encoding='utf8'))
    for name, sha in value.get('outputs', {}).items():
        if not Path(name).is_file() or digest_file(Path(name)) != sha:
            raise ValueError('Registered artifact changed: ' + name)


class Experiment:
    """Fixed finite experiment; no external outcomes enter module construction."""

    def __init__(self) -> None:
        self.config = ROOT / 'configs/cardio_public_background.json'
        self.c = json.loads(self.config.read_text(encoding='utf8'))
        self.b = yaml.safe_load((ROOT / self.c['baseline_config']).read_text(encoding='utf8'))
        self.parent = json.loads((ROOT / self.c['parent_config']).read_text(encoding='utf8'))
        self.out, self.proc = [ROOT / self.c[k] for k in ['output', 'processed']]
        self.out.mkdir(parents=True, exist_ok=True); self.proc.mkdir(parents=True, exist_ok=True)
        self.graph_dir = ROOT / self.b['graph_dir']
        self.nodes = pd.read_parquet(self.graph_dir / 'node_map.parquet')
        if self.nodes.node_index.tolist() != list(range(len(self.nodes))):
            raise ValueError('Node order is not the canonical sparse index order')
        self.graph = {name: load_npz(self.graph_dir / f'A_{name}.npz').tocsr() for name in RELATIONS}
        self.gix = self.nodes.loc[self.nodes.node_type.eq('gene'), 'node_index'].to_numpy(int)
        self.hindex = self.nodes.loc[self.nodes.node_type.eq('phenotype')].set_index('node_id').node_index.to_dict()
        self.kernel = self.make_kernel(self.graph)
        self.logger = configure_logger()
        self.freeze()

    def save(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.proc / (name + '.parquet'); path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return path

    def make_kernel(self, graph: dict) -> object:
        return harmonic_kernel(compose_transition_matrix(graph, self.b['relation_budget']))

    def vector(self, hpos: list[str], weights: list[float]) -> np.ndarray:
        seed = np.zeros(len(self.nodes))
        for hpo, weight in zip(hpos, weights, strict=True): seed[self.hindex[hpo]] = weight
        return seed

    def solve(self, kernel: object, profiles: pd.DataFrame) -> np.ndarray:
        vectors = np.column_stack([self.vector(list(r.hpo_ids), list(r.weights)) for r in profiles.itertuples()])
        values, diag = batched_clamped(kernel, vectors, **self.b['diffusion'])
        if diag['free_equation_max_residual'] > 1e-8 or diag['boundary_error'] > 1e-12:
            raise ValueError('Numerical boundary/residual gate failed')
        return values

    def calibration(self, kernel: object, profiles: pd.DataFrame) -> object:
        batch = self.c['background']['batch_size']
        values = np.column_stack([self.solve(kernel, profiles.iloc[start:start + batch])[self.gix]
                                  for start in range(0, len(profiles), batch)])
        return fit_background(values, floor_quantile=self.c['background']['sd_floor_positive_quantile'])

    def freeze(self) -> None:
        files = [self.config, Path(__file__), ROOT / self.c['baseline_config'], ROOT / self.c['plan'],
            ROOT / self.c['private_gateway'], Path(self.parent['draft']), ROOT / self.c['parent_seal'],
            ROOT / self.c['source_contributions'], ROOT / self.c['ontology_edges'], self.graph_dir / 'node_map.parquet']
        files += [self.graph_dir / f'A_{r}.npz' for r in RELATIONS]
        files += [ROOT / 'src/cardio_mechanism_system' / (n + '.py') for n in
                  ['public_background', 'simplified', 'mechanism', 'source_compare', 'source_repair',
                   'branch_modules', 'targeted_mechanism']]
        inputs = {str(p.resolve()): digest_file(p) for p in files}
        protocol = self.out / 'mechanism_protocol.json'
        if protocol.exists():
            if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
                raise ValueError('Frozen scientific inputs changed; create a new run or documented repair')
        else:
            save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
                'config': self.c, 'external_outcomes_used_for_selection': False,
                'null_test_is_degree_matched_approximation': True,
                'maximum_null_per_profile_method_controls_module_selection': True,
                'historical_sealed_outputs_modified': False})

    def complete(self, stage: str, paths: list[Path]) -> None:
        save_json(self.out / (stage + '_complete.json'), {'status': 'complete',
            'outputs': {str(p.resolve()): digest_file(p) for p in paths}})

    def done(self, stage: str) -> bool:
        receipt = self.out / (stage + '_complete.json')
        if receipt.exists(): verify_receipt(receipt); return True
        return False

    def s0(self) -> None:
        """Split all HPOs globally before sampling the predeclared matched pools."""
        if self.done('S0'): return
        edge = pd.read_parquet(ROOT / self.c['ontology_edges']).rename(
            columns={'child_hpo_id': 'child', 'parent_hpo_id': 'parent'})
        actual = {h for q in self.c['queries'] for h in q['hpo_ids']}
        excluded = ontology_closure(actual, edge)
        rng = np.random.default_rng(self.c['seed'])
        hpos = sorted(self.hindex)
        calibration_hpos = {h for h, value in zip(hpos, rng.random(len(hpos)))
                            if value < self.c['background']['global_calibration_fraction']}
        pools = {}; audit = []; all_paths = []
        nc, ne = [self.c['background'][k] for k in ['calibration_draws', 'evaluation_draws']]
        for i, q in enumerate(self.c['queries'][:3]):
            h = q['hpo_ids'][0]; ix = self.hindex[h]
            pool = matched_phenotype_pool(self.nodes, self.graph, h, excluded, pool_size=len(hpos))
            d = int(self.graph['hpo_gene'].getnnz(axis=1)[ix])
            o = int(self.graph['hpo_hpo'].getnnz(axis=1)[ix])
            ratio = self.c['background']['degree_ratio_limit']
            eligible = pool.direct_gene_degree.between(max(1, d / ratio), d * ratio)
            eligible &= pool.ontology_degree.add(1).between((o + 1) / ratio, (o + 1) * ratio)
            pool['eligibility_status'] = np.where(eligible, 'eligible', 'degree_ratio_exceeded')
            all_paths.append(self.save('pools/' + q['name'] + '_matching_audit', pool))
            candidates = pool.loc[eligible].head(self.c['background']['eligible_pool_cap']).copy()
            candidates['role'] = np.where(candidates.node_id.isin(calibration_hpos), 'calibration', 'evaluation')
            chosen = []
            for role, count in [('calibration', nc), ('evaluation', ne)]:
                source = candidates.loc[candidates.role.eq(role)]
                if len(source) < count:
                    raise ValueError('Predeclared degree match pool insufficient: ' + q['name'] + ':' + role)
                part = source.sample(n=count, replace=False, random_state=self.c['seed'] + i).copy()
                part['hpo_ids'] = [[str(h)] for h in part.node_id]
                part['weights'] = [[1.] for _ in range(len(part))]
                part['draw'] = np.arange(len(part)); part['query'] = q['name']
                chosen.append(part)
                audit.append({'query': q['name'], 'role': role, 'eligible_role_HPOs': len(source),
                    'selected_profiles': len(part), 'unique_HPOs': part.node_id.nunique(),
                    'query_direct_gene_degree': d, 'query_ontology_degree': o,
                    'mean_distance': float(part.distance.mean()), 'max_distance': float(part.distance.max()),
                    'sampled_direct_degree_min': int(part.direct_gene_degree.min()),
                    'sampled_direct_degree_max': int(part.direct_gene_degree.max()), 'approximate_match': True})
            pools[q['name']] = pd.concat(chosen, ignore_index=True)
        joint = []
        for role in ['calibration', 'evaluation']:
            a = pools['lipid'].loc[lambda x: x.role.eq(role)].reset_index(drop=True)
            b = pools['inflammation'].loc[lambda x: x.role.eq(role)].sample(
                frac=1, random_state=self.c['seed'] + 901).reset_index(drop=True)
            # The fixed rotation is solely to avoid repeating an anchor within a pair.
            for shift in range(len(b)):
                order = np.roll(np.arange(len(b)), shift)
                if all(a.node_id.iloc[j] != b.node_id.iloc[k] for j, k in enumerate(order)): break
            else: raise ValueError('Cannot construct distinct matched joint anchors')
            for j, k in enumerate(order):
                joint.append({'query': 'lipid_inflammation', 'role': role, 'draw': j,
                    'hpo_ids': [a.node_id.iloc[j], b.node_id.iloc[k]], 'weights': [.5, .5],
                    'distance': float(np.hypot(a.distance.iloc[j], b.distance.iloc[k]))})
        pools['lipid_inflammation'] = pd.DataFrame(joint)
        for name, frame in pools.items(): all_paths.append(self.save('pools/' + name, frame))
        cal = [list(v) for p in pools.values() for v in p.loc[p.role.eq('calibration'), 'hpo_ids']]
        eva = [list(v) for p in pools.values() for v in p.loc[p.role.eq('evaluation'), 'hpo_ids']]
        # Reuse of a single-HPO profile across different queries is permitted;
        # repeats within one query and leakage between roles are not.
        if {h for row in cal for h in row} & {h for row in eva for h in row}:
            raise ValueError('Global role leakage')
        for p in pools.values():
            assert_pool_separation([list(v) for v in p.loc[p.role.eq('calibration'), 'hpo_ids']],
                                   [list(v) for v in p.loc[p.role.eq('evaluation'), 'hpo_ids']])
        all_paths.append(self.save('pool_audit', pd.DataFrame(audit)))
        math = []
        for q in self.c['queries']:
            seed = self.vector(q['hpo_ids'], q['weights'])
            profiles = pd.DataFrame([{'hpo_ids': q['hpo_ids'], 'weights': q['weights']},
                {'hpo_ids': q['hpo_ids'], 'weights': [v * 4 for v in q['weights']]}])
            values = self.solve(self.kernel, profiles)
            anchors = seed > 0; free = np.flatnonzero(~anchors)
            boundary = seed / seed.sum()
            a = eye(len(free), format='csr') - self.b['diffusion']['continuation'] * self.kernel[free][:, free]
            rhs = self.b['diffusion']['continuation'] * (self.kernel[free][:, anchors] @ boundary[anchors])
            direct, info = gmres(a, rhs, rtol=1e-10, atol=1e-13, restart=30, maxiter=30)
            error = float(np.max(np.abs(direct - values[free, 0])))
            if info != 0 or error > 1e-8: raise ValueError('Independent sparse solve failed')
            row = {'query': q['name'], 'common_amplitude_scaling_max_difference': float(np.max(np.abs(values[:, 0] - values[:, 1]))),
                'independent_sparse_GMRES_max_difference': error, 'GMRES_info': int(info),
                'absolute_amplitude_preserved_by_normalized_solver': False}
            if len(q['hpo_ids']) == 2:
                p = pd.DataFrame([{'hpo_ids': q['hpo_ids'], 'weights': [.25, .75]},
                                  {'hpo_ids': q['hpo_ids'], 'weights': [.75, .25]}])
                ends = self.solve(self.kernel, p)
                row['fixed_anchor_linear_superposition_error'] = float(np.max(np.abs(ends.mean(axis=1) - values[:, 0])))
            math.append(row)
        all_paths.append(self.save('input_math_audit', pd.DataFrame(math)))
        save_json(self.out / 'S0_scope_audit.json', {'public_data_only': True,
            'graph_node_counts': self.nodes.groupby('node_type').size().to_dict(),
            'global_calibration_unique_HPOs': len({h for r in cal for h in r}),
            'global_evaluation_unique_HPOs': len({h for r in eva for h in r}),
            'role_overlap': 0, 'small_direct_sparse_reference_in_unit_tests': True,
            'full_graph_independent_reference': 'GMRES_to_avoid_sparse_LU_fill_in',
            'matching_semantic_pair_relationships_identical': False,
            'clinical_IVUS_validation': 'not_evaluable_no_paired_public_data',
            'published_study_independence_not_equivalent_to_disease_counts': True})
        all_paths.append(self.out / 'S0_scope_audit.json')
        self.complete('S0', all_paths)
        self.logger.info('public_background_S0_complete')

    def pools(self, query: str, role: str) -> pd.DataFrame:
        p = pd.read_parquet(self.proc / ('pools/' + query + '.parquet'))
        return p.loc[p.role.eq(role)].reset_index(drop=True)

    def s1(self) -> None:
        """Apply the complete two-arm search to independent evaluation HPOs."""
        if self.done('S1'): return
        paths = []; observed = []; tests = []; null_rows = []
        for q in self.c['queries']:
            name = q['name']; folder = 'mechanism/' + name
            bg = self.calibration(self.kernel, self.pools(name, 'calibration'))
            profiles = pd.DataFrame([{'hpo_ids': q['hpo_ids'], 'weights': q['weights']}])
            scores = self.solve(self.kernel, profiles)[:, 0]
            z = relative_support(scores[self.gix], bg)
            paths.append(self.save(folder + '/potentials', pd.DataFrame({'node_index': self.nodes.node_index, 'potential': scores})))
            ranking = self.nodes.iloc[self.gix][['node_index', 'node_id', 'node_name']].rename(columns={'node_id': 'gene_id'})
            ranking['raw_potential'] = scores[self.gix]; ranking['background_mean'] = bg.mean
            ranking['background_sd'] = bg.sd; ranking['background_usable'] = bg.usable
            ranking['relative_support'] = z
            ranking['background_exclusion'] = np.where(bg.usable, '', 'zero_or_below_fixed_quantile_variance')
            ranking['raw_rank'] = ranking.raw_potential.rank(ascending=False, method='first').astype(int)
            ranking['background_rank'] = ranking.relative_support.rank(ascending=False, method='first', na_option='bottom').astype(int)
            bases = {}
            for method in METHODS:
                base, chosen = calibrated_partition(scores, z, self.graph, self.nodes, self.b['modules'], method=method, seed=self.c['seed'])
                base['module_statistic'] = module_support(base, z, self.nodes)
                base['query'] = name; base['method'] = method
                base['module_key'] = self.c['release_id'] + '|' + name + '|' + method + ':' + base.module_id
                bases[method] = base
                ranking[method + '_selected'] = ranking.node_index.isin(chosen)
            paths.append(self.save(folder + '/gene_ranking', ranking))
            nulls = {m: [] for m in METHODS}; pool = self.pools(name, 'evaluation')
            batch = self.c['background']['batch_size']
            for start in range(0, len(pool), batch):
                values = self.solve(self.kernel, pool.iloc[start:start + batch])
                for j in range(values.shape[1]):
                    zs = relative_support(values[self.gix, j], bg)
                    for method in METHODS:
                        found, _ = calibrated_partition(values[:, j], zs, self.graph, self.nodes, self.b['modules'], method=method, seed=self.c['seed'])
                        stat = maximum_module_support(found, zs, self.nodes); nulls[method].append(stat)
                        null_rows.append({'query': name, 'method': method, 'draw': start + j,
                            'hpo_ids': list(pool.iloc[start + j].hpo_ids), 'maximum_module_statistic': stat,
                            'module_count': len(found), 'complete_pipeline_rerun': True})
            for method in METHODS:
                base = bases[method]
                base['max_null_FWER_p'] = [empirical_upper_p(v, np.asarray(nulls[method])) for v in base.module_statistic]
                observed.append(base)
                statistic = maximum_module_support(base, z, self.nodes)
                tests.append({'query': name, 'method': method, 'module_count': len(base),
                    'selected_gene_count': int(ranking[method + '_selected'].sum()),
                    'observed_max_module_statistic': statistic,
                    'null_mean_max_module_statistic': float(np.mean(nulls[method])),
                    'empirical_p': empirical_upper_p(statistic, np.asarray(nulls[method])),
                    'evaluation_draws': len(nulls[method]), 'minimum_p_resolution': 1 / (len(nulls[method]) + 1),
                    'calibration_draws': bg.calibration_count, 'sd_floor': bg.sd_floor,
                    'unscorable_gene_count': int((~bg.usable).sum())})
            self.logger.info(json.dumps({'event': 'public_background_S1_query_complete', 'query': name}))
        registry = pd.concat(observed, ignore_index=True)
        registry['module_q_all_candidates'] = benjamini_hochberg(registry.max_null_FWER_p)
        test = pd.DataFrame(tests); test['q_value'] = benjamini_hochberg(test.empirical_p)
        registry = registry.merge(test[['query', 'method', 'q_value']].rename(columns={'q_value': 'profile_method_q'}), on=['query', 'method'], validate='many_to_one')
        paths += [self.save('base_modules', registry), self.save('phenotype_specificity', test), self.save('evaluation_nulls', pd.DataFrame(null_rows))]
        self.complete('S1', paths)

    def s2(self) -> None:
        """Re-fit the entire calibration model for every actual perturbed graph."""
        if self.done('S2'): return
        base = pd.read_parquet(self.proc / 'base_modules.parquet')
        paths = []; match_rows = []
        for mode in self.c['stability']['graph_modes'] + ['algorithm_seed']:
            count = self.c['stability']['random_seed_runs' if mode == 'algorithm_seed' else 'runs_per_mode']
            for run in range(count):
                cache = self.proc / f'stability/{mode}_{run:02}.parquet'
                if cache.exists():
                    trial = pd.read_parquet(cache)
                else:
                    if mode == 'algorithm_seed': graph, kernel = self.graph, self.kernel
                    else:
                        seed = self.c['seed'] + run + (1000 if mode == 'edge_noise' else 2000)
                        graph = perturb_relations(self.graph, np.random.default_rng(seed), mode=mode,
                            drop_fraction=self.b['stability']['drop_fraction'], noise_sigma=self.b['stability']['edge_noise_sigma'])
                        kernel = self.make_kernel(graph)
                    records = []
                    for q in self.c['queries']:
                        name = q['name']
                        if mode == 'algorithm_seed':
                            ranking = pd.read_parquet(self.proc / f'mechanism/{name}/gene_ranking.parquet')
                            scores = pd.read_parquet(self.proc / f'mechanism/{name}/potentials.parquet').potential.to_numpy()
                            z = ranking.relative_support.to_numpy()
                        else:
                            bg = self.calibration(kernel, self.pools(name, 'calibration'))
                            scores = self.solve(kernel, pd.DataFrame([q]))[:, 0]
                            z = relative_support(scores[self.gix], bg)
                        for method in METHODS:
                            found, _ = calibrated_partition(scores, z, graph, self.nodes, self.b['modules'], method=method,
                                seed=self.c['seed'] + run + 1 if mode == 'algorithm_seed' else self.c['seed'])
                            found['query'] = name; found['method'] = method
                            records.append(found)
                    trial = pd.concat(records, ignore_index=True)
                    self.save(f'stability/{mode}_{run:02}', trial)
                paths.append(cache)
                for q in self.c['queries']:
                    for method in METHODS:
                        a = base.loc[base['query'].eq(q['name']) & base.method.eq(method)]
                        b = trial.loc[trial['query'].eq(q['name']) & trial.method.eq(method)]
                        match_rows.extend({**r, 'query': q['name'], 'method': method, 'mode': mode,
                            'run': run, 'effective_perturbation': True} for r in match_trials(a, b))
                self.logger.info(json.dumps({'event': 'public_background_stability_trial', 'mode': mode, 'run': run + 1, 'total': count}))
        matches = pd.DataFrame(match_rows); summaries = []; frequencies = []
        for q in self.c['queries']:
            for method in METHODS:
                a = base.loc[base['query'].eq(q['name']) & base.method.eq(method)]
                m = matches.loc[matches['query'].eq(q['name']) & matches.method.eq(method)]
                summary, freq = summarize_stability(a, m, self.c['stability'], method='weighted_leiden')
                # Use the intersection across graph AND algorithm-seed modes for the reported core.
                for idx, row in summary.iterrows():
                    f = freq.loc[freq.module_id.eq(row.module_id)]
                    retained = f.groupby('gene_id').frequency.min()
                    core = sorted(retained.loc[retained.ge(self.c['stability']['core_frequency'])].index, key=int)
                    summary.at[idx, 'stable_core_gene_ids'] = core
                    summary.at[idx, 'stable_core_gene_count'] = len(core)
                summary['hpo_dropout_status'] = ('not_evaluable_single_active_HPO' if len(q['hpo_ids']) == 1
                    else 'branch_removal_changes_research_question_reported_separately')
                summary['passes_phenotype_gate'] = summary.profile_method_q.le(.05) & summary.module_q_all_candidates.le(.05)
                summary['passes_combined_computational_gate'] = summary.passes_graph_and_seed_gate & summary.passes_phenotype_gate
                freq['query'] = q['name']; freq['method'] = method
                summaries.append(summary); frequencies.append(freq)
        registry = pd.concat(summaries, ignore_index=True)
        registry['module_signature'] = registry.gene_ids.map(lambda x: hashlib.sha256('|'.join(sorted(map(str, x), key=int)).encode()).hexdigest())
        paths += [self.save('stability_matches', matches), self.save('membership_frequency', pd.concat(frequencies, ignore_index=True)),
                  self.save('all_modules', registry)]
        paths += self.dependencies(registry)
        self.complete('S2', paths)

    def dependencies(self, registry: pd.DataFrame) -> list[Path]:
        """Separate source deletion, input-weight sensitivity, and branch removal."""
        contributions = pd.read_parquet(ROOT / self.c['source_contributions'])
        _, audit = aggregate_contributions(contributions, .99)
        rows = []; perturbations = []
        for q in self.c['queries']:
            name = q['name']; relevant = contributions.loc[contributions.hpo_id.isin(q['hpo_ids'])]
            totals = relevant.groupby('disease_id').contribution.sum().sort_values(ascending=False)
            if len(totals):
                dominant = str(totals.index[0]); kept = contributions.loc[~contributions.disease_id.eq(dominant)]
                edges, removal_audit = aggregate_contributions(kept, .99, fixed_cap=audit['clip_cap'])
                hg, gh = association_relations(self.nodes, edges)
                altered = dict(self.graph, hpo_gene=hg, gene_hpo=gh); kernel = self.make_kernel(altered)
                bg = self.calibration(kernel, self.pools(name, 'calibration'))
                scores = self.solve(kernel, pd.DataFrame([q]))[:, 0]; z = relative_support(scores[self.gix], bg)
                for method in METHODS:
                    found, _ = calibrated_partition(scores, z, altered, self.nodes, self.b['modules'], method=method, seed=self.c['seed'])
                    part = registry.loc[registry['query'].eq(name) & registry.method.eq(method)]
                    perturbations.extend({**r, 'query': name, 'method': method, 'mode': 'dominant_disease_removed',
                        'removed_disease': dominant, 'removed_contribution_rows': len(contributions) - len(kept),
                        'independent_study_removal': False} for r in match_trials(part, found))
            for row in registry.loc[registry['query'].eq(name)].itertuples():
                for h in q['hpo_ids']:
                    rows.append({'module_key': row.module_key, 'query': name, 'hpo_id': h,
                        **source_dependency(set(map(str, row.gene_ids)), h, contributions),
                        'publication_dependency_status': 'gene_association_study_IDs_not_available_no_independence_claim'})
        # Fixed-anchor weights are sensitivities. Removing an anchor is a different phenotype question.
        q = self.c['queries'][3]; pool = self.pools(q['name'], 'calibration')
        for weights in [[.4, .6], [.6, .4]]:
            p = pool.copy(); p['weights'] = [weights for _ in range(len(p))]
            bg = self.calibration(self.kernel, p)
            scores = self.solve(self.kernel, pd.DataFrame([dict(q, weights=weights)]))[:, 0]
            z = relative_support(scores[self.gix], bg)
            for method in METHODS:
                found, _ = calibrated_partition(scores, z, self.graph, self.nodes, self.b['modules'], method=method, seed=self.c['seed'])
                part = registry.loc[registry['query'].eq(q['name']) & registry.method.eq(method)]
                perturbations.extend({**r, 'query': q['name'], 'method': method, 'mode': 'fixed_anchor_weight_sensitivity',
                    'weights': weights} for r in match_trials(part, found))
        for single in ['lipid', 'inflammation']:
            for method in METHODS:
                a = registry.loc[registry['query'].eq('lipid_inflammation') & registry.method.eq(method)]
                b = registry.loc[registry['query'].eq(single) & registry.method.eq(method)]
                perturbations.extend({**r, 'query': 'lipid_inflammation', 'method': method, 'mode': 'different_question_branch_removal',
                    'remaining_branch': single, 'stability_failure': False} for r in match_trials(a, b))
        return [self.save('source_dependency', pd.DataFrame(rows)), self.save('dependency_sensitivity', pd.DataFrame(perturbations))]

    def s3(self) -> None:
        """Explain structurally eligible candidates with actual graph edges."""
        if self.done('S3'): return
        registry = pd.read_parquet(self.proc / 'all_modules.parquet')
        accepted = registry.loc[registry.passes_graph_and_seed_gate].copy()
        paths = []; cards = []; edge_rows = []; path_rows = []; failures = []; contributions = []
        candidates = pd.read_parquet(ROOT / self.b['candidate_file'])
        symbols = candidates.set_index('gene_id').gene_symbol.to_dict()
        hip = pd.read_parquet(ROOT / self.b['hiphive_store'] / 'scores.parquet').iloc[0]
        hip_lookup = dict(zip(candidates.gene_id.astype(str), hip.hiphive_scores))
        pops = pd.read_parquet(ROOT / 'data/processed/cardio_fusion/fusion_20261027_v1/pops_evidence.parquet')
        pop_lookup = pops.set_index('gene_id').evidence_score.to_dict()
        for q in self.c['queries']:
            seed = self.vector(q['hpo_ids'], q['weights'])
            result = clamped_diffusion(self.graph, seed, self.b['relation_budget'], **self.b['diffusion'])
            ranking = pd.read_parquet(self.proc / f'mechanism/{q["name"]}/gene_ranking.parquet').set_index('gene_id')
            for method in METHODS:
                selected = accepted.loc[accepted['query'].eq(q['name']) & accepted.method.eq(method)]
                targets = set()
                for row in selected.itertuples():
                    ordered = sorted(map(str, row.gene_ids), key=lambda g: (-float(ranking.loc[g, 'raw_potential']), int(g)))
                    for rank, g in enumerate(ordered[:self.c['explanations']['top_nodes_per_module']], 1):
                        targets.add(g)
                        cards.append({'module_key': row.module_key, 'module_signature': row.module_signature,
                            'query': q['name'], 'method': method, 'gene_id': g, 'gene_symbol': symbols.get(g, ''),
                            'within_module_raw_rank': rank, 'raw_potential': float(ranking.loc[g, 'raw_potential']),
                            'relative_support': float(ranking.loc[g, 'relative_support']),
                            'stable_core_member': g in set(map(str, row.stable_core_gene_ids)),
                            'HiPhive_inherited_CAD_query_score': hip_lookup.get(g),
                            'HiPhive_reference_hpo_ids': list(hip.hpo_ids),
                            'HiPhive_current_query_score': None,
                            'PoPS_published_CAD_window_score': pop_lookup.get(g),
                            'PoPS_is_independent_validation': False, 'passes_phenotype_gate': row.passes_phenotype_gate,
                            'scope': 'structural_candidate_not_validated_causal_target'})
                if not targets: continue
                found, failed = current_paths(result, self.nodes, seed, sorted(targets, key=int),
                    maximum_edges=self.c['explanations']['maximum_path_edges'])
                found['query'] = q['name']; found['method'] = method
                failed['query'] = q['name']; failed['method'] = method
                path_rows.append(found); failures.append(failed)
                for p in found.itertuples():
                    for step, (a, b) in enumerate(zip(p.node_indices[:-1], p.node_indices[1:])):
                        rels = [r for r in RELATIONS if self.graph[r][a, b] > 0 or self.graph[r][b, a] > 0]
                        edge_rows.append({'query': q['name'], 'method': method, 'target_gene_id': p.gene_id,
                            'step': step, 'from_id': str(self.nodes.iloc[a].node_id), 'to_id': str(self.nodes.iloc[b].node_id),
                            'relation_names': rels, 'source_artifacts': [str(self.graph_dir / f'A_{r}.npz') for r in rels],
                            'original_relation_weights': [float(max(self.graph[r][a, b], self.graph[r][b, a])) for r in rels],
                            'symmetrized_conductance': float(result.affinity[a, b]),
                            'causal_direction_asserted': False, 'publication_independence_proven': False})
                all_genes = {str(g) for values in selected.gene_ids for g in values}
                order = sorted(targets, key=lambda g: (-float(ranking.loc[g, 'raw_potential']), int(g)))
                for g in order[:self.c['explanations']['maximum_deletions_per_query_method']]:
                    ix = int(ranking.loc[g, 'node_index'])
                    altered = clamped_diffusion(delete_node(self.graph, ix), seed, self.b['relation_budget'], **self.b['diffusion'])
                    other = [int(ranking.loc[h, 'node_index']) for h in all_genes - {g}]
                    before = float(result.scores[other].sum()); after = float(altered.scores[other].sum())
                    contributions.append({'query': q['name'], 'method': method, 'gene_id': g,
                        'support_before': before, 'support_after': after, 'signed_support_delta': before - after,
                        'relative_support_delta': (before - after) / before if before else None,
                        'free_residual_after': altered.diagnostics['free_equation_max_residual'],
                        'boundary_error_after': altered.diagnostics['maximum_boundary_error_all_iterations'],
                        'scope': 'finite_model_sensitivity_not_in_vivo_knockout'})
        members = []
        for row in accepted.itertuples():
            members.extend({'branch': self.c['release_id'] + '|' + row.query + '|' + row.method,
                'module_id': row.module_id, 'module_key': row.module_key, 'gene_id': str(g),
                'module_signature': row.module_signature, 'passes_graph_and_seed_gate': True,
                'passes_phenotype_gate': row.passes_phenotype_gate} for g in row.gene_ids)
        paths += [self.save('accepted_membership', pd.DataFrame(members, columns=['branch', 'module_id', 'module_key', 'gene_id', 'module_signature', 'passes_graph_and_seed_gate', 'passes_phenotype_gate'])),
            self.save('node_cards', pd.DataFrame(cards)), self.save('node_contributions', pd.DataFrame(contributions)),
            self.save('explanation_paths', pd.concat(path_rows, ignore_index=True) if path_rows else pd.DataFrame()),
            self.save('path_failures', pd.concat(failures, ignore_index=True) if failures else pd.DataFrame()),
            self.save('path_edge_provenance', pd.DataFrame(edge_rows))]
        self.complete('S3', paths)
        self.logger.info('public_background_S3_complete')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'S0', 'S1', 'S2', 'S3'], default='all')
    args = parser.parse_args()
    e = Experiment()
    for stage in ['S0', 'S1', 'S2', 'S3']:
        getattr(e, stage.lower())()
        if args.stage == stage: break


if __name__ == '__main__':
    with threadpool_limits(limits=4): main()
