"""Frozen A/B/C mechanism comparison with matched gene-assignment controls."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
import yaml

from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.trait_cells import (
    select_magma, trait_relations, contextualize, stratified_permutation, module_statistic,
    paired_perturbations,
)
from cardio_mechanism_system.simplified import (
    clamped_diffusion, partition_potentials, current_paths, clamped_node_contributions,
)
from cardio_mechanism_system.source_compare import harmonic_kernel, batched_clamped
from cardio_mechanism_system.branch_modules import match_trials, summarize_stability
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix

LOGGER = logging.getLogger(__name__)
RELATIONS = ['hpo_hpo', 'hpo_gene', 'gene_hpo', 'gene_gene', 'gene_pathway', 'pathway_gene', 'pathway_pathway']


def check_receipt(path: Path) -> bool:
    if not path.exists():
        return False
    for name, sha in json.loads(path.read_text(encoding='utf8'))['outputs'].items():
        if digest_file(Path(name)) != sha:
            raise ValueError('Completed scientific stage changed: ' + name)
    return True


class Pilot:
    """Only predeclared inputs and sparse graph operations form candidates."""

    def __init__(self) -> None:
        self.config = ROOT / 'configs/cardio_trait_cells.json'
        self.c = json.loads(self.config.read_text(encoding='utf8'))
        self.b = yaml.safe_load((ROOT / self.c['baseline_config']).read_text(encoding='utf8'))
        self.proc, self.out = [ROOT / self.c[k] for k in ['processed', 'output']]
        self.graph_dir = ROOT / self.b['graph_dir']
        self.nodes = pd.read_parquet(self.graph_dir / 'node_map.parquet')
        if self.nodes.node_index.tolist() != list(range(len(self.nodes))):
            raise ValueError('Noncanonical sparse node ordering')
        self.original = {name: load_npz(self.graph_dir / f'A_{name}.npz').tocsr() for name in RELATIONS}
        self.gix = self.nodes.loc[self.nodes.node_type.eq('gene'), 'node_index'].to_numpy(int)
        self.hix = self.nodes.loc[self.nodes.node_type.eq('phenotype')].set_index('node_id').node_index.to_dict()
        self.selected = pd.read_parquet(self.proc / 'gwas_selected.parquet')
        self.evidence = self.selected[['hpo_id', 'gene_id', 'magma_z']].rename(columns={'magma_z': 'weight'})
        self.activity = pd.read_parquet(self.proc / 'gene_context.parquet').set_index('gene_id').activity
        self.arms = self.make_arms(self.original, self.evidence)
        self.kernels = {k: harmonic_kernel(compose_transition_matrix(g, self.b['relation_budget']))
                        for k, g in self.arms.items()}
        files = [self.config, Path(__file__), ROOT / 'src/cardio_mechanism_system/trait_cells.py',
            ROOT / 'docs/cardio_trait_cells_plan_20261102.md', self.out / 'scientific_protocol.json',
            self.out / 'reference_preparation_complete.json', self.out / 'scdrs_complete.json',
            ROOT / self.c['parent_seal'], self.graph_dir / 'node_map.parquet']
        files += [self.graph_dir / f'A_{name}.npz' for name in RELATIONS]
        files += [self.proc / name for name in ['gwas_complete.parquet', 'gwas_selected.parquet',
                                               'gene_context.parquet', 'gene_mean.parquet']]
        inputs = {str(p.resolve()): digest_file(p) for p in files}
        protocol = self.out / 'mechanism_protocol.json'
        if protocol.exists():
            if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
                raise ValueError('Frozen mechanism inputs changed')
        else:
            save_json(protocol, {'inputs': inputs, 'config': self.c,
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'external_outcomes_used_for_candidates': False,
                'new_null_not_equivalent_to_parent_HPO_specificity': True})

    def save(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.proc / (name + '.parquet')
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return path

    def complete(self, name: str, paths: list[Path]) -> None:
        save_json(self.out / (name + '_complete.json'), {'status': 'complete',
            'outputs': {str(p.resolve()): digest_file(p) for p in paths}})

    def make_arms(self, original: dict, evidence: pd.DataFrame) -> dict:
        trait = trait_relations(original, self.nodes, evidence, existing_mix=self.c['gwas']['existing_edge_mix'])
        cell = contextualize(trait, self.nodes, self.activity, floor=self.c['atlas']['context_floor'])
        return {'A_original': original, 'B_trait': trait, 'C_trait_cell': cell}

    def vector(self, q: dict) -> np.ndarray:
        seed = np.zeros(len(self.nodes))
        for hpo, value in zip(q['hpo_ids'], q['weights'], strict=True):
            seed[self.hix[hpo]] = value
        return seed

    def solve(self, kernel, q: dict) -> np.ndarray:
        values, diag = batched_clamped(kernel, self.vector(q), **self.b['diffusion'])
        if diag['boundary_error'] > 1e-12 or diag['free_equation_max_residual'] > 1e-8:
            raise ValueError('Propagation numerical gate failed')
        return values[:, 0]

    def found(self, scores: np.ndarray, graph: dict, seed: int | None = None) -> pd.DataFrame:
        return partition_potentials(scores, graph, self.nodes, self.b['modules'],
                                     seed=self.c['seed'] if seed is None else seed)

    def candidates(self) -> None:
        if check_receipt(self.out / 'candidates_complete.json'):
            return
        modules, rows, audits, paths = [], [], [], []
        for arm, graph in self.arms.items():
            for q in self.c['queries']:
                scores = self.solve(self.kernels[arm], q)
                base = self.found(scores, graph)
                base['query'] = q['name']; base['arm'] = arm
                base['module_key'] = self.c['release_id'] + '|' + q['name'] + '|' + arm + ':' + base.module_id
                base['module_statistic'] = module_statistic(base, scores, self.nodes)
                modules.append(base)
                ranking = self.nodes.iloc[self.gix][['node_index', 'node_id', 'node_name']].rename(columns={'node_id': 'gene_id'})
                ranking['potential'] = scores[self.gix]
                ranking['rank'] = ranking.potential.rank(ascending=False, method='first').astype(int)
                ranking['query'] = q['name']; ranking['arm'] = arm
                rows.append(ranking)
                paths.append(self.save(f'potentials/{q["name"]}/{arm}', pd.DataFrame({
                    'node_index': self.nodes.node_index, 'potential': scores})))
                if arm == 'A_original':
                    parent = pd.read_parquet(ROOT / self.c['parent_processed'] /
                        f'mechanism/{q["name"]}/potentials.parquet').potential.to_numpy(float)
                    error = float(np.max(np.abs(parent - scores)))
                    if error > 1e-12:
                        raise ValueError('Original baseline no longer reproduces parent potentials')
                    audits.append({'query': q['name'], 'parent_raw_potential_max_error': error})
            LOGGER.info('mechanism candidates complete: %s', arm)
        known = self.nodes.iloc[self.gix].node_id.isin(self.activity.index)
        save_json(self.out / 'context_audit.json', {'gene_nodes': len(self.gix),
            'reference_measured_gene_nodes': int(known.sum()), 'unknown_neutral_gene_nodes': int((~known).sum()),
            'new_gene_gene_edges_added': int((self.arms['C_trait_cell']['gene_gene'].sign() -
                self.original['gene_gene'].sign()).nnz),
            'activity_source': 'development_studies_only_equal_prespecified_celltype_weights',
            'celltype_chosen_using_scDRS_or_assay_outcomes': False})
        paths += [self.save('base_modules', pd.concat(modules, ignore_index=True)),
                  self.save('gene_rankings', pd.concat(rows, ignore_index=True)),
                  self.save('baseline_reproduction', pd.DataFrame(audits)), self.out / 'context_audit.json']
        self.complete('candidates', paths)

    def nulls(self) -> None:
        if check_receipt(self.out / 'gene_assignment_null_complete.json'):
            return
        full = pd.read_parquet(self.proc / 'gwas_complete.parquet')
        template = full.loc[full['query'].eq('lipid')].reset_index(drop=True)
        degree = pd.Series(self.original['gene_gene'].getnnz(axis=1)[self.gix],
                           index=self.nodes.iloc[self.gix].node_id)
        mean = pd.read_parquet(self.proc / 'gene_mean.parquet').set_index('gene_id').development_mean_logexpression
        def qbins(series: pd.Series) -> pd.Series:
            # Rank ties stay together. Missing measurements have their own explicit bin.
            return np.floor(series.rank(method='average', pct=True).mul(4.999)).fillna(-1).astype(int)
        degree_bins = qbins(degree)
        mean_bins = qbins(mean)
        bins = (template.gene_id.map(degree_bins).fillna(-1).astype(str) + ':' +
                template.gene_id.map(mean_bins).fillna(-1).astype(str)).to_numpy()
        matching = template[['source_row', 'source_symbol', 'gene_id', 'included']].copy()
        matching['null_bin'] = bins
        paths = [self.save('null_matching_audit', matching)]
        all_nulls = []
        for run in range(self.c['mechanism']['null_draws']):
            path = self.proc / f'nulls/draw_{run:03d}.parquet'
            if path.exists():
                result = pd.read_parquet(path)
            else:
                rng = np.random.default_rng(self.c['seed'] + 10000 + run)
                null_rows = []
                for q in self.c['queries'][:3]:
                    t = full.loc[full['query'].eq(q['name'])].reset_index(drop=True)
                    z = stratified_permutation(t.magma_z.to_numpy(float), bins, rng)
                    select = np.zeros(len(t), bool)
                    select[select_magma(z, top_genes=self.c['gwas']['top_genes'])] = True
                    keep = select & t.included.to_numpy(bool)
                    null_rows.append(pd.DataFrame({'hpo_id': q['hpo_ids'][0],
                        'gene_id': t.loc[keep, 'gene_id'], 'weight': z[keep]}))
                arms = self.make_arms(self.original, pd.concat(null_rows, ignore_index=True))
                records = []
                for arm in ['B_trait', 'C_trait_cell']:
                    graph = arms[arm]
                    kernel = harmonic_kernel(compose_transition_matrix(graph, self.b['relation_budget']))
                    for q in self.c['queries']:
                        scores = self.solve(kernel, q)
                        found = self.found(scores, graph)
                        stat = module_statistic(found, scores, self.nodes)
                        records.append({'draw': run, 'query': q['name'], 'arm': arm,
                            'maximum_module_statistic': float(stat.max()) if len(stat) else 0.,
                            'module_count': len(found), 'complete_pipeline_rerun': True})
                result = pd.DataFrame(records)
                self.save(f'nulls/draw_{run:03d}', result)
            paths.append(path); all_nulls.append(result)
            if (run + 1) % 10 == 0:
                LOGGER.info('gene-assignment controls %d/%d', run + 1, self.c['mechanism']['null_draws'])
        nulls = pd.concat(all_nulls, ignore_index=True)
        base = pd.read_parquet(self.proc / 'base_modules.parquet')
        tests, module_rows = [], []
        for (query, arm), group in base.groupby(['query', 'arm'], sort=True):
            if arm == 'A_original':
                g = group.copy(); g['gene_assignment_FWER_p'] = np.nan
                module_rows.append(g); continue
            values = nulls.loc[nulls['query'].eq(query) & nulls.arm.eq(arm), 'maximum_module_statistic'].to_numpy()
            empirical = lambda value: float((1 + (values >= value).sum()) / (len(values) + 1))
            g = group.copy(); g['gene_assignment_FWER_p'] = g.module_statistic.map(empirical)
            module_rows.append(g)
            tests.append({'query': query, 'arm': arm, 'module_count': len(group),
                'observed_maximum': float(group.module_statistic.max()),
                'null_mean_maximum': float(values.mean()), 'p_value': empirical(group.module_statistic.max()),
                'null_draws': len(values), 'null_scope': self.c['mechanism']['null_scope']})
        test = pd.DataFrame(tests)
        if len(test) != 8:
            raise ValueError('Expected all eight preregistered null hypotheses')
        test['q_value'] = benjamini_hochberg(test.p_value)
        registry = pd.concat(module_rows, ignore_index=True)
        registry['gene_assignment_module_q'] = benjamini_hochberg(registry.gene_assignment_FWER_p)
        registry = registry.merge(test[['query', 'arm', 'q_value']].rename(columns={'q_value': 'gene_assignment_profile_q'}),
            on=['query', 'arm'], how='left', validate='many_to_one')
        paths += [self.save('gene_assignment_nulls', nulls), self.save('gene_assignment_tests', test),
                  self.save('tested_modules', registry)]
        self.complete('gene_assignment_null', paths)

    def stability(self) -> None:
        if check_receipt(self.out / 'stability_complete.json'):
            return
        bases = pd.read_parquet(self.proc / 'tested_modules.parquet')
        trials, paths = [], []
        settings = {'graph_modes': ['edge_noise', 'network_subsample'], 'runs_per_mode': 20,
            'random_seed_runs': 10, 'threshold_mode_mean_jaccard': self.c['mechanism']['minimum_mean_jaccard'],
            'core_frequency': self.c['mechanism']['core_frequency'], 'minimum_core_genes': 5}
        for mode in ['edge_noise', 'network_subsample', 'algorithm_seed']:
            repeats = self.c['mechanism'][mode + '_runs'] if mode != 'algorithm_seed' else 10
            for run in range(repeats):
                path = self.proc / f'stability/{mode}_{run:02d}.parquet'
                if path.exists():
                    found_all = pd.read_parquet(path)
                else:
                    rows = []
                    disturbed = None if mode == 'algorithm_seed' else paired_perturbations(
                        self.arms, np.random.default_rng(self.c['seed'] + run +
                            (2000 if mode == 'edge_noise' else 3000)), mode=mode,
                        drop_fraction=self.b['stability']['drop_fraction'],
                        noise_sigma=self.b['stability']['edge_noise_sigma'])
                    for arm, graph in self.arms.items():
                        if mode == 'algorithm_seed':
                            altered = graph; kernel = self.kernels[arm]
                        else:
                            altered = disturbed[arm]
                            kernel = harmonic_kernel(compose_transition_matrix(altered, self.b['relation_budget']))
                        for q in self.c['queries']:
                            scores = self.solve(kernel, q)
                            found = self.found(scores, altered, seed=self.c['seed'] + run + 1 if mode == 'algorithm_seed' else None)
                            found['query'] = q['name']; found['arm'] = arm
                            rows.append(found)
                    found_all = pd.concat(rows, ignore_index=True)
                    self.save(f'stability/{mode}_{run:02d}', found_all)
                paths.append(path)
                for (query, arm), base in bases.groupby(['query', 'arm'], sort=True):
                    trial = found_all.loc[found_all['query'].eq(query) & found_all.arm.eq(arm)]
                    trials.extend({**r, 'query': query, 'arm': arm, 'mode': mode, 'run': run,
                                   'effective_perturbation': True} for r in match_trials(base, trial))
                if (run + 1) % 5 == 0:
                    LOGGER.info('paired stability %s %d/%d', mode, run + 1, repeats)
        matches = pd.DataFrame(trials)
        summaries, membership = [], []
        for (query, arm), base in bases.groupby(['query', 'arm'], sort=True):
            m = matches.loc[matches['query'].eq(query) & matches.arm.eq(arm)]
            summary, frequencies = summarize_stability(base, m, settings, method='weighted_leiden')
            for index, row in summary.iterrows():
                minimum = frequencies.loc[frequencies.module_id.eq(row.module_id)].groupby('gene_id').frequency.min()
                core = sorted(minimum.loc[minimum.ge(settings['core_frequency'])].index, key=int)
                summary.at[index, 'stable_core_gene_ids'] = core
                summary.at[index, 'stable_core_gene_count'] = len(core)
            summary['passes_gene_assignment_gate'] = summary.gene_assignment_profile_q.le(.05) & summary.gene_assignment_module_q.le(.05)
            summary['passes_original_HPO_specificity'] = False
            summary['original_HPO_gate_status'] = ('parent_failed_query_gate' if arm == 'A_original'
                else 'not_evaluable_changed_graph_and_gene_evidence_requires_new_matched_HPO_protocol')
            summary['validated_mechanism'] = False
            summary['hpo_dropout_status'] = 'single_HPO_not_evaluable' if query != 'lipid_inflammation' else 'branch_removal_not_interaction_test'
            frequencies['query'] = query; frequencies['arm'] = arm
            summaries.append(summary); membership.append(frequencies)
        paths += [self.save('stability_matches', matches), self.save('all_modules', pd.concat(summaries, ignore_index=True)),
                  self.save('module_membership_frequency', pd.concat(membership, ignore_index=True))]
        self.complete('stability', paths)

    def explanations(self) -> None:
        if check_receipt(self.out / 'explanations_complete.json'):
            return
        registry = pd.read_parquet(self.proc / 'all_modules.parquet')
        card_rows, all_paths, audits, deletions = [], [], [], []
        for arm, graph in self.arms.items():
            for q in self.c['queries']:
                result = clamped_diffusion(graph, self.vector(q), self.b['relation_budget'], **self.b['diffusion'])
                modules = registry.loc[registry['query'].eq(q['name']) & registry.arm.eq(arm) & registry.passes_graph_and_seed_gate]
                gi = self.nodes.loc[self.nodes.node_type.eq('gene')].set_index('node_id').node_index
                target = []
                for row in modules.itertuples():
                    genes = sorted(map(str, row.gene_ids), key=lambda g: (-result.scores[int(gi[g])], int(g)))[:10]
                    for g in genes:
                        card_rows.append({'module_key': row.module_key, 'query': q['name'], 'arm': arm,
                            'gene_id': g, 'potential': float(result.scores[int(gi[g])]),
                            'reference_activity': float(self.activity[g]) if g in self.activity else None,
                            'passes_gene_assignment_gate': row.passes_gene_assignment_gate,
                            'mechanism_validated': False})
                    target += genes
                path, audit = current_paths(result, self.nodes, self.vector(q), sorted(set(target), key=int), maximum_edges=6)
                for table in [path, audit]:
                    table['query'] = q['name']; table['arm'] = arm
                all_paths.append(path); audits.append(audit)
                if len(modules):
                    contribution = clamped_node_contributions(result, graph, self.nodes, self.vector(q),
                        modules, self.b['relation_budget'], self.b['diffusion'], maximum_nodes=3)
                    contribution['query'] = q['name']; contribution['arm'] = arm
                    deletions.append(contribution)
        files = [self.save('node_cards', pd.DataFrame(card_rows)),
                 self.save('actual_paths', pd.concat(all_paths, ignore_index=True)),
                 self.save('path_exclusions', pd.concat(audits, ignore_index=True)),
                 self.save('node_deletion_sensitivity', pd.concat(deletions, ignore_index=True)
                    if deletions else pd.DataFrame(columns=['query', 'arm', 'gene_id']))]
        self.complete('explanations', files)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    with threadpool_limits(limits=2):
        pilot = Pilot()
        pilot.candidates()
        pilot.nulls()
        pilot.stability()
        pilot.explanations()


if __name__ == '__main__':
    main()
