"""Fit one expression context on PESA training people and freeze mechanism outputs."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
from threadpoolctl import threadpool_limits
import yaml
from cardio_mechanism_system.branch_modules import match_trials, summarize_stability
from cardio_mechanism_system.focused_improvement import expression_context
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.mechanism import perturb_relations
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from cardio_mechanism_system.modular_pilot import align_feature_table, digest_file, save_json
from cardio_mechanism_system.simplified import clamped_diffusion, partition_potentials, current_paths, clamped_node_contributions
from cardio_mechanism_system.source_compare import harmonic_kernel, batched_clamped
from cardio_mechanism_system.targeted_mechanism import concentration_statistic
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix


def run() -> None:
    """No new cohort, outcome, or test-person expression enters graph fitting."""
    config = ROOT / 'configs/cardio_focused_improvement.json'
    c = json.loads(config.read_text(encoding='utf8'))
    out, proc, parent, pilot = [ROOT / c[k] for k in ['output', 'processed', 'parent_processed', 'pilot']]
    out.mkdir(parents=True, exist_ok=True); folder = proc / 'mechanism'; folder.mkdir(parents=True, exist_ok=True)
    b = yaml.safe_load((ROOT / c['baseline_config']).read_text(encoding='utf8'))
    branches = yaml.safe_load((ROOT / c['branches']).read_text(encoding='utf8'))['branches']
    graph_dir = ROOT / b['graph_dir']
    names = ['hpo_hpo', 'hpo_gene', 'gene_hpo', 'gene_gene', 'gene_pathway', 'pathway_gene', 'pathway_pathway']
    paths = [config, Path(__file__), ROOT / 'src/cardio_mechanism_system/focused_improvement.py',
        ROOT / c['baseline_config'], ROOT / c['branches'], pilot / 'folds.parquet', pilot / 'pesa_log_cpm.parquet',
        ROOT / c['cohorts'] / 'cohort/pesa_covariates.parquet', parent / 'mechanism/heterogeneous_modules.parquet',
        graph_dir / 'node_map.parquet', ROOT / c['private_gateway'], Path(c['draft'])]
    paths += [graph_dir / f'A_{name}.npz' for name in names]
    paths += [parent / f'mechanism/original/{branch["branch"]}/matched_null_pool.parquet' for branch in branches]
    inputs = {str(p.resolve()): digest_file(p) for p in paths}
    protocol = out / 'mechanism_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs: raise ValueError('Context mechanism inputs changed')
    else:
        save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
            'config': c['context'], 'heldout_fold': 0, 'labels_used_in_context_fit': False,
            'new_cohort_used_in_graph_fit': False, 'clinical_causality_claim': False})
    complete = out / 'mechanism_complete.json'
    if complete.exists():
        for path, sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(path)) != sha: raise ValueError('Context mechanism output changed')
        return
    logger = configure_logger()
    folds = pd.read_parquet(pilot / 'folds.parquet'); ids = folds.sample_id.tolist()
    train = np.flatnonzero(folds.fold.ne(0)); test = np.flatnonzero(folds.fold.eq(0))
    expression = align_feature_table(pd.read_parquet(pilot / 'pesa_log_cpm.parquet'), ids).set_index('sample_id')
    cov = align_feature_table(pd.read_parquet(ROOT / c['cohorts'] / 'cohort/pesa_covariates.parquet'), ids)
    covariates = np.column_stack([cov.age.to_numpy(float), cov.sex.eq('Male').astype(float)])
    nodes = pd.read_parquet(graph_dir / 'node_map.parquet')
    original = {name: load_npz(graph_dir / f'A_{name}.npz').tocsr() for name in names}
    weighted, audit, summary = expression_context(original['gene_gene'], nodes, expression, covariates, train)
    audit.to_parquet(folder / 'expression_edge_audit.parquet', index=False)
    save_npz(folder / 'A_gene_gene_context.npz', weighted)
    save_json(folder / 'context_fit_audit.json', {**summary,
        'training_sample_ids': [ids[i] for i in train], 'evaluation_sample_ids': [ids[i] for i in test]})
    graph = dict(original, gene_gene=weighted)
    # An expression bootstrap refits the edge weights on sampled training people;
    # baseline edges and phenotype seed remain fixed in this separate sensitivity.
    bootstraps = []
    for run in range(10):
        cache = folder / f'bootstrap_ppi_{run:02}.npz'
        if cache.exists(): ppi = load_npz(cache).tocsr()
        else:
            selected = np.random.default_rng(c['seed'] + 5000 + run).choice(train, len(train), replace=True)
            ppi, _, _ = expression_context(original['gene_gene'], nodes, expression, covariates, selected)
            save_npz(cache, ppi)
        bootstraps.append(ppi)
    baseline = pd.read_parquet(parent / 'mechanism/heterogeneous_modules.parquet')
    baseline = baseline.loc[baseline.graph_arm.eq('original')].copy()
    baseline['graph_arm'] = 'knowledge_reference'
    rows = []; null_rows = []
    settings = {'graph_modes': ['edge_noise', 'network_subsample'],
        'runs_per_mode': 20, 'random_seed_runs': 10, 'threshold_mode_mean_jaccard': .6,
        'core_frequency': .8, 'minimum_core_genes': 5}
    gene_ix = nodes.loc[nodes.node_type.eq('gene'), 'node_index'].to_numpy(int)
    kernel = harmonic_kernel(compose_transition_matrix(graph, b['relation_budget']))
    for branch in branches:
        name = branch['branch']; branch_dir = folder / name; branch_dir.mkdir(exist_ok=True)
        seed = np.zeros(len(nodes)); seed[int(nodes.loc[nodes.node_id.eq(branch['hpo_id']), 'node_index'].iloc[0])] = 1
        result = clamped_diffusion(graph, seed, b['relation_budget'], **b['diffusion'])
        pd.DataFrame({'node_index': nodes.node_index, 'potential': result.scores}).to_parquet(branch_dir / 'potentials.parquet', index=False)
        save_json(branch_dir / 'diffusion.json', result.diagnostics)
        base = partition_potentials(result.scores, graph, nodes, b['modules'], seed=c['seed'])
        base.to_parquet(branch_dir / 'base_modules.parquet', index=False)
        records = []
        for mode, total in [('edge_noise', 20), ('network_subsample', 20), ('algorithm_seed', 10), ('expression_bootstrap', 10)]:
            for run in range(total):
                cache = branch_dir / f'trial_{mode}_{run:02}.parquet'
                if cache.exists(): trial = pd.read_parquet(cache)
                else:
                    if mode == 'algorithm_seed':
                        trial = partition_potentials(result.scores, graph, nodes, b['modules'], seed=c['seed'] + run + 1)
                    else:
                        if mode == 'expression_bootstrap': altered = dict(graph, gene_gene=bootstraps[run])
                        else:
                            rng = np.random.default_rng(c['seed'] + run + (1000 if mode == 'edge_noise' else 2000))
                            altered = perturb_relations(graph, rng, mode=mode, drop_fraction=.15, noise_sigma=.10)
                        score = clamped_diffusion(altered, seed, b['relation_budget'], **b['diffusion'])
                        trial = partition_potentials(score.scores, altered, nodes, b['modules'], seed=c['seed'])
                    trial.to_parquet(cache, index=False)
                records.extend({**r, 'mode': mode, 'run': run, 'effective_perturbation': True} for r in match_trials(base, trial))
        matches = pd.DataFrame(records)
        summary, frequencies = summarize_stability(base, matches, settings, method='weighted_leiden')
        summary['passes_parent_comparable_gate'] = summary.passes_graph_and_seed_gate
        bootstrap_passes = []; bootstrap_means = []; extra_frequencies = []
        for row in summary.itertuples(index=False):
            trial = matches.loc[matches.module_id.eq(row.module_id) & matches['mode'].eq('expression_bootstrap')]
            core = []
            for gene in row.gene_ids:
                frequency = sum(str(gene) in set(map(str, x)) for x in trial.matched_gene_ids) / len(trial) if len(trial) else 0.
                extra_frequencies.append({'module_id': row.module_id, 'gene_id': str(gene),
                    'mode': 'expression_bootstrap', 'frequency': frequency, 'effective_runs': len(trial)})
                if frequency >= .8 and str(gene) in set(map(str, row.stable_core_gene_ids)): core.append(str(gene))
            mean = float(trial.matched_gene_jaccard.mean()) if len(trial) else 0.
            bootstrap_means.append(mean)
            bootstrap_passes.append(len(trial) == 10 and mean >= .6 and len(core) >= 5)
        summary['expression_bootstrap_mean_jaccard'] = bootstrap_means
        summary['passes_expression_bootstrap_gate'] = bootstrap_passes
        summary['passes_graph_and_seed_gate'] &= summary.passes_expression_bootstrap_gate
        frequencies = pd.concat([frequencies, pd.DataFrame(extra_frequencies)], ignore_index=True)
        summary['graph_arm'] = 'expression_context'; summary['branch'] = name; summary['method'] = 'heterogeneous_Leiden'
        summary.to_parquet(branch_dir / 'modules.parquet', index=False)
        matches.to_parquet(branch_dir / 'matches.parquet', index=False)
        frequencies.to_parquet(branch_dir / 'membership_frequency.parquet', index=False)
        rows.append(summary)
        # Retain exact graph paths and limited node contributions for draft alignment.
        genes = nodes.loc[nodes.node_type.eq('gene')].copy()
        genes['score'] = result.scores[genes.node_index.to_numpy(int)]
        genes = genes.sort_values(['score', 'node_index'], ascending=[False, True])
        genes.to_parquet(branch_dir / 'gene_ranking.parquet', index=False)
        paths, failures = current_paths(result, nodes, seed, genes.head(10).node_id.tolist())
        paths.to_parquet(branch_dir / 'explanation_paths.parquet', index=False)
        failures.to_parquet(branch_dir / 'path_failures.parquet', index=False)
        contribution = clamped_node_contributions(result, graph, nodes, seed,
            summary.loc[summary.passes_graph_and_seed_gate], b['relation_budget'], b['diffusion'], maximum_nodes=5)
        contribution.to_parquet(branch_dir / 'node_contributions.parquet', index=False)
        pool = pd.read_parquet(parent / f'mechanism/original/{name}/matched_null_pool.parquet')
        draws = []
        for start in range(0, len(pool), 12):
            part = pool.iloc[start:start+12]; seeds = np.zeros((len(nodes), len(part)))
            seeds[part.node_index.to_numpy(int), np.arange(len(part))] = 1
            scores, _ = batched_clamped(kernel, seeds, **b['diffusion'])
            draws.extend(concentration_statistic(scores[:, i], gene_ix) for i in range(len(part)))
        observed = concentration_statistic(result.scores, gene_ix)
        pool['context_concentration'] = draws
        pool.to_parquet(branch_dir / 'matched_null_results.parquet', index=False)
        null_rows.append({'branch': name, 'graph_arm': 'expression_context', 'observed': observed,
            'null_mean': float(np.mean(draws)), 'empirical_p': float((1 + np.sum(np.asarray(draws) >= observed)) / (1 + len(draws)))})
        logger.info(json.dumps({'event': 'expression_context_branch_complete', 'branch': name,
            'modules': len(summary), 'passes': int(summary.passes_graph_and_seed_gate.sum())}))
    contextual = pd.concat(rows, ignore_index=True)
    registry = pd.concat([baseline, contextual], ignore_index=True)
    registry.to_parquet(folder / 'all_modules.parquet', index=False)
    membership = []
    for row in registry.itertuples(index=False):
        membership.extend({'branch': row.graph_arm + '|' + row.branch, 'module_id': row.module_id,
            'gene_id': str(g), 'graph_arm': row.graph_arm, 'original_branch': row.branch,
            'passes_graph_and_seed_gate': row.passes_graph_and_seed_gate} for g in row.gene_ids)
    pd.DataFrame(membership).to_parquet(folder / 'membership.parquet', index=False)
    null = pd.DataFrame(null_rows)
    old_null = pd.read_parquet(parent / 'mechanism/phenotype_specificity.parquet')
    old_null = old_null.loc[old_null.graph_arm.eq('original'), ['branch', 'graph_arm', 'observed', 'null_mean', 'empirical_p']].copy()
    old_null['graph_arm'] = 'knowledge_reference'
    null = pd.concat([old_null, null], ignore_index=True)
    null['q_value'] = benjamini_hochberg(null.empirical_p)
    null.to_parquet(folder / 'phenotype_specificity.parquet', index=False)
    save_json(out / 'mechanism_summary.json', {'status': 'complete', 'context_fit': summary_dict(folder),
        'context_modules': len(contextual), 'context_stable_modules': int(contextual.passes_graph_and_seed_gate.sum()),
        'null_q_pass': int(null.q_value.lt(.05).sum()), 'source_bias_repaired_by_expression': False})
    save_json(complete, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p)
        for p in folder.rglob('*') if p.is_file()}})


def summary_dict(folder: Path) -> dict:
    return json.loads((folder / 'context_fit_audit.json').read_text(encoding='utf8'))


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
