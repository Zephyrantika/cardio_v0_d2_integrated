"""Evaluate frozen candidates on common measured assay domains without refitting."""
from __future__ import annotations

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
from sklearn.metrics import average_precision_score
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    c = json.loads((ROOT / 'configs/cardio_trait_cells.json').read_text(encoding='utf8'))
    proc, out = ROOT / c['processed'], ROOT / c['output']
    receipt = out / 'evaluation_complete.json'
    if receipt.exists():
        for name, sha in json.loads(receipt.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name)) != sha: raise ValueError('Changed functional evaluation output')
        return
    folder = ROOT / 'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/assays'
    assay_paths = [folder / (a + '_measured.parquet') for a in c['evaluation']['functional_endpoints']]
    input_paths = assay_paths + [proc / 'gene_rankings.parquet', proc / 'all_modules.parquet',
        out / 'explanations_complete.json', Path(__file__), ROOT / 'src/cardio_mechanism_system/trait_cells.py']
    inputs = {str(p.resolve()): digest_file(p) for p in input_paths}
    protocol = out / 'functional_evaluation_protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
        raise ValueError('Frozen evaluation inputs changed')
    if not protocol.exists():
        save_json(protocol, {'inputs': inputs, 'parameters': c['evaluation'],
            'already_exposed_development_assays': True, 'new_independent_validation': False,
            'eligibility': 'eligible_assay_true_and_unique_gene_in_all_three_graph_arms'})
    rank = pd.read_parquet(proc / 'gene_rankings.parquet')
    common = set.intersection(*(set(g.gene_id.astype(str)) for _, g in rank.groupby(['query', 'arm'])))
    metrics, differences, audits, used = [], [], [], []
    for assay, path in zip(c['evaluation']['functional_endpoints'], assay_paths, strict=True):
        source = pd.read_parquet(path)
        eligible = source.eligible_assay & source.gene_id.notna() & source.gene_id.isin(common)
        audit = source[['source_excel_row', 'gene_id', 'eligible_assay']].copy()
        audit['assay'] = assay; audit['included'] = eligible
        audit['reason'] = np.where(~source.eligible_assay, 'source_contract_excluded',
            np.where(~source.gene_id.isin(common), 'outside_common_graph_gene_universe', 'included'))
        audits.append(audit)
        target = source.loc[eligible, ['gene_id', 'assay_hit']].copy()
        if target.gene_id.duplicated().any(): raise ValueError('Nonunique measured assay gene')
        target = target.sort_values('gene_id', key=lambda s: s.astype(int)).reset_index(drop=True)
        y = target.assay_hit.to_numpy(int)
        if not 0 < y.sum() < len(y): raise ValueError('Degenerate measured-assay endpoint')
        for query in c['evaluation']['functional_queries']:
            scores = {}
            for arm in c['mechanism']['arms']:
                lookup = rank.loc[rank['query'].eq(query) & rank.arm.eq(arm)].set_index('gene_id').potential
                v = target.gene_id.map(lookup).to_numpy(float)
                if not np.isfinite(v).all(): raise ValueError('Missing common-universe score')
                scores[arm] = v
                row = {'assay': assay, 'query': query, 'arm': arm, 'measured_genes': len(y),
                    'assay_hits': int(y.sum()), 'hit_prevalence': float(y.mean()),
                    'AP': float(average_precision_score(y, v)), 'AP_over_prevalence': float(average_precision_score(y, v) / y.mean())}
                for k in c['evaluation']['top_k']:
                    ix = np.lexsort((target.gene_id.to_numpy(int), -v))[:k]
                    row[f'top{k}_assay_hits'] = int(y[ix].sum())
                    row[f'top{k}_recall'] = float(y[ix].sum() / y.sum())
                metrics.append(row)
                aligned = target.copy(); aligned['score'] = v
                aligned['arm'] = arm; aligned['query'] = query; aligned['assay'] = assay
                used.append(aligned)
            # Both the total change and the incremental contribution of cell context are reported.
            for baseline, selected in [('A_original', scores), ('B_trait', {
                    k: v for k, v in scores.items() if k in ['B_trait', 'C_trait_cell']})]:
                diff = paired_ap_bootstrap(y, selected, seed=c['seed'],
                    draws=c['evaluation']['bootstrap_draws'], baseline=baseline)
                diff['query'] = query; diff['assay'] = assay; differences.append(diff)
        logging.info('assay %s evaluated on %d measured genes and %d assay hits', assay, len(y), y.sum())
    paths = []
    for name, frame in [('functional_metrics', pd.DataFrame(metrics)),
        ('functional_paired_differences', pd.concat(differences, ignore_index=True)),
        ('functional_domain_audit', pd.concat(audits, ignore_index=True)),
        ('functional_aligned_scores', pd.concat(used, ignore_index=True))]:
        dest = proc / (name + '.parquet'); frame.to_parquet(dest, index=False); paths.append(dest)
    save_json(receipt, {'outputs': {str(p.resolve()): digest_file(p) for p in paths},
        'all_endpoints_reported': True, 'clinical_accuracy_or_causal_effect_estimated': False})


if __name__ == '__main__': main()
