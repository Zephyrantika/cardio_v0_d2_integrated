"""Correct the PCST NumPy ABI issue in a preserved, separately registered run."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import pandas as pd
from run_cardio_targeted_mechanism import Experiment
from cardio_mechanism_system.modular_pilot import digest_file, save_json


def run() -> None:
    """Repeat only the affected comparison with all scientific rules retained."""
    exp = Experiment()
    folder = exp.proc / 'domino_compat_v3'
    folder.mkdir(exist_ok=True)
    complete = exp.out / 'domino_compat_v3_complete.json'
    protocol = exp.out / 'domino_compat_v3_protocol.json'
    compat = ROOT / exp.c['external'] / 'domino_compat_runtime'
    paths = [Path(__file__), ROOT / 'scripts/workers/cardio_targeted_domino_compat_v3.py',
             exp.out / 'mechanism_protocol.json', exp.out / 'mechanism_complete.json',
             exp.proc / 'mechanism/heterogeneous_modules.parquet']
    paths += [p for p in compat.rglob('*') if p.is_file() and p.suffix in {'.py', '.pyd', '.dll'}]
    inputs = {str(p.resolve()): digest_file(p) for p in paths}
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
            raise ValueError('Corrected DOMINO inputs changed')
    else:
        save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
            'reason': 'pcst_fast_1.0.10_returns_corrupt_indices_with_Numpy2.4.6_in_this_Windows_environment',
            'fix': 'isolated_numpy1.26.4_pandas2.2.3_scipy1.13.1_same_pcst_and_official_DOMINO',
            'pandas_index_fix': 'input_index_astype_str_with_exact_active_gene_set_assertion', 'v2_invalid_zero_active': True, 'old_outputs_preserved': True, 'scientific_thresholds_changed': False,
            'old_DOMINO_biological_results_valid': False, 'other_mechanism_and_prediction_results_affected': False})
    if complete.exists():
        for name, sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name)) != sha:
                raise ValueError('Corrected DOMINO output changed')
        return

    def call(self, genes, edges, active, original_folder, seed, scores):
        target = folder / original_folder.relative_to(exp.proc / 'domino')
        target.mkdir(parents=True, exist_ok=True)
        job_path = target / 'job.json'
        save_json(job_path, {'genes': genes, 'edges': edges, 'active': active,
                            'folder': str(target.resolve()), 'seed': seed})
        result_path = target / 'domino_result.json'
        if not result_path.exists():
            with (target / 'worker.log').open('w', encoding='utf8') as stream:
                result = subprocess.run([str(ROOT / '.venv/python.exe'), '-X', 'utf8',
                    str(ROOT / 'scripts/workers/cardio_targeted_domino_compat_v3.py'), '--job', str(job_path)],
                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=120,
                    env=dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONUTF8='1'))
            if result.returncode:
                raise RuntimeError('Corrected DOMINO worker failed: ' + str(target))
        outcome = json.loads(result_path.read_text(encoding='utf8'))
        if outcome['status'] != 'complete':
            raise ValueError('Corrected DOMINO error')
        return self.wrap_modules(outcome['modules'], scores)

    original_save = exp.save

    def save(self, name, frame):
        original_save(name.replace('domino/', 'domino_compat_v3/', 1), frame)

    exp.domino_call = MethodType(call, exp)
    exp.save = MethodType(save, exp)
    exp.all_modules = pd.read_parquet(exp.proc / 'mechanism/heterogeneous_modules.parquet')
    exp.domino_comparison()
    registry = exp.all_modules
    registry.to_parquet(folder / 'all_module_registry.parquet', index=False)
    members = []
    for row in registry.itertuples(index=False):
        analysis = f'{row.graph_arm}|{row.method}|{row.branch}|{row.module_id}'
        members.extend({'branch': analysis, 'module_id': row.module_id, 'gene_id': str(gene),
                        'passes_graph_and_seed_gate': row.passes_graph_and_seed_gate,
                        'original_branch': row.branch, 'method': row.method,
                        'graph_arm': row.graph_arm, 'analysis_id': analysis} for gene in row.gene_ids)
    pd.DataFrame(members).to_parquet(folder / 'module_membership_for_external.parquet', index=False)
    save_json(complete, {'status': 'complete', 'outputs': {
        str(p.resolve()): digest_file(p) for p in folder.rglob('*') if p.is_file()}})


if __name__ == '__main__':
    run()
