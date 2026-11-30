"""Audit official DOMINO final enrichment without changing frozen experiment runs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.modular_pilot import digest_file, save_json


def run() -> None:
    """Replay fixed inputs in separate folders and include a synthetic control."""
    spec = importlib.util.spec_from_file_location('targeted_domino_worker', ROOT / 'scripts/workers/cardio_targeted_domino.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    from scipy.stats import hypergeom
    c = worker.C
    out = ROOT / c['output']
    base = ROOT / c['processed'] / 'domino_diagnostic'
    protocol = out / 'domino_diagnostic_protocol.json'
    paths = [Path(__file__), ROOT / 'scripts/workers/cardio_targeted_domino.py']
    paths += [ROOT / c['processed'] / f'domino/{b}/base/job.json' for b in ['lipid', 'urate', 'inflammation']]
    fingerprints = {str(p.resolve()): digest_file(p) for p in paths}
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != fingerprints:
            raise ValueError('DOMINO diagnostic inputs changed')
    else:
        save_json(protocol, {'inputs': fingerprints, 'changes_to_final_selection': False,
                            'real_input_thresholds_unchanged': True})
    original = worker.domino.get_final_modules
    records = []
    current = {}

    def observed_final(graph, putative, threshold):
        total = len(graph)
        active = sum(bool(graph.nodes[n]['pertubed_node']) for n in graph)
        tests = []
        for module in putative:
            hits = sum(bool(graph.nodes[n]['pertubed_node']) for n in module)
            tests.append({'genes': len(module), 'active': hits,
                          'p_value': float(hypergeom.sf(hits - 1, total, active, len(module))),
                          'threshold': threshold / len(putative)})
        selected = original(graph, putative, threshold)
        current.update(total_genes=total, correctly_recognized_active=active,
                       putative_tests=tests, final_modules=len(selected))
        return selected

    worker.domino.get_final_modules = observed_final
    jobs = []
    for branch in ['lipid', 'urate', 'inflammation']:
        job = json.loads((ROOT / c['processed'] / f'domino/{branch}/base/job.json').read_text(encoding='utf8'))
        job['folder'] = str(base / branch)
        jobs.append((branch, job))
    # A 10-gene active clique among 200 total genes provides an obvious
    # enrichment control; this is software validation, not biological evidence.
    genes = [str(i) for i in range(1, 201)]
    edges = [[str(i), str(j)] for start in range(1, 201, 10)
             for i in range(start, start + 10) for j in range(i + 1, start + 10)]
    jobs.append(('synthetic_positive', {'genes': genes, 'edges': edges,
                 'active': genes[:10], 'seed': c['seed'], 'folder': str(base / 'synthetic_positive')}))
    for name, job in jobs:
        current = {}
        cached = Path(job['folder']) / 'diagnostic.json'
        if cached.exists():
            record = json.loads(cached.read_text(encoding='utf8'))
        else:
            if (Path(job['folder']) / 'domino_result.json').exists():
                raise ValueError('Incomplete diagnostic run; use a new diagnostic version')
            result = worker.run_job(job)
            record = {'case': name, 'result': result, **current}
            save_json(cached, record)
        records.append(record)
    real = [r for r in records if r['case'] != 'synthetic_positive']
    positive = records[-1]
    if not all(r['correctly_recognized_active'] == 30 for r in real):
        raise ValueError('Real active gene identifiers not preserved')
    if not positive.get('final_modules', 0):
        raise ValueError('Synthetic DOMINO positive control did not pass')
    save_json(out / 'domino_diagnostic_summary.json', {
        'status': 'complete', 'records': records, 'positive_control_passed': True,
        'real_results_reproduced': all(not r['final_modules'] for r in real),
        'scope': 'official_core_with_Windows_compatibility_adapter_not_original_Linux_environment'})


if __name__ == '__main__':
    run()
