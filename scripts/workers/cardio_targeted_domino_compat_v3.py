"""Preserve integer gene IDs as strings and validate the isolated PCST runtime."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
C = json.loads((ROOT / 'configs/cardio_targeted_optimization.json').read_text(encoding='utf8'))
EXT = ROOT / C['external']
sys.path.insert(0, str(EXT / 'runtime'))
sys.path.insert(0, str(EXT / 'domino_compat_runtime'))
import numpy as np
import pandas as pd
import scipy
import pcst_fast


def main() -> None:
    """Verify dependency behavior and active identifiers before module inference."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    job = json.loads(Path(args.job).read_text(encoding='utf8'))
    if np.__version__ != '1.26.4':
        raise ValueError('Expected isolated NumPy 1.26.4')
    spec = importlib.util.spec_from_file_location('official_pcst_tests', EXT / 'runtime/pcst_fast/test_pcst_fast.py')
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    for name in ['test_simple1', 'test_simple2', 'test_num_clusters']:
        getattr(tests, name)()
    spec = importlib.util.spec_from_file_location('official_worker_adapter', ROOT / 'scripts/workers/cardio_targeted_domino.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    extract = worker.domino.extract_scores
    observed = {}

    def string_identifiers(path):
        table = extract(path)
        # Pandas 2 infers an integer index for a one-column numeric-ID file
        # despite dtype=str. Network nodes and project NCBI IDs are strings.
        table.index = table.index.astype(str)
        if set(table.index) != set(job['active']):
            raise ValueError('Active gene parsing changed identifiers')
        return table

    add_scores = worker.domino.add_scores_to_nodes

    def checked_activity(graph, table):
        graph = add_scores(graph, table)
        active = {str(n) for n in graph if graph.nodes[n]['pertubed_node']}
        expected = set(job['active']) & set(map(str, graph.nodes))
        if active != expected:
            raise ValueError('DOMINO did not recognize exactly the active gene set')
        observed['recognized_active_genes'] = len(active)
        return graph

    worker.domino.extract_scores = string_identifiers
    worker.domino.add_scores_to_nodes = checked_activity
    result = worker.run_job(job)
    folder = Path(job['folder'])
    receipt = folder / 'runtime_validation.json'
    if not receipt.exists():
        receipt.write_text(json.dumps({'numpy': np.__version__, 'pandas': pd.__version__,
            'scipy': scipy.__version__, 'official_pcst_unit_tests_passed': 3, **observed,
            'adaptation': 'input_index_astype_str;unchanged_official_module_selection',
            'solver_and_activity_checks_passed': True}, indent=2), encoding='utf8')
    if result['status'] != 'complete':
        raise RuntimeError(result)


if __name__ == '__main__':
    main()
