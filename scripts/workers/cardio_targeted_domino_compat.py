"""Use a separate NumPy 1 runtime for the unchanged official DOMINO worker."""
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
    """Fail before biological inference if the solver corrupts output indices."""
    if np.__version__ != '1.26.4':
        raise ValueError('Expected isolated NumPy 1.26.4')
    nodes, edges = pcst_fast.pcst_fast([[0, 1], [1, 2], [2, 3]], [1.] * 4,
                                     [.8, 1.8, 2.8], -1, 1, 'strong', 0)
    np.testing.assert_array_equal(nodes, [0, 1])
    np.testing.assert_array_equal(edges, [0])
    spec = importlib.util.spec_from_file_location('official_worker_adapter', ROOT / 'scripts/workers/cardio_targeted_domino.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.main()


if __name__ == '__main__':
    main()
