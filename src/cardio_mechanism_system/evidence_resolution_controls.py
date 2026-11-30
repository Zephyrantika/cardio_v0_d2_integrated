"""Fixed-topology checks of diffusion, module reselection and null statistics."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cardio_mechanism_system.affinity_modules import partition_from_adjacency
from cardio_mechanism_system.io import runtime_versions, write_json
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.next_delivery import relative_files, verify_files
from cardio_mechanism_system.public_background import empirical_upper_p

LOGGER = logging.getLogger(__name__)
CASES = ("planted_local_signal", "shared_hub", "oversized_common_module")


def synthetic_graph(case: str, *, seed: int) -> tuple[pd.DataFrame, csr_matrix, csr_matrix]:
    """Create one fixed topology with an observed HPO and 63 null HPOs.

    Every HPO has the same number and weights of incident gene links within
    a case. The signal case concentrates only the observed input on a planted
    six-gene clique. Other cases give all HPOs identical molecular neighbours,
    making molecular predictions exactly exchangeable by construction.
    """
    if case not in CASES:
        raise ValueError("Unknown synthetic control")
    hp_count, gene_count = 64, 160 if case == CASES[2] else 32
    nodes = pd.DataFrame(dict(node_index=np.arange(hp_count + gene_count),
        node_type=["phenotype"] * hp_count + ["gene"] * gene_count,
        node_id=[f"HP:{i + 1:07d}" for i in range(hp_count)] + [str(i + 1) for i in range(gene_count)]))
    rows, cols, values = [], [], []
    mr, mc, mv = [], [], []

    def edge(a: int, b: int, weight: float, molecular: bool = False) -> None:
        rows.extend((a, b)); cols.extend((b, a)); values.extend((weight, weight))
        if molecular:
            mr.extend((a, b)); mc.extend((b, a)); mv.extend((weight, weight))

    rng = np.random.default_rng(seed)
    if case == CASES[0]:
        for a in range(gene_count):
            for b in range(a + 1, gene_count):
                if a < 6 and b < 6:
                    edge(hp_count + a, hp_count + b, .2, True)
                elif b == a + 1:
                    edge(hp_count + a, hp_count + b, .01, True)
        for h in range(hp_count):
            neighbours = np.arange(6) if h == 0 else rng.choice(np.arange(6, gene_count), 6, replace=False)
            for gene in neighbours:
                edge(h, hp_count + int(gene), 1.)
    elif case == CASES[1]:
        for gene in range(1, gene_count):
            edge(hp_count, hp_count + gene, 1., True)
        for h in range(hp_count):
            for gene in range(6):
                edge(h, hp_count + gene, 1.)
    else:
        for a in range(gene_count):
            for b in range(a + 1, gene_count):
                edge(hp_count + a, hp_count + b, 1., True)
        for h in range(hp_count):
            for gene in range(gene_count):
                edge(h, hp_count + gene, 1.)
    shape = (len(nodes), len(nodes))
    return nodes, csr_matrix((values, (rows, cols)), shape=shape), csr_matrix((mv, (mr, mc)), shape=shape)


def run_control_cases(*, seed: int, null_draws: int = 199) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run actual C0 and W-Leiden with full null reselection on three controls."""
    if null_draws < 19:
        raise ValueError("At least 19 null draws required for a 0.05 empirical test")
    settings = dict(top_genes=300, top_pathways=80, resolution=1., minimum_genes=5, maximum_genes=150)
    summaries, readouts = [], []
    for case in CASES:
        nodes, affinity, molecular = synthetic_graph(case, seed=seed)
        operator = JointOperator.from_affinity(affinity)
        seeds = np.zeros((len(nodes), 64))
        seeds[np.arange(64), np.arange(64)] = 1.
        solved = sparse_graph_solve(operator, seeds, np.zeros(len(nodes)),
            continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20)
        rng = np.random.default_rng(seed)
        selected = np.r_[0, rng.integers(1, 64, null_draws)]
        statistics, counts, rejected = [], [], []
        for draw, hpo in enumerate(selected):
            modules, audit = partition_from_adjacency(solved.scores[:, int(hpo)], molecular, nodes, settings, seed=seed)
            maximum = float(modules.module_statistic.max()) if len(modules) else 0.
            statistics.append(maximum); counts.append(len(modules))
            rejected.append(int(audit.reason.eq("above_maximum_genes").sum()))
            readouts.append(dict(case=case, role="observed" if draw == 0 else "null", draw=draw,
                hpo_index=int(hpo), modules=len(modules), maximum_statistic=maximum,
                oversized_rejections=rejected[-1], full_reselection=True, synthetic_only=True))
        p_value = empirical_upper_p(statistics[0], np.asarray(statistics[1:]))
        target = set(map(str, range(1, 7)))
        actual, _ = partition_from_adjacency(solved.scores[:, 0], molecular, nodes, settings, seed=seed)
        recovered = max((len(target & set(gs)) / len(target | set(gs)) for gs in actual.gene_ids), default=0.)
        gene_ix = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        symmetry = float(np.max(np.abs(solved.scores[gene_ix, 1:] - solved.scores[gene_ix, 0][:, None])))
        passed = bool(p_value <= .05 and recovered >= .8) if case == CASES[0] else bool(p_value > .05 and symmetry <= 1e-12)
        if case == CASES[2]:
            passed = passed and rejected[0] > 0 and counts[0] == 0
        summaries.append(dict(case=case, nodes=len(nodes), genes=len(gene_ix), observed_modules=counts[0],
            observed_maximum=statistics[0], p_value=p_value, planted_core_jaccard=recovered,
            null_draws=null_draws, unique_null_profiles=len(set(selected[1:].tolist())),
            null_sampling="independent_with_replacement_from_63_fixed_HPO_profiles",
            repeated_draws_not_independent_biological_profiles=True,
            gene_prediction_symmetry_error=symmetry, oversized_rejections=rejected[0],
            converged=bool(solved.diagnostics["converged"]), boundary_error=solved.diagnostics["boundary_error"],
            maximum_residual=solved.diagnostics["fixed_point_max_residual"], passed=passed,
            synthetic_only=True, biological_validation=False))
        LOGGER.info("topology_control case=%s modules=%d p=%.6f passed=%s", case, counts[0], p_value, passed)
    return pd.DataFrame(summaries), pd.DataFrame(readouts)


def run_controls(root: Path, config_path: Path) -> None:
    """Freeze, execute and seal the independent synthetic controls."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    proc, out = [root / config[key] for key in ("processed", "output")]
    for path in (proc, out):
        if not path.resolve().is_relative_to(root.resolve()) or path.resolve().is_relative_to(root / "data/raw"):
            raise ValueError("Unsafe synthetic output path")
        path.mkdir(parents=True, exist_ok=True)
    target = out / "completion_manifest.json"
    if target.exists():
        record = json.loads(target.read_text(encoding="utf-8"))
        verify_files(root, record["inputs"]); verify_files(root, record["outputs"])
        return
    files = [config_path, Path(__file__).resolve(), root / "scripts/run_cardio_evidence_resolution_controls.py",
        root / "tests/cardio_system/test_evidence_resolution_controls.py", root / config["protocol"],
        root / "src/cardio_mechanism_system/affinity_modules.py", root / "src/cardio_mechanism_system/joint_model.py",
        root / "src/cardio_mechanism_system/public_background.py", root / "src/cardio_mechanism_system/io.py"]
    hashes = relative_files(root, files)
    freeze = out / "input_freeze.json"
    if freeze.exists():
        if json.loads(freeze.read_text(encoding="utf-8"))["inputs"] != hashes:
            raise ValueError("Synthetic prefitting inputs changed")
    else:
        write_json(freeze, dict(inputs=hashes, frozen_before_control_scoring=True))
    started = time.perf_counter()
    summary, draws = run_control_cases(seed=config["seed"], null_draws=config["null_draws"])
    summary.to_parquet(proc / "control_summary.parquet", index=False)
    draws.to_parquet(proc / "control_readouts.parquet", index=False)
    summary.to_csv(out / "control_summary.csv", index=False)
    write_json(out / "decision.json", dict(controls_passed=bool(summary.passed.all()),
        synthetic_only=True, new_independent_validation=False, seconds=time.perf_counter() - started))
    text = "# 固定拓扑统计能力检查\n\n使用实际C0稀疏传播、Leiden完整重选和选择后最大统计。三个固定case为植入局部信号、公共枢纽、超大公共模块；199次有放回Monte Carlo抽样不冒充199个独立生物profile。\n\n```csv\n" + summary.to_csv(index=False) + "```\n\n仅验证这一组合流程在受控合成图中的行为，不证明真实画像可交换或具有生物机制，也不替代真实匹配池资格。\n"
    (out / "report_zh.md").write_text(text, encoding="utf-8")
    outputs = [p for folder in (proc, out) for p in folder.iterdir() if p.is_file() and p != target]
    write_json(target, dict(status="complete", run_id=config["run_id"], created_utc=datetime.now(timezone.utc).isoformat(),
        inputs=hashes, outputs=relative_files(root, outputs), runtime=runtime_versions(),
        controls_passed=bool(summary.passed.all()), synthetic_only=True, new_independent_validation=False))
    verify_files(root, hashes)

