"""Fixed J3 phenotype-dependence and additive-reference diagnostics."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes
from cardio_mechanism_system.joint_fused import fused_components
from cardio_mechanism_system.joint_fused_cycle import FusedCycle, configure_methods, METHOD
from cardio_mechanism_system.joint_readout_fast import enable_fast_readout


def main() -> None:
    configure_logger(); configure_methods(); enable_fast_readout()
    cycle = FusedCycle(ROOT, ROOT / "configs/cardio_joint_fused.json")
    if (cycle.out / "completion_manifest.json").exists():
        raise ValueError("Cannot add diagnostics after sealing")
    if cycle.done("coupling"):
        return
    cycle.stage_calibrate(); cycle.set_observed_seeds()
    source = Path(__file__).resolve()
    snapshot = cycle.out / "technical_sources" / source.name
    if not snapshot.exists():
        shutil.copyfile(source, snapshot)
    protocol = cycle.out / "coupling_protocol.json"
    write_json(protocol, {"inputs": relative_hashes(ROOT, [source, snapshot, cycle.config_path, cycle.proc / "thresholds.parquet",
        cycle.out / "candidates_complete.json"]), "fixed_scale_query": "lipid_inflammation",
        "different_anchor_sets_also_affect_linear_model": True, "biological_synergy_test": False,
        "weights_fixed_in_original_plan": [.25, .5, .75]})
    with threadpool_limits(limits=1):
        q = "lipid_inflammation"
        seeds = {"joint": cycle.profile_seeds[q], "lipid_only": cycle.profile_seeds["lipid"],
                 "inflammation_only": cycle.profile_seeds["inflammation"]}
        results, linear, modules = {}, {}, {}
        rows = []
        base = pd.read_parquet(cycle.proc / "base_modules.parquet")
        base_genes = set(g for gs in base.loc[base["query"].eq(q) & base.method.eq(METHOD), "gene_ids"] for g in gs)
        for label, seed in seeds.items():
            result = cycle.fit_fused(cycle.tv(), seed, q)
            found, _ = fused_components(result, cycle.tv(), cycle.nodes, **cycle.c["modules"])
            results[label] = result.result.scores
            linear[label] = cycle.solve(cycle.tv().base, seed, np.zeros(len(cycle.nodes))).scores
            genes = set(g for gs in found.gene_ids for g in gs)
            rows.append({"scenario": label, "shared_penalty_calibration_query": q, "HPO_count": int((seed > 0).sum()),
                "modules": len(found), "active_genes": int((result.result.scores[cycle.genes] > 0).sum()),
                "module_gene_union_jaccard_to_joint": len(genes & base_genes)/len(genes | base_genes) if genes | base_genes else 0.,
                "test_role": "phenotype_dependence_not_invariance_or_causality"})
        mask = cycle.penalized
        delta = results["joint"] - .5 * (results["lipid_only"] + results["inflammation_only"])
        linear_delta = linear["joint"] - .5 * (linear["lipid_only"] + linear["inflammation_only"])
        additive = pd.DataFrame([{"method": METHOD, "shared_penalty_scale": True,
            "molecular_l1_joint_minus_additive": float(np.abs(delta[mask]).sum()),
            "linear_boundary_reference_l1_difference": float(np.abs(linear_delta[mask]).sum()),
            "l1_after_subtracting_linear_boundary_reference": float(np.abs((delta-linear_delta)[mask]).sum()),
            "biological_synergy_demonstrated": False}])
        weights = []
        for weight in [.25, .75]:
            seed = cycle.boundary(["HP:0003141", "HP:0011227"], [weight,1-weight], "fixed_joint_weight_sensitivity")
            result = cycle.fit_fused(cycle.tv(), seed, q)
            found, _ = fused_components(result, cycle.tv(), cycle.nodes, **cycle.c["modules"])
            weights.append({"lipid_weight": weight, "inflammation_weight":1-weight, "eligible_modules":len(found),
                "active_genes":int((result.result.scores[cycle.genes]>0).sum()), "clinical_calibration":False})
        counts = pd.DataFrame([{"name":"fixed_joint_scenarios", "input_count":5,"output_count":5,"removed_count":0,"unresolved_count":0}])
        paths = [protocol, snapshot, cycle.save("joint_dependency_fused",pd.DataFrame(rows)),
                 cycle.save("joint_vs_additive_fused",additive), cycle.save("joint_weight_sensitivity_fused",pd.DataFrame(weights)),
                 cycle.save("joint_diagnostic_counts",counts)]
        cycle.complete("coupling",paths)


if __name__ == "__main__":
    main()
