"""Build calibrated clinical constraints and optionally run mechanism propagation."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.clinical_signal import calibrate_clinical_query, clinical_calibration_template
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.query import seed_vector
from cardio_mechanism_system.simplified import clamped_diffusion, partition_potentials

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--measurements", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.template:
        write_json(args.output / "calibration_template.json", clinical_calibration_template())
        write_json(args.output / "readiness.json", {"status": "disabled_pending_external_calibration_and_observed_measurements",
            "approved_calibrations": 0, "patient_measurements_used": 0,
            "clinical_or_IVUS_validation_complete": False})
        return
    if args.calibration is None or args.measurements is None:
        parser.error("--calibration and --measurements are required without --template")
    spec = importlib.util.spec_from_file_location("simplified_runner", ROOT / "scripts/run_cardio_simplified.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    config = module.load_config(ROOT / "configs/cardio_simplified.yaml")
    base, candidates, _, _ = module.ranking_inputs(config)
    nodes, relations, original_seeds, graph_qc = module.load_graph(config, base, candidates)
    payload = yaml.safe_load(config["query_file"].read_text(encoding="utf-8"))
    payload["clinical_measurements"] = json.loads(args.measurements.read_text(encoding="utf-8"))
    query, audit, qc = calibrate_clinical_query(payload,
        json.loads(args.calibration.read_text(encoding="utf-8")), pd.read_parquet(config["hpo_nodes"]), nodes)
    seeds = seed_vector(query, nodes, pd.read_parquet(config["ic_file"]))
    query.phenotypes.to_parquet(args.output / "phenotypes.parquet", index=False)
    query.measurements.to_parquet(args.output / "clinical_measurements.parquet", index=False)
    audit.to_parquet(args.output / "clinical_mapping_audit.parquet", index=False)
    write_json(args.output / "mapping_qc.json", {**qc, "seed_vector_changed": not np.array_equal(seeds, original_seeds),
        "input_sha256": {str(p): file_hash(p) for p in (args.calibration, args.measurements)},
        "graph_qc": graph_qc, "hiphive_scores_reused": False,
        "official_hiphive_refresh_required": qc["hpo_set_changed"]})
    result = clamped_diffusion(relations, seeds, config["relation_budget"], **config["diffusion"])
    modules = partition_potentials(result.scores, relations, nodes, config["modules"], seed=config["seed"])
    modules.to_parquet(args.output / "experimental_modules.parquet", index=False)
    pd.DataFrame({"node_index": nodes.node_index, "seed": seeds, "potential": result.scores}).to_parquet(
        args.output / "node_potentials.parquet", index=False)
    write_json(args.output / "diffusion_diagnostics.json", result.diagnostics)
    configure_logger().info("stage=clinical_signal_complete activated=%s", qc["activated_measurements"])


if __name__ == "__main__":
    main()
