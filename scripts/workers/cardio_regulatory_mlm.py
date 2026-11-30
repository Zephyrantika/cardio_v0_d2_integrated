"""Execute the official decoupler MLM on training-only response artifacts."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import decoupler as dc
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cardio_mechanism_system.io import file_hash
from cardio_mechanism_system.regulatory_response_trial import (
    immutable_json, make_design, network_variant, reconstruct_response,
)

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """No heldout response values are supplied to this process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    root = args.root.resolve()
    c = json.loads(args.config.read_text(encoding="utf-8"))
    proc, out = root / c["processed"], root / c["output"]
    seal = out / "predictions_frozen.json"
    if seal.exists():
        previous = json.loads(seal.read_text(encoding="utf-8"))
        for k, v in previous["inputs"].items():
            if file_hash(root / k) != v:
                raise ValueError("Prediction input changed")
        for k, v in previous["outputs"].items():
            if file_hash(root / k) != v:
                raise ValueError("Frozen prediction changed")
        LOGGER.info("predictions_verified")
        return
    network = pd.read_parquet(root / c["network"])
    source_inputs = [args.config, Path(__file__), root / "src/cardio_mechanism_system/regulatory_response_trial.py", root / c["network"]]
    results, audits = [], []
    with threadpool_limits(limits=1):
        for contrast in c["contrasts"]:
            name = contrast["target"]
            folder = proc / name
            axes = pd.read_parquet(folder / "response_axes.parquet")
            training = pd.read_parquet(folder / "training_response.parquet")
            source_inputs += [folder / "response_axes.parquet", folder / "training_response.parquet"]
            train_ids = axes.loc[axes.role.eq("activity_input"), "gene_id"].tolist()
            heldout_ids = axes.loc[axes.role.eq("heldout_response_not_used_for_activity"), "gene_id"].tolist()
            y = training.set_index("gene_id").reindex(train_ids).observed_delta.to_numpy(float)
            mean = float(y.mean())
            for method in ("zero", "training_mean"):
                results.extend(dict(target=name, gene_id=g, method=method, predicted_delta=0. if method == "zero" else mean,
                    footprint_covered=False, prediction_role="fixed_baseline", selected_TFs=0,
                    intercept=0. if method == "zero" else mean) for g in heldout_ids)
            for method in ("signed_MLM", "unsigned_MLM", "permuted_MLM"):
                variant = network_variant(network, axes.gene_id.tolist(), method, seed=c["seed"])
                try:
                    design = make_design(variant, train_ids, heldout_ids,
                        minimum_targets=c["minimum_training_targets"], qr_tolerance=c["qr_relative_tolerance"],
                        maximum_condition=c["maximum_condition_number"])
                except ValueError as error:
                    audits.append(dict(target=name, method=method, status="stopped_design_gate", reason=str(error)))
                    continue
                design["source_audit"].to_parquet(folder / f"{method}_TF_audit.parquet", index=False)
                design["edge_audit"].to_parquet(folder / f"{method}_edge_audit.parquet", index=False)
                frame = pd.DataFrame([y], index=[name], columns=train_ids)
                coef, p = dc.mt.mlm(frame, design["fit_network"], tmin=c["minimum_training_targets"], empty=False, tval=False)
                if set(coef.columns) != set(design["sources"]) or len(coef) != 1:
                    raise ValueError("Official model source axes changed")
                beta = coef.reindex(columns=design["sources"]).iloc[0].to_numpy(float)
                pred, intercept = reconstruct_response(y, design["X"], design["Y"], beta)
                independent = np.linalg.lstsq(np.column_stack([np.ones(len(y)), design["X"]]), y, rcond=None)[0]
                beta_error = float(np.max(np.abs(beta - independent[1:])))
                intercept_error = float(abs(intercept - independent[0]))
                if beta_error > 1e-7 or intercept_error > 1e-7:
                    raise ValueError("Official coefficient/intercept reconstruction differs from independent OLS")
                pd.DataFrame(dict(source=design["sources"], coefficient=beta)).to_parquet(folder / f"{method}_coefficients.parquet", index=False)
                pd.DataFrame(dict(gene_id=train_ids, observed_delta=y,
                    reconstructed_delta=intercept + design["X"] @ beta)).to_parquet(folder / f"{method}_training_fit.parquet", index=False)
                results.extend(dict(target=name, gene_id=g, method=method, predicted_delta=float(value),
                    footprint_covered=bool(covered), prediction_role="official_MLM_after_train_only_QR_source_filter",
                    selected_TFs=design["selected_TFs"], intercept=intercept)
                    for g, value, covered in zip(heldout_ids, pred, design["covered"], strict=True))
                audits.append(dict(target=name, method=method, status="predicted", reason="",
                    training_genes=len(y), heldout_genes=len(heldout_ids), candidate_TFs=design["candidate_TFs"],
                    selected_TFs=design["selected_TFs"], design_rank=design["rank"] + 1,
                    condition_number=design["condition"], intercept=intercept,
                    independent_OLS_max_coefficient_error=beta_error, independent_OLS_intercept_error=intercept_error,
                    official_empty=False, official_tval=False, official_pvalues_used=False,
                    official_preprocessing="feature permutation seed0; float64; no scaling; full training background retained",
                    footprint_covered=int(design["covered"].sum()), footprint_uncovered=int((~design["covered"]).sum())))
                LOGGER.info("target=%s method=%s TFs=%d covered=%d/%d", name, method, design["selected_TFs"], design["covered"].sum(), len(heldout_ids))
    predictions = pd.DataFrame(results)
    predictions.to_parquet(proc / "heldout_predictions.parquet", index=False)
    pd.DataFrame(audits).to_parquet(proc / "model_audit.parquet", index=False)
    generated = [p for p in proc.rglob("*") if p.is_file()]
    immutable_json(seal, dict(status="predictions_frozen", official_package="decoupler", official_version=version("decoupler"),
        heldout_response_values_provided_to_worker=False, source_selection_uses_network_and_training_axes_only=True,
        default_changed=False, new_blind_validation=False,
        inputs={p.relative_to(root).as_posix():file_hash(p) for p in source_inputs},
        outputs={p.relative_to(root).as_posix():file_hash(p) for p in generated}))


if __name__ == "__main__":
    main()
