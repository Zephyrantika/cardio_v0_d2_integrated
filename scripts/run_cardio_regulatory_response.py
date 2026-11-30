"""Prepare, freeze and evaluate a finite official-MLM regulatory response pilot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from cardio_mechanism_system.carnival_feasibility import split_response_roles
from cardio_mechanism_system.io import configure_logger, file_hash
from cardio_mechanism_system.regulatory_response_trial import heldout_metrics, immutable_json

LOGGER = logging.getLogger(__name__)


def verify(root: Path, manifest: Path) -> dict:
    """Recheck frozen evidence without contacting any service."""
    value = json.loads(manifest.read_text(encoding="utf-8"))
    for section in ("inputs", "outputs"):
        for name, digest in value[section].items():
            if file_hash(root / name) != digest:
                raise ValueError("Trial evidence changed: " + name)
    return value


def main() -> None:
    """All three biological contrasts are fixed before reading heldout responses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_regulatory_response_trial.json"))
    parser.add_argument("--stage", choices=("all", "prepare", "predict", "evaluate", "verify"), default="all")
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    config = args.config if args.config.is_absolute() else root / args.config
    c = json.loads(config.read_text(encoding="utf-8"))
    proc, out = root / c["processed"], root / c["output"]
    manifest = out / "completion_manifest.json"
    if manifest.exists():
        verify(root, manifest)
        LOGGER.info("stage=verify status=complete")
        return
    if args.stage == "verify":
        parser.error("No completed trial")
    for folder in (proc, out):
        folder.mkdir(parents=True, exist_ok=True)
    inputs = [config, root / c["protocol"], Path(__file__), root / c["expression"], root / c["samples"], root / c["network"],
        root / "src/cardio_mechanism_system/regulatory_response_trial.py", root / "scripts/workers/cardio_regulatory_mlm.py"]
    identity = {p.relative_to(root).as_posix(): file_hash(p) for p in inputs}
    protocol = out / "protocol.json"
    if protocol.exists():
        saved = json.loads(protocol.read_text(encoding="utf-8"))
        if saved["inputs"] != identity:
            raise ValueError("Frozen trial inputs changed")
    else:
        immutable_json(protocol, dict(inputs=identity, created_utc=datetime.now(timezone.utc).isoformat(),
            config=c, new_blind_validation=False, hyperparameter_search=False))
    if args.stage in ("all", "prepare"):
        expr = pd.read_parquet(root / c["expression"])
        samples = pd.read_parquet(root / c["samples"])
        if expr.gene_id.duplicated().any():
            raise ValueError("Duplicate expression identifiers")
        for contrast in c["contrasts"]:
            folder = proc / contrast["target"]
            folder.mkdir(exist_ok=True)
            axes = split_response_roles(expr.gene_id.astype(str).tolist(), perturbed_gene_id=contrast["gene_id"], seed=c["seed"])
            chosen = samples.loc[samples.target.eq(contrast["target"]) | samples.role.eq("control")].copy()
            if not chosen.primary_analysis.all() or chosen.sample_id.duplicated().any() or chosen.cell_line.nunique() != 1 or chosen.condition.nunique() != 1:
                raise ValueError("Unqualified source samples")
            controls = chosen.loc[chosen.role.eq("control"), "sample_id"].tolist()
            treatments = chosen.loc[chosen.target.eq(contrast["target"]), "sample_id"].tolist()
            if len(controls) != 3 or len(treatments) != 3:
                raise ValueError("Expected three wells per arm")
            train_ids = axes.loc[axes.role.eq("activity_input"), "gene_id"]
            training = expr.set_index("gene_id").loc[train_ids]
            delta = training[treatments].mean(axis=1) - training[controls].mean(axis=1)
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite training values")
            axes.to_parquet(folder / "response_axes.parquet", index=False)
            pd.DataFrame(dict(gene_id=train_ids.tolist(), observed_delta=delta.to_numpy())).to_parquet(folder / "training_response.parquet", index=False)
            chosen.to_parquet(folder / "sample_design.parquet", index=False)
        LOGGER.info("stage=prepare contrasts=%d no_heldout_values_saved_for_worker", len(c["contrasts"]))
    if args.stage in ("all", "predict"):
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="2")
        with (out / "worker.log").open("a", encoding="utf-8") as stream:
            process = subprocess.run([str(root / c["external_python"]), "-X", "utf8", str(root / "scripts/workers/cardio_regulatory_mlm.py"),
                "--root", str(root), "--config", str(config)], cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            raise RuntimeError("Official MLM worker failed; see " + str(out / "worker.log"))
    if args.stage not in ("all", "evaluate"):
        return
    freeze = verify(root, out / "predictions_frozen.json")
    predictions = pd.read_parquet(proc / "heldout_predictions.parquet")
    expr = pd.read_parquet(root / c["expression"]).set_index("gene_id")
    evaluations, all_observed = [], []
    for contrast in c["contrasts"]:
        target = contrast["target"]
        folder = proc / target
        axes = pd.read_parquet(folder / "response_axes.parquet")
        sample = pd.read_parquet(folder / "sample_design.parquet")
        controls = sample.loc[sample.role.eq("control"), "sample_id"].tolist()
        treatments = sample.loc[sample.target.eq(target), "sample_id"].tolist()
        genes = axes.loc[axes.role.eq("heldout_response_not_used_for_activity"), "gene_id"]
        observed = expr.loc[genes, treatments].mean(axis=1) - expr.loc[genes, controls].mean(axis=1)
        all_observed.extend(dict(target=target, gene_id=g, observed_delta=float(y)) for g, y in observed.items())
        p = predictions.loc[predictions.target.eq(target)]
        signed_mask = p.loc[p.method.eq("signed_MLM")].set_index("gene_id").reindex(genes).footprint_covered.fillna(False).to_numpy(bool)
        for method, values in p.groupby("method", sort=True):
            v = values.set_index("gene_id").reindex(genes)
            if v.predicted_delta.isna().any():
                raise ValueError("Heldout denominator changed")
            for scope in ("all_heldout", "signed_footprint_covered"):
                mask = np.ones(len(v), bool) if scope == "all_heldout" else signed_mask
                if not mask.any():
                    continue
                evaluations.append(dict(target=target, contrast_role=contrast["role"], method=method, scope=scope,
                    **heldout_metrics(observed.to_numpy()[mask], v.predicted_delta.to_numpy()[mask], near_zero=c["near_zero_log2_delta"]),
                    heldout_universe=len(genes), covered_genes=int(v.footprint_covered.sum()),
                    unknown_footprint_genes=int((~v.footprint_covered).sum()),
                    new_blind_validation=False, independent_mechanism_validation=False))
    metrics = pd.DataFrame(evaluations)
    metrics.to_parquet(proc / "metrics.parquet", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(all_observed).to_parquet(proc / "heldout_observations_after_freeze.parquet", index=False)
    audit = pd.read_parquet(proc / "model_audit.parquet")
    primary = metrics.loc[metrics.target.eq("DHCR24") & metrics.scope.eq("all_heldout")]
    signed = primary.loc[primary.method.eq("signed_MLM")]
    passed = False
    if len(signed) == 1:
        s = signed.iloc[0]
        controls = primary.loc[~primary.method.eq("signed_MLM")]
        passed = bool(s.MSE < controls.MSE.min() and pd.notna(s.Spearman) and s.Spearman > controls.Spearman.max())
    summary = dict(status="completed_real_heldout_response_trial", target="DHCR24", sensitivity_targets=["CYP51A1", "SC5D"],
        official_decoupler_version=freeze["official_version"], official_model_runs=int(audit.status.eq("predicted").sum()),
        model_designs_stopped=int(audit.status.ne("predicted").sum()),
        primary_beats_all_fixed_controls_MSE_and_Spearman=passed,
        new_functional_gene_ranking=False, functional_AP_improvement_established=False,
        independent_mechanism_validation=False, complete_upstream_mechanism=False, default_changed=False,
        new_blind_validation=False, contrast_units="3 culture wells per arm; one shared Native group; one study",
        evaluation_scope="retrospective_heldout_response_gene_prediction_not_independent_biological_replication",
        prediction_rows=len(predictions), metric_rows=len(metrics), primary_metrics=primary.where(pd.notna(primary), None).to_dict("records"))
    # Convert dataframe float NaNs to JSON null.
    summary = json.loads(json.dumps(summary, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)).replace("NaN", "null"))
    immutable_json(out / "summary.json", summary)
    cols = ["target", "method", "genes", "covered_genes", "MSE", "MAE", "Spearman", "direction_agreement_abs_delta_ge_point1"]
    all_main = metrics.loc[metrics.scope.eq("all_heldout"), cols]
    lines = ["# 有符号调控足迹：真实留出响应预测", "", "三对比及网络/阈值在预测前固定，系数由官方decoupler MLM估计。QR仅基于训练网络矩阵筛除不可估计的TF列；不是监督大模型或CARNIVAL替代。", "",
        "全部留出基因是主要分母，缺足迹者仍保留并用训练截距预测；常数预测相关记缺失。", "", all_main.to_csv(index=False), "",
        f"DHCR24主比较同时胜过全部固定对照的MSE与Spearman：{passed}。该判断是有限开发结果，不构成独立机制验证。", "",
        "同一研究中3培养孔对3孔，多个对比共享Native；不把数千留出响应基因当独立患者。结果仅检验局部TF—响应足迹，不能补全靶点到TF的上游链，也不能解释为LDL摄取AP提升。"]
    (out / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = [p for base in (proc, out) for p in base.rglob("*") if p.is_file() and p != manifest]
    immutable_json(manifest, dict(status="complete", inputs=identity,
        outputs={p.relative_to(root).as_posix(): file_hash(p) for p in files},
        official_decoupler_version=freeze["official_version"], default_changed=False,
        independent_mechanism_validation=False, new_functional_ranking=False))
    LOGGER.info("stage=evaluate status=complete official_runs=%d primary_gate=%s", int(audit.status.eq("predicted").sum()), passed)


if __name__ == "__main__":
    main()
