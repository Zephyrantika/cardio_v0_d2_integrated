"""Compare independently frozen HiPhive sources without imitating missing scores."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import pandas as pd
import yaml

from cardio_mechanism_system.benchmark import SUMMARY_METRICS, _evaluate_frozen, aggregate_metrics
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.pipeline import _safe_destination
from cardio_mechanism_system.query import PhenotypeQuery
from cardio_mechanism_system.ranking import FrozenHiPhiveStore
from cardio_mechanism_system.report import _markdown_table


def run_source_ablation(
    config: dict[str, Any], *, specification: Path, benchmark_dir: Path, run_id: str,
) -> Path:
    """Freeze sources for an identical completed test cohort, then evaluate.

    This does not select the best source on test labels, train a model, call a
    server, or certify no-human sources as free of equivalent prior knowledge.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", run_id) or run_id in {".", ".."}:
        raise ValueError("Unsafe ablation run identifier")
    spec = yaml.safe_load(specification.read_text(encoding="utf-8"))
    config = deepcopy(config)
    config.setdefault("benchmark", {})["recall_ks"] = [1, 5, 10, 20, 500]
    if not isinstance(spec, dict) or spec.get("schema_version") != 1:
        raise ValueError("Expected source-ablation schema_version: 1")
    sources = spec.get("sources")
    if not isinstance(sources, dict) or len(sources) < 2:
        raise ValueError("Source ablation requires at least two declared variants")
    stores, readiness = {}, []
    resource_identity = None
    for name, settings in sources.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,40}", str(name)) or not isinstance(settings, dict):
            raise ValueError("Invalid source name or settings")
        params = str(settings.get("prioritiser_params", ""))
        if params and (
            len(set(params.split(","))) != len(params.split(","))
            or not set(params.split(",")) <= {"human", "mouse", "fish", "ppi"}
        ):
            raise ValueError("Invalid source prioritiser_params")
        path = Path(settings["store"]).expanduser()
        if not path.is_absolute():
            path = config["resolved_paths"]["data_root"] / path
        missing = [filename for filename in ("manifest.json", "scores.parquet") if not (path / filename).is_file()]
        readiness.append({
            "source": name, "prioritiser_params": params, "store": str(path.resolve()),
            "status": "missing_store" if missing else "ready", "missing_files": missing,
            "manifest_sha256": file_hash(path / "manifest.json") if not missing else None,
            "scores_sha256": file_hash(path / "scores.parquet") if not missing else None,
        })
        if not missing:
            stores[name] = FrozenHiPhiveStore(path, expected_params=params)
            identity = {
                key: value for key, value in stores[name].manifest.get("provenance", {}).items()
                if key != "prioritiserParams"
            }
            if resource_identity is not None and identity != resource_identity:
                raise ValueError("Source ablation must share the same official program and knowledge resources")
            resource_identity = identity
    destination = config["resolved_paths"]["output_root"] / run_id / "source_ablation"
    _safe_destination(destination, config["resolved_paths"])
    destination.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(readiness).to_parquet(destination / "source_readiness.parquet", index=False)
    metadata = {
        "protocol": "knowledge_assisted", "strict_discovery_allowed": False,
        "specification_sha256": file_hash(specification), "sources": readiness,
        "external_service_called": False, "source_selection_on_test": False,
        "recall_ks": [1, 5, 10, 20, 500],
    }
    write_json(destination / "manifest.json", {**metadata, "status": "running"})
    try:
        if len(stores) < 2:
            write_json(destination / "manifest.json", {**metadata, "status": "not_ready"})
            (destination / "REPORT.md").write_text(
                "# HiPhive 知识源消融：输入未齐\n\n" + _markdown_table(pd.DataFrame(readiness))
                + "\n\n至少两个分别计算且来源参数匹配的冻结库才可比较。"
                "不能把默认分数复制为去人类/去 PPI 分数；本次没有生成消融性能结果。\n",
                encoding="utf-8",
            )
            return destination
        parent = json.loads((benchmark_dir / "manifest.json").read_text(encoding="utf-8"))
        if parent.get("status") != "complete" or not parent.get("test_labels_read_after_prediction_freeze"):
            raise ValueError("Source comparison requires a completed frozen reference benchmark")
        contract = json.loads((benchmark_dir / "contract.json").read_text(encoding="utf-8"))
        for path, expected in contract["contract"]["input_sha256"].items():
            if file_hash(Path(path)) != expected:
                raise ValueError("Reference benchmark inputs changed; rerun with matching inputs")
        processed = config["resolved_paths"]["processed"]
        for name in ("cardiovascular_disease_genes", "cardiovascular_disease_phenotypes"):
            path = processed / f"{name}.parquet"
            if contract["contract"]["input_sha256"].get(str(path)) != file_hash(path):
                raise ValueError("Source comparison data root differs from benchmark")
        reference_path = benchmark_dir / "disease_metrics.parquet"
        if file_hash(reference_path) != parent["output_sha256"]["disease_metrics.parquet"]:
            raise ValueError("Reference benchmark metrics checksum mismatch")
        reference = pd.read_parquet(reference_path)
        cohort = reference.loc[reference.method.eq("rwr"), ["fold", "disease_id", "disease_family_id"]]
        records = []
        for case in cohort.itertuples(index=False):
            query_id = case.disease_id.replace(":", "_")
            original = benchmark_dir / f"fold_{case.fold}" / "test" / query_id
            original_freeze = json.loads((original / "freeze.json").read_text(encoding="utf-8"))
            if original_freeze["sha256"] != file_hash(original / "predictions.parquet"):
                raise ValueError("Reference query predictions checksum mismatch")
            base = pd.read_parquet(original / "predictions.parquet")
            phenotypes = pd.read_parquet(original / "query_phenotypes.parquet")
            query = PhenotypeQuery(
                query_id=query_id, disease_id=case.disease_id, fold=int(case.fold),
                phenotypes=phenotypes, measurements=pd.DataFrame(),
            )
            candidates = base.gene_id.astype(str).tolist()
            wide = base[["gene_id", "rwr_score", "rwr_rank", "rwr_scored"]].copy()
            for name, store in stores.items():
                ranking = store.rank(query, candidates).set_index("gene_id").loc[candidates]
                for column in ("score", "rank", "scored"):
                    wide[f"hiphive_source_{name}_{column}"] = ranking[column].to_numpy()
            folder = destination / f"fold_{case.fold}" / "test"
            output = folder / query_id
            output.mkdir(parents=True)
            wide.to_parquet(output / "predictions.parquet", index=False)
            phenotypes.to_parquet(output / "query_phenotypes.parquet", index=False)
            pd.DataFrame([
                {"source": name, "gene_id": str(gene), "reason": "unmapped_by_exomiser"}
                for name in stores
                for gene in wide.loc[~wide[f"hiphive_source_{name}_scored"], "gene_id"]
            ], columns=["source", "gene_id", "reason"]).to_parquet(output / "ranking_audit.parquet", index=False)
            write_json(output / "freeze.json", {
                "sha256": file_hash(output / "predictions.parquet"), "labels_used": False,
                "reference_prediction_sha256": original_freeze["sha256"],
                "source_store_sha256": {row["source"]: row["scores_sha256"] for row in readiness if row["status"] == "ready"},
            })
            records.extend(_evaluate_frozen(
                wide, case.disease_id, folder, config, case.disease_family_id, "test",
            ))
        metrics = pd.DataFrame(records)
        settings = config.get("benchmark", {})
        summary_metrics = (*SUMMARY_METRICS, "hit_at_1", "recall_at_500")
        delta_metrics = ("mrr", "hit_at_1", "hit_at_10", "hit_at_20", "recall_at_20", "recall_at_500")
        summary, deltas = aggregate_metrics(
            metrics, runs=int(settings.get("bootstrap_runs", 1000)), seed=config["seed"],
            confidence=float(settings.get("confidence_level", .95)),
            summary_metrics=summary_metrics, delta_metrics=delta_metrics,
        )
        if "all" in stores:
            _, versus_all = aggregate_metrics(
                metrics, runs=int(settings.get("bootstrap_runs", 1000)), seed=config["seed"],
                confidence=float(settings.get("confidence_level", .95)),
                summary_metrics=(), reference_method="hiphive_source_all", delta_metrics=delta_metrics,
            )
            deltas = pd.concat([deltas, versus_all], ignore_index=True)
        reproduced = []
        for method, original_method in (("rwr", "rwr"), ("hiphive_source_all", "hiphive")):
            if method not in set(metrics.method) or original_method not in set(reference.method):
                continue
            columns = [name for name in SUMMARY_METRICS if name in reference]
            current = metrics.loc[metrics.method.eq(method)].set_index("disease_id")[columns].sort_index()
            previous = reference.loc[reference.method.eq(original_method)].set_index("disease_id")[columns].sort_index()
            pd.testing.assert_frame_equal(current, previous, check_exact=False, atol=1e-12, rtol=0)
            reproduced.append(original_method)
        for name, table in (("disease_metrics", metrics), ("summary", summary), ("paired_deltas", deltas)):
            table.to_parquet(destination / f"{name}.parquet", index=False)
        write_json(destination / "manifest.json", {
            **metadata, "status": "complete" if len(stores) == len(sources) else "partial",
            "completed_test_diseases": len(cohort), "runtime": runtime_versions(),
            "benchmark_contract_sha256": contract["sha256"],
            "reproduced_reference_methods": reproduced,
            "output_sha256": {name: file_hash(destination / name) for name in (
                "disease_metrics.parquet", "summary.parquet", "paired_deltas.parquet",
            )},
        })
        overall = summary.loc[summary.scope.eq("overall")]
        (destination / "REPORT.md").write_text(
            "# HiPhive 知识源消融\n\n" + _markdown_table(pd.DataFrame(readiness))
            + "\n\n## 同输入绝对结果及家族 Bootstrap 区间\n\n" + _markdown_table(overall)
            + "\n\n本结果没有按测试表现选择来源。去人类来源也不等于严格新基因发现；"
            "动物/PPI 和背景知识仍可能有等价关系。缺失来源没有推算分数。\n",
            encoding="utf-8",
        )
        return destination
    except Exception as error:
        write_json(destination / "manifest.json", {**metadata, "status": "failed", "error": str(error)})
        raise
