"""CPU-only local/server command line interface."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from cardio_mechanism_system.graph import load_fold_graph
from cardio_mechanism_system.io import configure_logger, load_settings
from cardio_mechanism_system.pipeline import disease_payload, run_system


def main() -> None:
    """Run a curated query or a held-out batch without installing dependencies."""
    parser = argparse.ArgumentParser(description="Cardio Mechanism System: phenotype ranking + audited mechanism report")
    parser.add_argument(
        "--config", type=Path,
        default=Path(__file__).resolve().parents[2] / "configs/cardio_system.yaml",
    )
    parser.add_argument("--data-root", type=Path, help="Repository containing cleaned data/folds; never modified")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--hiphive-store", type=Path)
    parser.add_argument("--engine", choices=("hiphive", "rwr"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--disease", help="Canonical MONDO ID; automatically selects its test fold")
    inputs.add_argument("--query-file", type=Path, help="Deidentified YAML with weighted HPO and explicit fold")
    inputs.add_argument("--all-test", action="store_true", help="Run reports for all test diseases in one fold")
    inputs.add_argument("--benchmark", action="store_true", help="Same-input five-fold ranking benchmark without expensive per-disease reports")
    inputs.add_argument("--prepare-core", action="store_true", help="Audit core inputs and prepare minimum ontology queries, not patients")
    inputs.add_argument("--prepare-hiphive", action="store_true", help="Freeze matching positive-weight HPO inputs; never alter old stores")
    inputs.add_argument("--source-ablation", action="store_true", help="Compare independently frozen HiPhive sources, or audit missing stores")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--evaluate", action="store_true", help="Read known labels only after ranking freeze")
    parser.add_argument("--live-hiphive", action="store_true", help="Explicitly contact configured official REST endpoint")
    parser.add_argument("--run-id", help="New identifier; existing artifacts are never overwritten")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--resume", action="store_true", help="Explicitly resume a benchmark with an identical input/config/code contract")
    parser.add_argument("--limit", type=int, help="Engineering smoke-test limit per split; results are marked partial")
    parser.add_argument("--ablation-spec", type=Path, default=Path(__file__).resolve().parents[2] / "configs/cardio_hiphive_ablation.yaml")
    parser.add_argument("--benchmark-dir", type=Path, help="Completed same-input benchmark for source comparison")
    parser.add_argument("--service-provenance", type=Path, help="Verified official resource declaration for explicit HiPhive recomputation")
    parser.add_argument("--prioritiser-params", help="Explicit source mode for --prepare-hiphive; changes force full recomputation")
    args = parser.parse_args()
    config = load_settings(
        args.config, data_root=args.data_root, output_root=args.output_root, hiphive_store=args.hiphive_store,
    )
    if args.engine:
        config["ranking"]["engine"] = args.engine
    if args.resume and not (args.benchmark or args.prepare_hiphive):
        parser.error("--resume only applies to --benchmark or --prepare-hiphive")
    if args.prioritiser_params is not None and not args.prepare_hiphive:
        parser.error("--prioritiser-params only applies to --prepare-hiphive")
    if args.prepare_hiphive:
        if not args.run_id:
            parser.error("--prepare-hiphive requires --run-id")
        from cardio_mechanism_system.preparation import prepare_hiphive_inputs
        prepare_hiphive_inputs(
            config, run_id=args.run_id, allow_service=args.live_hiphive,
            service_provenance=args.service_provenance, resume=args.resume,
            prioritiser_params=args.prioritiser_params,
        )
    elif args.source_ablation:
        if not args.run_id or not args.benchmark_dir:
            parser.error("--source-ablation requires --run-id and --benchmark-dir")
        if args.live_hiphive:
            parser.error("Source comparison consumes only independently frozen score stores")
        from cardio_mechanism_system.ablation import run_source_ablation
        run_source_ablation(
            config, specification=args.ablation_spec, benchmark_dir=args.benchmark_dir, run_id=args.run_id,
        )
    elif args.benchmark:
        if not args.run_id:
            parser.error("--benchmark requires an explicit --run-id")
        if args.live_hiphive:
            parser.error("Benchmark requires a pre-frozen HiPhive store; freeze source ablations separately")
        from cardio_mechanism_system.benchmark import run_benchmark
        run_benchmark(config, run_id=args.run_id, folds=args.folds, resume=args.resume, limit=args.limit)
    elif args.prepare_core:
        if not args.run_id:
            parser.error("--prepare-core requires --run-id")
        from cardio_mechanism_system.readiness import prepare_core_inputs
        prepare_core_inputs(config, run_id=args.run_id, fold=args.fold or 0)
    elif args.all_test:
        if args.fold is None:
            parser.error("--all-test requires --fold")
        graph = load_fold_graph(config["resolved_paths"], args.fold, config["relation_budget"], None)
        for disease in sorted(graph.test):
            run_system(
                config, disease_payload(disease, config["resolved_paths"], fold=args.fold),
                evaluate=args.evaluate, live_service=args.live_hiphive, run_id=args.run_id,
                prepared_graph=graph,
            )
    else:
        if args.query_file:
            payload = yaml.safe_load(args.query_file.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                parser.error("Query YAML must be an object")
            if args.fold is not None:
                payload["fold"] = args.fold
        else:
            payload = disease_payload(args.disease, config["resolved_paths"], fold=args.fold)
        run_system(config, payload, evaluate=args.evaluate, live_service=args.live_hiphive, run_id=args.run_id)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        configure_logger().error("run_failed error=%s", error)
        raise SystemExit(1) from error
