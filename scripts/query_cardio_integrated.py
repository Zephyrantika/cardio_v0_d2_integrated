"""Run a source-audited phenotype query using the integrated CPU model."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger, write_json
from cardio_mechanism_system.integrated import PhenotypeInputError, infer_integrated
from cardio_mechanism_system.integrated_cycle import IntegratedCycle
from cardio_mechanism_system.joint_cycle import relative_hashes
from cardio_mechanism_system.simplified import ClampedResult, current_paths

LOGGER = logging.getLogger("cardio_mechanism_system.integrated_query")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/cardio_integrated.json"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feedback", action="store_true", help="Experimental feedback; baseline is default")
    args = parser.parse_args()
    if sys.version_info[:2] != (3,11):
        parser.error("Python 3.11 required")
    configure_logger()
    root = args.root.resolve()
    config = args.config if args.config.is_absolute() else root / args.config
    source = args.input.resolve()
    output = args.output.resolve()
    if output.is_relative_to(root / "data/raw"):
        parser.error("Query output cannot be inside data/raw")
    if output.exists() and any(output.iterdir()):
        parser.error("Query output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records,list) or not all(isinstance(row,dict) for row in records):
        write_json(output / "rejected_input.json",dict(reason="expected_JSON_list_of_records",original_input=records))
        parser.error("Expected JSON list of phenotype records; rejected input saved")
    cycle = IntegratedCycle(root,config)
    with threadpool_limits(limits=1):
        try:
            value, audit, counts = infer_integrated(records,cycle.graph,cycle.nodes,cycle.ontology,cycle.b["relation_budget"],
                cycle.b["modules"],cycle.c["solver"],seed=cycle.c["seed"],
                feedback_strength=cycle.c["feedback"]["strength"] if args.feedback else 0.,
                maximum_updates=cycle.c["feedback"]["maximum_updates"])
        except PhenotypeInputError as error:
            error.audit.to_parquet(output / "input_audit.parquet",index=False)
            write_json(output / "input_counts.json",error.counts)
            parser.error(str(error))
        audit.to_parquet(output / "input_audit.parquet",index=False)
        write_json(output / "input_counts.json",counts)
        ranking = cycle.nodes.loc[cycle.nodes.node_type.eq("gene"),["node_index","node_id"]].copy().rename(columns={"node_id":"gene_id"})
        ranking["score"] = value.result.scores[ranking.node_index.to_numpy(int)]
        ranking["trajectory_support"] = value.result.trajectory_support[ranking.node_index.to_numpy(int)]
        ranking["numeric_id"] = ranking.gene_id.astype(np.int64)
        ranking = ranking.sort_values(["score","numeric_id"],ascending=[False,True]).drop(columns="numeric_id")
        ranking["rank"] = np.arange(1,len(ranking)+1)
        ranking.to_parquet(output / "gene_rankings.parquet",index=False)
        value.modules.to_parquet(output / "modules.parquet",index=False)
        value.component_audit.to_parquet(output / "component_audit.parquet",index=False)
        value.selection_audit.to_parquet(output / "selection_audit.parquet",index=False)
        value.rounds.to_parquet(output / "feedback_rounds.parquet",index=False)
        # This one-query interface provides paths; controlled deletion tests are
        # supplied by the completed four-scenario research cycle.
        from cardio_mechanism_system.joint_model import phenotype_boundary
        boundary, _, _ = phenotype_boundary(records,cycle.nodes,cycle.ontology)
        wrapper = ClampedResult(value.result.scores,value.result.trajectory_support,value.operator.affinity,value.operator.kernel,
            {"continuation":cycle.c["solver"]["continuation"]})
        paths, path_audit = current_paths(wrapper,cycle.nodes,boundary,ranking.head(10).gene_id.tolist(),
            maximum_edges=cycle.c["contribution"]["maximum_path_edges"])
        paths.to_parquet(output / "explanation_paths.parquet",index=False)
        path_audit.to_parquet(output / "explanation_path_audit.parquet",index=False)
    files = [p for p in output.iterdir() if p.is_file()]
    from cardio_mechanism_system.io import file_hash
    write_json(output / "query_manifest.json",dict(status="inference_complete_not_research_validation",
        input_sha256=file_hash(source), input_name=source.name, config_sha256=file_hash(config),
        outputs={p.name:file_hash(p) for p in files}, diagnostics=value.result.diagnostics,
        independent_validation=False, clinical_validation=False, HiPhive="optional_legacy_component_not_called"))
    LOGGER.info("query_complete genes=%d modules=%d outer=%s output=%s",len(ranking),len(value.modules),value.result.diagnostics["outer_stop"],output)


if __name__ == "__main__":
    main()
