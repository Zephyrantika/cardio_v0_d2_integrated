"""Trace frozen mouse coverage failures without updating evidence or rankings."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.channel_inputs import identity_lookup
from phenotype_network_v0.data.mouse_phenotypes import ORTHOLOG_COLUMNS, read_source_table
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology
from phenotype_network_v0.evaluation.mouse_gap_audit import (
    assertion_decisions, semantic_pair_trace, source_gene_coverage,
)
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.cross_species import CrossSpeciesIndex
from phenotype_network_v0.models.rwr import build_seed_matrix

ROOT = Path(__file__).resolve().parents[1]
CODE = (
    "scripts/audit_mouse_evidence_gaps.py",
    "src/phenotype_network_v0/evaluation/mouse_gap_audit.py",
    "src/phenotype_network_v0/data/mouse_phenotypes.py",
    "src/phenotype_network_v0/data/channel_inputs.py",
    "src/phenotype_network_v0/models/cross_species.py",
    "src/phenotype_network_v0/models/rwr.py",
)


def read_json(path: Path) -> dict[str, Any]:
    """Read a local frozen metadata file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Never overwrite an existing audit result."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def safe(root: Path, name: str) -> Path:
    """Reject traversals and symlink escapes before reading parent metadata."""
    path = (root / name.replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes data root")
    return path


def run_name(value: str) -> str:
    """Validate a directory name, not a filesystem path."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value in {".", ".."}:
        raise ValueError("Unsafe run identifier")
    return value


def fingerprints(root: Path, paths: list[Path]) -> dict[str, Any]:
    """Use root-relative paths for server portability."""
    return {p.relative_to(root).as_posix(): source_fingerprint(p) for p in paths}


def check_files(root: Path, expected: dict[str, Any]) -> None:
    """Check the entire frozen input set, not just its manifest hash."""
    for name, identity in expected.items():
        if source_fingerprint(safe(root, name)) != identity:
            raise ValueError(f"Frozen file changed: {name}")


def folders(root: Path, name: str) -> tuple[Path, Path]:
    """Separate processed diagnostic tables from output metadata."""
    name = run_name(name)
    return (root / "data/processed/mouse_gap_audit" / name, root / "outputs/mouse_gap_audit" / name)


def source_inputs(root: Path, parent_run: str) -> tuple[dict[str, Path], dict[str, Any]]:
    """Validate both immutable parent runs before opening diagnostic references."""
    output = safe(root, f"outputs/evidence_channels/{run_name(parent_run)}")
    parent = read_json(output / "contract.json")
    catalogue_run = run_name(parent["policy"]["catalogue_run"])
    cross_out = safe(root, f"outputs/cross_species_evidence/{catalogue_run}")
    cross = read_json(cross_out / "contract.json")
    for out, contract in ((output, parent), (cross_out, cross)):
        manifest = read_json(out / "manifest.json")
        if manifest["status"] != "complete":
            raise ValueError("Incomplete parent run")
        check_files(ROOT, contract["code"])
        check_files(root, contract["inputs"])
        check_files(root, manifest["artifacts"])
    comparison = read_json(output / "comparison.json")
    if comparison["verification"]["status"] != "passed":
        raise ValueError("Parent predictions did not pass full recomputation")
    data = safe(root, f"data/processed/cross_species_evidence/{catalogue_run}")
    raw = safe(root, cross["policy"]["mouse_raw_dir"])
    paths = {
        "parent_contract": output / "contract.json", "parent_manifest": output / "manifest.json",
        "parent_comparison": output / "comparison.json",
        "references": output / "evaluation_label_identity_audit.parquet",
        "positive_ranks": output / "positive_ranks.parquet",
        "cross_contract": cross_out / "contract.json", "cross_manifest": cross_out / "manifest.json",
        "assertions": raw / "genotype-phenotype-assertions-IMPC.release-24.0.csv.gz",
        "orthologs": raw / "HOM_ProteinCoding.2026-10-19.rpt",
        **{name: data / f"{filename}.parquet" for name, filename in {
            "catalogue": "candidates", "mapping": "gene_id_decisions",
            "accepted_orthologs": "mouse_orthologs", "evidence": "mouse_evidence",
            "edges": "mouse_mp_gene_edges", "audit": "mouse_audit",
            "upheno_nodes": "upheno_nodes", "upheno_edges": "upheno_edges",
        }.items()},
        "queries": safe(root, parent["logical_inputs"]["queries"]),
        "assignments": safe(root, parent["logical_inputs"]["assignments"]),
    }
    count = int(parent["policy"]["fold_count"])
    for fold in range(count):
        paths[f"fold_{fold}_neutral_ic"] = data / f"fold_{fold}/neutral_ic.parquet"
        paths[f"fold_{fold}_hpo_ic"] = safe(root, parent["logical_inputs"][f"fold_{fold}_ic"])
        paths[f"fold_{fold}_nodes"] = safe(
            root, f"data/graphs/evidence_channels/{parent_run}/fold_{fold}/human_complete/node_map.parquet",
        )
    return paths, {
        "parent_run": parent_run, "catalogue_run": catalogue_run, "fold_count": count,
        "minimum_diseases": cross["policy"]["minimum_training_disease_count"],
        "maximum_prevalence": cross["policy"]["maximum_training_prevalence"],
        "references": "frozen_development_answers_for_diagnostics_only_not_training",
        "external_validation_read": False, "model_or_gate_modified": False,
        "new_rankings_computed": False,
        "absence": "absence_from_frozen_positive_export_not_proof_of_untested_gene_or_negative_result",
    }


def analyze(
    paths: dict[str, Path], policy: dict[str, Any], logger: logging.Logger,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Build label-free coverage first, then trace all frozen evaluation relations."""
    raw_assertions, assertion_format, assertion_count = read_source_table(paths["assertions"], source="assertions")
    raw_orth, orth_format, orth_count = read_source_table(
        paths["orthologs"], source="orthologs", columns=ORTHOLOG_COLUMNS,
    )
    catalogue = pd.read_parquet(paths["catalogue"])
    decisions = assertion_decisions(
        raw_assertions, pd.read_parquet(paths["evidence"]), pd.read_parquet(paths["audit"]),
    )
    edges = pd.read_parquet(paths["edges"])
    coverage, orth_audit = source_gene_coverage(
        catalogue, raw_orth, pd.read_parquet(paths["accepted_orthologs"]),
        identity_lookup(catalogue, pd.read_parquet(paths["mapping"])), decisions, edges,
    )
    logger.info("mouse_gap_global_source_audit genes=%d assertions=%d labels_read=false", len(coverage), len(decisions))
    index = CrossSpeciesIndex(PhenotypeOntology(
        pd.read_parquet(paths["upheno_nodes"]), pd.read_parquet(paths["upheno_edges"]),
        {}, pd.DataFrame(), {},
    ))
    # Only now open the previously frozen diagnostic labels, never a training input.
    raw_references = pd.read_parquet(paths["references"])
    references = raw_references[["disease_id", "evaluation_gene_id"]].drop_duplicates().rename(
        columns={"evaluation_gene_id": "gene_id"},
    )
    ranks = pd.read_parquet(paths["positive_ranks"])
    mouse = ranks.loc[ranks.scope.eq("all_human") & ranks.arm.eq("mouse_only")]
    if mouse.duplicated(["disease_id", "gene_id"]).any():
        raise ValueError("Repeated frozen mouse reference rank")
    fold_diseases = pd.read_parquet(paths["assignments"])[["disease_id", "fold"]]
    if fold_diseases.disease_id.duplicated().any():
        raise ValueError("A disease appears in multiple outer folds")
    references = references.merge(fold_diseases, on="disease_id", how="left", validate="m:1")
    if references.fold.isna().any():
        raise ValueError("Reference disease has no frozen fold assignment")
    references = references.merge(
        mouse[["disease_id", "gene_id", "score", "rank"]], on=["disease_id", "gene_id"],
        how="left", validate="1:1",
    )
    references["in_candidate_scope"] = references["rank"].notna()
    references["frozen_mouse_score"] = references.score.fillna(0.)
    references = references.drop(columns=["score", "rank"]).merge(coverage, on="gene_id", how="left", validate="m:1")
    references["coverage_stage"] = references.coverage_stage.fillna("unresolved_reference_identifier")
    mp_by_gene = edges.groupby("gene_id").mp_id.agg(list).to_dict()
    queries = pd.read_parquet(paths["queries"])
    pair_frames, weight_frames, relation_rows = [], [], []
    for fold, fold_references in references.groupby("fold", sort=True):
        fold = int(fold)
        nodes = pd.read_parquet(paths[f"fold_{fold}_nodes"])
        diseases = tuple(sorted(fold_references.disease_id.unique()))
        seeds, _ = build_seed_matrix(diseases, queries, pd.read_parquet(paths[f"fold_{fold}_hpo_ic"]), nodes)
        hpo_nodes = nodes.loc[nodes.node_type.eq("phenotype")]
        column_by_disease = {disease: n for n, disease in enumerate(diseases)}
        neutral_ic = pd.read_parquet(paths[f"fold_{fold}_neutral_ic"])
        weights_by_disease = {}
        for disease in diseases:
            selected = set(queries.loc[queries.disease_id.eq(disease), "hpo_id"])
            group = hpo_nodes.loc[hpo_nodes.node_id.isin(selected), ["node_id", "node_index"]].copy()
            group["weight"] = seeds[group.node_index.to_numpy(), column_by_disease[disease]]
            group = group.rename(columns={"node_id": "hpo_id"}).drop(columns="node_index")
            weights_by_disease[disease] = group
            weight_frames.append(group.assign(fold=fold, disease_id=disease))
        for row in fold_references.itertuples(index=False):
            mp_ids = mp_by_gene.get(row.gene_id, [])
            if not mp_ids:
                if row.frozen_mouse_score != 0:
                    raise ValueError("Frozen nonzero mouse score without a native MP edge")
                relation_rows.append({
                    "disease_id": row.disease_id, "gene_id": row.gene_id,
                    "recomputed_mouse_score": 0., "semantic_stage": "no_native_mp_evidence",
                })
                continue
            pairs, summary = semantic_pair_trace(
                index, weights_by_disease[row.disease_id], mp_ids, neutral_ic,
                minimum_diseases=policy["minimum_diseases"], maximum_prevalence=policy["maximum_prevalence"],
            )
            if not np.isclose(summary["recomputed_mouse_score"], row.frozen_mouse_score, atol=1e-14, rtol=1e-12):
                raise ValueError(f"Mouse score trace differs from frozen prediction: {row.disease_id}/{row.gene_id}")
            pair_frames.append(pairs.assign(fold=fold, disease_id=row.disease_id, gene_id=row.gene_id))
            relation_rows.append({"disease_id": row.disease_id, "gene_id": row.gene_id, **summary})
        logger.info("mouse_gap_fold_traced fold=%d reference_relations=%d", fold, len(fold_references))
    relations = references.merge(pd.DataFrame(relation_rows), on=["disease_id", "gene_id"], validate="1:1")
    missing = relations.loc[relations.coverage_stage.ne("native_mp_evidence")]
    semantic_missing = relations.loc[
        relations.coverage_stage.eq("native_mp_evidence") & relations.frozen_mouse_score.eq(0)
    ]
    table_frames = {
        "global_gene_coverage": coverage, "ortholog_identity_audit": orth_audit,
        "assertion_decisions": decisions, "source_format_audit": pd.concat([assertion_format, orth_format]),
        "reference_relation_audit": relations,
        "semantic_pair_trace": pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame(),
        "query_weights": pd.concat(weight_frames, ignore_index=True),
    }
    def counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
        return {str(k): int(v) for k, v in frame[column].value_counts().items()}

    summary = {
        "policy": policy, "source_counts": {
            "raw_assertions": {"input_records": assertion_count, "output_records": len(raw_assertions),
                               "removed_records": assertion_count - len(raw_assertions),
                               "unresolved_identifiers": assertion_count - len(raw_assertions)},
            "assertion_decisions": {"input_records": len(decisions),
                                   "output_records": int(decisions.reason.eq("retained").sum()),
                                   "removed_records": int(decisions.reason.ne("retained").sum()),
                                   "unresolved_identifiers": int(decisions.reason.isin([
                                       "invalid_assertion_identifier", "no_unique_one_to_one_ortholog",
                                       "unresolved_mp_identifier", "outside_global_gene_catalogue",
                                   ]).sum())},
            "raw_orthologs": {"input_records": orth_count, "output_records": len(raw_orth),
                             "removed_records": orth_count - len(raw_orth),
                             "unresolved_identifiers": int(orth_audit.gene_id.isna().sum())},
            "reference_deduplication": {"input_records": len(raw_references), "output_records": len(relations),
                                      "removed_records": len(raw_references) - len(relations),
                                      "unresolved_identifiers": int(relations.coverage_stage.eq(
                                          "unresolved_reference_identifier",
                                      ).sum())},
        },
        "global_gene_stages": counts(coverage, "coverage_stage"),
        "reference_relations": len(relations), "reference_diseases": int(relations.disease_id.nunique()),
        "reference_unique_genes": int(relations.gene_id.nunique()),
        "reference_relations_with_native_mp": int(relations.coverage_stage.eq("native_mp_evidence").sum()),
        "reference_relations_with_nonzero_score": int(relations.frozen_mouse_score.gt(0).sum()),
        "missing_gene_evidence": {
            "relations": len(missing), "unique_genes": int(missing.gene_id.nunique()),
            "stages": counts(missing, "coverage_stage"),
        },
        "missing_query_match": {
            "relations": len(semantic_missing), "unique_genes": int(semantic_missing.gene_id.nunique()),
            "stages": counts(semantic_missing, "semantic_stage"),
            "maximum_best_unfiltered_ic": float(semantic_missing.best_unfiltered_ic.max()) if len(semantic_missing) else None,
        },
        "assertion_rejections": counts(decisions.loc[decisions.reason.ne("retained")], "reason"),
        "sex_only_rejected_values": counts(decisions.loc[decisions.sex_only_provenance_rejection], "sex"),
        "missing_gene_relations_with_sex_only_rejected_rows": int(missing.sex_only_rejected_rows.gt(0).sum()),
        "reference_relations_nonzero_score_confirmed": True,
        "all_reference_mouse_scores_recomputed_without_new_ranking": True,
        "traced_pairs": len(table_frames["semantic_pair_trace"]),
        "interpretation": "coverage_source_diagnosis_not_new_accuracy_or_causality_evidence",
    }
    return table_frames, summary


def run(root: Path, run_id: str, parent_run: str, logger: logging.Logger) -> None:
    """Create a new immutable audit; never overwrite old tables."""
    data, output = folders(root, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("Audit run exists; use a new run ID")
    paths, policy = source_inputs(root, parent_run)
    contract = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": policy,
        "inputs": fingerprints(root, list(paths.values())), "code": fingerprints(ROOT, [ROOT / p for p in CODE]),
        "logical_inputs": {key: path.relative_to(root).as_posix() for key, path in paths.items()},
    }
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", contract)
    tables, summary = analyze(paths, policy, logger)
    for name, frame in tables.items():
        frame.to_parquet(data / f"{name}.parquet", index=False)
    write_json(output / "summary.json", summary)
    check_files(root, contract["inputs"])
    write_json(output / "manifest.json", {
        "status": "complete", "artifacts": fingerprints(root, [
            *sorted(data.glob("*.parquet")), output / "contract.json", output / "summary.json",
        ]),
    })
    logger.info("mouse_gap_audit_complete summary=%s", summary)


def verify(root: Path, run_id: str, logger: logging.Logger) -> dict[str, Any]:
    """Rebuild all tables and source decisions, including unchanged score traces."""
    data, output = folders(root, run_id)
    contract, manifest = read_json(output / "contract.json"), read_json(output / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Incomplete audit")
    check_files(ROOT, contract["code"])
    check_files(root, contract["inputs"])
    check_files(root, manifest["artifacts"])
    paths, policy = source_inputs(root, contract["policy"]["parent_run"])
    if policy != contract["policy"] or fingerprints(root, list(paths.values())) != contract["inputs"]:
        raise ValueError("Audit source lineage or policy changed")
    tables, summary = analyze(paths, policy, logger)
    for name, frame in tables.items():
        if not pq.read_table(data / f"{name}.parquet").equals(pa.Table.from_pandas(frame, preserve_index=False)):
            raise ValueError(f"Audit table differs from recomputation: {name}")
    if summary != read_json(output / "summary.json"):
        raise ValueError("Audit summary differs from recomputation")
    return {"status": "passed", "reference_relations": summary["reference_relations"],
            "traced_pairs": summary["traced_pairs"], "external_validation_read": False}


def main() -> None:
    """Run locally or with a copied server data tree, without external downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="mouse_gaps_20261023")
    parser.add_argument("--parent-run", default="channels_20261023")
    parser.add_argument("--stage", choices=("run", "verify"), default="run")
    args = parser.parse_args()
    logger = configure_logging(logger_name=__name__)
    if args.stage == "run":
        run(args.data_root.resolve(), args.run_id, args.parent_run, logger)
    else:
        logger.info("mouse_gap_verification=%s", verify(args.data_root.resolve(), args.run_id, logger))


if __name__ == "__main__":
    main()
