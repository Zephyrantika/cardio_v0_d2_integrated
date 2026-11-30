"""Repair stale phenotype-only score inputs without touching labels or old stores."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from cardio_mechanism_system.benchmark import _digest
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.pipeline import _safe_destination
from cardio_mechanism_system.query import normalize_query
from cardio_mechanism_system.ranking import FrozenHiPhiveStore, live_hiphive, rank_scores


def prepare_hiphive_inputs(
    config: dict[str, Any], *, run_id: str, allow_service: bool = False,
    service_provenance: Path | None = None, resume: bool = False,
    prioritiser_params: str | None = None,
) -> Path:
    """Freeze positive-weight HPO scores; reuse only exactly matching old queries.

    An explicit provenance declaration for the separately managed local service
    is mandatory for recomputation. Its program/resource identity must match
    the old store. This declaration is not remote server attestation.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", run_id) or run_id in {".", ".."}:
        raise ValueError("Unsafe preparation run identifier")
    paths = config["resolved_paths"]
    ranking_config = {**config["ranking"]}
    if prioritiser_params is not None:
        ranking_config["prioritiser_params"] = prioritiser_params
    params = str(ranking_config.get("prioritiser_params", ""))
    if params and (
        len(set(params.split(","))) != len(params.split(","))
        or not set(params.split(",")) <= {"human", "mouse", "fish", "ppi"}
    ):
        raise ValueError("Invalid HiPhive source parameters")
    source_manifest = json.loads((paths["hiphive_store"] / "manifest.json").read_text(encoding="utf-8"))
    source_params = str(source_manifest.get("provenance", {}).get("prioritiserParams", ""))
    source = FrozenHiPhiveStore(paths["hiphive_store"], expected_params=source_params)
    mode_changed = params != source_params
    if mode_changed and not allow_service:
        raise ValueError("Changed HiPhive source parameters require explicit live recomputation")
    provenance = dict(source.manifest["provenance"])
    if mode_changed:
        provenance["prioritiserParams"] = params
    if allow_service:
        if service_provenance is None:
            raise ValueError("Recomputation requires --service-provenance for the managed official resources")
        declared = json.loads(service_provenance.read_text(encoding="utf-8"))
        identity = lambda value: {key: item for key, item in value.items() if key != "prioritiserParams"}
        if (
            identity(declared) != identity(provenance)
            or str(declared.get("prioritiserParams", "")) != params
        ):
            raise ValueError("Service declaration and old store must use identical official resources")
    processed = paths["processed"]
    inputs = [processed / "hpo_nodes.parquet", processed / "cardiovascular_disease_phenotypes.parquet"]
    hpo = pd.read_parquet(inputs[0])
    # Prediction code deliberately reads only phenotype columns, never labels.
    phenotypes = pd.read_parquet(inputs[1], columns=["disease_id", "hpo_id", "frequency_weight", "source_database"])
    candidates = source.manifest["gene_ids"]
    for fold in range(5):
        path = paths["folds"] / f"fold_{fold}" / "candidate_gene_universe.parquet"
        if path.exists():
            inputs.append(path)
            if sorted(pd.read_parquet(path).gene_id.astype(str), key=int) != candidates:
                raise ValueError("Candidate universe/order differs from frozen HiPhive store")
    node_map = pd.DataFrame({"node_id": hpo.hpo_id, "node_type": "phenotype"})
    contract = {
        "input_sha256": {str(path): file_hash(path) for path in inputs},
        "source_scores_sha256": source.manifest["scores_sha256"],
        "source_manifest_sha256": file_hash(paths["hiphive_store"] / "manifest.json"),
        "policy": "exclude_zero_weights_max_deduplicate_replace_obsolete",
        "ranking": ranking_config, "allow_service": allow_service,
        "source_mode_changed": mode_changed,
        "service_provenance_sha256": file_hash(service_provenance) if allow_service else None,
        "code_sha256": {path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    }
    signature = _digest(contract)
    folder = paths["output_root"] / run_id / "hiphive_store"
    _safe_destination(folder, paths)
    if folder.exists():
        if not resume or not (folder / "contract.json").exists():
            raise FileExistsError("Existing preparation requires explicit --resume")
        if json.loads((folder / "contract.json").read_text(encoding="utf-8"))["sha256"] != signature:
            raise ValueError("Preparation resume contract differs")
    else:
        folder.mkdir(parents=True)
        write_json(folder / "contract.json", {"sha256": signature, "contract": contract})
    lock_path = folder / "run.lock"
    with lock_path.open("x", encoding="utf-8") as lock:
        lock.write(signature)
    logger = configure_logger()
    metadata, tables, audits, qc_rows = {}, [], [], []
    write_json(folder / "preparation_status.json", {"status": "running", "labels_used": False})
    try:
        for index, (disease, rows) in enumerate(phenotypes.groupby("disease_id", sort=True), start=1):
            payload = {
                "query_id": disease.replace(":", "_"), "disease_id": disease, "fold": 0,
                "phenotypes": [{"id": row.hpo_id, "weight": row.frequency_weight, "source": row.source_database}
                               for row in rows.itertuples(index=False)],
            }
            query, audit, qc = normalize_query(payload, hpo, node_map)
            if not query.hpo_ids:
                raise ValueError(f"No positive-weight HPO query for {disease}")
            destination = folder / "queries" / query.query_id
            destination.mkdir(parents=True, exist_ok=True)
            audit.to_parquet(destination / "query_audit.parquet", index=False)
            query.phenotypes.to_parquet(destination / "query_phenotypes.parquet", index=False)
            checkpoint = destination / "freeze.json"
            reused = (
                not mode_changed and disease in source.table.index
                and tuple(map(str, source.table.loc[disease].hpo_ids)) == query.hpo_ids
            )
            if checkpoint.exists() and resume:
                details = json.loads(checkpoint.read_text(encoding="utf-8"))
                if details["sha256"] != file_hash(destination / "ranking.parquet"):
                    raise ValueError("Prepared query checksum mismatch")
                ranking = pd.read_parquet(destination / "ranking.parquet")
            else:
                if reused:
                    old = source.table.loc[disease]
                    ranking = rank_scores(candidates, old.hiphive_scores, old.scored)
                    ranking_audit = pd.DataFrame(
                        [{"gene_id": gene, "reason": "unmapped_by_exomiser"} for gene in ranking.loc[~ranking.scored, "gene_id"]],
                        columns=["gene_id", "reason"],
                    )
                else:
                    if not allow_service:
                        raise ValueError(f"Stale HPO input for {disease}; explicit live recomputation is required")
                    ranking, ranking_audit, _ = live_hiphive(query, candidates, ranking_config)
                ranking.to_parquet(destination / "ranking.parquet", index=False)
                ranking_audit.to_parquet(destination / "ranking_audit.parquet", index=False)
                details = {
                    "sha256": file_hash(destination / "ranking.parquet"), "labels_used": False,
                    "old_store_reused": reused, "hpo_ids": list(query.hpo_ids),
                    "prioritiser_params": params,
                    "resource_identity": "operator_declared_matching_verified_local_assets",
                }
                write_json(checkpoint, details)
            aligned = ranking.set_index("gene_id").loc[candidates]
            tables.append({"disease_id": disease, "hpo_ids": list(query.hpo_ids),
                           "hiphive_scores": aligned.score.to_list(), "scored": aligned.scored.to_list()})
            metadata[disease] = details
            audits.append(audit.assign(disease_id=disease))
            qc_rows.append({"disease_id": disease, **qc})
            logger.info("stage=prepare_hiphive query=%s index=%s/%s reused=%s", disease, index,
                        phenotypes.disease_id.nunique(), details["old_store_reused"])
        pd.DataFrame(tables).to_parquet(folder / "scores.parquet", index=False, compression="zstd")
        pd.concat(audits, ignore_index=True).to_parquet(folder / "input_audit.parquet", index=False)
        write_json(folder / "preparation_counts.json", {
            "input_queries": len(tables), "output_queries": len(tables), "removed_queries": 0,
            "old_store_reused_queries": sum(row["old_store_reused"] for row in metadata.values()),
            "recomputed_queries": sum(not row["old_store_reused"] for row in metadata.values()),
            "source_mode_changed": mode_changed, "prioritiser_params": params,
            "input_hpo_records": len(phenotypes), "output_hpo_records": sum(len(row["hpo_ids"]) for row in tables),
            "removed_hpo_records": len(phenotypes) - sum(len(row["hpo_ids"]) for row in tables),
            "unresolved_hpo_records": sum(row["unresolved_count"] for row in qc_rows),
            "labels_used": False, "queries": qc_rows,
        })
        write_json(folder / "manifest.json", {
            "schema_version": 1, "protocol": "knowledge_assisted", "strict_discovery_allowed": False,
            "labels_used": False, "gene_ids": candidates, "candidate_count": len(candidates),
            "disease_count": len(tables), "provenance": provenance,
            "source_metadata": metadata, "input_sha256": contract["input_sha256"],
            "scores_sha256": file_hash(folder / "scores.parquet"), "preparation_contract_sha256": signature,
            "query_policy": contract["policy"],
        })
        write_json(folder / "preparation_status.json", {"status": "complete", "labels_used": False})
        return folder
    except Exception as error:
        write_json(folder / "preparation_status.json", {"status": "failed", "labels_used": False, "error": str(error)})
        raise
    finally:
        lock_path.unlink(missing_ok=True)
