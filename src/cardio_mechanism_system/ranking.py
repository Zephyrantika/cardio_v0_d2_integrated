"""Official HiPhive integration without labels, blending, or silent fallbacks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.request import Request, urlopen
import re

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import audit_frame, file_hash, transformation_counts
from cardio_mechanism_system.query import PhenotypeQuery


def rank_scores(
    candidates: Sequence[str], scores: np.ndarray, scored: np.ndarray | None = None,
) -> pd.DataFrame:
    """Rank scored candidates first with descending score and numeric-ID ties."""
    genes = list(map(str, candidates))
    values = np.asarray(scores, dtype=float)
    mask = np.ones(len(genes), dtype=bool) if scored is None else np.asarray(scored, dtype=bool)
    if (
        values.shape != (len(genes),) or mask.shape != values.shape
        or not np.isfinite(values).all() or len(set(genes)) != len(genes)
        or any(not re.fullmatch(r"[1-9][0-9]*", gene) for gene in genes)
    ):
        raise ValueError("Noncanonical candidates, nonfinite scores or ranking dimensions")
    frame = pd.DataFrame({"gene_id": genes, "score": values, "scored": mask})
    frame["numeric_id"] = frame.gene_id.astype("int64")
    frame = frame.sort_values(
        ["scored", "score", "numeric_id"], ascending=[False, False, True], kind="stable",
    ).drop(columns="numeric_id").reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    return frame


def load_frozen_hiphive(
    folder: Path, query: PhenotypeQuery, candidates: Sequence[str],
    *, expected_params: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Verify the existing V1 frozen score contract; never consume its labels."""
    manifest_path, scores_path = folder / "manifest.json", folder / "scores.parquet"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != 1 or manifest.get("protocol") != "knowledge_assisted"
        or manifest.get("labels_used") is not False or manifest.get("strict_discovery_allowed") is not False
    ):
        raise ValueError("Invalid HiPhive score provenance or strict-discovery claim")
    if expected_params is not None and (
        str(manifest.get("provenance", {}).get("prioritiserParams", "")) != expected_params
    ):
        raise ValueError("HiPhive frozen source parameters differ; obtain a matching score store")
    if list(map(str, candidates)) != manifest["gene_ids"]:
        raise ValueError("HiPhive store candidates/order differ from graph; use matching data root")
    if file_hash(scores_path) != manifest["scores_sha256"]:
        raise ValueError("HiPhive score checksum mismatch")
    if query.disease_id is None:
        raise ValueError("Novel queries require explicit live HiPhive; frozen store requires disease_id")
    frame = pd.read_parquet(
        scores_path, columns=["disease_id", "hpo_ids", "hiphive_scores", "scored"],
        filters=[("disease_id", "==", query.disease_id)],
    )
    if len(frame) != 1:
        raise ValueError("Query is absent or duplicated in frozen HiPhive store")
    row = frame.iloc[0]
    if tuple(map(str, row.hpo_ids)) != query.hpo_ids:
        raise ValueError("HiPhive phenotype input differs; do not reuse scores after changing HPO")
    ranking = rank_scores(candidates, row.hiphive_scores, row.scored)
    audit = audit_frame([
        dict(field="gene_id", original_id=gene, resolved_id="", reason="unmapped_by_exomiser")
        for gene in ranking.loc[~ranking.scored, "gene_id"]
    ])
    metadata = {
        "engine": "official_hiphive", "source": "frozen_store", "protocol": "knowledge_assisted",
        "strict_discovery_allowed": False, "labels_used": False,
        "query_weights_used": False, "provenance": manifest["provenance"],
        "score_store_sha256": manifest["scores_sha256"], "manifest_sha256": file_hash(manifest_path),
        "counts": transformation_counts("hiphive_candidate_mapping", len(candidates), int(ranking.scored.sum()), audit),
    }
    return ranking, audit, metadata


class FrozenHiPhiveStore:
    """Verify a score store once and reuse only its phenotype-only score columns."""

    def __init__(self, folder: Path, *, expected_params: str = "") -> None:
        manifest_path, scores_path = folder / "manifest.json", folder / "scores.parquet"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            self.manifest.get("schema_version") != 1
            or self.manifest.get("protocol") != "knowledge_assisted"
            or self.manifest.get("labels_used") is not False
            or self.manifest.get("strict_discovery_allowed") is not False
            or str(self.manifest.get("provenance", {}).get("prioritiserParams", "")) != expected_params
        ):
            raise ValueError("Invalid frozen HiPhive contract or source parameters")
        if file_hash(scores_path) != self.manifest["scores_sha256"]:
            raise ValueError("HiPhive score checksum mismatch")
        self.table = pd.read_parquet(
            scores_path, columns=["disease_id", "hpo_ids", "hiphive_scores", "scored"],
        )
        if self.table.disease_id.duplicated().any():
            raise ValueError("Duplicated HiPhive disease queries")
        self.table = self.table.set_index("disease_id")

    def rank(self, query: PhenotypeQuery, candidates: Sequence[str]) -> pd.DataFrame:
        """Reject stale source/HPO/candidate inputs instead of silently reusing scores."""
        if list(candidates) != self.manifest["gene_ids"]:
            raise ValueError("HiPhive store candidates/order differ from graph")
        if query.disease_id not in self.table.index:
            raise ValueError("Query absent from frozen HiPhive store")
        row = self.table.loc[query.disease_id]
        if tuple(map(str, row.hpo_ids)) != query.hpo_ids:
            raise ValueError("HiPhive phenotype input differs")
        return rank_scores(candidates, row.hiphive_scores, row.scored)


def live_hiphive(
    query: PhenotypeQuery, candidates: Sequence[str], config: dict[str, Any],
    *, opener: Callable[..., Any] = urlopen,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Call an explicitly requested, separately managed official REST service."""
    params = str(config.get("prioritiser_params", ""))
    if params and (
        len(set(params.split(","))) != len(params.split(","))
        or not set(params.split(",")) <= {"human", "mouse", "fish", "ppi"}
    ):
        raise ValueError("Invalid HiPhive source parameters")
    payload = {
        "phenotypes": list(query.hpo_ids), "genes": [int(gene) for gene in candidates],
        "prioritiser": "hiphive", "prioritiserParams": params, "limit": 0,
    }
    request = Request(
        str(config["endpoint"]), data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener(request, timeout=float(config.get("timeout", 600))) as response:
        result = json.load(response)
    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
        raise ValueError("Official HiPhive response has no results list")
    scores, audit = {}, []
    universe = set(candidates)
    for record in result["results"]:
        original, reason = str(record.get("geneId", "")), None
        gene = original
        if original == "-1" and re.fullmatch(r"GENE:[1-9][0-9]*", str(record.get("geneSymbol", ""))):
            gene, reason = str(record["geneSymbol"]).removeprefix("GENE:"), "unmapped_by_exomiser"
        else:
            try:
                value = float(record["score"])
                if not re.fullmatch(r"[1-9][0-9]*", gene) or not np.isfinite(value):
                    raise ValueError("Invalid score or ID")
                if gene not in universe:
                    reason = "outside_candidate_universe"
                elif gene in scores:
                    reason = "duplicate_max_score"
                    scores[gene] = max(scores[gene], value)
                else:
                    scores[gene] = value
            except (ValueError, KeyError, TypeError):
                reason = "malformed"
        if reason:
            audit.append(dict(field="gene_id", original_id=gene, resolved_id=original, reason=reason))
    already_audited = {row["original_id"] for row in audit if row["reason"] == "unmapped_by_exomiser"}
    for gene in candidates:
        if gene not in scores and gene not in already_audited:
            audit.append(dict(field="gene_id", original_id=gene, resolved_id="", reason="unmapped_by_exomiser"))
    ranked = rank_scores(
        candidates, np.asarray([scores.get(g, 0.0) for g in candidates]),
        np.asarray([g in scores for g in candidates]),
    )
    accepted_terms = {
        str(term["id"]) for row in result["results"]
        for term in row.get("queryPhenotypeTerms", []) if isinstance(term, dict) and "id" in term
    }
    for term in query.hpo_ids:
        if term not in accepted_terms:
            audit.append(dict(field="hpo_id", original_id=term, resolved_id="",
                              reason="not_returned_by_tool"))
    audit_table = audit_frame(audit)
    return ranked, audit_table, {
        "engine": "official_hiphive", "source": "live_service", "protocol": "knowledge_assisted",
        "strict_discovery_allowed": False, "labels_used": False, "query_weights_used": False,
        "resource_versions": config["resource_versions"], "resource_identity": "operator_declared",
        "payload_fields": sorted(payload), "returned_hpo_ids": sorted(accepted_terms),
        "counts": transformation_counts("live_hiphive_mapping", len(result["results"]), len(scores), audit_table),
    }
