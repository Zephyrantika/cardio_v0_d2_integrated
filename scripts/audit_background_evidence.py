"""Trace frozen benchmark evidence gaps without changing data or predictions."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import (
    _normalize_disease,
    _read_source,
    source_fingerprint,
)
from phenotype_network_v0.logging_utils import configure_logging


def classify_evidence_gap(
    *, in_candidates: bool, annotated: bool, raw_gene_records: int,
    mapped_diseases: set[str], positive_diseases: set[str],
    effective_diseases: set[str], allowed: set[str], blocked: set[str],
    heldout: set[str], query: str,
) -> str:
    """Assign mutually exclusive retrospective reasons, never relaxing embargoes."""
    if not in_candidates:
        return "outside_fixed_candidate_universe"
    if annotated:
        return "direct_annotation_present"
    if not raw_gene_records:
        return "gene_absent_from_raw_source"
    if not mapped_diseases:
        return "all_gene_records_removed_during_source_processing"
    if not positive_diseases:
        return "no_retained_positive_hpo_for_mapped_gene_diseases"
    if not effective_diseases:
        return "no_positive_ic_hpo_for_mapped_gene_diseases"
    if effective_diseases & allowed:
        return "allowed_positive_source_but_no_positive_edge"
    if effective_diseases <= blocked:
        if effective_diseases <= {query}:
            return "only_query_disease_evidence_embargoed"
        if effective_diseases <= heldout:
            return "query_and_other_heldout_evidence_embargoed"
        return "also_family_or_ancestor_evidence_embargoed"
    return "other_source_selection_exclusion"


def check_source_partition(
    raw: pd.DataFrame, kept: pd.DataFrame, removed: pd.DataFrame,
    fields: dict[str, str],
) -> dict[str, int]:
    """Prove that every parsed source row survives or has exactly one audit reason."""
    raw_rows, kept_rows, removed_rows = (
        set(frame.source_row.astype(int)) for frame in (raw, kept, removed)
    )
    if any(frame.source_row.duplicated().any() for frame in (raw, kept, removed)):
        raise ValueError("Duplicate source row in source partition")
    if kept_rows & removed_rows or kept_rows | removed_rows != raw_rows:
        raise ValueError("Incomplete or overlapping source partition")
    if len(removed) and (removed.reason.isna().any() or removed.reason.eq("").any()):
        raise ValueError("Removed source row lacks an audit reason")
    lookup = raw.set_index("source_row")
    for frame in (kept, removed):
        for original, processed in fields.items():
            expected = lookup.loc[frame.source_row, original].fillna("").astype(str).to_numpy()
            actual = frame[processed].fillna("").astype(str).to_numpy()
            if not np.array_equal(expected, actual):
                raise ValueError(f"Source values changed: {original}")
    return {
        "input_records": len(raw), "output_records": len(kept),
        "removed_records": len(removed), "unaccounted_records": 0,
    }


def ontology_context(path: Path, source_ids: set[str]) -> pd.DataFrame:
    """Extract literal OBO context; a 'consider' hint is NOT an accepted mapping."""
    wanted = {_normalize_disease(value) for value in source_ids}
    rows: list[dict[str, Any]] = []
    stanza: list[str] = []

    def inspect(lines: list[str]) -> None:
        aliases = {
            _normalize_disease(line.split(" ", 1)[1].split(" ", 1)[0])
            for line in lines if line.startswith(("xref: ", "alt_id: ", "id: "))
        }
        matches = sorted(wanted & aliases)
        if not matches:
            return
        values: dict[str, list[str]] = {}
        for line in lines:
            key, separator, value = line.partition(": ")
            if separator:
                values.setdefault(key, []).append(value)
        for source in sorted(source_ids):
            if _normalize_disease(source) in matches:
                rows.append({
                    "original_disease_id": source,
                    "mondo_term_id": values.get("id", [""])[0],
                    "mondo_term_name": values.get("name", [""])[0],
                    "is_obsolete": values.get("is_obsolete", ["false"])[0] == "true",
                    "replaced_by": values.get("replaced_by", []),
                    "consider": values.get("consider", []),
                    "raw_stanza": "\n".join(lines),
                    "mapping_changed": False,
                })

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if line.startswith("["):
                inspect(stanza)
                stanza = []
            else:
                stanza.append(line)
    inspect(stanza)
    return pd.DataFrame(rows, columns=[
        "original_disease_id", "mondo_term_id", "mondo_term_name", "is_obsolete",
        "replaced_by", "consider", "raw_stanza", "mapping_changed",
    ])


def direct_evidence_matrix(
    edges: pd.DataFrame, ic: pd.DataFrame, candidates: tuple[str, ...],
) -> csr_matrix:
    """Prepare one sparse, independently reconstructed HPO-gene matrix per fold."""
    terms = tuple(ic.hpo_id.astype(str))
    ti, gi = {v: i for i, v in enumerate(terms)}, {v: i for i, v in enumerate(candidates)}
    if len(ti) != len(terms) or len(gi) != len(candidates):
        raise ValueError("Duplicate phenotype or candidate identifiers")
    if edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Duplicate HPO-gene edges")
    if not set(edges.hpo_id) <= set(ti) or not set(edges.gene_id) <= set(gi):
        raise ValueError("HPO-gene edge identifier absent from matrix")
    if not np.isfinite(edges.weight).all() or edges.weight.lt(0).any():
        raise ValueError("Invalid annotation weights")
    return csr_matrix((
        edges.weight.to_numpy(dtype=float),
        ([ti[v] for v in edges.hpo_id], [gi[v] for v in edges.gene_id]),
    ), shape=(len(terms), len(candidates)))


def direct_query_scores(
    matrix: csr_matrix, query: pd.DataFrame, ic: pd.DataFrame,
    candidates: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact weighted HPO evidence, not ontology semantic similarity."""
    terms = tuple(ic.hpo_id.astype(str))
    ti = {value: i for i, value in enumerate(terms)}
    if matrix.shape != (len(terms), len(candidates)):
        raise ValueError("Direct evidence dimensions do not match")
    if not np.isfinite(query.frequency_weight).all() or query.frequency_weight.lt(0).any():
        raise ValueError("Invalid query frequency")
    if not np.isfinite(ic.ic).all() or ic.ic.lt(0).any():
        raise ValueError("Invalid information content")
    selected = query.loc[query.frequency_weight.gt(0)].groupby("hpo_id").frequency_weight.max()
    if selected.empty or not set(selected.index) <= set(ti):
        raise ValueError("Empty or unknown query HPO")
    ic_lookup = ic.set_index("hpo_id").ic
    weights = selected.to_numpy(dtype=float) * ic_lookup.loc[selected.index].to_numpy(dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(selected), dtype=float)
    weights /= weights.sum()
    vector = np.zeros(len(terms), dtype=float)
    vector[[ti[term] for term in selected.index]] = weights
    scores = np.asarray(matrix.transpose() @ vector).ravel()
    order = np.lexsort((np.asarray(candidates, dtype=np.int64), -scores))
    ranks = np.empty(len(candidates), dtype=int)
    ranks[order] = np.arange(1, len(candidates) + 1)
    return scores, ranks


def audit(config: dict[str, Any], diagnostics: Path, qdgp: Path, destination: Path) -> dict[str, Any]:
    """Write a new post-hoc audit only; reference labels never feed graph construction."""
    output_root = (Path(config["paths"]["outputs"]) / "evidence_audit").resolve()
    destination = destination.resolve()
    if not destination.is_relative_to(output_root) or destination == output_root:
        raise ValueError("Audit destination must be a named run under outputs/evidence_audit")
    protected = [
        Path(config["paths"][key]).resolve()
        for key in ("raw", "interim", "processed", "folds", "graphs")
    ] + [diagnostics.resolve(), qdgp.resolve()]
    if any(destination == p or destination.is_relative_to(p) or p.is_relative_to(destination)
           for p in protected):
        raise ValueError("Audit destination overlaps frozen inputs")
    if destination.exists():
        raise FileExistsError("Audit destination already exists; use a new run-id")
    logger = configure_logging(logger_name="evidence_audit")
    processed, folds = (Path(config["paths"][key]) for key in ("processed", "folds"))
    background = Path(config["background_expansion"]["data_dir"])
    inputs: dict[str, dict[str, Any]] = {}

    def fingerprint(path: Path) -> dict[str, Any]:
        key = str(path.resolve())
        if key not in inputs:
            inputs[key] = source_fingerprint(path)
        return inputs[key]

    def read(path: Path) -> pd.DataFrame:
        fingerprint(path)
        return pd.read_parquet(path)

    def read_json(path: Path) -> dict[str, Any]:
        fingerprint(path)
        return json.loads(path.read_text(encoding="utf-8"))

    manifests = {str(folder): read_json(folder / "manifest.json") for folder in (diagnostics, qdgp)}
    for folder in (diagnostics, qdgp):
        manifest = manifests[str(folder)]
        if manifest["status"] != "complete":
            raise ValueError("Only completed frozen experiments may be audited")
        for name in ("positive_gene_diagnostics.parquet",):
            if fingerprint(folder / name) != manifest["outputs"][name]:
                raise ValueError("Frozen positive diagnostics changed")
    reference = read(diagnostics / "positive_gene_diagnostics.parquet")
    reference = reference.loc[reference.method.eq("expanded_rwr")].copy()
    if reference.duplicated(["fold", "disease_id", "gene_id"]).any():
        raise ValueError("Duplicate reference relation")
    direct = read(qdgp / "positive_gene_diagnostics.parquet")
    direct = direct.loc[direct.method.eq("direct_hpo_gene"), [
        "fold", "disease_id", "gene_id", "rank", "score",
    ]].rename(columns={"rank": "direct_rank", "score": "direct_score"})
    reference = reference.merge(direct, on=["fold", "disease_id", "gene_id"],
                                how="left", validate="one_to_one", indicator=True)
    if not reference._merge.eq("both").all():
        raise ValueError("Diagnostic cohorts differ")
    reference = reference.drop(columns="_merge")
    original_manifest = read_json(background / "manifest.json")
    source_paths = {
        "hpoa": Path(config["hpo"]["annotation_file"]),
        "genes_to_disease": Path(config["hpo"]["gene_disease_file"]),
        "mondo": Path(config["mondo"]["ontology_file"]),
        "benchmark_genes": processed / "cardiovascular_disease_genes.parquet",
        "benchmark_phenotypes": processed / "cardiovascular_disease_phenotypes.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "hpo_nodes": processed / "hpo_nodes.parquet",
        "hpo_edges": processed / "hpo_edges.parquet",
        "obsolete_hpo_mapping": Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet",
    }
    for name, path in source_paths.items():
        if fingerprint(path) != original_manifest["sources"][name]:
            raise ValueError(f"Frozen source changed: {name}")
    source_g = read(background / "source_genes.parquet")
    source_p = read(background / "source_phenotypes.parquet")
    rejected = read(background / "source_audit.parquet")
    mapping = read(background / "disease_mapping.parquet")
    base_g = read(source_paths["benchmark_genes"])
    base_p = read(source_paths["benchmark_phenotypes"])
    candidates = tuple(read(source_paths["candidates"]).gene_id.astype(str))
    gi = {gene: i for i, gene in enumerate(candidates)}
    raw_g, malformed_g = _read_source(source_paths["genes_to_disease"], {"ncbi_gene_id", "disease_id"})
    raw_p, malformed_p = _read_source(source_paths["hpoa"], {"database_id", "hpo_id"})
    if malformed_g or malformed_p:
        raise ValueError("Malformed raw rows require explicit raw-record linkage before this audit")
    partition = {
        "genes": check_source_partition(raw_g, source_g, rejected.loc[
            rejected.source_table.eq(source_paths["genes_to_disease"].name)
        ], {column: "original_disease_id" if column == "disease_id" else column
            for column in raw_g.columns if column != "source_row"}),
        "phenotypes": check_source_partition(raw_p, source_p, rejected.loc[
            rejected.source_table.eq(source_paths["hpoa"].name)
        ], {column: {"database_id": "original_disease_id", "hpo_id": "original_hpo_id"}.get(
            column, column,
        ) for column in raw_p.columns if column != "source_row"}),
    }
    raw_g["gene_id"] = raw_g.ncbi_gene_id.str.extract(
        r"(?i)^(?:NCBIGene:)?([1-9]\d*)$", expand=False,
    )
    raw_g = raw_g.rename(columns={"disease_id": "original_disease_id"})
    map_lookup = mapping.set_index("original_disease_id")
    raw_g["disease_id"] = raw_g.original_disease_id.map(map_lookup.disease_id)
    raw_g["source_outcome"] = np.where(raw_g.source_row.isin(source_g.source_row), "retained", "removed")
    reject_g = rejected.loc[rejected.source_table.eq(source_paths["genes_to_disease"].name)]
    reject_lookup = reject_g.set_index("source_row").reason
    raw_g["source_removal_reason"] = raw_g.source_row.map(reject_lookup).fillna("")
    raw_gene_groups = {str(k): v for k, v in raw_g.groupby("gene_id")}
    source_gene_diseases = {str(k): set(v.disease_id) for k, v in source_g.groupby("gene_id")}
    source_hpo_diseases = set(source_p.disease_id)
    source_hpo_counts = source_p.groupby("disease_id").size().to_dict()
    raw_hpo_counts = raw_p.groupby("database_id").size().to_dict()
    empty_raw = raw_g.iloc[:0]
    rows: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    checked_scores = 0
    for fold, cases in reference.groupby("fold", sort=True):
        fold = int(fold)
        folder = background / f"fold_{fold}"
        allowed = set(read(folder / "expanded" / "allowed_diseases.parquet").disease_id)
        embargo = read(folder / "embargo.parquet")
        blocked = set(embargo.disease_id)
        if allowed & blocked:
            raise ValueError("Allowed and embargoed disease sets overlap")
        embargo_reasons = embargo.set_index("disease_id").exclusion_reasons.to_dict()
        ids: dict[str, set[str]] = {}
        for split in ("train", "val", "test"):
            path = folds / f"fold_{fold}" / f"{split}_diseases.txt"
            fingerprint(path)
            ids[split] = set(path.read_text(encoding="utf-8").split())
        if set(cases.disease_id) != ids["test"]:
            raise ValueError("Reference fold does not match frozen test diseases")
        heldout = ids["val"] | ids["test"]
        edges_path = folder / "expanded" / "phenotype_gene_edges.parquet"
        ic_path = folder / "train_hpo_ic.parquet"
        for key, path in (
            (f"fold_{fold}_phenotype_gene_edges.parquet", edges_path),
            (f"fold_{fold}_train_hpo_ic.parquet", ic_path),
            (f"fold_{fold}_allowed_diseases.parquet", folder / "expanded" / "allowed_diseases.parquet"),
            (f"fold_{fold}_embargo.parquet", folder / "embargo.parquet"),
        ):
            for manifest in manifests.values():
                if manifest["contract"]["inputs"][key] != fingerprint(path):
                    raise ValueError(f"Frozen experiment input changed: {key}")
        edges, ic = read(edges_path), read(ic_path)
        if not np.isfinite(edges.weight).all() or edges.weight.lt(0).any():
            raise ValueError("Invalid annotation weights")
        if not set(edges.gene_id) <= set(candidates):
            raise ValueError("Annotation gene outside fixed candidate universe")
        annotated = set(edges.loc[edges.weight.gt(0), "gene_id"])
        edge_genes = set(edges.gene_id)
        contributors = {str(d) for values in edges.contributing_disease_ids for d in values}
        if not contributors <= allowed or contributors & blocked:
            raise ValueError("Forbidden source contributor")
        direct_matrix = direct_evidence_matrix(edges, ic, candidates)
        positive_ic = set(ic.loc[ic.ic.gt(0), "hpo_id"])
        effective_hpo_diseases = set(source_p.loc[
            source_p.hpo_id.isin(positive_ic) & source_p.frequency_weight.gt(0), "disease_id"
        ])
        decisions = read(folder / "source_disease_decisions.parquet").set_index("original_disease_id")
        for disease, disease_cases in cases.groupby("disease_id", sort=True):
            query = base_p.loc[base_p.disease_id.eq(disease)]
            # This uses frozen weights only, not labels, and is not a new experiment.
            scores, ranks = direct_query_scores(direct_matrix, query, ic, candidates)
            for case in disease_cases.itertuples(index=False):
                gene = str(case.gene_id)
                inside = gene in gi
                if bool(case.in_candidates) != inside or bool(case.has_direct_background_annotation) != (gene in annotated):
                    raise ValueError("Reference candidate or annotation status changed")
                if inside:
                    if not math.isclose(float(case.direct_score), float(scores[gi[gene]]),
                                        abs_tol=1e-12, rel_tol=1e-10):
                        raise ValueError("Independent direct evidence score disagrees")
                    if int(case.direct_rank) != int(ranks[gi[gene]]):
                        raise ValueError("Independent direct evidence rank disagrees")
                    checked_scores += 1
                source_records = raw_gene_groups.get(gene, empty_raw)
                mapped = source_gene_diseases.get(gene, set())
                positive = mapped & source_hpo_diseases
                effective = mapped & effective_hpo_diseases
                reason = classify_evidence_gap(
                    in_candidates=inside, annotated=gene in annotated,
                    raw_gene_records=len(source_records), mapped_diseases=mapped,
                    positive_diseases=positive, effective_diseases=effective,
                    allowed=allowed, blocked=blocked, heldout=heldout, query=str(disease),
                )
                symbols = sorted(set(base_g.loc[base_g.gene_id.eq(gene), "gene_symbol"]))
                names = sorted(set(base_g.loc[base_g.disease_id.eq(disease), "disease_name"]))
                alternative_unresolved = source_records.loc[source_records.source_removal_reason.eq(
                    "unresolved_disease"
                )]
                row = {
                    "fold": fold, "disease_id": str(disease), "disease_name": "; ".join(names),
                    "gene_id": gene, "gene_symbol": "; ".join(symbols),
                    "in_candidates": inside, "rwr_rank": case.rank, "rwr_score": case.score,
                    "direct_rank": case.direct_rank, "direct_score": case.direct_score,
                    "has_direct_background_annotation": gene in annotated,
                    "has_any_background_edge_including_zero": gene in edge_genes,
                    "primary_reason": reason, "raw_gene_records": len(source_records),
                    "retained_gene_disease_count": len(mapped),
                    "positive_hpo_source_disease_count": len(positive),
                    "positive_ic_source_disease_count": len(effective),
                    "allowed_effective_source_disease_count": len(effective & allowed),
                    "embargoed_effective_source_disease_count": len(effective & blocked),
                    "effective_source_diseases": sorted(effective),
                    "unresolved_alternative_source_records": len(alternative_unresolved),
                    "unresolved_alternative_source_ids": sorted(set(alternative_unresolved.original_disease_id)),
                    "analysis_only_not_training_input": True,
                }
                rows.append(row)
                for source in source_records.itertuples(index=False):
                    canonical = str(source.disease_id) if pd.notna(source.disease_id) else ""
                    provenance.append({
                        "fold": fold, "query_disease_id": str(disease), "gene_id": gene,
                        "source_row": int(source.source_row),
                        "source_table": source.source_table,
                        "original_disease_id": source.original_disease_id,
                        "canonical_source_disease_id": canonical,
                        "association_type": source.association_type, "source": source.source,
                        "source_outcome": source.source_outcome,
                        "source_removal_reason": source.source_removal_reason,
                        "fold_source_decision": str(decisions.loc[source.original_disease_id, "status"]),
                        "is_query_disease": canonical == disease,
                        "is_other_heldout_disease": canonical in heldout and canonical != disease,
                        "is_allowed": canonical in allowed, "is_embargoed": canonical in blocked,
                        "embargo_reasons": list(embargo_reasons.get(canonical, [])),
                        "original_source_raw_hpo_records": int(raw_hpo_counts.get(source.original_disease_id, 0)),
                        "canonical_source_retained_hpo_records": int(source_hpo_counts.get(canonical, 0)),
                        "can_form_positive_ic_evidence_before_embargo": canonical in effective,
                    })
        checks.append({
            "fold": fold, "reference_relations": len(cases), "allowed_diseases": len(allowed),
            "embargoed_diseases": len(blocked), "annotation_edges": len(edges),
            "zero_weight_edges": int(edges.weight.eq(0).sum()),
            "annotation_contributors": len(contributors), "forbidden_contributors": 0,
        })
        logger.info("Audited fold=%d reference_relations=%d", fold, len(cases))
    relations = pd.DataFrame(rows)
    trace = pd.DataFrame(provenance)
    missing = relations.loc[relations.in_candidates & ~relations.has_direct_background_annotation]
    annotated_missed = relations.loc[
        relations.in_candidates & relations.has_direct_background_annotation & relations.rwr_rank.gt(500)
    ]
    unexplained = missing.loc[missing.primary_reason.isin([
        "allowed_positive_source_but_no_positive_edge", "other_source_selection_exclusion",
    ])]
    unresolved_ids = {
        value for values in missing.unresolved_alternative_source_ids for value in values
    }
    context = ontology_context(source_paths["mondo"], unresolved_ids)
    annotated_signal = annotated_missed.loc[annotated_missed.direct_score.gt(0)]
    annotation_strata = {}
    for label, group in relations.loc[relations.in_candidates].groupby("has_direct_background_annotation"):
        annotation_strata["present" if label else "absent"] = {
            "relations": len(group),
            "in_top20": int(group.rwr_rank.le(20).sum()),
            "in_top500": int(group.rwr_rank.le(500).sum()),
            "median_rank": float(group.rwr_rank.median()),
        }
    summary: dict[str, Any] = {
        "reference_relations": len(relations),
        "reference_diseases": int(relations.disease_id.nunique()),
        "fixed_candidate_genes": len(candidates),
        "candidate_relations": int(relations.in_candidates.sum()),
        "candidate_external_relations": int((~relations.in_candidates).sum()),
        "missing_annotation_relations": len(missing),
        "missing_annotation_unique_genes": int(missing.gene_id.nunique()),
        "missing_annotation_diseases": int(missing.disease_id.nunique()),
        "missing_primary_reasons": dict(Counter(missing.primary_reason)),
        "missing_relations_outside_top500": int(missing.rwr_rank.gt(500).sum()),
        "missing_relations_in_top500": int(missing.rwr_rank.le(500).sum()),
        "missing_with_unresolved_alternative": int(missing.unresolved_alternative_source_records.gt(0).sum()),
        "unresolved_alternative_source_ids": sorted(unresolved_ids),
        "unexplained_selection_or_edge_gaps": len(unexplained),
        "annotated_relations_outside_top500": len(annotated_missed),
        "annotated_missed500_without_exact_query_signal": int(annotated_missed.direct_score.eq(0).sum()),
        "annotated_missed500_with_exact_query_signal": int(annotated_missed.direct_score.gt(0).sum()),
        "annotated_missed500_direct_top500_but_rwr_outside": int((
            annotated_missed.direct_score.gt(0) & annotated_missed.direct_rank.le(500)
        ).sum()),
        "annotated_missed500_direct_top20": int((
            annotated_missed.direct_score.gt(0) & annotated_missed.direct_rank.le(20)
        ).sum()),
        "annotated_missed500_positive_signal_rwr_rank_better": int((
            annotated_signal.rwr_rank < annotated_signal.direct_rank
        ).sum()),
        "annotated_missed500_positive_signal_rwr_rank_worse": int((
            annotated_signal.rwr_rank > annotated_signal.direct_rank
        ).sum()),
        "annotation_strata": annotation_strata,
        "candidate_relations_with_positive_rwr_score": int((
            relations.in_candidates & relations.rwr_score.gt(0)
        ).sum()),
        "independently_checked_direct_scores_and_ranks": checked_scores,
        "source_partitions": partition,
        "source_removed_by_reason": {
            str(k): int(v) for k, v in rejected.groupby(["source_table", "reason"]).size().items()
        },
        "unresolved_source_identifiers": int(rejected.reason.isin([
            "unresolved_disease", "unresolved_hpo", "invalid_ncbi_gene_id",
        ]).sum()),
        "fold_checks": checks,
        "external_validation_used": False, "training_data_modified": False,
        "new_predictions_or_tuning": False,
        "interpretation": "Retrospective provenance audit, not a causal intervention or new efficacy test.",
    }
    # Check every input again before saving; existing experiment outputs are immutable.
    for path, expected in inputs.items():
        if source_fingerprint(Path(path)) != expected:
            raise ValueError(f"Input changed during audit: {path}")
    destination.mkdir(parents=True, exist_ok=False)
    relations.to_parquet(destination / "reference_evidence_audit.parquet", index=False)
    missing.to_parquet(destination / "missing_annotation_relations.parquet", index=False)
    annotated_missed.to_parquet(destination / "annotated_missed500_relations.parquet", index=False)
    trace.to_parquet(destination / "source_record_provenance.parquet", index=False)
    context.to_parquet(destination / "unresolved_ontology_context.parquet", index=False)
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    outputs = {p.name: source_fingerprint(p) for p in sorted(destination.iterdir()) if p.is_file()}
    manifest = {
        "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs, "outputs": outputs, "script": source_fingerprint(Path(__file__)),
        "scope": "Retrospective audit only. Do not use reference-derived strata to select training evidence.",
    }
    (destination / "manifest.json").write_text(json.dumps(
        manifest, ensure_ascii=False, indent=2, sort_keys=True,
    ) + "\n", encoding="utf-8")
    logger.info("Audit complete destination=%s missing=%d unexplained=%d",
                destination, len(missing), len(unexplained))
    return summary


def main() -> None:
    """Run the local, download-free audit with portable project configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/background_expansion.yaml"))
    parser.add_argument("--diagnostics-run", default="diagnostics_20261018_final")
    parser.add_argument("--qdgp-run", default="qdgp_20261019_final")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    for value in (args.run_id, args.diagnostics_run, args.qdgp_run):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            parser.error("Run identifiers must be safe single directory names")
    config = load_config(args.config)
    outputs = Path(config["paths"]["outputs"])
    audit(
        config, outputs / "ranking_diagnostics" / args.diagnostics_run,
        outputs / "qdgp_experiment" / args.qdgp_run,
        outputs / "evidence_audit" / args.run_id,
    )


if __name__ == "__main__":
    main()
