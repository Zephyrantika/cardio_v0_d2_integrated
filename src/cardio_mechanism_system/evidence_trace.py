"""Read-only lineage tracing of frozen official HiPhive evidence.

Model scores are observations, not additive score attributions. PPI neighbour
models never become direct assertions about the ranked candidate.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.data.hiphive_knowledge import original_identity

FIELDS = ("phenotypeEvidence", "diseaseMatches", "ppiEvidence")
TRACE_COLUMNS = [
    "occurrence_id", "gene_id", "field", "evidence_ordinal", "match_ordinal",
    "role", "organism", "model_id", "source_gene_id", "original_disease_id",
    "source_disease_name", "source_disease_type", "inheritance_mode", "model_score",
    "query_hpo_id", "original_match_id", "lcs_id", "match_score", "simj",
    "evidence_sha256", "duplicate_of", "structural_decision", "raw_invalid_record",
]
ANNOTATION_COLUMNS = [
    "disease_id", "match_hpo_id", "hpo_mapping", "gene_decisions", "phenotype_decisions",
    "gene_source_rows", "phenotype_source_rows", "corroborating_parent_keys",
    "parent_positive", "parent_negative", "old_dg_present", "old_disease_hpo_present",
    "source_qualified", "current_split", "embargo_reasons", "expansion_scope",
    "current_training_ic", "prior_projection_decisions", "source_edge_present",
    "source_edge_weight", "source_edge_contributors", "source_disease_contributes",
    "candidate_edge_present", "exact_query_match", "trace_reason", "reviewable_absent_support",
]


def check_hashes(folder: Path, hashes: dict[str, Any]) -> None:
    """Reject traversal and changed frozen inputs, accepting either hash format."""
    folder = folder.resolve()
    for name, expected in hashes.items():
        path = (folder / name).resolve()
        value = expected["sha256"] if isinstance(expected, dict) else expected
        if not path.is_relative_to(folder) or file_hash(path) != value:
            raise ValueError(f"Frozen checksum mismatch: {name}")


def extract_matches(
    response: dict[str, Any], ranking: pd.DataFrame, hpo_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain all evidence occurrences and malformed records in stable order."""
    if not isinstance(response.get("results"), list):
        raise ValueError("Official response has no results list")
    if ranking.gene_id.duplicated().any():
        raise ValueError("Duplicate ranked candidate")
    universe = set(ranking.gene_id)
    expected = ranking.set_index("gene_id")
    seen_genes: set[str] = set()
    evidence_seen: dict[tuple[str, str, str], str] = {}
    rows, audit = [], []
    for result_ordinal, result in enumerate(response["results"]):
        if not isinstance(result, dict):
            raise ValueError("Unidentifiable result record")
        gene = str(result.get("geneId", ""))
        unmapped = gene == "-1" and re.fullmatch(r"GENE:[1-9]\d*", str(result.get("geneSymbol", "")))
        if unmapped:
            gene = result["geneSymbol"][5:]
        if gene not in universe or gene in seen_genes:
            raise ValueError("Response candidate missing, duplicated or outside frozen universe")
        seen_genes.add(gene)
        if bool(expected.loc[gene, "scored"]) == bool(unmapped):
            raise ValueError("Response mapping status differs from frozen ranking")
        score = float(result["score"])
        if not np.isfinite(score) or score != expected.loc[gene, "score"]:
            raise ValueError("Response score differs from frozen ranking")
        if [t.get("id") for t in result.get("queryPhenotypeTerms", [])] != hpo_ids:
            raise ValueError("Response query differs from frozen case")
        for field in FIELDS:
            evidence = result.get(field)
            if not isinstance(evidence, list):
                audit.append({"gene_id": gene, "location": f"{result_ordinal}/{field}",
                              "reason": "malformed_evidence_list", "raw_record": json.dumps(evidence)})
                continue
            for ordinal, item in enumerate(evidence):
                occurrence = f"{result_ordinal}/{field}/{ordinal}"
                raw = json.dumps(item, sort_keys=True, ensure_ascii=False)
                signature = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                role = "ppi_neighbour" if field == "ppiEvidence" else "own_model"
                key = (gene, role, signature)
                duplicate = evidence_seen.get(key, "")
                evidence_seen.setdefault(key, occurrence)
                valid_item = isinstance(item, dict)
                model = item.get("model", {}) if valid_item else {}
                model = model if isinstance(model, dict) else {}
                disease = model.get("disease", {})
                disease = disease if isinstance(disease, dict) else {}
                organism = str(model.get("organism", ""))
                source_gene = str(disease.get("associatedGeneId", "") if organism == "HUMAN"
                                  else model.get("entrezGeneId", ""))
                matches = item.get("bestPhenotypeMatches") if valid_item else None
                try:
                    finite_score = valid_item and np.isfinite(float(item.get("score")))
                except (TypeError, ValueError):
                    finite_score = False
                malformed = (
                    not model.get("modelId") or organism not in {"HUMAN", "MOUSE", "FISH"}
                    or not re.fullmatch(r"[1-9]\d*", source_gene)
                    or (role == "own_model" and source_gene != gene)
                    or not isinstance(matches, list) or not matches
                    or not finite_score
                )
                if malformed:
                    audit.append({"gene_id": gene, "location": occurrence,
                                  "reason": "malformed_model_or_matches", "raw_record": raw})
                for match_ordinal, match in enumerate(matches if isinstance(matches, list) and matches else [{}]):
                    match = match if isinstance(match, dict) else {}
                    def term_id(name: str) -> str:
                        term = match.get(name, {})
                        return str(term.get("id", "")) if isinstance(term, dict) else ""

                    query_id, matched_id = term_id("query"), term_id("match")
                    invalid = bool(malformed or query_id not in hpo_ids or not matched_id)
                    if invalid and not malformed:
                        audit.append({"gene_id": gene, "location": occurrence + f"/{match_ordinal}",
                                      "reason": "malformed_phenotype_match", "raw_record": raw})
                    rows.append({
                        "occurrence_id": occurrence, "gene_id": gene, "field": field,
                        "evidence_ordinal": ordinal, "match_ordinal": match_ordinal, "role": role,
                        "organism": organism, "model_id": str(model.get("modelId", "")),
                        "source_gene_id": source_gene,
                        "original_disease_id": original_identity(disease.get("diseaseId", "")),
                        "source_disease_name": str(disease.get("diseaseName", "")),
                        "source_disease_type": str(disease.get("diseaseType", "")),
                        "inheritance_mode": str(disease.get("inheritanceMode", "")),
                        "model_score": float(item["score"]) if finite_score else None,
                        "query_hpo_id": query_id, "original_match_id": matched_id,
                        "lcs_id": term_id("lcs"), "match_score": match.get("score"),
                        "simj": match.get("simj"), "evidence_sha256": signature,
                        "duplicate_of": duplicate,
                        "structural_decision": "malformed" if invalid else "parsed",
                        "raw_invalid_record": raw if invalid else "",
                    })
    if seen_genes != universe:
        raise ValueError("Response does not cover the full frozen candidate universe")
    return pd.DataFrame(rows, columns=TRACE_COLUMNS), pd.DataFrame(
        audit, columns=["gene_id", "location", "reason", "raw_record"],
    )


def trace_matches(
    matches: pd.DataFrame, genes: pd.DataFrame, phenotypes: pd.DataFrame,
    mapping: pd.DataFrame, obsolete: pd.DataFrame, hpo_nodes: pd.DataFrame,
    edges: pd.DataFrame, ic: pd.DataFrame, splits: dict[str, set[str]],
    embargo: pd.DataFrame, prior_projection: pd.DataFrame, candidates: set[str],
) -> pd.DataFrame:
    """Separate source qualification, split/embargo scope and actual edge presence."""
    if mapping.original_disease_id.duplicated().any() or obsolete.original_hpo_id.duplicated().any():
        raise ValueError("Ambiguous identifier mapping")
    if any(splits[a] & splits[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Overlapping disease splits")
    if edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Duplicate training edge")
    if any(not set(values) <= splits["train"] for values in edges.contributing_disease_ids):
        raise ValueError("Non-training edge contributor")
    disease_map = mapping.set_index("original_disease_id").disease_id.to_dict()
    replacements = obsolete.set_index("original_hpo_id").replacement_hpo_id.to_dict()
    hpos = set(hpo_nodes.hpo_id)
    ic_map = ic.set_index("hpo_id").ic.to_dict()
    blocked = embargo.set_index("disease_id").exclusion_reasons.to_dict()
    g_lookup = defaultdict(list)
    for row in genes.to_dict("records"):
        g_lookup[(row["original_disease_id"], str(row["gene_id"]))].append(row)
    needed = {
        (r.original_disease_id, replacements.get(r.original_match_id, r.original_match_id))
        for r in matches.itertuples(index=False) if r.organism == "HUMAN"
    }
    p_lookup = defaultdict(list)
    mask = [(d, h) in needed for d, h in phenotypes[["original_disease_id", "hpo_id"]].itertuples(index=False, name=None)]
    for row in phenotypes.loc[mask].to_dict("records"):
        p_lookup[(row["original_disease_id"], row["hpo_id"])].append(row)
    prior_lookup = defaultdict(set)
    for row in prior_projection.itertuples(index=False):
        prior_lookup[(row.original_disease_id, str(row.gene_id), row.hpo_id)].add(row.projection_decision)
    edge_lookup = {
        (r.hpo_id, str(r.gene_id)): (float(r.weight), set(r.contributing_disease_ids))
        for r in edges.itertuples(index=False)
        if r.hpo_id in hpos and str(r.gene_id) in candidates and r.weight > 0
    }
    annotations = []
    for row in matches.itertuples(index=False):
        human = row.organism == "HUMAN"
        disease = disease_map.get(row.original_disease_id)
        disease = str(disease) if pd.notna(disease) else ""
        hpo = replacements.get(row.original_match_id, row.original_match_id)
        known_hpo = bool(re.fullmatch(r"HP:\d{7}", hpo) and hpo in hpos)
        g_rows = g_lookup.get((row.original_disease_id, row.source_gene_id), []) if human else []
        p_rows = p_lookup.get((row.original_disease_id, hpo), []) if human else []
        gd, pd_ = sorted({r["decision"] for r in g_rows}), sorted({r["decision"] for r in p_rows})
        qualified = human and "eligible" in gd and "eligible" in pd_
        split = next((k for k, values in splits.items() if disease in values),
                     "outside_cohort" if disease else "unresolved")
        embargo_reasons = list(blocked.get(disease, []))
        expansion_scope = ("unresolved" if not disease else
                           "embargoed_disease_or_family" if embargo_reasons else
                           "benchmark_not_training" if split in {"val", "test"} else "permitted")
        weight, contributors = edge_lookup.get((hpo, row.source_gene_id), (0., set()))
        candidate_weight, _ = edge_lookup.get((hpo, row.gene_id), (0., set()))
        information = float(ic_map.get(hpo, 0.))
        if not np.isfinite(information):
            information = 0.
        if row.structural_decision != "parsed":
            reason = "malformed_evidence"
        elif not human:
            reason = "cross_species_not_direct_hpo_edge"
        elif not disease:
            reason = "unresolved_disease"
        elif not known_hpo:
            reason = "unresolved_hpo"
        elif not qualified:
            reason = "unqualified_source_assertion"
        elif expansion_scope != "permitted":
            reason = "heldout_disease_or_family"
        elif row.source_gene_id not in candidates:
            reason = "source_gene_outside_candidates"
        elif weight > 0:
            reason = "present_same_source" if disease in contributors else "present_other_source"
        elif split == "outside_cohort":
            reason = "outside_current_training_cohort"
        elif information <= 0:
            reason = "nonpositive_or_missing_current_ic"
        else:
            reason = "permitted_training_assertion_missing_edge"
        annotations.append({
            "disease_id": disease, "match_hpo_id": hpo,
            "hpo_mapping": "unique_obsolete_replacement" if hpo != row.original_match_id else "unchanged",
            "gene_decisions": gd, "phenotype_decisions": pd_,
            "gene_source_rows": sorted({r["source_row"] for r in g_rows}),
            "phenotype_source_rows": sorted({r["source_row"] for r in p_rows}),
            "corroborating_parent_keys": sorted({str(k) for r in p_rows for k in r["corroborating_parent_keys"]}),
            "parent_positive": any(r["parent_positive"] for r in p_rows),
            "parent_negative": any(r["parent_negative"] or r["canonical_parent_veto"] for r in p_rows),
            "old_dg_present": any(r["existing_old_dg"] for r in g_rows),
            "old_disease_hpo_present": any(r["existing_old_disease_hpo"] for r in p_rows),
            "source_qualified": qualified, "current_split": split,
            "embargo_reasons": embargo_reasons, "expansion_scope": expansion_scope,
            "current_training_ic": information,
            "prior_projection_decisions": sorted(prior_lookup.get((row.original_disease_id, row.source_gene_id, hpo), set())),
            "source_edge_present": weight > 0, "source_edge_weight": weight,
            "source_edge_contributors": sorted(contributors),
            "source_disease_contributes": disease in contributors,
            "candidate_edge_present": candidate_weight > 0,
            "exact_query_match": known_hpo and hpo == row.query_hpo_id,
            "trace_reason": reason,
            "reviewable_absent_support": bool(
                row.structural_decision == "parsed" and qualified and expansion_scope == "permitted"
                and known_hpo and row.source_gene_id in candidates and information > 0 and weight == 0
            ),
        })
    return pd.concat([
        matches.reset_index(drop=True), pd.DataFrame(annotations, columns=ANNOTATION_COLUMNS),
    ], axis=1)


def candidate_coverage(
    ranking: pd.DataFrame, response: dict[str, Any], traced: pd.DataFrame,
    direct_edges: pd.DataFrame,
) -> pd.DataFrame:
    """Keep all candidates, including unmapped/unsupported tails; no score changes."""
    grouped = {str(g): f for g, f in traced.groupby("gene_id", sort=False)}
    symbols = {}
    for row in response["results"]:
        key = str(row["geneId"]) if row["geneId"] != -1 else row["geneSymbol"][5:]
        symbols[key] = row["geneSymbol"]
    direct = set(direct_edges.gene_id.astype(str))
    records = []
    for row in ranking.itertuples(index=False):
        frame = grouped.get(row.gene_id, traced.iloc[:0])
        own = frame.loc[frame.role.eq("own_model")]
        human = own.loc[own.organism.eq("HUMAN")]
        unique = frame.drop_duplicates(["role", "organism", "model_id"])
        records.append({
            "gene_id": row.gene_id, "gene_symbol": symbols.get(row.gene_id, ""),
            "rank": row.rank, "score": row.score, "scored": row.scored,
            "evidence_occurrences": int(frame.occurrence_id.nunique()),
            "unique_model_identities": len(unique),
            "has_own_human_model": len(human) > 0,
            "has_own_mouse_model": bool((own.organism == "MOUSE").any()),
            "has_own_fish_model": bool((own.organism == "FISH").any()),
            "has_ppi_neighbour_model": bool((frame.role == "ppi_neighbour").any()),
            "has_own_human_exact_query": bool(human.exact_query_match.any()),
            "has_own_human_exact_qualified": bool((human.exact_query_match & human.source_qualified).any()),
            "has_own_human_susceptibility": bool(human.source_disease_type.eq("SUSCEPTIBILITY").any()),
            "has_current_direct_query_edge": row.gene_id in direct,
            "own_human_trace_reasons": sorted(set(human.trace_reason)),
            "has_own_qualified_embargoed_evidence": bool(
                (human.source_qualified & human.expansion_scope.eq("embargoed_disease_or_family")).any()
            ),
            "has_own_reviewable_absent_exact_support": bool(
                (human.exact_query_match & human.reviewable_absent_support).any()
            ),
            **{
                f"max_own_{organism.lower()}_model_score": (
                    float(own.loc[own.organism.eq(organism), "model_score"].max())
                    if own.loc[own.organism.eq(organism), "model_score"].notna().any() else None
                ) for organism in ("HUMAN", "MOUSE", "FISH")
            },
        })
    return pd.DataFrame(records)


def trace_summary(coverage: pd.DataFrame, traced: pd.DataFrame, audit: pd.DataFrame) -> dict[str, Any]:
    """Summarize candidate counts separately from non-independent evidence counts."""
    flags = [c for c in coverage if c.startswith("has_")]
    groups = {}
    for name, subset in (("all_candidates", coverage), ("top_100", coverage.head(100))):
        selected = traced.loc[traced.gene_id.isin(subset.gene_id)]
        own = selected.loc[selected.role.eq("own_model") & selected.organism.eq("HUMAN")]
        qualified_exact = own.loc[own.exact_query_match & own.source_qualified]
        groups[name] = {
            "candidate_count": len(subset), "scored_candidates": int(subset.scored.sum()),
            **{c: int(subset[c].sum()) for c in flags},
            "own_human_reason_gene_counts_overlapping": {
                str(reason): int(frame.gene_id.nunique()) for reason, frame in own.groupby("trace_reason")
            },
            "unique_own_human_original_disease_gene_hpo": len(
                own[["original_disease_id", "source_gene_id", "match_hpo_id"]].drop_duplicates()
            ),
            "qualified_exact_reason_gene_counts_overlapping": {
                str(reason): int(frame.gene_id.nunique()) for reason, frame in qualified_exact.groupby("trace_reason")
            },
        }
    return {
        **groups,
        "transformations": {
            "candidate_coverage": {"input_count": len(coverage), "output_count": len(coverage),
                                   "removed_count": 0, "unresolved_identifiers": int((~coverage.scored).sum())},
            "evidence_matches": {
                "input_count": len(traced), "output_count": int(traced.structural_decision.eq("parsed").sum()),
                "removed_count": int(traced.structural_decision.ne("parsed").sum()),
                "unresolved_identifiers": int(traced.trace_reason.isin({"unresolved_disease", "unresolved_hpo"}).sum()),
                "all_rejected_rows_retained": True, "audit_records": len(audit),
            },
        },
        "evidence_occurrences": int(traced.occurrence_id.nunique()),
        "duplicate_match_rows": int(traced.duplicate_of.ne("").sum()),
        "trace_reason_counts_occurrences_not_independent": {
            str(k): int(v) for k, v in traced.trace_reason.value_counts().items()
        },
        "default_graph_modified": False, "ranking_modified": False,
        "accuracy_evaluated": False, "independent_validation": False,
        "model_scores_are_additive_attribution": False,
    }


def trace_destinations(data_root: Path, output_root: Path, run_id: str, protected: list[Path]) -> tuple[Path, Path]:
    """Validate new, disjoint run roots before making any directory."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
        raise ValueError("Unsafe run ID")
    data = (data_root / "data/processed/case_evidence_trace" / run_id).resolve()
    output = (output_root / run_id).resolve()
    protected = [p.resolve() for p in protected]
    for path in (data, output):
        if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
            raise ValueError("Unsafe trace destination")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite trace run: {path}")
    if data.is_relative_to(output) or output.is_relative_to(data):
        raise ValueError("Overlapping trace destinations")
    return data, output


def run_trace(
    data_root: Path, comparison: Path, store: Path, knowledge_run_id: str,
    output_root: Path, run_id: str,
) -> Path:
    """Join frozen records only; never read held-out DG or external validation labels."""
    data_root, comparison, store = (p.resolve() for p in (data_root, comparison, store))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", knowledge_run_id):
        raise ValueError("Unsafe knowledge run ID")
    processed = data_root / "data/processed"
    knowledge = processed / "hiphive_knowledge" / knowledge_run_id
    knowledge_out = data_root / "outputs/hiphive_knowledge" / knowledge_run_id
    export = data_root / "data/interim/hiphive_knowledge" / knowledge_run_id
    protected = [data_root / name for name in (
        "data/raw", "data/interim", "data/folds", "data/graphs", "src", "scripts", "tests",
        "configs", "docs", ".git",
    )] + [comparison.parent, store, knowledge, knowledge_out]
    data, output = trace_destinations(data_root, output_root, run_id, protected)
    logger = configure_logger()
    logger.info("stage=verify_frozen_evidence")
    case_manifest = json.loads((comparison / "manifest.json").read_text(encoding="utf-8"))
    if case_manifest.get("status") != "complete" or case_manifest.get("labels_used") is not False:
        raise ValueError("Expected a completed unlabelled case comparison")
    check_hashes(comparison, case_manifest["output_sha256"])
    case = json.loads((comparison / "contract.json").read_text(encoding="utf-8"))
    report = comparison.parent / Path(case_manifest["report_directory"]).name
    report_manifest = json.loads((report / "manifest.json").read_text(encoding="utf-8"))
    if file_hash(report / "manifest.json") != case_manifest["report_manifest_sha256"]:
        raise ValueError("Changed case report manifest")
    check_hashes(report, report_manifest["output_sha256"])
    check_hashes(data_root, case["graph"]["input_sha256"])
    store_manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    check_hashes(store, {"scores.parquet": store_manifest["scores_sha256"],
                         "official_response.json": store_manifest["official_response_sha256"]})
    if store_manifest.get("labels_used") is not False or store_manifest.get("strict_discovery_allowed") is not False:
        raise ValueError("Unexpected frozen ranking protocol")
    knowledge_manifest = json.loads((knowledge_out / "manifest.json").read_text(encoding="utf-8"))
    if knowledge_manifest.get("status") != "complete":
        raise ValueError("Incomplete source audit")
    check_hashes(knowledge, knowledge_manifest["processed"])
    check_hashes(knowledge_out, knowledge_manifest["outputs"])
    old_contract = json.loads((knowledge_out / "contract.json").read_text(encoding="utf-8"))
    if old_contract.get("default_graph_modified") is not False or old_contract.get("heldout_dg_labels") != "never_read":
        raise ValueError("Unexpected source audit protocol")
    # Export-to-service identity is local operator provenance, not remote attestation.
    export_manifest = json.loads((export / "manifest.json").read_text(encoding="utf-8"))
    check_hashes(export, export_manifest["artifacts"])
    export_contract = json.loads((export / "contract.json").read_text(encoding="utf-8"))
    if (
        export_contract["official_jar"]["sha256"] != store_manifest["provenance"]["jar"]["sha256"]
        or export_contract["phenotype_package_label"] != case["effective_parameters"]["ranking"]["resource_versions"]["phenotype_database"]
    ):
        raise ValueError("Frozen knowledge resources differ from the case")
    fold = int(case["graph"]["fold"])
    folds = data_root / f"data/folds/fold_{fold}"
    inputs = {
        "response": store / "official_response.json", "store_manifest": store / "manifest.json",
        "scores": store / "scores.parquet", "comparison_manifest": comparison / "manifest.json",
        "case_contract": comparison / "contract.json", "ranking": report / "primary_ranking.parquet",
        "knowledge_manifest": knowledge_out / "manifest.json", "knowledge_contract": knowledge_out / "contract.json",
        "export_contract": export / "contract.json", "export_manifest": export / "manifest.json",
        **{name: knowledge / f"{name}.parquet" for name in (
            "gene_decisions", "phenotype_decisions", "disease_mapping", "corroborating_parent_assertions",
        )},
        "prior_projection": knowledge / f"fold_{fold}/projection_decisions.parquet",
        "edges": folds / "phenotype_gene_edges.parquet", "ic": folds / "train_hpo_ic.parquet",
        "embargo": processed / f"background_expansion/fold_{fold}/embargo.parquet",
        "hpo_nodes": processed / "hpo_nodes.parquet",
        "obsolete": data_root / "data/interim/obsolete_hpo_mapping.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        **{part: folds / f"{part}_diseases.txt" for part in ("train", "val", "test")},
        **{
            f"case_graph_input_{index}": data_root / name
            for index, name in enumerate(sorted(case["graph"]["input_sha256"]))
        },
    }
    for name, old_name in (("embargo", f"fold_{fold}_blocked"), ("obsolete", "obsolete")):
        if file_hash(inputs[name]) != old_contract["inputs"][old_name]["sha256"]:
            raise ValueError(f"Changed source audit input: {name}")
    fingerprints = {name: {"path": str(path), "sha256": file_hash(path)} for name, path in inputs.items()}
    ranking = pd.read_parquet(inputs["ranking"])
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    if set(ranking.gene_id) != candidates or set(store_manifest["gene_ids"]) != candidates:
        raise ValueError("Candidate universes differ")
    if ranking["rank"].tolist() != list(range(1, len(ranking) + 1)):
        raise ValueError("Incomplete candidate ranking")
    response = json.loads(inputs["response"].read_text(encoding="utf-8"))
    if response.get("params", {}).get("phenotypes") != case["hpo_ids"]:
        raise ValueError("Frozen response input differs from case")
    matches, audit = extract_matches(response, ranking, case["hpo_ids"])
    splits = {k: set(inputs[k].read_text(encoding="utf-8").splitlines()) for k in ("train", "val", "test")}
    logger.info("stage=join_lineage match_rows=%d candidates=%d", len(matches), len(candidates))
    tables = {k: pd.read_parquet(inputs[k]) for k in (
        "gene_decisions", "phenotype_decisions", "disease_mapping", "obsolete",
        "hpo_nodes", "edges", "ic", "embargo", "prior_projection",
    )}
    traced = trace_matches(
        matches, tables["gene_decisions"], tables["phenotype_decisions"], tables["disease_mapping"],
        tables["obsolete"], tables["hpo_nodes"], tables["edges"], tables["ic"],
        splits, tables["embargo"], tables["prior_projection"], candidates,
    )
    direct = tables["edges"].loc[
        tables["edges"].hpo_id.isin(case["hpo_ids"]) & tables["edges"].gene_id.isin(candidates)
        & tables["edges"].weight.gt(0)
    ]
    coverage = candidate_coverage(ranking, response, traced, direct)
    summary = trace_summary(coverage, traced, audit)
    parent = pd.read_parquet(inputs["corroborating_parent_assertions"])
    used_keys = {str(k) for keys in traced.corroborating_parent_keys for k in keys}
    selected_parents = parent.loc[parent.source_record_key.isin(used_keys)].copy()
    reviewable_rows = traced.loc[
        traced.role.eq("own_model") & traced.organism.eq("HUMAN")
        & traced.exact_query_match & traced.reviewable_absent_support
    ]
    reviewable_assertions = reviewable_rows.drop_duplicates(
        ["gene_id", "original_disease_id", "source_gene_id", "match_hpo_id"]
    ).reset_index(drop=True)
    summary["transformations"]["reviewable_exact_assertion_selection"] = {
        "input_count": len(traced), "output_count": len(reviewable_assertions),
        "removed_count": len(traced) - len(reviewable_assertions), "unresolved_identifiers": 0,
        "removed_reasons": {
            "not_own_qualified_permitted_absent_exact_support": len(traced) - len(reviewable_rows),
            "repeated_original_disease_gene_hpo": len(reviewable_rows) - len(reviewable_assertions),
        },
        "all_source_rows_retained_in_full_trace": True, "approval_to_import": False,
    }
    summary["transformations"]["parent_assertion_selection"] = {
        "input_count": len(parent), "output_count": len(selected_parents),
        "removed_count": len(parent) - len(selected_parents), "unresolved_identifiers": 0,
        "removed_reason": "not_referenced_by_case_match_trace",
    }
    data.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    code_root = Path(__file__).resolve().parents[2]
    write_json(output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "run_id": run_id,
        "inputs": fingerprints, "disease_id": case["disease_id"], "hpo_ids": case["hpo_ids"], "fold": fold,
        "code_sha256": {p: file_hash(code_root / p) for p in (
            "src/cardio_mechanism_system/evidence_trace.py", "scripts/trace_coronary_evidence.py",
            "scripts/verify_coronary_evidence_trace.py",
        )},
        "data_directory": str(data), "candidate_count": len(candidates),
        "top_k_detail": 100, "default_graph_modified": False, "ranking_modified": False,
        "heldout_dg_labels": "never_read", "external_validation": "never_read",
        "hierarchy_transfer": "forbidden", "unverified_assertions": "not_imported",
        "score_attribution": "model scores only; no additive or causal attribution",
        "deduplication": "exact payload repeats flagged; coverage counts genes/model identities, not independent supports",
        "scope": "Current graph uses cohort training diseases only; prior audit also permits non-embargoed outside-cohort diseases",
        "resource_identity": "same declared package and JAR; relies on frozen local export/service provenance",
    })
    for name, frame in (
        ("evidence_match_trace", traced), ("structural_audit", audit),
        ("candidate_coverage", coverage), ("top100_candidates", coverage.head(100)),
        ("top100_evidence", traced.loc[traced.gene_id.isin(coverage.head(100).gene_id)]),
        ("referenced_parent_assertions", selected_parents),
        ("reviewable_exact_assertions", reviewable_assertions),
    ):
        frame.to_parquet(data / f"{name}.parquet", index=False)
    write_json(output / "summary.json", summary)
    write_trace_report(output / "REPORT.md", coverage, traced, summary, data)
    if any(file_hash(Path(value["path"])) != value["sha256"] for value in fingerprints.values()):
        raise ValueError("Frozen input changed during tracing")
    write_json(output / "manifest.json", {
        "status": "complete", "processed_directory": str(data),
        "processed_sha256": {p.name: file_hash(p) for p in sorted(data.glob("*")) if p.is_file()},
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.glob("*")) if p.is_file()},
    })
    logger.info("stage=complete output=%s top100_reviewable_exact=%d", output,
                summary["top_100"]["has_own_reviewable_absent_exact_support"])
    return output


def write_trace_report(
    path: Path, coverage: pd.DataFrame, traced: pd.DataFrame, summary: dict[str, Any], data: Path,
) -> None:
    """Render a compact complete top100 index and the actual source identities."""
    lines = [
        "# 冠状动脉案例：HiPhive 证据到当前训练图的追踪", "",
        "这里只查证据去向，没有补边、重排、修改模型，也没有计算准确率。"
        "输入是疾病级单 HPO 研究案例，不是患者或完整表型谱。", "",
        "## 覆盖统计", "",
        "| 统计项（基因数） | 前100 | 全候选 |", "| --- | ---: | ---: |",
    ]
    labels = {
        "candidate_count": "候选总数", "scored_candidates": "官方成功映射",
        "has_own_human_model": "有自身人类疾病模型",
        "has_own_human_exact_query": "自身人类模型精确命中查询HPO",
        "has_own_human_exact_qualified": "上述精确命中且原断言合格",
        "has_own_mouse_model": "有自身小鼠模型", "has_own_fish_model": "有自身斑马鱼模型",
        "has_ppi_neighbour_model": "有PPI邻居模型（不是自身直接证据）",
        "has_current_direct_query_edge": "当前图有直接查询HPO边",
        "has_own_reviewable_absent_exact_support": "精确匹配、来源合格且扩充隔离允许，但当前无边",
        "has_own_qualified_embargoed_evidence": "有来源合格但被扩充隔离规则禁止的证据",
    }
    for key, label in labels.items():
        lines.append(f"| {label} | {summary['top_100'][key]} | {summary['all_candidates'][key]} |")
    lines += [
        "", "以上是可重叠覆盖，不相加。证据有重复展示和同模型不同遗传方式，不能当独立研究。",
        "自身合格精确命中按去向计基因（同一基因可有多个来源，仍不能相加）："
        + "；".join(
            f"{reason}={count}"
            for reason, count in summary["all_candidates"]["qualified_exact_reason_gene_counts_overlapping"].items()
        ) + "。",
        "", "## 关键基因原始来源", "",
        "| 候选 | 来源疾病 | 源基因 | 匹配HPO | 来源审查 | 当前范围 | 隔离 | 追踪结果 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    examples = traced.loc[
        traced.gene_id.isin({"338", "3949", "4629"}) & traced.role.eq("own_model")
        & traced.organism.eq("HUMAN")
    ].drop_duplicates(["gene_id", "original_disease_id", "source_gene_id", "match_hpo_id"])
    symbols = coverage.set_index("gene_id").gene_symbol.to_dict()
    for row in examples.itertuples(index=False):
        lines.append(
            f"| {symbols[row.gene_id]} | {row.original_disease_id} → {row.disease_id} | "
            f"{row.source_gene_id} | {row.match_hpo_id} | {row.source_qualified} | "
            f"{row.current_split} | {', '.join(row.embargo_reasons) or '无'} | {row.trace_reason} |"
        )
    reviewable_genes = coverage.loc[coverage.has_own_reviewable_absent_exact_support]
    lines += [
        "", "## 可进一步审查的缺边来源（没有导入）", "",
        "本次去重后有 "
        f"{summary['transformations']['reviewable_exact_assertion_selection']['output_count']} "
        "条原始疾病–基因–HPO支持，涉及以下基因：",
        "、".join(reviewable_genes.gene_symbol) + "。",
        "`reviewable_exact_assertions.parquet` 保留具体来源疾病及审查理由；"
        "它不是目标疾病的阳性标签，也不是整基因放行名单。"
        "同一基因的其他疾病来源仍可能受隔离规则禁止。",
    ]
    lines += [
        "", "## 前100名逐基因索引", "",
        "| 排名 | 基因 | HiPhive分数 | 自身人类精确匹配 | 当前直接边 | 自身人类证据去向 |",
        "| ---: | --- | ---: | --- | --- | --- |",
    ]
    for row in coverage.head(100).itertuples(index=False):
        lines.append(
            f"| {row.rank} | {row.gene_symbol} ({row.gene_id}) | {row.score:.6f} | "
            f"{row.has_own_human_exact_query} | {row.has_current_direct_query_edge} | "
            f"{', '.join(row.own_human_trace_reasons) or '没有自身人类模型'} |"
        )
    lines += [
        "", "## 怎么解释、接下来怎么做", "",
        "- `outside_current_training_cohort`：来源疾病不在当前451病种训练范围；"
        "不是清洗误删。若扩充需单独新建背景图实验，沿用疾病/家族隔离。",
        "- `heldout_disease_or_family`：不应直接补回；原断言和隔离原因分别保留。",
        "- `unqualified_source_assertion`：逐列查看gene/phenotype decisions、原始父断言；"
        "聚合库列出不等于已确认阳性。TYPE非D（如易感/修饰模型）不能直接升级。",
        "- `present_same_source`/`present_other_source`：已存在，不重复补边。"
        "匹配的可能是语义相近HPO，而非查询HPO本身。",
        "- `permitted_training_assertion_missing_edge`：需核查同疾病的候选、IC、原训练输入；"
        "是待核查项，不自动判定程序错误。",
        "- 小鼠、鱼及PPI来源分别保留；PPI模型的源基因不是候选本身时，"
        "不得把邻居疾病关系转成候选的直接关系。",
        "", "模型分数不是最终分数的可加贡献；不能据此给人类/动物/PPI分配贡献百分比。"
        "单案例不能证明哪类扩充能提升MRR或机制有效性。"
        "本轮不按结果批准待审表型，不把来源疾病表型转成目标病标签。",
        "", f"完整Parquet（含原始JSON字段定位、父断言行号、重复标记和排除原因）：`{data}`。",
        "迁移复现使用新的数据根目录和run ID；原contract中的绝对路径只是运行记录。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
