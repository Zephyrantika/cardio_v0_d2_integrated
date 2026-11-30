"""Independently verify frozen trace coverage, joins and exclusion conservation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import re
from typing import Any

import pandas as pd


def _verify_raw_lineage(response: dict[str, Any], trace: pd.DataFrame) -> None:
    """Check every raw occurrence independently, including repeated model payloads."""
    observed = {}
    for row in trace.itertuples(index=False):
        key = (row.occurrence_id, row.match_ordinal)
        if key in observed:
            raise ValueError("Duplicate raw occurrence locator")
        observed[key] = row
    expected_keys = set()
    seen = {}
    for result_index, result in enumerate(response["results"]):
        gene = str(result["geneId"])
        if gene == "-1":
            gene = result["geneSymbol"][5:]
        for field in ("phenotypeEvidence", "diseaseMatches", "ppiEvidence"):
            items = result.get(field)
            if not isinstance(items, list):
                continue  # The separate structural audit retains the invalid list.
            for ordinal, item in enumerate(items):
                occurrence = f"{result_index}/{field}/{ordinal}"
                raw = json.dumps(item, sort_keys=True, ensure_ascii=False)
                signature = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                role = "ppi_neighbour" if field == "ppiEvidence" else "own_model"
                duplicate = seen.setdefault((gene, role, signature), occurrence)
                duplicate = "" if duplicate == occurrence else duplicate
                model = item.get("model", {}) if isinstance(item, dict) else {}
                model = model if isinstance(model, dict) else {}
                disease = model.get("disease", {})
                disease = disease if isinstance(disease, dict) else {}
                organism = str(model.get("organism", ""))
                source_gene = str(disease.get("associatedGeneId", "") if organism == "HUMAN"
                                  else model.get("entrezGeneId", ""))
                raw_matches = item.get("bestPhenotypeMatches") if isinstance(item, dict) else None
                matches = raw_matches if isinstance(raw_matches, list) and raw_matches else [{}]
                try:
                    score = float(item.get("score"))
                    finite_score = math.isfinite(score)
                except (TypeError, ValueError, AttributeError):
                    score, finite_score = None, False
                malformed_model = (
                    not model.get("modelId") or organism not in {"HUMAN", "MOUSE", "FISH"}
                    or not re.fullmatch(r"[1-9]\d*", source_gene)
                    or (role == "own_model" and source_gene != gene)
                    or not isinstance(raw_matches, list) or not raw_matches or not finite_score
                )
                for match_ordinal, match in enumerate(matches):
                    key = (occurrence, match_ordinal)
                    expected_keys.add(key)
                    if key not in observed:
                        raise ValueError("Raw evidence occurrence missing")
                    row = observed[key]
                    match = match if isinstance(match, dict) else {}
                    original_disease = str(disease.get("diseaseId", "")).strip().upper()
                    if original_disease.startswith("ORPHANET:"):
                        original_disease = "ORPHA:" + original_disease[9:]
                    expected = {
                        "gene_id": gene, "field": field, "evidence_ordinal": ordinal,
                        "role": role, "organism": organism, "source_gene_id": source_gene,
                        "model_id": str(model.get("modelId", "")),
                        "original_disease_id": original_disease,
                        "source_disease_type": str(disease.get("diseaseType", "")),
                        "evidence_sha256": signature, "duplicate_of": duplicate,
                    }
                    for name, raw_name in (("query_hpo_id", "query"), ("original_match_id", "match"),
                                           ("lcs_id", "lcs")):
                        term = match.get(raw_name, {})
                        expected[name] = str(term.get("id", "")) if isinstance(term, dict) else ""
                    invalid = (
                        malformed_model or expected["query_hpo_id"] not in response["params"]["phenotypes"]
                        or not expected["original_match_id"]
                    )
                    expected["structural_decision"] = "malformed" if invalid else "parsed"
                    if any(getattr(row, name) != value for name, value in expected.items()):
                        raise ValueError("Raw evidence identity differs")
                    if (finite_score and row.model_score != score) or (
                        not finite_score and pd.notna(row.model_score)
                    ):
                        raise ValueError("Raw model score differs")
    if set(observed) != expected_keys:
        raise ValueError("Unexpected raw evidence occurrence")


def _verify_coverage(
    coverage: pd.DataFrame, trace: pd.DataFrame, response: dict[str, Any], direct: set[str],
) -> None:
    """Rebuild gene flags from evidence rather than trusting stored flag columns."""
    own = trace.role.eq("own_model")
    human = own & trace.organism.eq("HUMAN")
    masks = {
        "has_own_human_model": human,
        "has_own_mouse_model": own & trace.organism.eq("MOUSE"),
        "has_own_fish_model": own & trace.organism.eq("FISH"),
        "has_ppi_neighbour_model": trace.role.eq("ppi_neighbour"),
        "has_own_human_exact_query": human & trace.exact_query_match,
        "has_own_human_exact_qualified": human & trace.exact_query_match & trace.source_qualified,
        "has_own_human_susceptibility": human & trace.source_disease_type.eq("SUSCEPTIBILITY"),
        "has_own_qualified_embargoed_evidence": (
            human & trace.source_qualified & trace.expansion_scope.eq("embargoed_disease_or_family")
        ),
        "has_own_reviewable_absent_exact_support": (
            human & trace.exact_query_match & trace.reviewable_absent_support
        ),
    }
    for flag, mask in masks.items():
        expected = coverage.gene_id.isin(set(trace.loc[mask, "gene_id"]))
        if not coverage[flag].equals(expected):
            raise ValueError(f"Derived coverage flag differs: {flag}")
    if not coverage.has_current_direct_query_edge.equals(coverage.gene_id.isin(direct)):
        raise ValueError("Direct query edge coverage differs")
    symbols = {
        str(r["geneId"]) if str(r["geneId"]) != "-1" else r["geneSymbol"][5:]: r["geneSymbol"]
        for r in response["results"]
    }
    if not coverage.gene_symbol.equals(coverage.gene_id.map(symbols)):
        raise ValueError("Candidate symbol differs from raw response")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(output: Path) -> dict[str, Any]:
    """Recompute candidate coverage and actual edge/source membership, no labels."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Incomplete tracing")
    data = Path(manifest["processed_directory"])
    for folder, hashes in ((output, manifest["output_sha256"]), (data, manifest["processed_sha256"])):
        for name, expected in hashes.items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()) or _hash(path) != expected:
                raise ValueError(f"Changed artifact: {name}")
    contract = json.loads((output / "contract.json").read_text(encoding="utf-8"))
    for item in contract["inputs"].values():
        if _hash(Path(item["path"])) != item["sha256"]:
            raise ValueError("Changed trace input")
    trace = pd.read_parquet(data / "evidence_match_trace.parquet")
    coverage = pd.read_parquet(data / "candidate_coverage.parquet")
    inputs = {k: Path(v["path"]) for k, v in contract["inputs"].items()}
    response = json.loads(inputs["response"].read_text(encoding="utf-8"))
    _verify_raw_lineage(response, trace)
    ranking = pd.read_parquet(inputs["ranking"])
    if not coverage[["gene_id", "rank", "score", "scored"]].equals(ranking[["gene_id", "rank", "score", "scored"]]):
        raise ValueError("Ranking or candidate completeness changed")
    if not pd.read_parquet(data / "top100_candidates.parquet").equals(coverage.head(100)):
        raise ValueError("Top100 selection differs")
    top_trace = trace.loc[trace.gene_id.isin(coverage.head(100).gene_id)].reset_index(drop=True)
    if not pd.read_parquet(data / "top100_evidence.parquet").equals(top_trace):
        raise ValueError("Top100 lineage incomplete")
    reviewable = trace.loc[
        trace.role.eq("own_model") & trace.organism.eq("HUMAN")
        & trace.exact_query_match & trace.reviewable_absent_support
    ].drop_duplicates(["gene_id", "original_disease_id", "source_gene_id", "match_hpo_id"]).reset_index(drop=True)
    if not pd.read_parquet(data / "reviewable_exact_assertions.parquet").equals(reviewable):
        raise ValueError("Reviewable assertion selection differs")
    edges = pd.read_parquet(inputs["edges"])
    hpos = set(pd.read_parquet(inputs["hpo_nodes"]).hpo_id)
    candidates = set(coverage.gene_id)
    lookup = {
        (r.hpo_id, str(r.gene_id)): set(r.contributing_disease_ids)
        for r in edges.itertuples(index=False)
        if r.hpo_id in hpos and str(r.gene_id) in candidates and r.weight > 0
    }
    splits = {k: set(inputs[k].read_text(encoding="utf-8").splitlines()) for k in ("train", "val", "test")}
    train = splits["train"]
    if any(splits[a] & splits[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Overlapping disease splits")
    if any(not v <= train for v in lookup.values()):
        raise ValueError("Non-training contributors")
    gene_rows = pd.read_parquet(inputs["gene_decisions"])
    phenotype_rows = pd.read_parquet(inputs["phenotype_decisions"])
    qualified_g = set(gene_rows.loc[gene_rows.decision.eq("eligible"), ["original_disease_id", "gene_id"]]
                      .itertuples(index=False, name=None))
    qualified_p = set(phenotype_rows.loc[phenotype_rows.decision.eq("eligible"), ["original_disease_id", "hpo_id"]]
                      .itertuples(index=False, name=None))
    mapping = pd.read_parquet(inputs["disease_mapping"]).set_index("original_disease_id").disease_id.to_dict()
    obsolete = pd.read_parquet(inputs["obsolete"]).set_index("original_hpo_id").replacement_hpo_id.to_dict()
    blocked = pd.read_parquet(inputs["embargo"]).set_index("disease_id").exclusion_reasons.to_dict()
    ic = pd.read_parquet(inputs["ic"]).set_index("hpo_id").ic.to_dict()
    for row in trace.itertuples(index=False):
        disease = mapping.get(row.original_disease_id)
        disease = str(disease) if pd.notna(disease) else ""
        hpo = obsolete.get(row.original_match_id, row.original_match_id)
        current_split = next((k for k, values in splits.items() if disease in values),
                             "outside_cohort" if disease else "unresolved")
        embargo = list(blocked.get(disease, []))
        scope = ("unresolved" if not disease else "embargoed_disease_or_family" if embargo else
                 "benchmark_not_training" if current_split in {"val", "test"} else "permitted")
        information = float(ic.get(hpo, 0.))
        information = information if math.isfinite(information) else 0.
        if (
            row.disease_id != disease or row.match_hpo_id != hpo
            or row.current_split != current_split or row.expansion_scope != scope
            or set(row.embargo_reasons) != set(embargo)
            or row.current_training_ic != information
            or row.exact_query_match != (hpo in hpos and hpo == row.query_hpo_id)
        ):
            raise ValueError("Identifier, split, IC or embargo derivation differs")
        contributors = lookup.get((hpo, row.source_gene_id), set())
        qualified = (
            row.organism == "HUMAN"
            and (row.original_disease_id, row.source_gene_id) in qualified_g
            and (row.original_disease_id, row.match_hpo_id) in qualified_p
        )
        if (
            row.source_edge_present != bool(contributors)
            or set(row.source_edge_contributors) != contributors
            or row.source_disease_contributes != (row.disease_id in contributors)
            or row.source_qualified != qualified
        ):
            raise ValueError("Evidence joins or edge membership differ")
        if row.role == "own_model" and row.structural_decision == "parsed" and row.gene_id != row.source_gene_id:
            raise ValueError("Neighbour evidence mislabelled as direct")
        reviewable = (
            row.structural_decision == "parsed" and qualified and scope == "permitted"
            and hpo in hpos and row.source_gene_id in candidates and information > 0 and not contributors
        )
        if row.reviewable_absent_support != reviewable:
            raise ValueError("Reviewable evidence gate differs")
        expected_reason = (
            "malformed_evidence" if row.structural_decision != "parsed" else
            "cross_species_not_direct_hpo_edge" if row.organism != "HUMAN" else
            "unresolved_disease" if not disease else
            "unresolved_hpo" if hpo not in hpos else
            "unqualified_source_assertion" if not qualified else
            "heldout_disease_or_family" if scope != "permitted" else
            "source_gene_outside_candidates" if row.source_gene_id not in candidates else
            ("present_same_source" if disease in contributors else "present_other_source") if contributors else
            "outside_current_training_cohort" if current_split == "outside_cohort" else
            "nonpositive_or_missing_current_ic" if information <= 0 else
            "permitted_training_assertion_missing_edge"
        )
        if row.trace_reason != expected_reason:
            raise ValueError("Trace reason derivation differs")
    direct = set(edges.loc[
        edges.hpo_id.isin(contract["hpo_ids"]) & edges.weight.gt(0), "gene_id"
    ].astype(str))
    _verify_coverage(coverage, trace, response, direct)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    flags = [c for c in coverage if c.startswith("has_")]
    for name, subset in (("all_candidates", coverage), ("top_100", coverage.head(100))):
        if summary[name]["candidate_count"] != len(subset):
            raise ValueError("Candidate count differs")
        for flag in flags:
            if summary[name][flag] != int(subset[flag].sum()):
                raise ValueError("Coverage flag count differs")
        selected = trace.loc[trace.gene_id.isin(subset.gene_id)]
        own_human = selected.loc[selected.role.eq("own_model") & selected.organism.eq("HUMAN")]
        exact = own_human.loc[own_human.exact_query_match & own_human.source_qualified]
        for key, frame in (
            ("own_human_reason_gene_counts_overlapping", own_human),
            ("qualified_exact_reason_gene_counts_overlapping", exact),
        ):
            counts = {str(reason): int(group.gene_id.nunique()) for reason, group in frame.groupby("trace_reason")}
            if summary[name][key] != counts:
                raise ValueError("Reason gene count differs")
    for counts in summary["transformations"].values():
        if counts["input_count"] != counts["output_count"] + counts["removed_count"]:
            raise ValueError("Unaccounted transformation records")
    if summary["ranking_modified"] or summary["default_graph_modified"] or summary["accuracy_evaluated"]:
        raise ValueError("Out-of-scope ranking/graph/accuracy change")
    return {
        "status": "passed", "candidate_checks": len(coverage), "match_join_checks": len(trace),
        "ranking_unchanged": True, "default_graph_unchanged": True,
        "raw_lineage_verified": True, "coverage_flags_recomputed": True,
        "split_and_embargo_recomputed": True,
        "independent_biological_validation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.trace_dir)
    destination = args.trace_dir / "independent_verification.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info("trace_verification=%s", result)


if __name__ == "__main__":
    main()
