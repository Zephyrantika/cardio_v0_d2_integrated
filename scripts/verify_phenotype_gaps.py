"""Independently verify gap diagnosis and frozen-fold recovery proposals using sets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pronto

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import _mondo_mapping, source_fingerprint
from phenotype_network_v0.data.phenotype_gaps import validate_source_artifacts
from phenotype_network_v0.logging_utils import configure_logging


def verify(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Recount with Python sets; do not call gap diagnosis or audit_fold."""
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Unsafe run ID")
    settings = config["phenotype_gap_audit"]
    source = str(settings["source_run_id"])
    if Path(source).name != source or source in {".", ".."}:
        raise ValueError("Unsafe source run ID")
    gene_settings = config["gene_validity_audit"]
    data, output = Path(settings["processed_dir"]) / run_id, Path(settings["outputs_dir"]) / run_id
    parent_data = Path(gene_settings["processed_dir"]) / source
    parent_output = Path(gene_settings["outputs_dir"]) / source
    root = Path(config["project_root"])
    parent_contract = validate_source_artifacts(parent_data, parent_output, root)
    contract = json.loads((output / "contract.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Gap audit incomplete")
    verified = 0
    for label, folder in (("processed", data), ("outputs", output)):
        for relative, identity in manifest[label].items():
            if identity != source_fingerprint(folder / relative.replace("\\", "/")):
                raise ValueError(f"Artifact changed: {relative}")
            verified += 1
    for relative, identity in contract["code"].items():
        if identity != source_fingerprint(root / relative.replace("\\", "/")):
            raise ValueError(f"Code changed: {relative}")
    inputs = {
        "mondo": Path(config["mondo"]["ontology_file"]),
        "hpoa": Path(config["hpo"]["annotation_file"]),
        "source_genes": Path(config["background_expansion"]["data_dir"]) / "source_genes.parquet",
        "source_phenotypes": Path(config["background_expansion"]["data_dir"]) / "source_phenotypes.parquet",
        "base_genes_train_only": Path(config["paths"]["processed"]) / "cardiovascular_disease_genes.parquet",
        "assignments": Path(config["paths"]["folds"]) / "disease_fold_assignments.parquet",
        "candidates": Path(config["paths"]["folds"]) / "candidate_gene_universe.parquet",
        "source_contract": parent_output / "contract.json",
        "source_manifest": parent_output / "manifest.json",
        "source_summary": parent_output / "summary.json",
    }
    for name in (
        "global_increment", "assertion_decisions", "raw_parent_assertion_audit",
        "phenotype_parent_decisions", "benchmark_phenotype_parent_decisions",
    ):
        inputs[name] = parent_data / f"{name}.parquet"
    background = Path(config["background_expansion"]["data_dir"])
    folds = Path(config["paths"]["folds"])
    for fold in range(int(config["number_of_folds"])):
        for label, relative in (
            ("embargo", "embargo.parquet"), ("ic", "train_hpo_ic.parquet"),
            ("edges", "expanded/phenotype_gene_edges.parquet"),
            ("allowed", "expanded/allowed_diseases.parquet"),
        ):
            inputs[f"fold_{fold}_{label}"] = background / f"fold_{fold}/{relative}"
        for label in ("train", "val", "test"):
            inputs[f"fold_{fold}_{label}"] = folds / f"fold_{fold}/{label}_diseases.txt"
    if contract["inputs"] != {name: source_fingerprint(path) for name, path in inputs.items()}:
        raise ValueError("Frozen inputs changed since gap audit")
    for name in set(parent_contract["inputs"]) & set(inputs):
        if parent_contract["inputs"][name] != source_fingerprint(inputs[name]):
            raise ValueError(f"Parent input changed: {name}")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    global_pairs = pd.read_parquet(inputs["global_increment"])
    expected_gaps = set(zip(
        global_pairs.loc[~global_pairs.existing_pair & ~global_pairs.has_qualified_positive_hpo].disease_id,
        global_pairs.loc[~global_pairs.existing_pair & ~global_pairs.has_qualified_positive_hpo].gene_id,
    ))
    gap = pd.read_parquet(data / "gap_pair_audit.parquet")
    if len(gap) != len(expected_gaps) or set(zip(gap.disease_id, gap.gene_id)) != expected_gaps:
        raise ValueError("Gap pair universe mismatch")
    parents = pd.read_parquet(inputs["raw_parent_assertion_audit"])
    ontology = pronto.Ontology(inputs["mondo"], encoding="utf-8")
    mapping = _mondo_mapping(set(parents.original_disease_id), ontology)
    lookup = mapping.set_index("original_disease_id").disease_id.to_dict()
    statuses: dict[tuple[str, str], set[str]] = {}
    for row in parents.itertuples():
        statuses.setdefault((row.original_disease_id, row.hpo_id), set()).add(row.assertion_status)
    raw = pd.read_parquet(data / "raw_identity_decisions.parquet")
    if len(raw) != len(parents) or raw.duplicated(["source_table", "source_row"]).any():
        raise ValueError("Raw parent accounting mismatch")
    eligible_keys = set()
    eligible_diseases: set[str] = set()
    for row in parents.itertuples():
        disease = lookup.get(row.original_disease_id)
        if pd.notna(disease) and statuses[(row.original_disease_id, row.hpo_id)] == {"positive_phenotype"}:
            if row.frequency_weight > 0:
                eligible_keys.add((row.source_table, row.source_row))
                eligible_diseases.add(str(disease))
    admitted = raw.loc[raw.recovery_decision.eq("eligible_same_identity")]
    if set(zip(admitted.source_table, admitted.source_row)) != eligible_keys:
        raise ValueError("Original-identity positive gate mismatch")
    current = pd.read_parquet(inputs["phenotype_parent_decisions"])
    current = current.loc[
        current.evidence_decision.eq("eligible_positive_parent") & current.frequency_weight.gt(0)
    ]
    current_keys = set(zip(current.original_disease_id, current.hpo_id))
    targets = {d for d, _ in expected_gaps}
    expected_recovery = {
        (row.source_table, row.source_row, str(lookup[row.original_disease_id]), row.hpo_id)
        for row in parents.itertuples()
        if (row.source_table, row.source_row) in eligible_keys
        and lookup[row.original_disease_id] in targets
        and (row.original_disease_id, row.hpo_id) not in current_keys
    }
    recovery = pd.read_parquet(data / "same_identity_recovery_proposals.parquet")
    if set(zip(recovery.source_table, recovery.source_row, recovery.disease_id, recovery.hpo_id)) != expected_recovery:
        raise ValueError("Reliable recovery set mismatch")
    hierarchy = pd.read_parquet(data / "hierarchy_diagnostic_links.parquet")
    expected_links = set()
    for disease in targets:
        for relation, terms in (
            ("descendant", ontology[disease].subclasses(with_self=False)),
            ("ancestor", ontology[disease].superclasses(with_self=False)),
        ):
            expected_links.update(
                (disease, term.id, relation) for term in terms if term.id in eligible_diseases
            )
    if set(zip(hierarchy.disease_id, hierarchy.related_disease_id, hierarchy.relationship)) != expected_links:
        raise ValueError("Hierarchy diagnosis mismatch")
    if hierarchy.transfer_permitted.any() or gap.hierarchy_transfer_permitted.any():
        raise ValueError("Hierarchy annotation transfer was admitted")
    diseases = pd.read_parquet(data / "gap_disease_audit.parquet")
    raw_canonical_ids = {str(d) for d in lookup.values() if pd.notna(d)}
    recovery_diseases = {d for _, _, d, _ in expected_recovery}
    ambiguous = {
        disease for row in mapping.itertuples()
        if row.reason == "ambiguous_mondo_mapping" for disease in row.mapping_candidates
    }
    expected_reasons = {}
    for disease in targets:
        expected_reasons[disease] = (
            "recoverable_same_identity_omission" if disease in recovery_diseases else
            "same_identity_records_rejected_by_parent_gate" if disease in raw_canonical_ids else
            "ambiguous_identity_requires_curation" if disease in ambiguous else
            "broader_category_than_available_profiles" if any(
                d == disease and r == "descendant" for d, _, r in expected_links
            ) else
            "only_ancestor_profiles_available" if any(
                d == disease and r == "ancestor" for d, _, r in expected_links
            ) else "no_same_or_lineage_profile_in_frozen_source"
        )
    if dict(zip(diseases.disease_id, diseases.primary_reason)) != expected_reasons:
        raise ValueError("Disease diagnosis mismatch")
    if gap.primary_reason.tolist() != gap.disease_id.map(expected_reasons).tolist():
        raise ValueError("Pair diagnosis mismatch")
    if summary["pair_reason_counts"] != dict(Counter(expected_reasons[d] for d, _ in expected_gaps)):
        raise ValueError("Pair reason counts mismatch")
    benchmark = set(pd.read_parquet(inputs["assignments"]).disease_id)
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    source_genes = pd.read_parquet(inputs["source_genes"])
    base_genes = pd.read_parquet(inputs["base_genes_train_only"])
    base_p = pd.read_parquet(inputs["benchmark_phenotype_parent_decisions"])
    results = []
    for fold in range(int(config["number_of_folds"])):
        train = set(inputs[f"fold_{fold}_train"].read_text(encoding="utf-8").split())
        blocked = set(pd.read_parquet(inputs[f"fold_{fold}_embargo"]).disease_id)
        train -= blocked
        allowed = set(pd.read_parquet(inputs[f"fold_{fold}_allowed"]).disease_id)
        old_pairs = (
            set(zip(base_genes.loc[base_genes.disease_id.isin(train)].disease_id,
                    base_genes.loc[base_genes.disease_id.isin(train)].gene_id))
            | set(zip(source_genes.loc[source_genes.disease_id.isin(allowed - benchmark)].disease_id,
                      source_genes.loc[source_genes.disease_id.isin(allowed - benchmark)].gene_id))
        )
        folder = data / f"fold_{fold}"
        expected_decisions = {
            (d, g): (
                "embargoed_disease" if d in blocked else
                "benchmark_not_training" if d in benchmark - train else
                "no_reliable_same_identity_recovery" if d not in recovery_diseases else
                "outside_fixed_candidates" if g not in candidates else "permitted"
            ) for d, g in expected_gaps
        }
        decisions = pd.read_parquet(folder / "gap_pair_decisions.parquet")
        if dict(zip(zip(decisions.disease_id, decisions.gene_id), decisions.decision)) != expected_decisions:
            raise ValueError(f"Fold recovery decisions mismatch: {fold}")
        permitted = {p for p, decision in expected_decisions.items() if decision == "permitted"}
        ic = pd.read_parquet(inputs[f"fold_{fold}_ic"]).set_index("hpo_id").ic.to_dict()
        old_edges = pd.read_parquet(inputs[f"fold_{fold}_edges"])
        old_edges = old_edges.loc[old_edges.weight.gt(0)]
        edge_set = set(zip(old_edges.gene_id, old_edges.hpo_id))
        projected = {
            (d, g, h) for _, _, d, h in expected_recovery for pdisease, g in permitted
            if d == pdisease and (d, g) not in old_pairs and ic.get(h, 0) > 0
        }
        rows = pd.read_parquet(folder / "recovery_projection_decisions.parquet")
        selected = rows.loc[rows.decision.eq("permitted") & ~rows.existing_disease_gene_pair]
        if set(zip(selected.disease_id, selected.gene_id, selected.hpo_id)) != projected:
            raise ValueError("Recovered projection mismatch")
        new_edges = {(g, h) for _, g, h in projected} - edge_set
        valid_base = base_p.loc[
            base_p.evidence_decision.eq("eligible_positive_parent")
            & base_p.frequency_weight.gt(0) & base_p.disease_id.isin(train)
        ]
        allowed_profile_ids = set(valid_base.disease_id) | (set(current.disease_id) - benchmark)
        expected_support = {
            (d, g, subtype) for d, g in expected_gaps
            for parent_id, subtype, relation in expected_links
            if d == parent_id and relation == "descendant"
            and d not in blocked | (benchmark - train) and g in candidates
            and subtype in allowed_profile_ids and subtype not in blocked | (benchmark - train)
            and (subtype, g) in old_pairs
        }
        support = pd.read_parquet(folder / "existing_subtype_support.parquet")
        if set(zip(support.disease_id, support.gene_id, support.related_disease_id)) != expected_support:
            raise ValueError("Existing subtype support recount mismatch")
        if support.transfer_permitted.any():
            raise ValueError("Subtype diagnostic became a training annotation")
        recount = {
            "new_positive_hpo_gene_pairs": len(new_edges),
            "newly_annotated_candidates": len({g for g, _ in new_edges} - set(old_edges.gene_id)),
            "new_source_disease_gene_hpo_triples": len(projected),
            "gap_pairs_with_existing_same_gene_subtype_support": len({(d, g) for d, g, _ in expected_support}),
            "existing_same_gene_subtype_links": len(expected_support),
        }
        expected = summary["folds"][fold]
        if any(expected[name] != value for name, value in recount.items()):
            raise ValueError("Fold summary recount mismatch")
        results.append({"fold": fold, **recount, "forbidden_recovered_triples": 0})
    if summary["gap_pairs"] != len(expected_gaps) or summary["recoverable_source_records"] != len(expected_recovery):
        raise ValueError("Global summary recount mismatch")
    return {
        "status": "passed", "artifacts_verified": verified,
        "gap_pairs_verified": len(expected_gaps), "disease_diagnoses_verified": len(targets),
        "raw_parent_records_verified": len(parents), "recovery_records_verified": len(expected_recovery),
        "hierarchy_links_verified": len(expected_links), "folds": results,
        "method": "independent set reconstruction; no audit_missing_phenotypes or audit_fold reuse",
        "ranking_improvement_tested": False,
    }


def main() -> None:
    """Write an exclusive verification record outside the frozen run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phenotype_gap_audit.yaml"))
    parser.add_argument("--run-id", default="clingen_gaps_20261020")
    args = parser.parse_args()
    logger = configure_logging()
    config = load_config(args.config)
    result = verify(config, args.run_id)
    path = Path(config["phenotype_gap_audit"]["outputs_dir"]) / f"{args.run_id}_verification.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    logger.info("Independent phenotype-gap verification=%s pairs=%d", result["status"], result["gap_pairs_verified"])


if __name__ == "__main__":
    main()
