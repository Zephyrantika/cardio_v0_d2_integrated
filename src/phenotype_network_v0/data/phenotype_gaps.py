"""Frozen-source diagnosis of missing disease phenotypes, without hierarchy transfer."""

from __future__ import annotations

import json
import logging
import platform
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pronto

from phenotype_network_v0.data.background_expansion import (
    _mondo_mapping,
    build_disease_embargo,
    source_fingerprint,
)
from phenotype_network_v0.data.gene_validity import audit_fold

PAIR = ["disease_id", "gene_id"]
HIERARCHY_COLUMNS = [
    "disease_id", "related_disease_id", "relationship", "related_disease_name",
    "qualified_source_records", "original_disease_ids", "transfer_permitted",
]


@dataclass(frozen=True)
class GapAudit:
    """Row-level decisions and derived, explicitly non-ranking summary."""

    tables: dict[str, pd.DataFrame]
    summary: dict[str, Any]


def qualify_raw_identities(
    parents: pd.DataFrame, mapping: pd.DataFrame,
) -> pd.DataFrame:
    """Require positive, conflict-free parents at the original disease/HPO identity."""
    if mapping.original_disease_id.duplicated().any():
        raise ValueError("Duplicate disease mapping identity")
    if parents.duplicated(["source_table", "source_row"]).any():
        raise ValueError("Duplicate raw source row identity")
    rows = parents.merge(mapping, on="original_disease_id", how="left", validate="m:1")
    keys = ["original_disease_id", "hpo_id"]
    group_keys = [rows[name] for name in keys]
    rows["parent_positive"] = rows.assertion_status.eq("positive_phenotype").groupby(
        group_keys, dropna=False,
    ).transform("any")
    rows["parent_negative"] = rows.assertion_status.isin({
        "negative_phenotype", "zero_frequency",
    }).groupby(group_keys, dropna=False).transform("any")
    rows["parent_unresolved"] = (~rows.assertion_status.isin({
        "positive_phenotype", "negative_phenotype", "zero_frequency",
    })).groupby(group_keys, dropna=False).transform("any")
    rows["recovery_decision"] = np.select(
        [
            rows.disease_id.isna(),
            rows.parent_positive & rows.parent_negative,
            rows.parent_negative,
            rows.parent_unresolved,
            ~rows.parent_positive | rows.assertion_status.ne("positive_phenotype")
            | ~rows.frequency_weight.gt(0),
        ],
        [
            "unresolved_disease_identity", "conflicting_original_parent_assertions",
            "negative_or_zero_original_parent", "unresolved_original_parent",
            "no_positive_original_parent",
        ],
        default="eligible_same_identity",
    )
    return rows


def audit_missing_phenotypes(
    global_pairs: pd.DataFrame, parents: pd.DataFrame, existing_parents: pd.DataFrame,
    assertions: pd.DataFrame, ontology: pronto.Ontology,
) -> GapAudit:
    """Diagnose every new DG gap; only same-identity positive rows may be proposed."""
    if global_pairs.duplicated(PAIR).any():
        raise ValueError("Duplicate canonical disease-gene pair")
    gaps = global_pairs.loc[
        ~global_pairs.existing_pair & ~global_pairs.has_qualified_positive_hpo
    ].copy()
    targets = set(gaps.disease_id)
    mapping = _mondo_mapping(set(parents.original_disease_id), ontology)
    raw = qualify_raw_identities(parents, mapping)
    eligible = raw.loc[raw.recovery_decision.eq("eligible_same_identity")].copy()
    current = existing_parents.loc[
        existing_parents.evidence_decision.eq("eligible_positive_parent")
        & existing_parents.frequency_weight.gt(0)
    ]
    if targets & set(current.disease_id):
        raise ValueError("Gap flags disagree with existing qualified phenotype records")
    recovery = eligible.loc[eligible.disease_id.isin(targets)].copy()
    # Retain original source identity: a positive in an alias cannot erase another
    # alias's NOT. No parent/child, shared gene, name similarity, or consider links.
    existing_keys = set(zip(current.original_disease_id, current.hpo_id))
    recovery["already_in_qualified_source"] = [
        key in existing_keys for key in zip(recovery.original_disease_id, recovery.hpo_id)
    ]
    recovery = recovery.loc[~recovery.already_in_qualified_source].copy()
    recovery["recovery_basis"] = "frozen_unique_identity_and_positive_original_parent"
    profiles = {
        str(disease): group for disease, group in eligible.groupby("disease_id", sort=True)
    }
    raw_counts = raw.groupby("disease_id").size().to_dict()
    ambiguous_rows = []
    for row in mapping.itertuples():
        if row.reason != "ambiguous_mondo_mapping":
            continue
        for target in sorted(set(row.mapping_candidates) & targets):
            ambiguous_rows.append({
                "disease_id": target, "original_disease_id": row.original_disease_id,
                "mapping_candidates": list(row.mapping_candidates),
                "decision": "ambiguous_not_equivalent",
            })
    ambiguous = pd.DataFrame(ambiguous_rows, columns=[
        "disease_id", "original_disease_id", "mapping_candidates", "decision",
    ])
    hierarchy, diseases = [], []
    for disease in sorted(targets):
        term = ontology[disease]
        descendants = {t.id for t in term.subclasses(with_self=False)} & profiles.keys()
        ancestors = {t.id for t in term.superclasses(with_self=False)} & profiles.keys()
        for relation, relatives in (("descendant", descendants), ("ancestor", ancestors)):
            for related in sorted(relatives):
                profile = profiles[related]
                hierarchy.append({
                    "disease_id": disease, "related_disease_id": related,
                    "relationship": relation, "related_disease_name": ontology[related].name,
                    "qualified_source_records": len(profile),
                    "original_disease_ids": sorted(set(profile.original_disease_id)),
                    "transfer_permitted": False,
                })
        recovered = recovery.loc[recovery.disease_id.eq(disease)]
        ambiguous_ids = sorted(set(ambiguous.loc[
            ambiguous.disease_id.eq(disease), "original_disease_id",
        ]))
        reason = (
            "recoverable_same_identity_omission" if not recovered.empty else
            "same_identity_records_rejected_by_parent_gate" if raw_counts.get(disease, 0) else
            "ambiguous_identity_requires_curation" if ambiguous_ids else
            "broader_category_than_available_profiles" if descendants else
            "only_ancestor_profiles_available" if ancestors else
            "no_same_or_lineage_profile_in_frozen_source"
        )
        diseases.append({
            "disease_id": disease, "disease_name": term.name,
            "ontology_subsets": sorted(term.subsets),
            "primary_reason": reason, "raw_same_identity_records": int(raw_counts.get(disease, 0)),
            "qualified_same_identity_records": len(profiles.get(disease, [])),
            "recoverable_source_records": len(recovered),
            "recoverable_hpo_terms": int(recovered.hpo_id.nunique()),
            "descendant_profile_diseases": len(descendants),
            "ancestor_profile_diseases": len(ancestors),
            "ambiguous_original_ids": ambiguous_ids,
            "hierarchy_transfer_permitted": False,
        })
    disease_columns = [
        "disease_id", "disease_name", "ontology_subsets", "primary_reason",
        "raw_same_identity_records", "qualified_same_identity_records",
        "recoverable_source_records", "recoverable_hpo_terms", "descendant_profile_diseases",
        "ancestor_profile_diseases", "ambiguous_original_ids", "hierarchy_transfer_permitted",
    ]
    disease_audit = pd.DataFrame(diseases, columns=disease_columns)
    pair_audit = gaps.merge(disease_audit, on="disease_id", validate="m:1")
    # Source assertion metadata (original identifiers, label, MOI, URL) remains
    # a separate normalized table linked by assertion_key, not guessed by names.
    linked_keys = {str(key) for keys in gaps.assertion_keys for key in keys}
    source_assertions = assertions.loc[assertions.assertion_key.isin(linked_keys)].copy()
    if linked_keys != set(source_assertions.assertion_key):
        raise ValueError("Gap pair source assertion provenance incomplete")
    summary = {
        "input_global_pairs": len(global_pairs), "gap_pairs": len(pair_audit),
        "gap_diseases": len(disease_audit),
        "non_gap_pairs": len(global_pairs) - len(pair_audit),
        "pair_reason_counts": {str(k): int(v) for k, v in pair_audit.primary_reason.value_counts().items()},
        "disease_reason_counts": {
            str(k): int(v) for k, v in disease_audit.primary_reason.value_counts().items()
        },
        "raw_parent_accounting": {
            "input_records": len(parents), "output_audited_records": len(raw),
            "output_records": len(eligible), "removed_records": len(raw) - len(eligible),
            "unresolved_identifiers": int(raw.disease_id.isna().sum()),
            "decision_counts": {
                str(k): int(v) for k, v in raw.recovery_decision.value_counts().items()
            },
            "unaccounted_records": len(parents) - len(raw),
        },
        "identity_mapping": {
            "input_records": len(mapping), "output_records": int(mapping.disease_id.notna().sum()),
            "removed_records": int(mapping.disease_id.isna().sum()),
            "unresolved_identifiers": int(mapping.disease_id.isna().sum()),
        },
        "recoverable_source_records": len(recovery),
        "recoverable_disease_hpo_pairs": len(recovery[["disease_id", "hpo_id"]].drop_duplicates()),
        "recoverable_dg_pairs": int(pair_audit.recoverable_source_records.gt(0).sum()),
        "ambiguous_identity_links": len(ambiguous),
        "hierarchy_links_diagnostic_only": len(hierarchy),
        "hierarchy_transfer_permitted": False,
        "absence_scope": "frozen HPOA and MONDO only; not absence in all biomedical knowledge",
        "primary_reason_policy": "same identity > rejected identity > ambiguity > descendant > ancestor > absent",
    }
    return GapAudit({
        "gap_pair_audit": pair_audit, "gap_disease_audit": disease_audit,
        "gap_source_assertions": source_assertions,
        "raw_disease_mapping": mapping, "raw_identity_decisions": raw,
        "ambiguous_identity_links": ambiguous,
        "hierarchy_diagnostic_links": pd.DataFrame(hierarchy, columns=HIERARCHY_COLUMNS),
        "same_identity_recovery_proposals": recovery,
    }, summary)


def audit_unresolved_assertions(
    assertions: pd.DataFrame, ontology: pronto.Ontology,
) -> pd.DataFrame:
    """Inspect frozen ontology evidence; consider and absent IDs are never replacements."""
    unresolved = assertions.loc[assertions.disease_id.isna()].copy()
    records = []
    for _, row in unresolved.iterrows():
        identifier = str(row.original_disease_id)
        term = ontology.get(identifier)
        replacements, consider, errors = [], [], []
        if term is not None:
            for name, output in (("replaced_by", replacements), ("consider", consider)):
                try:
                    output.extend(sorted(t.id for t in getattr(term, name)))
                except KeyError as error:
                    errors.append(f"{name}: {error}")
        records.append({
            **row.to_dict(), "frozen_ontology_name": term.name if term is not None else "",
            "ontology_status": (
                "absent_from_frozen_ontology" if term is None else
                "obsolete_without_accepted_unique_replacement" if term.obsolete else
                "active_but_unresolved_requires_review"
            ),
            "replaced_by_candidates": replacements, "consider_candidates": consider,
            "ontology_xrefs": sorted(x.id for x in term.xrefs) if term is not None else [],
            "ontology_lookup_errors": errors,
            "recovery_approved": False,
            "next_action": (
                "separate_versioned_ontology_review_not_silent_upgrade" if term is None else
                "curator_review_required_consider_or_shared_name_not_equivalence"
            ),
        })
    return pd.DataFrame(records, columns=[
        *unresolved.columns, "frozen_ontology_name", "ontology_status",
        "replaced_by_candidates", "consider_candidates", "ontology_xrefs",
        "ontology_lookup_errors", "recovery_approved", "next_action",
    ])


def audit_subtype_support(
    pair_audit: pd.DataFrame, hierarchy: pd.DataFrame, allowed_genes: pd.DataFrame,
    allowed_profiles: set[str], blocked: set[str], benchmark: set[str], train: set[str],
    candidates: set[str],
) -> pd.DataFrame:
    """Count already available same-gene subtype links; never derive new HPO edges."""
    descendants = hierarchy.loc[
        hierarchy.relationship.eq("descendant")
        & hierarchy.related_disease_id.isin(allowed_profiles)
        & ~hierarchy.related_disease_id.isin(blocked)
        & ~hierarchy.related_disease_id.isin(benchmark - train),
        ["disease_id", "related_disease_id"],
    ]
    admissible = pair_audit.loc[
        ~pair_audit.disease_id.isin(blocked | (benchmark - train))
        & pair_audit.gene_id.isin(candidates), PAIR,
    ]
    joined = admissible.merge(descendants, on="disease_id").merge(
        allowed_genes[PAIR].drop_duplicates().rename(columns={"disease_id": "related_disease_id"}),
        on=["related_disease_id", "gene_id"], validate="m:1",
    ).drop_duplicates(["disease_id", "gene_id", "related_disease_id"])
    joined["decision"] = "existing_subtype_support_not_new_parent_annotation"
    joined["transfer_permitted"] = False
    return joined.sort_values(["disease_id", "gene_id", "related_disease_id"]).reset_index(drop=True)


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def validate_source_artifacts(
    data: Path, output: Path, root: Path,
) -> dict[str, Any]:
    """Check completed parent-run artifacts and implementation before using its decisions."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Parent audit is incomplete")
    for name, folder in (("processed", data), ("outputs", output)):
        for relative, identity in manifest[name].items():
            path = folder / relative.replace("\\", "/")
            if identity != source_fingerprint(path):
                raise ValueError(f"Parent artifact changed: {relative}")
    contract = json.loads((output / "contract.json").read_text(encoding="utf-8"))
    for relative, identity in contract["code"].items():
        if identity != source_fingerprint(root / relative.replace("\\", "/")):
            raise ValueError(f"Parent implementation changed: {relative}")
    return contract


def run_gap_audit(config: dict[str, Any], run_id: str, logger: logging.Logger) -> dict[str, Any]:
    """Write isolated diagnostic artifacts; do not change any graph or ranking input."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    settings = config["phenotype_gap_audit"]
    if settings["hierarchy_transfer"] != "forbidden" or settings["external_validation_policy"] != "never_read":
        raise ValueError("Hierarchy transfer and external validation import are forbidden")
    source_id = str(settings["source_run_id"])
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", source_id):
        raise ValueError("Unsafe source run ID")
    gene_settings = config["gene_validity_audit"]
    source_data = Path(gene_settings["processed_dir"]) / source_id
    source_output = Path(gene_settings["outputs_dir"]) / source_id
    destination = Path(settings["processed_dir"]) / run_id
    output = Path(settings["outputs_dir"]) / run_id
    root = Path(config["project_root"])
    for target in (destination, output):
        resolved = target.resolve()
        for protected in (
            Path(config["paths"]["raw"]), source_data, source_output,
            Path(config["background_expansion"]["data_dir"]), Path(config["paths"]["folds"]),
            Path(config["paths"].get("graphs", root / "data/graphs")),
        ):
            if resolved.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(resolved):
                raise ValueError("Diagnostic outputs must be separate from protected inputs")
        if target.exists():
            raise FileExistsError(f"Refusing overwrite: {target}")
    if destination.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(destination.resolve()):
        raise ValueError("Processed and output destinations must be separate")
    source_contract = validate_source_artifacts(source_data, source_output, root)
    background = Path(config["background_expansion"]["data_dir"])
    folds = Path(config["paths"]["folds"])
    inputs = {
        "mondo": Path(config["mondo"]["ontology_file"]),
        "hpoa": Path(config["hpo"]["annotation_file"]),
        "source_genes": background / "source_genes.parquet",
        "source_phenotypes": background / "source_phenotypes.parquet",
        "base_genes_train_only": Path(config["paths"]["processed"]) / "cardiovascular_disease_genes.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
    }
    for fold in range(int(config["number_of_folds"])):
        for name in ("embargo", "ic", "edges", "allowed", "train", "val", "test"):
            if name in {"train", "val", "test"}:
                path = folds / f"fold_{fold}/{name}_diseases.txt"
            else:
                filename = {
                    "embargo": "embargo.parquet", "ic": "train_hpo_ic.parquet",
                    "edges": "expanded/phenotype_gene_edges.parquet",
                    "allowed": "expanded/allowed_diseases.parquet",
                }[name]
                path = background / f"fold_{fold}/{filename}"
            inputs[f"fold_{fold}_{name}"] = path
    for name, path in inputs.items():
        if source_contract["inputs"].get(name) != source_fingerprint(path):
            raise ValueError(f"Frozen parent input changed: {name}")
    for name in (
        "global_increment", "assertion_decisions", "raw_parent_assertion_audit",
        "phenotype_parent_decisions", "benchmark_phenotype_parent_decisions",
    ):
        inputs[name] = source_data / f"{name}.parquet"
    inputs.update({
        "source_contract": source_output / "contract.json",
        "source_manifest": source_output / "manifest.json",
        "source_summary": source_output / "summary.json",
    })
    identities = {name: source_fingerprint(path) for name, path in inputs.items()}
    code_paths = [
        Path(__file__), root / "scripts/audit_phenotype_gaps.py",
        root / "scripts/verify_phenotype_gaps.py",
        root / "configs/phenotype_gap_audit.yaml",
        root / "src/phenotype_network_v0/data/gene_validity.py",
        root / "src/phenotype_network_v0/data/background_expansion.py",
        root / "src/phenotype_network_v0/config.py",
    ]
    code = {p.relative_to(root).as_posix(): source_fingerprint(p) for p in code_paths}
    ontology = pronto.Ontology(inputs["mondo"], encoding="utf-8")
    frames = {name: pd.read_parquet(inputs[name]) for name in (
        "global_increment", "assertion_decisions", "raw_parent_assertion_audit",
        "phenotype_parent_decisions", "benchmark_phenotype_parent_decisions",
    )}
    logger.info("Diagnosing missing same-disease phenotypes source_run=%s", source_id)
    audit = audit_missing_phenotypes(
        frames["global_increment"], frames["raw_parent_assertion_audit"],
        frames["phenotype_parent_decisions"], frames["assertion_decisions"], ontology,
    )
    unresolved = audit_unresolved_assertions(frames["assertion_decisions"], ontology)
    destination.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "contract.json", {
        "run_id": run_id, "source_run_id": source_id, "inputs": identities, "code": code,
        "python": platform.python_version(), "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hierarchy_transfer": "forbidden", "external_validation_read": False,
        "test_gene_labels_used_for_recovery": False,
        "global_topology_diagnostic_only": True, "default_graph_modified": False,
        "ranking_experiment": False,
    })
    for name, frame in {**audit.tables, "unresolved_assertion_review": unresolved}.items():
        frame.to_parquet(destination / f"{name}.parquet", index=False)
    assignments = pd.read_parquet(inputs["assignments"])
    benchmark = set(assignments.disease_id)
    candidates = set(pd.read_parquet(inputs["candidates"]).gene_id.astype(str))
    source_genes = pd.read_parquet(inputs["source_genes"])
    base_genes = pd.read_parquet(inputs["base_genes_train_only"])
    parent = frames["phenotype_parent_decisions"]
    base = frames["benchmark_phenotype_parent_decisions"]
    source_p = parent.loc[parent.evidence_decision.eq("eligible_positive_parent")]
    base_p = base.loc[base.evidence_decision.eq("eligible_positive_parent")]
    fold_summaries = []
    for fold in range(int(config["number_of_folds"])):
        train, val, test = (
            set(inputs[f"fold_{fold}_{part}"].read_text(encoding="utf-8").split())
            for part in ("train", "val", "test")
        )
        if train & (val | test) or val & test or train | val | test != benchmark:
            raise ValueError("Frozen split disease separation changed")
        embargo = set(pd.read_parquet(inputs[f"fold_{fold}_embargo"]).disease_id)
        if embargo != set(build_disease_embargo(val | test, assignments, ontology).disease_id):
            raise ValueError("Frozen family/ancestor embargo changed")
        strict_train = train - embargo
        allowed = set(pd.read_parquet(inputs[f"fold_{fold}_allowed"]).disease_id)
        if allowed & embargo:
            raise ValueError("Frozen allowed diseases overlap embargo")
        old_genes = pd.concat([
            base_genes.loc[base_genes.disease_id.isin(strict_train)],
            source_genes.loc[source_genes.disease_id.isin(allowed - benchmark)],
        ], ignore_index=True)
        gap_pairs = audit.tables["gap_pair_audit"]
        decisions, projections, qc = audit_fold(
            gap_pairs, audit.tables["same_identity_recovery_proposals"], old_genes,
            pd.read_parquet(inputs[f"fold_{fold}_edges"]), candidates,
            pd.read_parquet(inputs[f"fold_{fold}_ic"]), embargo, benchmark, strict_train,
        )
        decisions["decision"] = decisions.decision.replace({
            "no_qualified_positive_hpo": "no_reliable_same_identity_recovery",
        })
        profiles = set(pd.concat([
            base_p.loc[base_p.disease_id.isin(strict_train)],
            source_p.loc[~source_p.disease_id.isin(benchmark)],
        ]).disease_id)
        support = audit_subtype_support(
            gap_pairs, audit.tables["hierarchy_diagnostic_links"], old_genes,
            profiles, embargo, benchmark, strict_train, candidates,
        )
        qc.update({
            "fold": fold, "existing_same_gene_subtype_links": len(support),
            "gap_pairs_with_existing_same_gene_subtype_support": len(support[PAIR].drop_duplicates()),
            "hierarchy_edges_transferred": 0, "graph_modified": False,
        })
        qc["decision_counts"] = {str(k): int(v) for k, v in decisions.decision.value_counts().items()}
        if qc["forbidden_permitted_pairs"] or qc["forbidden_permitted_triples"]:
            raise ValueError("Recovered evidence violates frozen embargo")
        folder = destination / f"fold_{fold}"
        folder.mkdir()
        decisions.to_parquet(folder / "gap_pair_decisions.parquet", index=False)
        projections.to_parquet(folder / "recovery_projection_decisions.parquet", index=False)
        support.to_parquet(folder / "existing_subtype_support.parquet", index=False)
        fold_summaries.append(qc)
        logger.info(
            "Audited gap fold=%d recovery_hpo_gene=%d newly_annotated=%d existing_subtype_pairs=%d",
            fold, qc["new_positive_hpo_gene_pairs"], qc["newly_annotated_candidates"],
            qc["gap_pairs_with_existing_same_gene_subtype_support"],
        )
    summary = {
        **audit.summary, "source_run_id": source_id,
        "unresolved_assertion_records": len(unresolved),
        "unresolved_assertion_status_counts": {
            str(k): int(v) for k, v in unresolved.ontology_status.value_counts().items()
        },
        "unresolved_assertions_recovered": 0, "folds": fold_summaries,
        "external_validation_read": False, "default_graph_modified": False,
        "ranking_improvement_tested": False,
    }
    _write_json(output / "summary.json", summary)
    if identities != {name: source_fingerprint(path) for name, path in inputs.items()}:
        raise ValueError("Frozen inputs changed during gap audit")
    if code != {p.relative_to(root).as_posix(): source_fingerprint(p) for p in code_paths}:
        raise ValueError("Implementation changed during gap audit")
    _write_json(output / "manifest.json", {
        "status": "complete",
        "processed": {p.relative_to(destination).as_posix(): source_fingerprint(p)
                      for p in sorted(destination.rglob("*.parquet"))},
        "outputs": {p.name: source_fingerprint(p) for p in sorted(output.iterdir()) if p.is_file()},
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    logger.info("Completed phenotype gap audit output=%s", output)
    return summary
