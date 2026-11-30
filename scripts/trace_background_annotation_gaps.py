"""Trace frozen unannotated missed diseases to raw evidence; never train or repair."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import runpy
from typing import Any

import pandas as pd

from cardio_mechanism_system.io import configure_logger
from phenotype_network_v0.data.background_expansion import _read_source, source_fingerprint
from phenotype_network_v0.data.human_knowledge import qualify_parent_phenotypes
from phenotype_network_v0.evaluation.evidence_gap_trace import (
    assemble_trace_sources, select_trace_targets, trace_fold,
)

ROOT = Path(__file__).resolve().parents[1]
DIAG = runpy.run_path(str(ROOT / "scripts/diagnose_background_scope_failures.py"))
SCOPE = DIAG["SCOPE"]
AUDIT = runpy.run_path(str(ROOT / "scripts/audit_background_evidence.py"))


def run_path(root: Path, run_id: str) -> Path:
    """Restrict writes and verification to one named, isolated output directory."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe gap-trace run ID")
    base = (root / "outputs/background_gap_trace").resolve()
    path = base / run_id
    if not path.resolve().is_relative_to(base):
        raise ValueError("Gap-trace destination escapes output root")
    return path


def code_identity() -> dict[str, Any]:
    """Freeze this implementation and source-parsing/provenance dependencies."""
    return {
        name: source_fingerprint(ROOT / name) for name in (
            "scripts/trace_background_annotation_gaps.py", "scripts/audit_background_evidence.py",
            "src/phenotype_network_v0/evaluation/evidence_gap_trace.py",
            "src/phenotype_network_v0/data/human_knowledge.py",
            "src/phenotype_network_v0/data/background_expansion.py",
            "src/phenotype_network_v0/data/disease_benchmark.py",
        )
    }


def input_paths(settings: dict[str, Any], source_run: str, diagnostic_run: str) -> dict[str, Path]:
    """Allowlist local provenance inputs; no external-validation dataset is opened."""
    root = settings["data_root"]
    for value in (source_run, diagnostic_run):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise ValueError("Unsafe source run ID")
    diagnostic = root / "outputs/background_scope_diagnostics" / diagnostic_run
    background = root / "data/processed/background_expansion"
    parent = root / "outputs/clingen_rwr" / settings["parent_run"] / "contract.json"
    # Resolve the audit source run from its frozen parent, rather than a machine path.
    parent_contract = SCOPE["read_json"](parent)
    audit_run = parent_contract["inputs"]["audit_contract"]["sha256"]
    candidates = [
        p for p in (root / "outputs/gene_validity").glob("*/contract.json")
        if source_fingerprint(p)["sha256"] == audit_run
    ]
    if len(candidates) != 1:
        raise ValueError("Cannot uniquely locate frozen parent-assertion audit")
    audit_data = root / "data/processed/gene_validity" / candidates[0].parent.name
    paths = {
        "parent_contract": parent, "background_manifest": background / "manifest.json",
        "diagnostic_manifest": diagnostic / "manifest.json",
        "disease_diagnostics": diagnostic / "disease_diagnostics.parquet",
        "positive_diagnostics": diagnostic / "positive_diagnostics.parquet",
        "raw_genes": root / "data/raw/hpo/genes_to_disease.txt",
        "raw_hpoa": root / "data/raw/hpo/phenotype.hpoa",
        "raw_mondo": root / "data/raw/mondo" / SCOPE["read_json"](
            background / "manifest.json"
        )["sources"]["mondo"]["name"],
        "source_g": background / "source_genes.parquet",
        "source_p": background / "source_phenotypes.parquet",
        "source_audit": background / "source_audit.parquet",
        "disease_mapping": background / "disease_mapping.parquet",
        "source_parent": audit_data / "phenotype_parent_decisions.parquet",
        "base_parent": audit_data / "benchmark_phenotype_parent_decisions.parquet",
        "base_p": root / "data/processed/cardiovascular_disease_phenotypes.parquet",
        "base_g": root / "data/processed/cardiovascular_disease_genes.parquet",
        "assignments": root / "data/folds/disease_fold_assignments.parquet",
        "hpo_nodes": root / "data/processed/hpo_nodes.parquet",
        "obsolete_hpo_mapping": root / "data/interim/obsolete_hpo_mapping.parquet",
    }
    for fold in range(settings["fold_count"]):
        key = f"fold_{fold}"
        scope = root / "data/processed/background_scope" / source_run / key / "all_disease"
        paths.update({
            f"{key}_ic": background / key / "train_hpo_ic.parquet",
            f"{key}_embargo": background / key / "embargo.parquet",
            **{f"{key}_{name}": scope / file for name, file in {
                "allowed": "allowed_diseases.parquet", "edges": "phenotype_gene_edges.parquet",
                "g": "gene_sources.parquet", "p": "phenotype_sources.parquet",
            }.items()},
            **{f"{key}_{part}": root / "data/folds" / key / f"{part}_diseases.txt"
               for part in ("val", "test")},
        })
    return paths


def check_sources(paths: dict[str, Path]) -> None:
    """Connect additional raw/processed provenance inputs to the historical contract."""
    sources = SCOPE["read_json"](paths["background_manifest"])["sources"]
    for name, old in (
        ("raw_genes", "genes_to_disease"), ("raw_hpoa", "hpoa"), ("raw_mondo", "mondo"),
        ("base_g", "benchmark_genes"), ("base_p", "benchmark_phenotypes"),
        ("assignments", "assignments"), ("hpo_nodes", "hpo_nodes"),
        ("obsolete_hpo_mapping", "obsolete_hpo_mapping"),
    ):
        if source_fingerprint(paths[name]) != sources[old]:
            raise ValueError(f"Frozen raw provenance source changed: {name}")
    parent = SCOPE["read_json"](paths["parent_contract"])["inputs"]
    for name, old in (("source_parent", "source_p"), ("base_parent", "base_p"), ("source_g", "source_g")):
        if source_fingerprint(paths[name]) != parent[old]:
            raise ValueError(f"Frozen parent source changed: {name}")


def verify_upstream(settings: dict[str, Any], source_run: str, diagnostic_run: str) -> None:
    """Check graph/diagnostic lineage and frozen processed scope source artifacts."""
    DIAG["verify"](settings, source_run, diagnostic_run)
    data, _, output = SCOPE["roots"](settings, source_run)
    SCOPE["check_artifacts"](data, SCOPE["read_json"](output / "preparation.json")["artifacts"])


def analyze(
    settings: dict[str, Any], source_run: str, diagnostic_run: str,
    run_id: str, logger: logging.Logger,
) -> Path:
    """Generate source and relation audits only after verifying frozen diagnostics."""
    root = settings["data_root"]
    output = run_path(root, run_id)
    if output.exists():
        raise FileExistsError("Gap-trace destination exists; use a new run ID")
    verify_upstream(settings, source_run, diagnostic_run)
    paths = input_paths(settings, source_run, diagnostic_run)
    check_sources(paths)
    frozen = SCOPE["fingerprints"](paths)
    code = code_identity()
    frames = {name: pd.read_parquet(paths[name]) for name in (
        "source_g", "source_p", "source_audit", "disease_mapping", "source_parent", "base_parent",
        "base_p", "base_g", "assignments", "hpo_nodes", "obsolete_hpo_mapping",
    )}
    raw_g, malformed_g = _read_source(paths["raw_genes"], {"ncbi_gene_id", "disease_id"})
    raw_p, malformed_p = _read_source(paths["raw_hpoa"], {"database_id", "hpo_id"})
    if malformed_g or malformed_p:
        # No output is published if raw source-line linkage cannot be proved.
        raise ValueError("Malformed raw rows require explicit source linkage before tracing")
    partition = {}
    for name, raw, kept, fields in (
        ("genes", raw_g, frames["source_g"], {"disease_id": "original_disease_id"}),
        ("phenotypes", raw_p, frames["source_p"],
         {"database_id": "original_disease_id", "hpo_id": "original_hpo_id"}),
    ):
        removed = frames["source_audit"].loc[frames["source_audit"].source_table.eq(raw.source_table.iloc[0])]
        partition[name] = AUDIT["check_source_partition"](
            raw, kept, removed,
            {column: fields.get(column, column) for column in raw.columns if column != "source_row"},
        )
        partition[name]["unresolved_identifiers"] = int(removed.reason.isin({
            "unresolved_disease", "unresolved_hpo", "invalid_ncbi_gene_id",
        }).sum())
    # Independently reconstruct positive/NOT/zero/conflict gates from literal raw HPOA.
    gate_counts = {}
    raw_parent = pd.DataFrame()
    for name, original in (("source_parent", "source_p"), ("base_parent", "base_p")):
        actual, raw_parent, malformed, qc = qualify_parent_phenotypes(
            frames[original], paths["raw_hpoa"], frames["hpo_nodes"], frames["obsolete_hpo_mapping"],
        )
        if len(malformed):
            raise ValueError("Malformed parent assertions")
        pd.testing.assert_frame_equal(actual, frames[name])
        gate_counts[name] = qc
    p, g, policy_audit, policy_counts = assemble_trace_sources(
        frames["source_parent"], frames["base_parent"], frames["source_g"], frames["base_g"],
        set(frames["assignments"].disease_id),
    )
    targets, selection = select_trace_targets(
        pd.read_parquet(paths["disease_diagnostics"]), pd.read_parquet(paths["positive_diagnostics"]),
    )
    if targets.empty:
        raise ValueError("No diseases meet the frozen trace selection")
    raw_g["gene_id"] = raw_g.ncbi_gene_id.str.extract(r"(?i)^(?:NCBIGene:)?([1-9]\d*)$", expand=False)
    raw_g = raw_g.rename(columns={"disease_id": "original_disease_id"})
    mapping = frames["disease_mapping"].set_index("original_disease_id")
    if mapping.index.duplicated().any() or not set(raw_g.original_disease_id) <= set(mapping.index):
        raise ValueError("Raw disease identity lacks a unique mapping decision")
    raw_g["canonical_source_disease_id"] = raw_g.original_disease_id.map(mapping.disease_id)
    raw_g["mapping_method"] = raw_g.original_disease_id.map(mapping.mapping_method)
    raw_g["mapping_reason"] = raw_g.original_disease_id.map(mapping.reason)
    raw_g["mapping_candidates"] = raw_g.original_disease_id.map(mapping.mapping_candidates)
    for name in ("source_g", "source_p"):
        retained = frames[name]
        expected = retained.original_disease_id.map(mapping.disease_id)
        if not expected.eq(retained.disease_id).all():
            raise ValueError(f"Canonical disease mapping disagrees with retained {name}")
    rejected_g = frames["source_audit"].loc[
        frames["source_audit"].source_table.eq(paths["raw_genes"].name)
    ].set_index("source_row")
    raw_g["source_removal_reason"] = raw_g.source_row.map(rejected_g.reason).fillna("")
    raw_g["source_retained"] = raw_g.source_row.isin(set(frames["source_g"].source_row))
    relation_tables, source_tables, raw_tables, hpo_tables = [], [], [], []
    parent_rows = raw_parent.groupby(["original_disease_id", "hpo_id"]).source_row.agg(list).rename(
        "raw_parent_source_rows",
    ).reset_index()
    if p.merge(parent_rows, on=["original_disease_id", "hpo_id"], how="left").raw_parent_source_rows.isna().any():
        raise ValueError("Policy phenotype lacks raw parent source linkage")
    checks = []
    for fold in range(settings["fold_count"]):
        key = f"fold_{fold}"
        allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
        embargo = pd.read_parquet(paths[f"{key}_embargo"])
        heldout = set.union(*[set(paths[f"{key}_{part}"].read_text().split()) for part in ("val", "test")])
        test = set(paths[f"{key}_test"].read_text().split())
        selected = targets.loc[targets.fold.eq(fold)]
        if not set(selected.disease_id) <= test:
            raise ValueError("Target appears in the wrong frozen fold")
        # Verify pre-embargo reconstruction against actual retained source keys/counts.
        for table, expected, fields in (
            ("p", p.loc[p.evidence_decision.eq("eligible_positive_parent") & p.disease_id.isin(allowed)],
             ["disease_id", "original_disease_id", "hpo_id", "frequency_weight"]),
            ("g", g.loc[g.disease_id.isin(allowed)], ["disease_id", "original_disease_id", "gene_id"]),
        ):
            actual = pd.read_parquet(paths[f"{key}_{table}"])
            pd.testing.assert_frame_equal(
                expected[fields].sort_values(fields).reset_index(drop=True),
                actual[fields].sort_values(fields).reset_index(drop=True), check_dtype=False,
            )
        relations, sources, raw_trace = trace_fold(
            selected, p, g, raw_g, pd.read_parquet(paths[f"{key}_ic"]), allowed,
            embargo, heldout, pd.read_parquet(paths[f"{key}_edges"]),
        )
        relation_tables.append(relations)
        source_tables.append(sources)
        raw_tables.append(raw_trace)
        hpo_trace = sources.merge(
            p, left_on="source_disease_id", right_on="disease_id", how="inner", validate="m:m",
            suffixes=("_source", ""),
        ).merge(parent_rows, on=["original_disease_id", "hpo_id"], how="left", validate="m:1")
        ic_lookup = pd.read_parquet(paths[f"{key}_ic"]).set_index("hpo_id").ic
        hpo_trace["training_ic"] = hpo_trace.hpo_id.map(ic_lookup)
        if hpo_trace.training_ic.isna().any():
            raise ValueError("Source HPO absent from training IC table")
        hpo_trace["effective_assertion_before_embargo"] = (
            hpo_trace.evidence_decision.eq("eligible_positive_parent") & hpo_trace.training_ic.gt(0)
        )
        hpo_tables.append(hpo_trace)
        checks.append({"fold": fold, "target_relations": len(relations),
                       "canonical_source_supports": len(sources), "raw_record_traces": len(raw_trace),
                       "unexplained_gaps": 0, "source_reconstruction": "passed"})
        logger.info("gap_trace fold=%d targets=%d source_supports=%d raw_traces=%d",
                    fold, len(relations), len(sources), len(raw_trace))
    relations = pd.concat(relation_tables, ignore_index=True)
    sources = pd.concat(source_tables, ignore_index=True)
    raw_trace = pd.concat(raw_tables, ignore_index=True)
    hpo_trace = pd.concat(hpo_tables, ignore_index=True)
    context = AUDIT["ontology_context"](paths["raw_mondo"], set(raw_trace.original_disease_id))
    context_missing = sorted(set(raw_trace.original_disease_id) - set(context.original_disease_id))
    # Review ontology hints without promoting "consider" to an identity mapping.
    hints = []
    unresolved_trace = raw_trace.loc[raw_trace.source_removal_reason.eq("unresolved_disease")]
    for fold, records in unresolved_trace.groupby("fold"):
        key = f"fold_{int(fold)}"
        embargo = pd.read_parquet(paths[f"{key}_embargo"])
        blocked = embargo.set_index("disease_id").exclusion_reasons.to_dict()
        allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
        for record in records.itertuples(index=False):
            matches = context.loc[context.original_disease_id.eq(record.original_disease_id)]
            for term in matches.itertuples(index=False):
                for hint in term.consider:
                    hints.append({
                        "fold": int(fold), "query_disease_id": record.query_disease_id,
                        "gene_id": record.gene_id, "source_row": int(record.source_row),
                        "original_disease_id": record.original_disease_id,
                        "obsolete_mondo_id": term.mondo_term_id, "consider_hint": str(hint),
                        "hint_is_embargoed": str(hint) in blocked,
                        "hint_is_allowed": str(hint) in allowed,
                        "hint_embargo_reasons": list(blocked.get(str(hint), [])),
                        "hint_canonical_hpo_records": int(p.disease_id.eq(str(hint)).sum()),
                        "mapping_adopted": False,
                        "reason": "consider_is_not_reliable_equivalent_identity",
                    })
    hint_columns = [
        "fold", "query_disease_id", "gene_id", "source_row", "original_disease_id",
        "obsolete_mondo_id", "consider_hint", "hint_is_embargoed", "hint_is_allowed",
        "hint_embargo_reasons", "hint_canonical_hpo_records", "mapping_adopted", "reason",
    ]
    hint_review = pd.DataFrame(hints, columns=hint_columns)
    effective = sources.loc[sources.effective_before_embargo.astype(bool)]
    inactive = sources.loc[~sources.effective_before_embargo.astype(bool)]
    summary = {
        "source_run": source_run, "diagnostic_run": diagnostic_run,
        "target_diseases": int(targets.disease_id.nunique()), "target_relations": len(relations),
        "unique_target_genes": int(targets.gene_id.nunique()),
        "primary_reasons": {str(k): int(v) for k, v in relations.primary_reason.value_counts().items()},
        "effective_source_supports": len(effective),
        "effective_self_supports": int(effective.is_query.sum()),
        "effective_other_heldout_supports": int(effective.is_other_heldout.sum()),
        "effective_family_or_ancestor_supports": int(effective.is_family_or_ancestor_not_heldout.sum()),
        "allowed_effective_supports": int(effective.is_allowed.sum()),
        "target_relations_with_unresolved_alternatives": int(relations.unresolved_alternative_records.gt(0).sum()),
        "target_raw_removed_records": int((~raw_trace.source_retained.astype(bool)).sum()),
        "raw_trace_records": len(raw_trace),
        "unique_raw_gene_source_rows": int(raw_trace.source_row.nunique()),
        "canonical_source_supports": len(sources),
        "phenotype_trace_rows": len(hpo_trace),
        "ineffective_source_supports": {
            "no_policy_hpo_records": int(inactive.hpo_records_before_parent_gate.eq(0).sum()),
            "hpo_present_but_parent_gate_rejects_all": int((
                inactive.hpo_records_before_parent_gate.gt(0)
                & inactive.eligible_parent_hpo_records.eq(0)
            ).sum()),
            "eligible_hpo_but_all_zero_training_ic": int(inactive.eligible_parent_hpo_records.gt(0).sum()),
        },
        "unresolved_consider_hint_rows": len(hint_review),
        "consider_hints_adopted": 0,
        "raw_source_ids_without_literal_mondo_context": context_missing,
        "raw_source_partitions": partition, "reconstructed_parent_gates": gate_counts,
        "policy_source_counts": policy_counts, "fold_checks": checks,
        "target_selection_counts": {
            "input_diseases": len(selection), "output_diseases": int(selection.trace_selected.sum()),
            "removed_diseases": int((~selection.trace_selected).sum()), "unresolved_identifiers": 0,
        },
        "provenance_expansion_counts": {
            "input_target_relations": len(relations), "output_source_supports": len(sources),
            "output_raw_record_links": len(raw_trace), "output_phenotype_links": len(hpo_trace),
            "removed_records": 0,
            "unresolved_raw_record_links": int((~raw_trace.source_retained.astype(bool)).sum()),
            "unlinked_policy_parent_assertions": 0,
            "note": "one-to-many provenance expansion; source rows may support multiple target relations",
        },
        "external_validation_read": False, "training_data_modified": False, "new_predictions": False,
        "limitations": [
            "Repeatedly used development folds; post-hoc provenance, not independent validation.",
            "Counts describe the frozen human HPOA/DG projection, not all public evidence or all failure causes.",
            "Embargoed known disease evidence must not be restored to improve strict-discovery metrics.",
            "Alternative-source mapping context is review-only; consider/ancestor hints are not identity mappings.",
        ],
    }
    # No partial success output; detect any upstream/code drift before publication.
    verify_upstream(settings, source_run, diagnostic_run)
    check_sources(paths)
    if frozen != SCOPE["fingerprints"](paths) or code != code_identity():
        raise ValueError("Gap-trace inputs or implementation changed during analysis")
    output.mkdir(parents=True, exist_ok=False)
    SCOPE["write_json"](output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": source_run, "diagnostic_run": diagnostic_run, "inputs": frozen, "code": code,
        "policy": "posthoc_trace_only_no_training_no_targeted_evidence_repair_no_embargo_relaxation",
    })
    for name, table in {
        "relation_trace": relations, "source_disease_trace": sources, "raw_gene_trace": raw_trace,
        "phenotype_source_trace": hpo_trace,
        "ontology_context": context, "target_selection": selection,
        "unresolved_hint_review": hint_review,
        "ontology_context_unresolved": pd.DataFrame({
            "original_disease_id": context_missing,
            "reason": ["no_literal_id_alt_id_or_xref_in_frozen_mondo"] * len(context_missing),
        }),
        "policy_exclusions": policy_audit,
        "parent_gate_exclusions": p.loc[p.evidence_decision.ne("eligible_positive_parent")],
        "raw_source_exclusions": frames["source_audit"],
    }.items():
        table.to_parquet(output / f"{name}.parquet", index=False)
    SCOPE["write_json"](output / "summary.json", summary)
    report = [
        "# Background annotation gap trace", "",
        "Post-hoc development diagnosis only. No graph, ranking or embargo was changed.", "",
        f"Targets: {summary['target_diseases']} diseases, {len(relations)} reference relations, "
        f"{summary['unique_target_genes']} unique genes.", "",
        "| Primary reason | Relations |", "|---|---:|",
        *[f"| {reason} | {count} |" for reason, count in summary["primary_reasons"].items()],
        "", f"Allowed effective source supports: {summary['allowed_effective_supports']}.",
        f"Relations with unresolved raw alternatives: {summary['target_relations_with_unresolved_alternatives']}.",
        "", *[f"- {line}" for line in summary["limitations"]], "",
    ]
    with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report))
    if frozen != SCOPE["fingerprints"](paths) or code != code_identity():
        raise ValueError("Gap-trace inputs or code changed during publication")
    SCOPE["write_json"](output / "manifest.json", {
        "status": "complete", "artifacts": {
            p.name: source_fingerprint(p) for p in sorted(output.iterdir()) if p.is_file()
        },
    })
    logger.info("gap_trace_complete output=%s reasons=%s", output, summary["primary_reasons"])
    return output


def verify(
    settings: dict[str, Any], source_run: str, diagnostic_run: str, run_id: str,
) -> dict[str, Any]:
    """Read-only digest verification of trace outputs, inputs, and upstream lineage."""
    output = run_path(settings["data_root"], run_id)
    manifest = SCOPE["read_json"](output / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Gap trace incomplete")
    SCOPE["check_artifacts"](output, manifest["artifacts"])
    verify_upstream(settings, source_run, diagnostic_run)
    contract = SCOPE["read_json"](output / "contract.json")
    paths = input_paths(settings, source_run, diagnostic_run)
    check_sources(paths)
    if (contract["source_run"] != source_run or contract["diagnostic_run"] != diagnostic_run
            or contract["inputs"] != SCOPE["fingerprints"](paths) or contract["code"] != code_identity()):
        raise ValueError("Gap-trace input/code/lineage drift")
    return {"status": "passed", "run_id": run_id}


def main() -> None:
    """Expose a portable, non-overwriting, download-free provenance audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--source-run", default="scope_20261022_final")
    parser.add_argument("--diagnostic-run", default="failures_20261023")
    parser.add_argument("--parent-run", default="clingen_rwr_20261020")
    parser.add_argument("--trace-run", default="coronary_trace_20261022_final")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    settings = SCOPE["configuration"](args.data_root, args.parent_run, args.trace_run)
    logger = configure_logger()
    if args.verify:
        logger.info("gap_trace_verification=%s",
                    verify(settings, args.source_run, args.diagnostic_run, args.run_id))
    else:
        analyze(settings, args.source_run, args.diagnostic_run, args.run_id, logger)


if __name__ == "__main__":
    main()
