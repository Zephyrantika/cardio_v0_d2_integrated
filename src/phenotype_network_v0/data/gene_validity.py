"""Conservative GenCC/ClinGen assertion import and frozen-fold evidence audit."""

from __future__ import annotations

import csv
import json
import logging
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pronto

from phenotype_network_v0.data.background_expansion import _mondo_mapping, _read_source, source_fingerprint
from phenotype_network_v0.data.human_knowledge import qualify_parent_phenotypes

POSITIVE = frozenset({"Definitive", "Strong", "Moderate"})
ADVERSE = frozenset({"Disputed", "Refuted"})
MOI = {
    "AD": "HP:0000006", "AR": "HP:0000007", "XL": "HP:0001417",
    "XLR": "HP:0001419", "XLD": "HP:0001423", "MT": "HP:0001427",
    "YL": "HP:0001450", "SD": "HP:0032113",
}
PAIR = ["disease_id", "gene_id"]


def _counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    return {str(k): int(v) for k, v in frame[column].value_counts().items()}


def _qc(frame: pd.DataFrame, accepted: str, column: str = "decision") -> dict[str, Any]:
    output = int(frame[column].eq(accepted).sum())
    return {
        "input_records": len(frame), "output_records": output,
        "removed_records": len(frame) - output,
        "unresolved_identifiers": int(frame[column].str.contains("unresolved|ambiguous").sum()),
        "decision_counts": _counts(frame, column), "unaccounted_records": 0,
    }


def read_assertions(gencc: Path | None, clingen: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Preserve all export columns, including version, MOI, references, and dates."""
    g, malformed = pd.DataFrame(), []
    if gencc is not None:
        g, malformed = _read_source(gencc, {
            "sgc_id", "version_number", "gene_curie", "disease_curie",
            "classification_title", "moi_curie", "submitter_title", "submitted_as_date",
        })
        g["source_dataset"] = "gencc"
        g["record_id"] = g.sgc_id
        g["original_gene_id"] = g.gene_curie.str.strip()
        g["original_disease_id"] = g.disease_curie.str.strip()
        g["original_moi"] = g.moi_curie.str.strip()
        g["classification"] = g.classification_title.str.strip()
        g["assertion_date"] = g.submitted_as_date
        g["source_family"] = g.submitter_title.str.strip().str.casefold()
        is_clingen = g.source_family.str.contains(r"\bclingen\b", regex=True)
        g.loc[is_clingen, "source_family"] = "clingen"
    required = {"GENE ID (HGNC)", "DISEASE ID (MONDO)", "CLASSIFICATION", "MOI", "ONLINE REPORT"}
    records: list[dict[str, Any]] = []
    header: list[str] | None = None
    with clingen.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for row in reader:
            line = reader.line_num
            if not row or not any(row):
                continue
            if header is None:
                if required <= set(row):
                    header = row
                    if len(header) != len(set(header)):
                        raise ValueError("Duplicate ClinGen column names")
                continue  # Official title/date/separator preamble is metadata, not an assertion.
            if all(value.startswith("++") for value in row):
                continue
            if len(row) != len(header):
                malformed.append({"source_table": clingen.name, "source_row": line,
                                  "reason": "malformed_column_count", "raw_record": json.dumps(row)})
                continue
            records.append({**dict(zip(header, row)), "source_table": clingen.name, "source_row": line})
    if header is None:
        raise ValueError("Missing official ClinGen header")
    c = pd.DataFrame(records, columns=[*header, "source_table", "source_row"])
    c["source_dataset"] = "clingen"
    c["record_id"] = c["ONLINE REPORT"]
    c["original_gene_id"] = c["GENE ID (HGNC)"].str.strip()
    c["original_disease_id"] = c["DISEASE ID (MONDO)"].str.strip()
    c["original_moi"] = c.MOI.str.strip()
    c["classification"] = c.CLASSIFICATION.str.strip()
    c["assertion_date"] = c.get("CLASSIFICATION DATE", pd.Series("", index=c.index))
    c["source_family"] = "clingen"
    result = pd.concat([g, c], ignore_index=True, sort=False).fillna("")
    result["assertion_key"] = result.source_dataset + ":" + result.source_row.astype(str)
    if result.assertion_key.duplicated().any():
        raise ValueError("Nonunique source row identity")
    bad = pd.DataFrame(malformed, columns=["source_table", "source_row", "reason", "raw_record"])
    return result, bad, {
        "input_records": len(result) + len(bad), "output_records": len(result),
        "removed_records": len(bad), "unresolved_identifiers": 0,
        "source_counts": _counts(result, "source_dataset"),
        "source_scope": ["gencc", "clingen"] if gencc is not None else ["clingen"],
        "clingen_preamble_policy": "nonassertion metadata lines excluded from assertion input counts",
        "withdrawal_policy": "export has no withdrawal status column; no historical withdrawal reconstruction",
    }


def hgnc_mapping(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Use only approved, unambiguous HGNC-to-Entrez mappings; never infer by symbol."""
    frame, malformed = _read_source(path, {"hgnc_id", "status", "entrez_id", "symbol"})
    frame["gene_id"] = frame.entrez_id.str.extract(r"^([1-9]\d*)$", expand=False)
    frame["decision"] = np.select(
        [frame.status.ne("Approved"), ~frame.hgnc_id.str.fullmatch(r"HGNC:[1-9]\d*"),
         frame.gene_id.isna()],
        ["not_approved", "unresolved_hgnc", "unresolved_ncbi_gene"], default="mapped",
    )
    eligible = frame.loc[frame.decision.eq("mapped")]
    ambiguous_hgnc = set(eligible.groupby("hgnc_id").gene_id.nunique().loc[lambda s: s.gt(1)].index)
    ambiguous_ncbi = set(eligible.groupby("gene_id").hgnc_id.nunique().loc[lambda s: s.gt(1)].index)
    mask = frame.decision.eq("mapped") & (
        frame.hgnc_id.isin(ambiguous_hgnc) | frame.gene_id.isin(ambiguous_ncbi)
    )
    frame.loc[mask, "decision"] = "ambiguous_gene_mapping"
    duplicate = frame.loc[frame.decision.eq("mapped")].duplicated(["hgnc_id", "gene_id"])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_mapping"
    mapping = frame.loc[frame.decision.eq("mapped")].copy()
    qc = _qc(frame, "mapped")
    qc["input_records"] += len(malformed)
    qc["removed_records"] += len(malformed)
    qc["malformed_records"] = len(malformed)
    if malformed:
        frame = pd.concat([frame, pd.DataFrame(malformed).assign(decision="malformed_column_count")],
                          ignore_index=True, sort=False)
    return mapping, frame, qc


def canonicalize_assertions(
    frame: pd.DataFrame, mapping: pd.DataFrame, genes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Resolve aliases, versions and conflicting assertions before canonical pair collapse."""
    frame = frame.copy()
    # GenCC uses "Disputed Evidence"/"Refuted Evidence", ClinGen uses short titles.
    frame["classification_raw"] = frame.classification
    frame["classification"] = frame.classification.replace({
        "Disputed Evidence": "Disputed", "Refuted Evidence": "Refuted",
    })
    frame["decision"] = ""
    frame["version"] = pd.to_numeric(frame.get("version_number", ""), errors="coerce")
    gencc = frame.source_dataset.eq("gencc")
    invalid_version = gencc & (
        frame.version.isna() | frame.version.lt(1) | frame.version.mod(1).ne(0)
        | ~frame.record_id.str.fullmatch(r"SGC-\d+")
    )
    frame.loc[invalid_version, "decision"] = "invalid_submission_version_or_id"
    # An invalid version could be newer than the valid row: do not fall back to
    # a historical positive for the same submission when ordering is unknowable.
    uncertain_ids = set(frame.loc[invalid_version, "record_id"])
    frame.loc[gencc & frame.record_id.isin(uncertain_ids) & ~invalid_version,
              "decision"] = "uncertain_submission_version_history"
    latest = frame.loc[gencc & frame.decision.eq("")].groupby("record_id").version.transform("max")
    old = latest.index[frame.loc[latest.index, "version"].lt(latest)]
    frame.loc[old, "decision"] = "superseded_version"
    active = frame.loc[gencc & frame.decision.eq("")]
    # Same SGC/version with different contents is ambiguous, not a vote.
    compare = [name for name in frame.columns if name not in {
        "source_row", "assertion_key", "decision",
    }]
    unique_versions = active.drop_duplicates(compare)
    ambiguous = set(unique_versions.loc[unique_versions.record_id.duplicated(False), "record_id"])
    frame.loc[gencc & frame.record_id.isin(ambiguous) & frame.decision.eq(""),
              "decision"] = "conflicting_same_submission_version"
    duplicate = frame.loc[gencc & frame.decision.eq("")].sort_values(
        ["source_row", "assertion_key"], kind="stable",
    ).duplicated(["record_id", "version"])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_submission_version"

    disease_lookup = mapping.set_index("original_disease_id").disease_id.to_dict()
    ambiguous_ids = set(mapping.loc[mapping.reason.eq("ambiguous_mondo_mapping"), "original_disease_id"])
    gene_lookup = genes.set_index("hgnc_id").gene_id.to_dict()
    frame["gene_id"] = frame.original_gene_id.map(gene_lookup)
    frame["moi_id"] = frame.original_moi.map(MOI).fillna(frame.original_moi)
    frame["moi_resolved"] = frame.moi_id.str.fullmatch(r"HP:\d{7}")
    frame["disease_id"] = None
    frame["disease_mapping_inputs"] = ""
    frame["disease_mapping_reason"] = ""
    for index, row in frame.iterrows():
        identifiers = {
            str(row.get(name, "")).strip() for name in (
                "original_disease_id", "disease_original_curie", "submitted_as_disease_id",
            )
        } - {""}
        resolved = {disease_lookup[x] for x in identifiers if pd.notna(disease_lookup.get(x))}
        frame.at[index, "disease_mapping_inputs"] = "|".join(sorted(identifiers))
        if identifiers & ambiguous_ids or len(resolved) > 1:
            frame.at[index, "disease_mapping_reason"] = "ambiguous_or_conflicting_disease_identity"
        elif len(resolved) == 1:
            frame.at[index, "disease_id"] = next(iter(resolved))
        else:
            frame.at[index, "disease_mapping_reason"] = "unresolved_disease"
    submitted_gene = frame.get("submitted_as_hgnc_id", pd.Series("", index=frame.index)).str.strip()
    gene_conflict = gencc & submitted_gene.ne("") & submitted_gene.ne(frame.original_gene_id)
    problems = np.select(
        [frame.gene_id.isna(), gene_conflict, frame.disease_id.isna(),
         ~frame.moi_resolved, frame.source_family.eq("")],
        ["unresolved_gene", "conflicting_gene_identity", "unresolved_or_conflicting_disease",
         "unresolved_moi", "unresolved_submitter"], default="",
    )
    mask = frame.decision.eq("")
    frame.loc[mask, "decision"] = problems[mask]
    # Preserve all mapped current evidence levels for conflict detection, not only positives.
    # An unknown MOI must not hide a mapped current adverse assertion from a
    # pair-level, cross-MOI conflict rule. It still cannot become positive support.
    identity_valid = frame.decision.isin({"", "unresolved_moi", "unresolved_submitter"})
    current = frame.loc[identity_valid]
    positive_pairs = set(map(tuple, current.loc[current.classification.isin(POSITIVE), PAIR].to_numpy()))
    adverse_pairs = set(map(tuple, current.loc[current.classification.isin(ADVERSE), PAIR].to_numpy()))
    conflicts = positive_pairs & adverse_pairs
    frame["pair_conflict"] = [tuple(pair) in conflicts for pair in frame[PAIR].to_numpy()]
    frame.loc[identity_valid & frame.pair_conflict, "decision"] = "conflicting_pair_quarantined"
    frame.loc[frame.decision.eq("") & ~frame.classification.isin(POSITIVE),
              "decision"] = "classification_not_prespecified_positive"
    frame.loc[frame.decision.eq(""), "decision"] = "eligible"
    # Direct ClinGen and its GenCC submissions share ONE provenance family.
    eligible = frame.loc[frame.decision.eq("eligible")].copy()
    eligible["priority"] = eligible.source_dataset.map({"clingen": 0, "gencc": 1})
    eligible = eligible.sort_values(["priority", "record_id", "source_row"], kind="stable")
    source_keys = [*PAIR, "moi_id", "source_family"]
    overlaps = eligible.duplicated(source_keys)
    frame.loc[eligible.index[overlaps], "decision"] = "same_source_assertion_overlap"
    support = frame.loc[frame.decision.eq("eligible")]
    pairs = support.groupby(PAIR, sort=True).agg(
        source_families=("source_family", lambda x: sorted(set(x))),
        assertion_keys=("assertion_key", lambda x: sorted(set(x))),
        moi_ids=("moi_id", lambda x: sorted(set(x))),
        classifications=("classification", lambda x: sorted(set(x))),
    ).reset_index()
    pairs["source_family_count"] = pairs.source_families.map(len)
    qc = _qc(frame, "eligible")
    qc.update({
        "unique_eligible_pairs": len(pairs), "conflicting_unique_pairs": len(conflicts),
        "classification_counts": _counts(frame, "classification"),
        "original_classification_counts": _counts(frame, "classification_raw"),
        "conflict_policy": "any current Disputed/Refuted plus positive canonical pair quarantines all MOIs",
        "no_known_policy": "not positive; NOT interpreted as a confirmed negative",
        "support_policy": "one vote per source family/canonical pair/MOI; ClinGen overlap never independent",
    })
    return frame, pairs, qc


def audit_fold(
    pairs: pd.DataFrame, phenotypes: pd.DataFrame, old_genes: pd.DataFrame,
    old_edges: pd.DataFrame, candidates: set[str], ic: pd.DataFrame,
    blocked: set[str], benchmark_ids: set[str], train: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Quantify candidate evidence without reading test labels or fitting a ranker."""
    if train & blocked:
        raise ValueError("Training IDs overlap embargo")
    positive = phenotypes.loc[phenotypes.frequency_weight.gt(0)].copy()
    existing_pairs = set(map(tuple, old_genes[PAIR].drop_duplicates().to_numpy()))
    decisions = pairs.copy()
    decisions["existing_disease_gene_pair"] = [tuple(p) in existing_pairs for p in pairs[PAIR].to_numpy()]
    decisions["decision"] = np.select(
        [decisions.disease_id.isin(blocked),
         decisions.disease_id.isin(benchmark_ids - train),
         ~decisions.disease_id.isin(set(positive.disease_id)),
         ~decisions.gene_id.isin(candidates)],
        ["embargoed_disease", "benchmark_not_training", "no_qualified_positive_hpo",
         "outside_fixed_candidates"], default="permitted",
    )
    permitted = decisions.loc[decisions.decision.eq("permitted")]
    joined = permitted[PAIR + ["existing_disease_gene_pair"]].merge(
        positive[["disease_id", "hpo_id"]].drop_duplicates(), on="disease_id",
    ).drop_duplicates([*PAIR, "hpo_id"])
    ic_lookup = ic.set_index("hpo_id").ic
    joined["training_ic"] = joined.hpo_id.map(ic_lookup)
    joined["decision"] = np.where(joined.training_ic.gt(0), "permitted", "nonpositive_or_missing_training_ic")
    old_positive = old_edges.loc[old_edges.weight.gt(0), ["gene_id", "hpo_id"]].drop_duplicates()
    joined = joined.merge(old_positive.assign(existing_positive_edge=True),
                          on=["gene_id", "hpo_id"], how="left", validate="m:1")
    joined["existing_positive_edge"] = joined.existing_positive_edge.eq(True)
    # Existing canonical DG relations are provenance updates, not new disease-derived evidence.
    usable = joined.loc[joined.decision.eq("permitted") & ~joined.existing_disease_gene_pair]
    new_edges = usable.loc[~usable.existing_positive_edge, ["gene_id", "hpo_id"]].drop_duplicates()
    qc = _qc(decisions, "permitted")
    qc.update({
        "new_permitted_disease_gene_pairs": int((~permitted.existing_disease_gene_pair).sum()),
        "existing_permitted_disease_gene_pairs": int(permitted.existing_disease_gene_pair.sum()),
        "new_positive_hpo_gene_pairs": len(new_edges),
        "newly_annotated_candidates": len(set(new_edges.gene_id) - set(old_positive.gene_id)),
        "candidates_with_any_new_hpo_pair": int(new_edges.gene_id.nunique()),
        "new_source_disease_gene_hpo_triples": len(usable),
        "hpo_projection": _qc(joined, "permitted"),
        "forbidden_permitted_pairs": int(permitted.disease_id.isin(blocked).sum()),
        "forbidden_permitted_triples": int(usable.disease_id.isin(blocked).sum()),
        "derived_not_direct_hpo_evidence": True,
    })
    return decisions, joined, qc


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run_audit(config: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Run source and five-fold incremental audits without editing any model input."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    settings = config["gene_validity_audit"]
    if frozenset(settings["accepted_classifications"]) != POSITIVE:
        raise ValueError("Prespecified accepted classifications changed")
    if settings["external_validation_policy"] != "never_read":
        raise ValueError("External validation must not be imported")
    raw = Path(settings["raw_dir"])
    processed = Path(config["paths"]["processed"])
    folds = Path(config["paths"]["folds"])
    background = Path(config["background_expansion"]["data_dir"])
    destination = Path(settings["processed_dir"]) / run_id
    output = Path(settings["outputs_dir"]) / run_id
    for path in (destination, output):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite audit run: {path}")
        if path.is_relative_to(Path(config["paths"]["raw"])) or path in raw.parents:
            raise ValueError("Audit output must be separate from raw")
    paths = {
        name: raw / spec["filename"] for name, spec in settings["sources"].items()
    }
    paths.update({
        "snapshot_manifest": raw / "manifest.json",
        "mondo": Path(config["mondo"]["ontology_file"]),
        "hpoa": Path(config["hpo"]["annotation_file"]),
        "source_phenotypes": background / "source_phenotypes.parquet",
        "source_genes": background / "source_genes.parquet",
        "background_manifest": background / "manifest.json",
        "base_phenotypes": processed / "cardiovascular_disease_phenotypes.parquet",
        "base_genes_train_only": processed / "cardiovascular_disease_genes.parquet",
        "hpo_nodes": processed / "hpo_nodes.parquet",
        "obsolete_mapping": Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
    })
    for fold in range(int(config["number_of_folds"])):
        for name, path in {
            "embargo": background / f"fold_{fold}/embargo.parquet",
            "ic": background / f"fold_{fold}/train_hpo_ic.parquet",
            "edges": background / f"fold_{fold}/expanded/phenotype_gene_edges.parquet",
            "allowed": background / f"fold_{fold}/expanded/allowed_diseases.parquet",
            **{part: folds / f"fold_{fold}/{part}_diseases.txt" for part in ("train", "val", "test")},
        }.items():
            paths[f"fold_{fold}_{name}"] = path
    identities = {name: source_fingerprint(path) for name, path in paths.items()}
    manifest = json.loads(paths["snapshot_manifest"].read_text(encoding="utf-8"))
    for name, entry in manifest["resources"].items():
        if identities[name] != entry["resource"]:
            raise ValueError(f"Snapshot identity mismatch: {name}")
    historical = json.loads(paths["background_manifest"].read_text(encoding="utf-8"))
    if identities["mondo"] != historical["sources"]["mondo"] or identities["hpoa"] != historical["sources"]["hpoa"]:
        raise ValueError("Frozen source version changed")
    destination.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(config["project_root"])
    code_paths = [Path(__file__), root / "scripts/run_gene_validity_audit.py",
                  root / "scripts/verify_gene_validity_audit.py",
                  root / "src/phenotype_network_v0/data/background_expansion.py",
                  root / "src/phenotype_network_v0/data/human_knowledge.py",
                  root / "src/phenotype_network_v0/data/disease_benchmark.py",
                  root / "src/phenotype_network_v0/config.py",
                  *[root / f"configs/{name}.yaml" for name in (
                      "gene_validity_audit", "clingen_validity_audit",
                      "background_expansion", "default", "data", "graph", "experiment",
                  )]]
    code = {str(path.relative_to(root)): source_fingerprint(path) for path in code_paths}
    _write_json(output / "contract.json", {
        "inputs": identities, "code": code, "run_id": run_id,
        "accepted_classifications": sorted(POSITIVE), "external_validation": "never_read",
        "assertion_sources": sorted(set(settings["sources"]) - {"hgnc"}),
        "test_labels_policy": "never joined or used for inclusion; base genes filtered to train per fold",
        "default_graph_modified": False, "ranking_or_performance_evaluation": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("pandas", "numpy", "pronto", "pyarrow", "PyYAML")},
    })
    logger.info("Parsing official assertions and HGNC identifiers")
    assertions, malformed, parse_qc = read_assertions(paths.get("gencc"), paths["clingen"])
    hgnc, gene_audit, gene_qc = hgnc_mapping(paths["hgnc"])
    disease_ids = set(assertions.original_disease_id)
    for name in ("disease_original_curie", "submitted_as_disease_id"):
        if name in assertions:
            disease_ids.update(assertions[name].str.strip())
    disease_ids.discard("")
    ontology = pronto.Ontology(paths["mondo"], encoding="utf-8")
    disease_mapping = _mondo_mapping(disease_ids, ontology)
    qualified, pairs, assertion_qc = canonicalize_assertions(assertions, disease_mapping, hgnc)
    # Keep concordance visible even when one source was excluded as overlap or conflict.
    mapped_current = qualified.loc[
        qualified.source_family.eq("clingen") & qualified.gene_id.notna()
        & qualified.disease_id.notna() & ~qualified.decision.isin({
            "superseded_version", "invalid_submission_version_or_id",
            "uncertain_submission_version_history",
            "conflicting_same_submission_version", "duplicate_submission_version",
        })
    ]
    overlap_keys = [*PAIR, "moi_id"]
    comparison: list[pd.DataFrame] = []
    for source in ("gencc", "clingen"):
        comparison.append(mapped_current.loc[mapped_current.source_dataset.eq(source)]
                          .groupby(overlap_keys).classification.agg(lambda x: "|".join(sorted(set(x))))
                          .rename(f"{source}_classifications").reset_index())
    concordance = comparison[0].merge(comparison[1], on=overlap_keys, how="outer").fillna("")
    concordance["in_both"] = (
        concordance.gencc_classifications.ne("") & concordance.clingen_classifications.ne("")
    )
    concordance["same_classifications"] = (
        concordance.in_both & concordance.gencc_classifications.eq(concordance.clingen_classifications)
    )
    for name, frame in {
        "assertion_decisions": qualified, "malformed_assertions": malformed,
        "hgnc_mapping_audit": gene_audit, "disease_mapping": disease_mapping,
        "eligible_disease_gene_pairs": pairs,
        "gencc_clingen_concordance": concordance,
    }.items():
        frame.to_parquet(destination / f"{name}.parquet", index=False)
    source_p = pd.read_parquet(paths["source_phenotypes"])
    source_g = pd.read_parquet(paths["source_genes"])
    parent, parent_rows, parent_bad, parent_qc = qualify_parent_phenotypes(
        source_p, paths["hpoa"], pd.read_parquet(paths["hpo_nodes"]),
        pd.read_parquet(paths["obsolete_mapping"]),
    )
    parent.to_parquet(destination / "phenotype_parent_decisions.parquet", index=False)
    parent_rows.to_parquet(destination / "raw_parent_assertion_audit.parquet", index=False)
    parent_bad.to_parquet(destination / "malformed_parent_assertions.parquet", index=False)
    source_p = parent.loc[parent.evidence_decision.eq("eligible_positive_parent")].copy()
    base_p = pd.read_parquet(paths["base_phenotypes"])
    # The benchmark file also needs the original-identity negation/conflict gate.
    base_p, _, _, base_parent_qc = qualify_parent_phenotypes(
        base_p, paths["hpoa"], pd.read_parquet(paths["hpo_nodes"]),
        pd.read_parquet(paths["obsolete_mapping"]),
    )
    base_p.to_parquet(destination / "benchmark_phenotype_parent_decisions.parquet", index=False)
    base_p = base_p.loc[base_p.evidence_decision.eq("eligible_positive_parent")].copy()
    global_old = source_g[PAIR].drop_duplicates()
    global_pairs = pairs.merge(global_old.assign(existing_pair=True), on=PAIR, how="left", validate="1:1")
    global_pairs["existing_pair"] = global_pairs.existing_pair.eq(True)
    global_pairs["has_qualified_positive_hpo"] = global_pairs.disease_id.isin(set(source_p.disease_id))
    global_pairs.to_parquet(destination / "global_increment.parquet", index=False)
    assignments = pd.read_parquet(paths["assignments"])
    benchmark_ids = set(assignments.disease_id)
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    base_g = pd.read_parquet(paths["base_genes_train_only"])
    fold_summaries = []
    for fold in range(int(config["number_of_folds"])):
        folder = destination / f"fold_{fold}"
        folder.mkdir()
        train, validation, test = (
            set(paths[f"fold_{fold}_{part}"].read_text(encoding="utf-8").split())
            for part in ("train", "val", "test")
        )
        if train & (validation | test) or validation & test or train | validation | test != benchmark_ids:
            raise ValueError(f"Invalid frozen split fold={fold}")
        blocked = set(pd.read_parquet(paths[f"fold_{fold}_embargo"]).disease_id)
        if not (validation | test) <= blocked:
            raise ValueError("Held-out diseases missing from embargo")
        # Rebuild the existing conservative rule for newly introduced MONDO diseases.
        from phenotype_network_v0.data.background_expansion import build_disease_embargo

        rebuilt = set(build_disease_embargo(validation | test, assignments, ontology).disease_id)
        if blocked != rebuilt:
            raise ValueError("Historical embargo differs from current ontology/rule")
        strict_train = train - blocked
        selected_p = pd.concat([
            base_p.loc[base_p.disease_id.isin(strict_train)],
            source_p.loc[~source_p.disease_id.isin(benchmark_ids)],
        ], ignore_index=True, sort=False)
        old_allowed = set(pd.read_parquet(paths[f"fold_{fold}_allowed"]).disease_id)
        if old_allowed & blocked:
            raise ValueError("Frozen allowed sources overlap embargo")
        old_g = pd.concat([
            base_g.loc[base_g.disease_id.isin(strict_train)],
            source_g.loc[source_g.disease_id.isin(old_allowed - benchmark_ids)],
        ], ignore_index=True, sort=False)
        decisions, triples, qc = audit_fold(
            pairs, selected_p, old_g, pd.read_parquet(paths[f"fold_{fold}_edges"]), candidates,
            pd.read_parquet(paths[f"fold_{fold}_ic"]), blocked, benchmark_ids, strict_train,
        )
        permitted = decisions.loc[decisions.decision.eq("permitted")]
        qc.update({
            "fold": fold,
            "new_hpo_source_diseases_not_previously_allowed": len(set(permitted.disease_id) - old_allowed),
            "fixed_candidates": len(candidates), "strict_train_diseases": len(strict_train),
            "embargo_diseases": len(blocked),
        })
        if qc["forbidden_permitted_pairs"] or qc["forbidden_permitted_triples"]:
            raise ValueError("Evidence leakage detected")
        decisions.to_parquet(folder / "pair_decisions.parquet", index=False)
        triples.to_parquet(folder / "hpo_projection_decisions.parquet", index=False)
        _write_json(folder / "qc.json", qc)
        fold_summaries.append(qc)
        logger.info(
            "Audited fold=%d new_disease_gene=%d new_hpo_gene=%d newly_annotated_candidates=%d forbidden=%d",
            fold, qc["new_permitted_disease_gene_pairs"], qc["new_positive_hpo_gene_pairs"],
            qc["newly_annotated_candidates"], qc["forbidden_permitted_triples"],
        )
    summary = {
        "parser": parse_qc, "hgnc_mapping": gene_qc, "assertions": assertion_qc,
        "post_parse_conservation": {
            "input_source_assertions": parse_qc["input_records"],
            "eligible_source_assertions": assertion_qc["output_records"],
            "removed_source_assertions": assertion_qc["removed_records"] + len(malformed),
            "unresolved_identifiers": assertion_qc["unresolved_identifiers"],
            "unaccounted_records": (
                parse_qc["input_records"] - assertion_qc["output_records"]
                - assertion_qc["removed_records"] - len(malformed)
            ),
        },
        "disease_mapping": {
            "input_records": len(disease_mapping),
            "output_records": int(disease_mapping.disease_id.notna().sum()),
            "removed_records": int(disease_mapping.disease_id.isna().sum()),
            "unresolved_identifiers": int(disease_mapping.disease_id.isna().sum()),
        },
        "clingen_source_comparison": {
            "canonical_pair_moi_in_both": int(concordance.in_both.sum()),
            "same_classifications": int(concordance.same_classifications.sum()),
            "different_classifications": int((concordance.in_both & ~concordance.same_classifications).sum()),
            "gencc_only": int(concordance.clingen_classifications.eq("").sum()),
            "clingen_only": int(concordance.gencc_classifications.eq("").sum()),
            "policy": "shared provenance; not an independent validation set",
        },
        "phenotype_parent_gate": parent_qc, "benchmark_parent_gate": base_parent_qc,
        "global": {
            "eligible_unique_disease_gene_pairs": len(global_pairs),
            "already_in_hpo_disease_gene_source": int(global_pairs.existing_pair.sum()),
            "new_disease_gene_pairs": int((~global_pairs.existing_pair).sum()),
            "new_pairs_with_qualified_positive_hpo": int((
                ~global_pairs.existing_pair & global_pairs.has_qualified_positive_hpo
            ).sum()),
            "new_pairs_without_qualified_positive_hpo": int((
                ~global_pairs.existing_pair & ~global_pairs.has_qualified_positive_hpo
            ).sum()),
        },
        "folds": fold_summaries,
        "conclusion_scope": "evidence increment only; no ranking improvement demonstrated",
        "temporal_holdout": "not claimed; source snapshots postdate original benchmark",
        "default_graph_modified": False, "external_validation_read": False,
        "source_scope": parse_qc["source_scope"],
        "combined_gencc_clingen_audit": "gencc" in parse_qc["source_scope"],
    }
    _write_json(output / "summary.json", summary)
    if identities != {name: source_fingerprint(path) for name, path in paths.items()}:
        raise ValueError("Frozen inputs changed during audit")
    if code != {str(path.relative_to(root)): source_fingerprint(path) for path in code_paths}:
        raise ValueError("Audit implementation changed during run")
    _write_json(output / "manifest.json", {
        "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "processed": {str(p.relative_to(destination)): source_fingerprint(p)
                      for p in sorted(destination.rglob("*")) if p.is_file()},
        "outputs": {p.name: source_fingerprint(p) for p in sorted(output.iterdir()) if p.is_file()},
    })
    logger.info("Completed evidence-only audit output=%s", output)
