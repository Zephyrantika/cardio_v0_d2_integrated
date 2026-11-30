"""Audit G2P Cardiac assertion-scoped increments; never alter graphs or rankings."""

from __future__ import annotations

import argparse
import json
import logging
import re
import runpy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pronto

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import (
    _mondo_mapping, build_disease_embargo, source_fingerprint,
)
from phenotype_network_v0.data.g2p import (
    PAIR, TRIPLE, assertion_phenotypes, canonicalize_assertions, disease_identifiers,
    gap_recovery, project_assertion_support, read_cardiac,
)
from phenotype_network_v0.data.gene_validity import hgnc_mapping
from phenotype_network_v0.data.orphadata import accounting, fold_scope
from phenotype_network_v0.logging_utils import configure_logging


def write_json(path: Path, value: Any) -> None:
    """Exclusively create one JSON run artifact."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def roots(config: dict[str, Any], run_id: str) -> tuple[Path, Path]:
    """Keep this evidence audit separate from protected data, code and prior runs."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    settings = config["g2p_audit"]
    if (settings["external_validation_policy"] != "never_read"
            or settings["phenotype_policy"] != "assertion_scoped_only"
            or settings["disease_policy"] != "all_supplied_identifiers_concordant"
            or settings["hierarchy_transfer"] != "forbidden"
            or set(settings["accepted_confidences"]) != {"definitive", "strong", "moderate"}):
        raise ValueError("Prespecified G2P policy changed")
    destinations = tuple((Path(settings[key]) / run_id).resolve()
                         for key in ("processed_dir", "outputs_dir"))
    protected = [Path(config["paths"][key]).resolve()
                 for key in ("raw", "interim", "folds", "graphs")]
    for section in ("gene_validity_audit", "orphadata_audit"):
        protected += [Path(config[section][key]).resolve()
                      for key in ("processed_dir", "outputs_dir")]
    protected += [Path(config["orphadata_audit"][key]).resolve()
                  for key in ("reference_data_dir", "reference_outputs_dir")]
    protected += [Path(config["project_root"]) / key
                  for key in ("src", "scripts", "tests", "configs", "docs", ".git")]
    for path in destinations:
        if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
            raise ValueError("Unsafe G2P destination")
    if destinations[0].is_relative_to(destinations[1]) or destinations[1].is_relative_to(destinations[0]):
        raise ValueError("Overlapping G2P destinations")
    return destinations


def input_paths(config: dict[str, Any]) -> dict[str, Path]:
    """Reuse only frozen evidence/folds; do not read held-out DG or external labels."""
    root = Path(config["project_root"])
    parent = runpy.run_path(str(root / "scripts/audit_orphadata.py"))
    paths = parent["input_paths"](config)
    settings = config["g2p_audit"]
    raw = Path(settings["raw_dir"])
    paths.update({f"g2p_{name}": raw / spec["filename"]
                  for name, spec in settings["sources"].items()})
    paths["g2p_license_bundle"] = raw / "site_licence_bundle.js"
    paths["g2p_manifest"] = raw / "manifest.json"
    data = Path(config["orphadata_audit"]["processed_dir"]) / settings["orphadata_run_id"]
    output = Path(config["orphadata_audit"]["outputs_dir"]) / settings["orphadata_run_id"]
    paths.update({f"orpha_{name}": output / (name + ".json")
                  for name in ("contract", "manifest", "summary")})
    for name in ("phenotype_decisions", "gene_decisions"):
        paths["orpha_" + name] = data / (name + ".parquet")
    for fold in range(int(config["number_of_folds"])):
        paths[f"orpha_fold_{fold}_projections"] = data / f"fold_{fold}/projection_decisions.parquet"
    return paths


def comparison_support(paths: dict[str, Path], fold: int) -> dict[str, pd.DataFrame]:
    """Compare against frozen positive support, not an assumed new weighted graph."""
    comparisons = {}
    for name in ("control", "clingen"):
        frame = pd.read_parquet(paths[f"fold_{fold}_{name}_edges"])
        comparisons[name] = frame.loc[frame.weight.gt(0), ["hpo_id", "gene_id"]].drop_duplicates()
    orpha = pd.read_parquet(paths[f"orpha_fold_{fold}_projections"])
    comparisons["prior_combined"] = pd.concat([
        comparisons["clingen"],
        orpha.loc[orpha.decision.eq("eligible"), ["hpo_id", "gene_id"]],
    ], ignore_index=True).drop_duplicates()
    return comparisons


def run_audit(config: dict[str, Any], run_id: str, logger: logging.Logger) -> dict[str, Any]:
    """Validate lineage and record all exclusion, gap and fold-specific decisions."""
    data, output = roots(config, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("G2P run already exists")
    root = Path(config["project_root"])
    settings = config["g2p_audit"]
    logger.info("Checking completed Orphadata lineage and independent support verification")
    parent_verifier = runpy.run_path(str(root / "scripts/verify_orphadata.py"))
    parent_verifier["verify"](config, settings["orphadata_run_id"])
    paths = input_paths(config)
    identities = {name: source_fingerprint(path) for name, path in paths.items()}
    snapshot = json.loads(paths["g2p_manifest"].read_text(encoding="utf-8"))
    if snapshot["license"] != "CC BY 4.0":
        raise ValueError("G2P license not confirmed")
    for name, resource in snapshot["resources"].items():
        if identities["g2p_" + name] != resource["resource"]:
            raise ValueError("Raw G2P snapshot changed")
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    code = [
        Path(__file__), root / "scripts/fetch_g2p.py", root / "scripts/verify_g2p.py",
        root / "src/phenotype_network_v0/data/g2p.py", root / "configs/g2p_audit.yaml",
        root / "src/phenotype_network_v0/data/background_expansion.py",
        root / "src/phenotype_network_v0/data/gene_validity.py",
        root / "src/phenotype_network_v0/data/orphadata.py",
        root / "src/phenotype_network_v0/config.py", root / "scripts/audit_orphadata.py",
    ]
    write_json(output / "contract.json", {
        "inputs": identities,
        "code": {p.relative_to(root).as_posix(): source_fingerprint(p) for p in code},
        "run_id": run_id, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phenotype_policy": "assertion_scoped_only",
        "disease_policy": "all_supplied_identifiers_concordant",
        "positive_confidences": sorted(settings["accepted_confidences"]),
        "adverse_policy": "any mapped G2P or ClinGen disputed/refuted pair vetoes G2P positives",
        "hierarchy_transfer": "forbidden", "heldout_dg_labels": "never_read",
        "external_validation": "never_read", "default_graph_modified": False,
        "ranking_evaluated": False,
        "comparison": "Unweighted evidence support; not a conflict-harmonized combined graph",
        "existing_profile_policy": "Qualified frozen same-disease HPOA/Orphadata only; G2P terms never transferred",
    })
    rows, malformed, parse_qc = read_cardiac(paths["g2p_cardiac"])
    ids = set()
    for mondo, mim in rows[["disease MONDO", "disease mim"]].itertuples(index=False, name=None):
        supplied, _ = disease_identifiers(mondo, mim)
        ids.update(supplied)
    ontology = pronto.Ontology(paths["mondo"], encoding="utf-8")
    raw_parents = pd.read_parquet(paths["raw_parents"])
    ids.update(raw_parents.original_disease_id)
    mapping = _mondo_mapping(ids, ontology)
    hgnc, hgnc_audit, hgnc_qc = hgnc_mapping(paths["hgnc"])
    clin = pd.read_parquet(paths["clingen_assertions"])
    adverse = set(clin.loc[
        clin.classification.isin({"Disputed", "Refuted"})
        & clin.disease_id.notna() & clin.gene_id.notna(), PAIR,
    ].itertuples(index=False, name=None))
    assertions = canonicalize_assertions(rows, mapping, hgnc, adverse)
    old_bad = raw_parents.loc[raw_parents.assertion_status.ne("positive_phenotype")].merge(
        mapping[["original_disease_id", "disease_id"]], on="original_disease_id",
        how="left", validate="m:1",
    )
    veto = set(old_bad.loc[old_bad.disease_id.notna(), ["disease_id", "hpo_id"]]
               .itertuples(index=False, name=None))
    orpha_p = pd.read_parquet(paths["orpha_phenotype_decisions"])
    veto.update(orpha_p.loc[
        orpha_p.decision.isin({
            "negative_or_zero_frequency", "unresolved_frequency",
            "conflicting_original_parent", "conflicting_frozen_hpoa_parent",
        }) & orpha_p.disease_id.notna(), ["disease_id", "hpo_id"],
    ].itertuples(index=False, name=None))
    parent_runner = runpy.run_path(str(root / "scripts/audit_orphadata.py"))
    phenotypes = assertion_phenotypes(
        assertions, pd.read_parquet(paths["hpo_nodes"]), pd.read_parquet(paths["obsolete"]),
        parent_runner["phenotype_descendants"](pd.read_parquet(paths["hpo_edges"])), veto,
    )
    eligible_a = assertions.loc[assertions.decision.eq("eligible")].copy()
    eligible_p = phenotypes.loc[phenotypes.decision.eq("eligible")].copy()
    old_p = pd.read_parquet(paths["parent_p"])
    old_p = old_p.loc[old_p.evidence_decision.eq("eligible_positive_parent")]
    old_g = pd.read_parquet(paths["source_genes"])
    orpha_g = pd.read_parquet(paths["orpha_gene_decisions"])
    prior_g = pd.concat([
        old_g[PAIR], pd.read_parquet(paths["clingen_pairs"])[PAIR],
        orpha_g.loc[orpha_g.decision.eq("eligible"), PAIR],
    ], ignore_index=True).drop_duplicates()
    prior_p = pd.concat([
        old_p[["disease_id", "hpo_id"]],
        orpha_p.loc[orpha_p.decision.eq("eligible"), ["disease_id", "hpo_id"]],
    ], ignore_index=True).drop_duplicates()
    old_g_keys = set(old_g[PAIR].itertuples(index=False, name=None))
    prior_g_keys = set(prior_g.itertuples(index=False, name=None))
    prior_p_keys = set(prior_p.itertuples(index=False, name=None))
    assertions["existing_old_dg"] = [k in old_g_keys for k in assertions[PAIR].itertuples(index=False, name=None)]
    assertions["existing_prior_combined_dg"] = [
        k in prior_g_keys for k in assertions[PAIR].itertuples(index=False, name=None)
    ]
    phenotypes["existing_prior_disease_hpo"] = [
        k in prior_p_keys for k in phenotypes[["disease_id", "hpo_id"]].itertuples(index=False, name=None)
    ]
    gaps = gap_recovery(pd.read_parquet(paths["gap_pairs"]), eligible_p)
    global_qc = {
        "eligible_assertions": len(eligible_a),
        "eligible_unique_dg_pairs": len(eligible_a[PAIR].drop_duplicates()),
        "novel_dg_pairs_vs_old": len(set(eligible_a[PAIR].itertuples(index=False, name=None)) - old_g_keys),
        "novel_dg_pairs_vs_prior_combined": len(
            set(eligible_a[PAIR].itertuples(index=False, name=None)) - prior_g_keys,
        ),
        "eligible_assertion_phenotype_rows": len(eligible_p),
        "eligible_unique_triples": len(eligible_p[TRIPLE].drop_duplicates()),
        "novel_disease_hpo_pairs_vs_prior_combined": len(
            set(eligible_p[["disease_id", "hpo_id"]].itertuples(index=False, name=None)) - prior_p_keys,
        ),
        "gap_pairs_input": len(gaps), "gap_diseases_input": int(gaps.disease_id.nunique()),
        "gap_pairs_same_disease_listing": int(gaps.same_disease_listed_hpo_count.gt(0).sum()),
        "gap_pairs_recovered_exact_assertion": int(gaps.recovered_exact_pair.sum()),
        "gap_diseases_recovered": int(gaps.loc[gaps.recovered_exact_pair].disease_id.nunique()),
        "mechanism_counts_eligible": {str(k): int(v) for k, v in
                                    eligible_a["molecular mechanism"].value_counts().items()},
        "allelic_requirement_counts_eligible": {str(k): int(v) for k, v in
                                             eligible_a["allelic requirement"].value_counts().items()},
        "eligible_assertions_no_usable_hpo": len(set(eligible_a.assertion_key) - set(eligible_p.assertion_key)),
    }
    for name, frame in {
        "assertion_decisions": assertions, "phenotype_decisions": phenotypes,
        "malformed_rows": malformed, "disease_mapping": mapping,
        "hgnc_mapping_audit": hgnc_audit, "gap_recovery": gaps,
    }.items():
        frame.to_parquet(data / f"{name}.parquet", index=False)
    assignments = pd.read_parquet(paths["assignments"])
    benchmark = set(assignments.disease_id)
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    fold_qc = []
    for fold in range(int(config["number_of_folds"])):
        prefix = f"fold_{fold}_"
        train, val, test = (set(paths[prefix + part].read_text().split())
                            for part in ("train", "val", "test"))
        if train & (val | test) or val & test or train | val | test != benchmark:
            raise ValueError("Frozen folds inconsistent")
        blocked = set(pd.read_parquet(paths[prefix + "blocked"]).disease_id)
        if blocked != set(build_disease_embargo(val | test, assignments, ontology).disease_id):
            raise ValueError("Frozen embargo changed")
        strict_train = train - blocked
        scoped = {
            name: fold_scope(frame, blocked, benchmark, strict_train)
            for name, frame in (("assertion", eligible_a), ("phenotype", eligible_p), ("gap", gaps))
        }
        folder = data / f"fold_{fold}"
        folder.mkdir()
        for name, frame in scoped.items():
            frame.to_parquet(folder / f"{name}_scope.parquet", index=False)
        permitted = scoped["phenotype"].loc[scoped["phenotype"].scope_decision.eq("permitted")]
        permitted_a = scoped["assertion"].loc[scoped["assertion"].scope_decision.eq("permitted")]
        control_p = pd.read_parquet(paths[prefix + "control_p"])
        profiles = control_p[["disease_id", "hpo_id"]].drop_duplicates().assign(
            profile_origin="g2p_dg_frozen_hpoa", profile_identity="frozen_hpoa_canonical_profile",
        )
        orpha_eligible = orpha_p.loc[orpha_p.decision.eq("eligible")]
        orpha_scoped = fold_scope(orpha_eligible, blocked, benchmark, strict_train)
        orpha_profiles = orpha_scoped.loc[
            orpha_scoped.scope_decision.eq("permitted"),
            ["disease_id", "hpo_id", "original_disease_id"],
        ].drop_duplicates().rename(columns={"original_disease_id": "profile_identity"})
        orpha_profiles["profile_origin"] = "g2p_dg_frozen_orphadata"
        profiles = pd.concat([profiles, orpha_profiles], ignore_index=True)
        if set(profiles.disease_id) & (blocked | (benchmark - strict_train)):
            raise ValueError("Forbidden existing phenotype profile")
        profiles.to_parquet(folder / "existing_qualified_profiles.parquet", index=False)
        projected, qc = project_assertion_support(
            permitted, pd.read_parquet(paths[prefix + "ic"]), candidates,
            comparison_support(paths, fold), permitted_a, profiles,
        )
        forbidden = int(projected.disease_id.isin(blocked | (benchmark - strict_train)).sum())
        if forbidden:
            raise ValueError("Forbidden G2P evidence projection")
        gap = scoped["gap"]
        exact = set(projected.loc[projected.decision.eq("eligible"), PAIR]
                    .itertuples(index=False, name=None))
        gap["effective_candidate_support"] = [
            k in exact for k in gap[PAIR].itertuples(index=False, name=None)
        ]
        gap.to_parquet(folder / "gap_scope.parquet", index=False)
        qc.update({
            "fold": fold, "forbidden_projection_rows": forbidden,
            "gap_pairs_recovered_and_scope_permitted": int((
                gap.recovered_exact_pair & gap.scope_decision.eq("permitted")
            ).sum()),
            "gap_pairs_with_effective_support": int(gap.effective_candidate_support.sum()),
            "scope_accounting": {
                name: {
                    "input_records": len(frame),
                    "output_records": int(frame.scope_decision.eq("permitted").sum()),
                    "removed_records": int(frame.scope_decision.ne("permitted").sum()),
                    "unresolved_identifiers": 0,
                    "decisions": {str(k): int(v) for k, v in frame.scope_decision.value_counts().items()},
                } for name, frame in scoped.items()
            },
        })
        projected.to_parquet(folder / "projection_decisions.parquet", index=False)
        write_json(folder / "qc.json", qc)
        fold_qc.append(qc)
        logger.info("fold=%d new_vs_control=%d beyond_prior_combined=%d new_candidates=%d recovered=%d",
                    fold, qc["new_support_vs_control"], qc["new_support_vs_prior_combined"],
                    qc["new_annotated_candidates_vs_prior_combined"],
                    qc["gap_pairs_with_effective_support"])
    summary = {
        "parse": parse_qc, "assertions": accounting(assertions),
        "phenotypes": accounting(phenotypes), "hgnc": hgnc_qc,
        "global": global_qc, "folds": fold_qc, "default_graph_modified": False,
        "ranking_evaluated": False, "independent_validation": False,
        "interpretation": "Assertion-scoped positive support only; unknown mechanism is not a causal claim",
    }
    write_json(output / "summary.json", summary)
    if identities != {name: source_fingerprint(path) for name, path in paths.items()}:
        raise ValueError("Input changed during G2P audit")
    write_json(output / "manifest.json", {
        "status": "complete",
        **{name: {p.relative_to(folder).as_posix(): source_fingerprint(p)
                  for p in sorted(folder.rglob("*")) if p.is_file()}
           for name, folder in (("processed", data), ("outputs", output))},
    })
    return summary


def main() -> None:
    """Run a new independent non-overwriting audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/g2p_audit.yaml"))
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run_audit(load_config(args.config), args.run_id, configure_logging(logger_name=__name__))


if __name__ == "__main__":
    main()
