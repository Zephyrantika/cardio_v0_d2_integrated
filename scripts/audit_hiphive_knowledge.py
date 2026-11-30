"""Audit existing HiPhive human knowledge without importing it into a graph."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import runpy
from typing import Any

import pandas as pd
import pronto

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import (
    _mondo_mapping, build_disease_embargo, source_fingerprint,
)
from phenotype_network_v0.data.gene_validity import hgnc_mapping
from phenotype_network_v0.data.hiphive_knowledge import (
    PAIR, PHENO, TRIPLE, explode_profiles, gap_diagnostics, original_identity,
    parent_evidence, qualify_genes, qualify_phenotypes, same_identity_triples,
    support_diagnostics,
)
from phenotype_network_v0.data.orphadata import accounting, fold_scope
from phenotype_network_v0.logging_utils import configure_logging

CODE_PATHS = (
    "scripts/export_hiphive_knowledge.py", "scripts/audit_hiphive_knowledge.py",
    "scripts/verify_hiphive_knowledge.py",
    "src/phenotype_network_v0/data/hiphive_knowledge.py",
    "configs/hiphive_knowledge_audit.yaml", "tests/data/test_hiphive_knowledge.py",
)


def write_json(path: Path, value: Any) -> None:
    """Create an artifact without replacing a previous run."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def roots(config: dict[str, Any], run_id: str) -> tuple[Path, Path]:
    """Require separate new audit directories, away from frozen inputs."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    settings = config["hiphive_knowledge_audit"]
    if (settings["external_validation_policy"] != "never_read"
            or settings["hierarchy_transfer"] != "forbidden"
            or settings["novel_unverified_assertions"] != "quarantine"
            or settings["redistribution"] != "not_authorized_by_this_audit"):
        raise ValueError("Prespecified evidence policy changed")
    destinations = tuple((Path(settings[key]) / run_id).resolve()
                         for key in ("processed_dir", "outputs_dir"))
    protected = [Path(config["paths"][key]).resolve()
                 for key in ("raw", "interim", "folds", "graphs")]
    for section in ("gene_validity_audit", "orphadata_audit", "g2p_audit"):
        protected += [Path(config[section][key]).resolve()
                      for key in ("processed_dir", "outputs_dir")]
    protected += [Path(config["orphadata_audit"][key]).resolve()
                  for key in ("reference_data_dir", "reference_outputs_dir")]
    protected += [Path(config["project_root"]) / key
                  for key in ("src", "scripts", "tests", "configs", "docs", ".git")]
    for path in destinations:
        if any(path == p or path.is_relative_to(p) or p.is_relative_to(path)
               for p in protected):
            raise ValueError("Unsafe audit destination")
    if destinations[0].is_relative_to(destinations[1]) or destinations[1].is_relative_to(destinations[0]):
        raise ValueError("Overlapping audit destinations")
    return destinations


def input_paths(config: dict[str, Any], export_id: str) -> dict[str, Path]:
    """Whitelist frozen evidence and splits, never external or held-out DG labels."""
    root = Path(config["project_root"])
    parent = runpy.run_path(str(root / "scripts/audit_g2p.py"))
    paths = parent["input_paths"](config)
    settings = config["hiphive_knowledge_audit"]
    g2p_data = Path(config["g2p_audit"]["processed_dir"]) / settings["g2p_run_id"]
    g2p_out = Path(config["g2p_audit"]["outputs_dir"]) / settings["g2p_run_id"]
    for name in ("contract", "manifest", "summary"):
        paths["prior_g2p_" + name] = g2p_out / f"{name}.json"
    for name in ("assertion_decisions", "phenotype_decisions"):
        paths["prior_g2p_" + name] = g2p_data / f"{name}.parquet"
    for fold in range(int(config["number_of_folds"])):
        paths[f"g2p_fold_{fold}_projections"] = g2p_data / f"fold_{fold}/projection_decisions.parquet"
    exporter = runpy.run_path(str(root / "scripts/export_hiphive_knowledge.py"))
    folder = exporter["destination"](config, export_id)
    for name in ("contract", "manifest", "summary", "source_metadata"):
        paths["export_" + name] = folder / f"{name}.json"
    for name in ("disease", "disease_hp", "metadata", "schema_tables", "schema_columns"):
        paths["export_" + name] = folder / f"{name}.parquet"
    return paths


def validate_export(config: dict[str, Any], folder: Path) -> None:
    """Check the entire read-only export and frozen importer implementation."""
    manifest = json.loads((folder / "manifest.json").read_text())
    contract = json.loads((folder / "contract.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    if manifest["status"] != "complete" or not summary["database_unchanged_sha256"]:
        raise ValueError("Incomplete or mutated database export")
    for name, fingerprint in manifest["artifacts"].items():
        if source_fingerprint(folder / name) != fingerprint:
            raise ValueError(f"Changed export artifact: {name}")
    for name, fingerprint in contract["code"].items():
        if source_fingerprint(Path(config["project_root"]) / name) != fingerprint:
            raise ValueError(f"Export implementation changed: {name}")


def comparison_support(config: dict[str, Any], paths: dict[str, Path], fold: int) -> dict[str, pd.DataFrame]:
    """Include G2P's assertion-scoped support only as previously materialized."""
    parent = runpy.run_path(str(Path(config["project_root"]) / "scripts/audit_g2p.py"))
    comparisons = parent["comparison_support"](paths, fold)
    g2p = pd.read_parquet(paths[f"g2p_fold_{fold}_projections"])
    comparisons["all_prior"] = pd.concat([
        comparisons.pop("prior_combined"),
        g2p.loc[g2p.decision.eq("eligible"), ["hpo_id", "gene_id"]],
    ], ignore_index=True).drop_duplicates()
    return comparisons


def _keys(frame: pd.DataFrame, columns: list[str]) -> set[tuple]:
    return set(frame[columns].itertuples(index=False, name=None))


def run_audit(
    config: dict[str, Any], run_id: str, export_id: str, logger: logging.Logger,
) -> dict[str, Any]:
    """Record raw differences, corroboration, exact-model gaps and strict-fold gates."""
    data, output = roots(config, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("Audit run already exists")
    root = Path(config["project_root"])
    settings = config["hiphive_knowledge_audit"]
    logger.info("stage=verify_frozen_lineage")
    runpy.run_path(str(root / "scripts/verify_g2p.py"))["verify"](config, settings["g2p_run_id"])
    paths = input_paths(config, export_id)
    validate_export(config, paths["export_contract"].parent)
    identities = {name: source_fingerprint(path) for name, path in paths.items()}
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", {
        "run_id": run_id, "export_id": export_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": identities,
        "code": {p: source_fingerprint(root / p) for p in CODE_PATHS},
        "heldout_dg_labels": "never_read", "external_validation": "never_read",
        "hierarchy_transfer": "forbidden", "novel_unverified_assertions": "quarantine",
        "phenotype_policy": "exact original disease ID and positive frozen HPOA/Orphadata parent; conflicts vetoed",
        "dg_policy": "TYPE D, approved NCBI gene and corroborated frozen canonical pair; adverse pairs vetoed",
        "redistribution": "not authorized; biological eligibility is not a license grant",
        "comparison": "Unweighted positive support, not a harmonized combined graph",
        "default_graph_modified": False, "ranking_evaluated": False,
    })
    logger.info("stage=canonicalize_human_records")
    raw_g = pd.read_parquet(paths["export_disease"])
    raw_p = pd.read_parquet(paths["export_disease_hp"])
    orpha_p = pd.read_parquet(paths["orpha_phenotype_decisions"])
    orpha_g = pd.read_parquet(paths["orpha_gene_decisions"])
    g2p_g = pd.read_parquet(paths["prior_g2p_assertion_decisions"])
    old_p = pd.read_parquet(paths["parent_p"])
    old_p = old_p.loc[old_p.evidence_decision.eq("eligible_positive_parent")]
    old_g = pd.read_parquet(paths["source_genes"])
    parents = parent_evidence(pd.read_parquet(paths["raw_parents"]), orpha_p)
    original_ids = set(parents.original_disease_id)
    original_ids.update(raw_g.DISEASE_ID.map(original_identity))
    original_ids.update(raw_p.DISEASE_ID.map(original_identity))
    ontology = pronto.Ontology(paths["mondo"], encoding="utf-8")
    mapping = _mondo_mapping(original_ids, ontology)
    hgnc, hgnc_audit, hgnc_qc = hgnc_mapping(paths["hgnc"])
    prior_g = pd.concat([
        old_g[PAIR], pd.read_parquet(paths["clingen_pairs"])[PAIR],
        orpha_g.loc[orpha_g.decision.eq("eligible"), PAIR],
        g2p_g.loc[g2p_g.decision.eq("eligible"), PAIR],
    ], ignore_index=True).drop_duplicates()
    prior_p = pd.concat([
        old_p[PHENO], orpha_p.loc[orpha_p.decision.eq("eligible"), PHENO],
    ], ignore_index=True).drop_duplicates()
    clin = pd.read_parquet(paths["clingen_assertions"])
    adverse = _keys(clin.loc[
        clin.classification.isin({"Disputed", "Refuted"})
        & clin.disease_id.notna() & clin.gene_id.notna(),
    ], PAIR)
    adverse |= _keys(g2p_g.loc[
        g2p_g.adverse_pair & g2p_g.disease_id.notna() & g2p_g.gene_id.notna(),
    ], PAIR)
    descendants = runpy.run_path(str(root / "scripts/audit_orphadata.py"))["phenotype_descendants"](
        pd.read_parquet(paths["hpo_edges"]),
    )
    genes = qualify_genes(raw_g, mapping, set(hgnc.gene_id), _keys(prior_g, PAIR), adverse)
    phenotypes = qualify_phenotypes(
        explode_profiles(raw_p), mapping, pd.read_parquet(paths["hpo_nodes"]),
        pd.read_parquet(paths["obsolete"]), descendants, parents,
    )
    old_dg, prior_dg, old_ph, prior_ph = (
        _keys(frame, columns)
        for frame, columns in ((old_g, PAIR), (prior_g, PAIR), (old_p, PHENO), (prior_p, PHENO))
    )
    for name, keys in (("old", old_dg), ("all_prior", prior_dg)):
        genes["existing_" + name + "_dg"] = [
            key in keys for key in genes[PAIR].itertuples(index=False, name=None)
        ]
    for name, keys in (("old", old_ph), ("all_prior", prior_ph)):
        phenotypes["existing_" + name + "_disease_hpo"] = [
            key in keys for key in phenotypes[PHENO].itertuples(index=False, name=None)
        ]
    triples = same_identity_triples(genes, phenotypes)
    gaps = gap_diagnostics(pd.read_parquet(paths["gap_pairs"]), genes, phenotypes, triples)
    mapped_g = genes.loc[genes.disease_id.notna() & genes.gene_id.notna()]
    mapped_p = phenotypes.loc[phenotypes.disease_id.notna() & phenotypes.is_phenotypic_abnormality]
    valid_g = genes.loc[genes.decision.eq("eligible")]
    valid_p = phenotypes.loc[phenotypes.decision.eq("eligible")]
    global_qc = {
        "database_dg_rows": len(genes), "database_phenotype_profiles": len(raw_p),
        "disease_type_counts": {str(k): int(v) for k, v in genes.TYPE.value_counts().items()},
        "mapped_raw_dg_pairs": len(_keys(mapped_g, PAIR)),
        "mapped_raw_disease_abnormality_pairs": len(_keys(mapped_p, PHENO)),
        "raw_dg_pairs_not_in_all_prior": len(_keys(mapped_g, PAIR) - prior_dg),
        "raw_abnormality_pairs_not_in_all_prior": len(_keys(mapped_p, PHENO) - prior_ph),
        "corroborated_dg_pairs": len(_keys(valid_g, PAIR)),
        "corroborated_abnormality_pairs": len(_keys(valid_p, PHENO)),
        "corroborated_new_dg_pairs_vs_all_prior": len(_keys(valid_g, PAIR) - prior_dg),
        "corroborated_new_abnormality_pairs_vs_all_prior": len(_keys(valid_p, PHENO) - prior_ph),
        "eligible_exact_original_triples": len(triples.loc[triples.decision.eq("eligible")]),
        "gap_pairs_input": len(gaps), "gap_diseases_input": int(gaps.disease_id.nunique()),
        "gap_pairs_with_any_database_hpo_listing": int(gaps.database_listed_hpo_count.gt(0).sum()),
        "gap_pairs_with_database_abnormality_listing": int(gaps.database_listed_abnormality_count.gt(0).sum()),
        "gap_pairs_with_exact_database_dg_model": int(gaps.exact_database_dg_model.sum()),
        "gap_pairs_with_exact_model_and_raw_hpo": int(gaps.exact_database_model_with_listed_hpo.sum()),
        "gap_pairs_recovered_verified": int(gaps.recovered_verified_exact_model.sum()),
        "gap_diseases_recovered_verified": int(gaps.loc[gaps.recovered_verified_exact_model].disease_id.nunique()),
        "gene_models_without_any_original_profile": int(
            (~genes.original_disease_id.isin(phenotypes.original_disease_id)).sum(),
        ),
        "phenotype_rows_without_any_original_gene_model": int(
            (~phenotypes.original_disease_id.isin(genes.original_disease_id)).sum(),
        ),
    }
    for name, frame in {
        "gene_decisions": genes, "phenotype_decisions": phenotypes,
        "triple_decisions": triples, "disease_mapping": mapping,
        "corroborating_parent_assertions": parents, "gap_recovery": gaps,
        "hgnc_mapping_audit": hgnc_audit,
    }.items():
        frame.to_parquet(data / f"{name}.parquet", index=False)
    assignments = pd.read_parquet(paths["assignments"])
    benchmark = set(assignments.disease_id)
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    folds = []
    for fold in range(int(config["number_of_folds"])):
        logger.info("stage=strict_support_audit fold=%d", fold)
        prefix = f"fold_{fold}_"
        train, val, test = (set(paths[prefix + part].read_text().split())
                            for part in ("train", "val", "test"))
        if train & (val | test) or val & test or train | val | test != benchmark:
            raise ValueError("Frozen folds inconsistent")
        blocked = set(pd.read_parquet(paths[prefix + "blocked"]).disease_id)
        if blocked != set(build_disease_embargo(val | test, assignments, ontology).disease_id):
            raise ValueError("Frozen embargo changed")
        strict_train = train - blocked
        scoped = fold_scope(triples, blocked, benchmark, strict_train)
        projected, qc = support_diagnostics(
            scoped, pd.read_parquet(paths[prefix + "ic"]), candidates,
            comparison_support(config, paths, fold),
        )
        usable = projected.loc[projected.projection_decision.eq("eligible")]
        forbidden = int(usable.disease_id.isin(blocked | (benchmark - strict_train)).sum())
        if forbidden:
            raise ValueError("Forbidden HiPhive evidence projection")
        gap = fold_scope(gaps, blocked, benchmark, strict_train)
        effective = _keys(usable, PAIR)
        gap["effective_candidate_support"] = [
            key in effective for key in gap[PAIR].itertuples(index=False, name=None)
        ]
        qc.update({
            "fold": fold, "forbidden_eligible_projection_rows": forbidden,
            "gap_pairs_recovered_and_scope_permitted": int((
                gap.recovered_verified_exact_model & gap.scope_decision.eq("permitted")
            ).sum()),
            "gap_pairs_with_effective_support": int(gap.effective_candidate_support.sum()),
            "scope_decisions": {str(k): int(v) for k, v in scoped.scope_decision.value_counts().items()},
        })
        folder = data / f"fold_{fold}"
        folder.mkdir()
        projected.to_parquet(folder / "projection_decisions.parquet", index=False)
        gap.to_parquet(folder / "gap_scope.parquet", index=False)
        write_json(folder / "qc.json", qc)
        folds.append(qc)
        logger.info("fold=%d new_support_vs_all_prior=%d new_candidates=%d gap_recovery=%d",
                    fold, qc["new_support_vs_all_prior"],
                    qc["new_annotated_candidates_vs_all_prior"],
                    qc["gap_pairs_with_effective_support"])
    summary = {
        "genes": accounting(genes), "phenotypes": accounting(phenotypes),
        "triples": accounting(triples), "hgnc": hgnc_qc, "global": global_qc,
        "folds": folds, "default_graph_modified": False, "ranking_evaluated": False,
        "independent_validation": False,
        "interpretation": "Raw differences are retrieval leads, not verified new positive evidence",
        "redistribution": "not authorized by this audit",
    }
    write_json(output / "summary.json", summary)
    if identities != {name: source_fingerprint(path) for name, path in paths.items()}:
        raise ValueError("Frozen input changed during audit")
    write_json(output / "manifest.json", {
        "status": "complete",
        **{name: {p.relative_to(folder).as_posix(): source_fingerprint(p)
                  for p in sorted(folder.rglob("*")) if p.is_file()}
           for name, folder in (("processed", data), ("outputs", output))},
    })
    return summary


def main() -> None:
    """Audit a frozen export with a fresh non-overwriting run ID."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hiphive_knowledge_audit.yaml"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--export-id", required=True)
    args = parser.parse_args()
    run_audit(load_config(args.config), args.run_id, args.export_id,
              configure_logging(logger_name=__name__))


if __name__ == "__main__":
    main()
