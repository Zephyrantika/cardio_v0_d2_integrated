"""Audit Orphadata increment independently of default graphs and ranking models."""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pronto

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import (
    _mondo_mapping, build_disease_embargo, source_fingerprint,
)
from phenotype_network_v0.data.gene_validity import hgnc_mapping
from phenotype_network_v0.data.orphadata import (
    PAIR, PHENO, accounting, canonicalize_genes, canonicalize_phenotypes,
    fold_scope, parse_product, project_increment,
)
from phenotype_network_v0.data.phenotype_gaps import validate_source_artifacts
from phenotype_network_v0.logging_utils import configure_logging


def write_json(path: Path, value: Any) -> None:
    """Exclusively create a run artifact."""
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def roots(config: dict[str, Any], run_id: str) -> tuple[Path, Path]:
    """Require dedicated, separate output roots, never raw or historical artifacts."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    settings = config["orphadata_audit"]
    if (settings["external_validation_policy"] != "never_read"
            or settings["hierarchy_transfer"] != "forbidden"
            or settings["association_policy"] != "assessed_germline_disease_causing_only"
            or settings["frequency_policy"] != "hpo_category_midpoints_unknown_excluded"):
        raise ValueError("Prespecified Orphadata policies changed")
    destinations = tuple((Path(settings[name]) / run_id).resolve()
                         for name in ("processed_dir", "outputs_dir"))
    protected = [Path(config["paths"][name]).resolve() for name in ("raw", "folds", "interim", "graphs")]
    protected += [Path(settings[name]).resolve() for name in (
        "reference_data_dir", "reference_outputs_dir",
    )]
    protected += [Path(config["gene_validity_audit"][name]).resolve()
                  for name in ("processed_dir", "outputs_dir")]
    protected += [Path(config["project_root"]) / name
                  for name in ("src", "scripts", "configs", "tests", ".git", "docs")]
    for path in destinations:
        if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
            raise ValueError("Unsafe Orphadata destination")
    if any(destinations[0].is_relative_to(p) or p.is_relative_to(destinations[0])
           for p in destinations[1:]):
        raise ValueError("Run destinations overlap")
    return destinations


def input_paths(config: dict[str, Any]) -> dict[str, Path]:
    """Only import allowlisted data; external validation and held-out DG are absent."""
    settings = config["orphadata_audit"]
    raw = Path(settings["raw_dir"])
    paths = {name: raw / spec["filename"] for name, spec in settings["sources"].items()}
    processed, folds = (Path(config["paths"][name]) for name in ("processed", "folds"))
    parent = Path(config["gene_validity_audit"]["processed_dir"]) / settings["clingen_run_id"]
    parent_out = Path(config["gene_validity_audit"]["outputs_dir"]) / settings["clingen_run_id"]
    background = Path(config["background_expansion"]["data_dir"])
    paths.update({
        "snapshot_manifest": raw / "manifest.json",
        "mondo": Path(config["mondo"]["ontology_file"]),
        "hgnc": Path(config["gene_validity_audit"]["raw_dir"]) / "hgnc_complete_set.txt",
        "hpo_nodes": processed / "hpo_nodes.parquet", "hpo_edges": processed / "hpo_edges.parquet",
        "obsolete": Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet",
        "source_genes": background / "source_genes.parquet",
        "parent_p": parent / "phenotype_parent_decisions.parquet",
        "raw_parents": parent / "raw_parent_assertion_audit.parquet",
        "clingen_pairs": parent / "eligible_disease_gene_pairs.parquet",
        "clingen_assertions": parent / "assertion_decisions.parquet",
        "parent_contract": parent_out / "contract.json", "parent_manifest": parent_out / "manifest.json",
        "gap_pairs": processed / "phenotype_gaps" / settings["gap_run_id"] / "gap_pair_audit.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        "reference_preparation": Path(settings["reference_outputs_dir"]) / "preparation.json",
    })
    for fold in range(int(config["number_of_folds"])):
        for name, path in {
            "blocked": background / f"fold_{fold}/embargo.parquet",
            "ic": background / f"fold_{fold}/train_hpo_ic.parquet",
            **{part: folds / f"fold_{fold}/{part}_diseases.txt" for part in ("train", "val", "test")},
            **{f"control_{name}": Path(settings["reference_data_dir"])
               / f"fold_{fold}/matched_control/{filename}.parquet" for name, filename in {
                   "p": "phenotype_sources", "g": "gene_sources", "edges": "phenotype_gene_edges",
               }.items()},
            "clingen_edges": Path(settings["reference_data_dir"])
            / f"fold_{fold}/plus_clingen/phenotype_gene_edges.parquet",
        }.items():
            paths[f"fold_{fold}_{name}"] = path
    return paths


def phenotype_descendants(edges: pd.DataFrame) -> set[str]:
    """Traverse only frozen HPO is-a edges; exclude inheritance/onset/clinical modifiers."""
    children = edges.groupby("parent_hpo_id").child_hpo_id.agg(list).to_dict()
    found, pending = {"HP:0000118"}, ["HP:0000118"]
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in found:
                found.add(child)
                pending.append(child)
    return found - {"HP:0000118"}


def run_audit(config: dict[str, Any], run_id: str, logger: logging.Logger) -> dict[str, Any]:
    """Freeze lineage, import sources, and count strictly allowed support increments."""
    data, output = roots(config, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("Orphadata audit refuses to overwrite an existing run")
    settings = config["orphadata_audit"]
    paths = input_paths(config)
    parent_data = paths["clingen_pairs"].parent
    parent_out = paths["parent_contract"].parent
    parent_contract = validate_source_artifacts(parent_data, parent_out, Path(config["project_root"]))
    if source_fingerprint(paths["mondo"]) != parent_contract["inputs"]["mondo"]:
        raise ValueError("Frozen MONDO changed")
    # Reference artifacts are checked against the completed experiment preparation.
    preparation = json.loads(paths["reference_preparation"].read_text())
    if preparation["status"] != "complete":
        raise ValueError("Matched reference preparation incomplete")
    for name, path in paths.items():
        if "_control_" in name or name.endswith("_clingen_edges"):
            relative = path.relative_to(Path(settings["reference_data_dir"])).as_posix()
            if source_fingerprint(path) != preparation["artifacts"][relative]:
                raise ValueError(f"Frozen reference changed: {relative}")
    identities = {name: source_fingerprint(path) for name, path in paths.items()}
    snapshot = json.loads(paths["snapshot_manifest"].read_text())
    for name, entry in snapshot["resources"].items():
        if identities[name] != entry["resource"]:
            raise ValueError(f"Raw snapshot changed: {name}")
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    root = Path(config["project_root"])
    code_files = [
        Path(__file__), root / "scripts/fetch_orphadata.py", root / "scripts/verify_orphadata.py",
        root / "src/phenotype_network_v0/data/orphadata.py",
        root / "src/phenotype_network_v0/data/background_expansion.py",
        root / "src/phenotype_network_v0/data/gene_validity.py",
        root / "src/phenotype_network_v0/config.py", root / "configs/orphadata_audit.yaml",
    ]
    write_json(output / "contract.json", {
        "run_id": run_id, "inputs": identities,
        "code": {p.relative_to(root).as_posix(): source_fingerprint(p) for p in code_files},
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in settings.items()},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_validation": "never_read", "heldout_dg_labels": "never_read",
        "hierarchy_transfer": "forbidden", "default_graph_modified": False,
        "ranking_or_performance_evaluation": False,
        "comparison": "Unweighted support vs frozen matched control and +ClinGen",
        "temporal_holdout": "not claimed; Orphadata root date 2026-06-23, retrieved 2026-10-20",
    })
    logger.info("Parsing complete Orphadata XML products")
    p_raw, p_parents = parse_product(paths["phenotypes"], "phenotypes")
    g_raw, g_parents = parse_product(paths["genes"], "genes")
    ontology = pronto.Ontology(paths["mondo"], encoding="utf-8")
    raw_parent = pd.read_parquet(paths["raw_parents"])
    old_bad = raw_parent.loc[raw_parent.assertion_status.ne("positive_phenotype")].copy()
    mapping = _mondo_mapping(
        set(p_raw.original_disease_id) | set(g_raw.original_disease_id)
        | set(old_bad.original_disease_id), ontology,
    )
    old_bad = old_bad.merge(mapping[["original_disease_id", "disease_id"]],
                            on="original_disease_id", how="left", validate="m:1")
    hgnc, gene_map_audit, gene_qc = hgnc_mapping(paths["hgnc"])
    p = canonicalize_phenotypes(
        p_raw, mapping, pd.read_parquet(paths["hpo_nodes"]), pd.read_parquet(paths["obsolete"]),
        phenotype_descendants(pd.read_parquet(paths["hpo_edges"])), old_bad,
    )
    assertions = pd.read_parquet(paths["clingen_assertions"])
    adverse = set(map(tuple, assertions.loc[
        assertions.classification.isin({"Disputed", "Refuted"})
        & assertions.disease_id.notna() & assertions.gene_id.notna(), PAIR,
    ].to_numpy()))
    g = canonicalize_genes(g_raw, mapping, hgnc, adverse)
    eligible_p, eligible_g = (f.loc[f.decision.eq("eligible")].copy() for f in (p, g))
    old_p = pd.read_parquet(paths["parent_p"])
    old_p = old_p.loc[old_p.evidence_decision.eq("eligible_positive_parent")]
    old_g = pd.read_parquet(paths["source_genes"])
    old_p_keys = pd.MultiIndex.from_frame(old_p[PHENO].drop_duplicates())
    p["existing_canonical_phenotype"] = pd.MultiIndex.from_frame(p[PHENO]).isin(old_p_keys)
    old_g_keys = pd.MultiIndex.from_frame(old_g[PAIR].drop_duplicates())
    g["existing_canonical_dg"] = pd.MultiIndex.from_frame(g[PAIR]).isin(old_g_keys)
    clingen = pd.read_parquet(paths["clingen_pairs"])
    gaps = pd.read_parquet(paths["gap_pairs"])
    gaps["orpha_positive_hpo_count"] = gaps.disease_id.map(
        eligible_p.groupby("disease_id").hpo_id.nunique(),
    ).fillna(0).astype(int)
    gaps["recovered_same_identity"] = gaps.orpha_positive_hpo_count.gt(0)
    global_summary = {
        "qualified_orphadata_pheno_pairs": len(eligible_p[PHENO].drop_duplicates()),
        "novel_canonical_pheno_pairs": len(p.loc[
            p.decision.eq("eligible") & ~p.existing_canonical_phenotype, PHENO,
        ].drop_duplicates()),
        "qualified_orphadata_dg_pairs": len(eligible_g[PAIR].drop_duplicates()),
        "novel_canonical_dg_pairs": len(g.loc[
            g.decision.eq("eligible") & ~g.existing_canonical_dg, PAIR,
        ].drop_duplicates()),
        "gap_pairs_input": len(gaps), "gap_diseases_input": int(gaps.disease_id.nunique()),
        "gap_pairs_recovered": int(gaps.recovered_same_identity.sum()),
        "gap_diseases_recovered": int(gaps.loc[gaps.recovered_same_identity].disease_id.nunique()),
        "gap_pairs_unrecovered": int((~gaps.recovered_same_identity).sum()),
    }
    for name, frame in {
        "phenotype_decisions": p, "gene_decisions": g, "phenotype_disorders": p_parents,
        "gene_disorders": g_parents, "disease_mapping": mapping, "hgnc_mapping_audit": gene_map_audit,
        "gap_recovery": gaps,
    }.items():
        frame.to_parquet(data / f"{name}.parquet", index=False)
    assignments = pd.read_parquet(paths["assignments"])
    benchmark = set(assignments.disease_id)
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    fold_summaries = []
    for fold in range(int(config["number_of_folds"])):
        prefix = f"fold_{fold}_"
        train, val, test = (
            set(paths[prefix + part].read_text().split()) for part in ("train", "val", "test")
        )
        if train & (val | test) or val & test or train | val | test != benchmark:
            raise ValueError("Frozen folds inconsistent")
        blocked = set(pd.read_parquet(paths[prefix + "blocked"]).disease_id)
        if blocked != set(build_disease_embargo(val | test, assignments, ontology).disease_id):
            raise ValueError("Frozen embargo changed")
        strict_train = train - blocked
        scoped = [fold_scope(frame, blocked, benchmark, strict_train)
                  for frame in (eligible_p, eligible_g, clingen, gaps)]
        new_p, new_g, clin, gap = scoped
        folder = data / f"fold_{fold}"
        folder.mkdir()
        for name, frame in zip(("phenotype_scope", "gene_scope", "clingen_scope", "gap_scope"), scoped):
            frame.to_parquet(folder / f"{name}.parquet", index=False)
        allowed_p, allowed_g, allowed_c = [
            frame.loc[frame.scope_decision.eq("permitted")] for frame in (new_p, new_g, clin)
        ]
        control_p = pd.read_parquet(paths[prefix + "control_p"])
        control_g = pd.read_parquet(paths[prefix + "control_g"])
        for frame in (control_p, control_g, allowed_p, allowed_g, allowed_c):
            if set(frame.disease_id) & (blocked | (benchmark - strict_train)):
                raise ValueError("Forbidden evidence source")
        projected, qc = project_increment(
            control_p, control_g, allowed_c, allowed_p, allowed_g,
            pd.read_parquet(paths[prefix + "ic"]), candidates,
            pd.read_parquet(paths[prefix + "control_edges"]),
            pd.read_parquet(paths[prefix + "clingen_edges"]),
        )
        forbidden = int(projected.disease_id.isin(blocked | (benchmark - strict_train)).sum())
        if forbidden:
            raise ValueError("Projection leakage")
        qc.update({
            "fold": fold, "forbidden_projection_rows": forbidden,
            "gap_pairs_recovered_and_scope_permitted": int((
                gap.recovered_same_identity & gap.scope_decision.eq("permitted")
            ).sum()),
            "gap_candidate_pairs_recovered_and_scope_permitted": int((
                gap.recovered_same_identity & gap.scope_decision.eq("permitted")
                & gap.gene_id.isin(candidates)
            ).sum()),
            "scope_accounting": {
                name: {str(k): int(v) for k, v in frame.scope_decision.value_counts().items()}
                for name, frame in zip(("phenotypes", "genes", "clingen", "gaps"), scoped)
            },
        })
        projected.to_parquet(folder / "projection_decisions.parquet", index=False)
        write_json(folder / "qc.json", qc)
        fold_summaries.append(qc)
        logger.info("fold=%d new_support_vs_control=%d beyond_clingen=%d new_genes=%d recovered_gaps=%d",
                    fold, qc["new_hpo_gene_support_pairs_vs_control"],
                    qc["new_hpo_gene_support_pairs_beyond_clingen"],
                    qc["newly_annotated_candidates_vs_control"],
                    qc["gap_pairs_recovered_and_scope_permitted"])
    summary = {
        "phenotypes": accounting(p), "genes": accounting(g), "hgnc_mapping": gene_qc,
        "global": global_summary, "folds": fold_summaries,
        "default_graph_modified": False, "ranking_evaluated": False,
        "independence": "Orphanet overlaps HPOA and ClinGen literature; not independent validation",
        "weight_caution": "New support pairs are not a new weighted graph; weights/ranking untested",
    }
    write_json(output / "summary.json", summary)
    # Fail if any consumed artifact changed while this audit was running.
    if identities != {name: source_fingerprint(path) for name, path in paths.items()}:
        raise ValueError("An input changed during audit")
    write_json(output / "manifest.json", {
        "status": "complete",
        **{name: {p.relative_to(folder).as_posix(): source_fingerprint(p)
                  for p in sorted(folder.rglob("*")) if p.is_file()}
           for name, folder in (("processed", data), ("outputs", output))},
    })
    return summary


def main() -> None:
    """Run one new, non-overwriting evidence audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/orphadata_audit.yaml"))
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run_audit(load_config(args.config), args.run_id, configure_logging(logger_name=__name__))


if __name__ == "__main__":
    main()
