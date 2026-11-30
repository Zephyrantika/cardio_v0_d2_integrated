"""Independently re-count stored decisions and check immutable audit artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging


def verify(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Recompute fold increments using Python sets rather than audit-fold joins."""
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Unsafe run ID")
    settings = config["gene_validity_audit"]
    data = Path(settings["processed_dir"]) / run_id
    output = Path(settings["outputs_dir"]) / run_id
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Incomplete audit")
    checked = 0
    for label, folder in (("processed", data), ("outputs", output)):
        for relative, identity in manifest[label].items():
            if identity != source_fingerprint(folder / relative):
                raise ValueError(f"Artifact changed: {relative}")
            checked += 1
    contract = json.loads((output / "contract.json").read_text())
    root = Path(config["project_root"])
    for name, identity in contract["code"].items():
        if identity != source_fingerprint(root / name):
            raise ValueError(f"Code changed since run: {name}")
    raw = Path(settings["raw_dir"])
    background = Path(config["background_expansion"]["data_dir"])
    folds = Path(config["paths"]["folds"])
    processed = Path(config["paths"]["processed"])
    inputs = {name: raw / spec["filename"] for name, spec in settings["sources"].items()}
    inputs.update({
        "snapshot_manifest": raw / "manifest.json",
        "mondo": Path(config["mondo"]["ontology_file"]),
        "hpoa": Path(config["hpo"]["annotation_file"]),
        "background_manifest": background / "manifest.json",
        "source_phenotypes": background / "source_phenotypes.parquet",
        "source_genes": background / "source_genes.parquet",
        "base_phenotypes": processed / "cardiovascular_disease_phenotypes.parquet",
        "base_genes_train_only": processed / "cardiovascular_disease_genes.parquet",
        "hpo_nodes": processed / "hpo_nodes.parquet",
        "obsolete_mapping": Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
    })
    for fold in range(int(config["number_of_folds"])):
        for label, path in {
            "embargo": background / f"fold_{fold}/embargo.parquet",
            "ic": background / f"fold_{fold}/train_hpo_ic.parquet",
            "edges": background / f"fold_{fold}/expanded/phenotype_gene_edges.parquet",
            "allowed": background / f"fold_{fold}/expanded/allowed_diseases.parquet",
            **{part: folds / f"fold_{fold}/{part}_diseases.txt" for part in ("train", "val", "test")},
        }.items():
            inputs[f"fold_{fold}_{label}"] = path
    if contract["inputs"] != {name: source_fingerprint(path) for name, path in inputs.items()}:
        raise ValueError("Frozen inputs changed since audit")
    summary = json.loads((output / "summary.json").read_text())
    decisions = pd.read_parquet(data / "assertion_decisions.parquet")
    malformed = pd.read_parquet(data / "malformed_assertions.parquet")
    if len(decisions) + len(malformed) != summary["parser"]["input_records"]:
        raise ValueError("Incomplete source accounting")
    if decisions.assertion_key.duplicated().any() or decisions.decision.eq("").any():
        raise ValueError("Incomplete or duplicate assertion decisions")
    positive = decisions.loc[decisions.decision.eq("eligible")]
    if not set(positive.classification) <= {"Definitive", "Strong", "Moderate"}:
        raise ValueError("Unqualified positive evidence")
    if positive.pair_conflict.any():
        raise ValueError("Conflicting pair admitted")
    current_identity = decisions.loc[
        decisions.gene_id.notna() & decisions.disease_id.notna()
        & ~decisions.decision.isin({
            "invalid_submission_version_or_id", "uncertain_submission_version_history",
            "superseded_version", "conflicting_same_submission_version",
            "duplicate_submission_version", "conflicting_gene_identity",
            "unresolved_or_conflicting_disease",
        })
    ]
    adverse = current_identity.loc[current_identity.classification.isin({"Disputed", "Refuted"})]
    if set(zip(positive.disease_id, positive.gene_id)) & set(zip(adverse.disease_id, adverse.gene_id)):
        raise ValueError("Mapped adverse assertion bypassed pair-level conflict quarantine")
    if positive.duplicated(["disease_id", "gene_id", "moi_id", "source_family"]).any():
        raise ValueError("Source family counted twice")
    if positive[["gene_id", "disease_id"]].isna().any().any():
        raise ValueError("Unresolved mapping admitted")
    pairs = pd.read_parquet(data / "eligible_disease_gene_pairs.parquet")
    expected_pairs = set(zip(positive.disease_id, positive.gene_id))
    if pairs.duplicated(["disease_id", "gene_id"]).any() or set(zip(pairs.disease_id, pairs.gene_id)) != expected_pairs:
        raise ValueError("Canonical pair collapse mismatch")
    candidates = set(pd.read_parquet(folds / "candidate_gene_universe.parquet").gene_id.astype(str))
    parent = pd.read_parquet(data / "phenotype_parent_decisions.parquet")
    base_parent = pd.read_parquet(data / "benchmark_phenotype_parent_decisions.parquet")
    benchmark = set(pd.read_parquet(folds / "disease_fold_assignments.parquet").disease_id)
    source_g = pd.read_parquet(background / "source_genes.parquet")
    base_g = pd.read_parquet(Path(config["paths"]["processed"]) / "cardiovascular_disease_genes.parquet")
    results = []
    for expected in summary["folds"]:
        fold = expected["fold"]
        blocked = set(pd.read_parquet(background / f"fold_{fold}/embargo.parquet").disease_id)
        train = set((folds / f"fold_{fold}/train_diseases.txt").read_text().split()) - blocked
        allowed = set(pd.read_parquet(background / f"fold_{fold}/expanded/allowed_diseases.parquet").disease_id)
        permitted_hpo: dict[str, set[str]] = {}
        for source, scope in ((parent, None), (base_parent, train)):
            selected = source.loc[source.evidence_decision.eq("eligible_positive_parent")]
            selected = selected.loc[~selected.disease_id.isin(benchmark)] if scope is None else selected.loc[
                selected.disease_id.isin(scope)
            ]
            for row in selected.itertuples():
                permitted_hpo.setdefault(row.disease_id, set()).add(row.hpo_id)
        old_genes = set(zip(
            source_g.loc[source_g.disease_id.isin(allowed - benchmark)].disease_id,
            source_g.loc[source_g.disease_id.isin(allowed - benchmark)].gene_id,
        )) | set(zip(base_g.loc[base_g.disease_id.isin(train)].disease_id,
                     base_g.loc[base_g.disease_id.isin(train)].gene_id))
        permitted_pairs = {
            (disease, gene) for disease, gene in expected_pairs
            if disease not in blocked and disease not in benchmark - train
            and disease in permitted_hpo and gene in candidates
        }
        new_dg = permitted_pairs - old_genes
        ic = pd.read_parquet(background / f"fold_{fold}/train_hpo_ic.parquet")
        positive_hpo = set(ic.loc[ic.ic.gt(0)].hpo_id)
        projected = {
            (disease, gene, hpo) for disease, gene in new_dg
            for hpo in permitted_hpo[disease] if hpo in positive_hpo
        }
        old_edges = pd.read_parquet(background / f"fold_{fold}/expanded/phenotype_gene_edges.parquet")
        old_edges = old_edges.loc[old_edges.weight.gt(0)]
        old_hp = set(zip(old_edges.gene_id, old_edges.hpo_id))
        new_hp = {(gene, hpo) for _, gene, hpo in projected} - old_hp
        recomputed = {
            "new_permitted_disease_gene_pairs": len(new_dg),
            "new_positive_hpo_gene_pairs": len(new_hp),
            "newly_annotated_candidates": len({gene for gene, _ in new_hp} - set(old_edges.gene_id)),
            "candidates_with_any_new_hpo_pair": len({gene for gene, _ in new_hp}),
            "new_source_disease_gene_hpo_triples": len(projected),
            "new_hpo_source_diseases_not_previously_allowed": len({
                disease for disease, _ in permitted_pairs
            } - allowed),
        }
        for name, count in recomputed.items():
            if count != expected[name]:
                raise ValueError(f"Independent recount mismatch fold={fold} {name}: {count} != {expected[name]}")
        stored = pd.read_parquet(data / f"fold_{fold}/pair_decisions.parquet")
        stored = stored.loc[stored.decision.eq("permitted")]
        if set(zip(stored.disease_id, stored.gene_id)) != permitted_pairs:
            raise ValueError("Permitted pair set differs from independent reconstruction")
        triples = pd.read_parquet(data / f"fold_{fold}/hpo_projection_decisions.parquet")
        triples = triples.loc[triples.decision.eq("permitted") & ~triples.existing_disease_gene_pair]
        if set(zip(triples.disease_id, triples.gene_id, triples.hpo_id)) != projected:
            raise ValueError("Derived HPO triples differ from independent reconstruction")
        if set(triples.disease_id) & blocked:
            raise ValueError("Embargo violation")
        results.append({"fold": fold, **recomputed, "forbidden_pairs": 0})
    return {
        "status": "passed", "artifacts_verified": checked,
        "source_assertion_rows_accounted": len(decisions) + len(malformed),
        "folds": results, "method": "independent Python-set fold reconstruction, no audit_fold reuse",
        "ranking_improvement_tested": False,
    }


def main() -> None:
    """Write a separate non-overwriting verification record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/gene_validity_audit.yaml"))
    parser.add_argument("--run-id", default="gencc_clingen_20261020")
    args = parser.parse_args()
    logger = configure_logging()
    config = load_config(args.config)
    result = verify(config, args.run_id)
    path = Path(config["gene_validity_audit"]["outputs_dir"]) / f"{args.run_id}_verification.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    logger.info("Independent audit verification=%s artifacts=%d", result["status"], result["artifacts_verified"])


if __name__ == "__main__":
    main()
