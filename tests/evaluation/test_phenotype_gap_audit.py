"""Isolated end-to-end audit, recovery, immutable output and verification tests."""

import json
import logging
import runpy
from pathlib import Path
from typing import Any

import pandas as pd
import pronto
import pytest

from phenotype_network_v0.data.background_expansion import build_disease_embargo, source_fingerprint
from phenotype_network_v0.data.phenotype_gaps import run_gap_audit

ROOT = Path(__file__).resolve().parents[2]


def fixture_config(tmp_path: Path, include_recovery: bool = True) -> dict[str, Any]:
    raw, processed, background, folds, parent, reports = [
        tmp_path / name for name in ("raw", "processed", "background", "folds", "parent", "reports")
    ]
    for folder in (raw, processed, background / "fold_0/expanded", folds / "fold_0",
                   parent / "prior", reports / "prior"):
        folder.mkdir(parents=True)
    mondo = raw / "mondo.obo"
    mondo.write_text(
        "format-version: 1.2\nontology: mondo\n\n"
        "[Term]\nid: MONDO:10\nname: root\n\n"
        + "".join(
            f"[Term]\nid: MONDO:{i}\nname: disease {i}\nxref: OMIM:{i}\n"
            f"is_a: MONDO:{3 if i == 5 else 10}\n\n"
            for i in (1, 2, 3, 4, 5, 6)
        ), encoding="utf-8",
    )
    hpoa = raw / "hpoa"
    hpoa.write_text("synthetic parent source identity\n", encoding="utf-8")
    global_pairs = pd.DataFrame({
        "disease_id": ["MONDO:3", "MONDO:6"], "gene_id": ["10", "20"],
        "existing_pair": [False, False], "has_qualified_positive_hpo": [False, False],
        "assertion_keys": [["clingen:1"], ["clingen:2"]],
    })
    assertions = global_pairs[["disease_id", "gene_id"]].assign(
        original_disease_id=["MONDO:3", "MONDO:6"], assertion_key=["clingen:1", "clingen:2"],
    )
    raw_parents = pd.DataFrame({
        "original_disease_id": ["OMIM:1", "OMIM:5", "OMIM:6"],
        "hpo_id": ["HP:1", "HP:1", "HP:2"], "frequency_weight": [1., 1., 1.],
        "assertion_status": ["positive_phenotype"] * 3,
        "source_table": ["hpoa"] * 3, "source_row": [1, 2, 3],
    })
    if not include_recovery:
        raw_parents = raw_parents.iloc[:2].copy()
    old_parents = raw_parents.iloc[:2].assign(
        disease_id=["MONDO:1", "MONDO:5"], evidence_decision="eligible_positive_parent",
    )
    base_parent = old_parents.iloc[:1].copy()
    for name, frame in {
        "global_increment": global_pairs, "assertion_decisions": assertions,
        "raw_parent_assertion_audit": raw_parents,
        "phenotype_parent_decisions": old_parents,
        "benchmark_phenotype_parent_decisions": base_parent,
    }.items():
        frame.to_parquet(parent / f"prior/{name}.parquet", index=False)
    old_parents.to_parquet(background / "source_phenotypes.parquet", index=False)
    pd.DataFrame({"disease_id": ["MONDO:5"], "gene_id": ["10"]}).to_parquet(
        background / "source_genes.parquet", index=False,
    )
    pd.DataFrame({"disease_id": ["MONDO:1"], "gene_id": ["10"]}).to_parquet(
        processed / "cardiovascular_disease_genes.parquet", index=False,
    )
    assignments = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:2", "MONDO:4"],
        "disease_family_id": ["MONDO:1", "MONDO:2", "MONDO:4"],
    })
    assignments.to_parquet(folds / "disease_fold_assignments.parquet", index=False)
    pd.DataFrame({"gene_id": ["10", "20"]}).to_parquet(
        folds / "candidate_gene_universe.parquet", index=False,
    )
    for label, disease in (("train", "MONDO:1"), ("val", "MONDO:2"), ("test", "MONDO:4")):
        (folds / f"fold_0/{label}_diseases.txt").write_text(disease + "\n", encoding="utf-8")
    embargo = build_disease_embargo({"MONDO:2", "MONDO:4"}, assignments, pronto.Ontology(mondo))
    embargo.to_parquet(background / "fold_0/embargo.parquet", index=False)
    pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 2.]}).to_parquet(
        background / "fold_0/train_hpo_ic.parquet", index=False,
    )
    pd.DataFrame({"gene_id": ["10"], "hpo_id": ["HP:1"], "weight": [1.]}).to_parquet(
        background / "fold_0/expanded/phenotype_gene_edges.parquet", index=False,
    )
    pd.DataFrame({"disease_id": ["MONDO:1", "MONDO:5"]}).to_parquet(
        background / "fold_0/expanded/allowed_diseases.parquet", index=False,
    )
    inputs = {
        "mondo": mondo, "hpoa": hpoa,
        "source_genes": background / "source_genes.parquet",
        "source_phenotypes": background / "source_phenotypes.parquet",
        "base_genes_train_only": processed / "cardiovascular_disease_genes.parquet",
        "assignments": folds / "disease_fold_assignments.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        **{f"fold_0_{label}": folds / f"fold_0/{label}_diseases.txt" for label in ("train", "val", "test")},
        **{f"fold_0_{label}": background / f"fold_0/{relative}" for label, relative in (
            ("embargo", "embargo.parquet"), ("ic", "train_hpo_ic.parquet"),
            ("edges", "expanded/phenotype_gene_edges.parquet"),
            ("allowed", "expanded/allowed_diseases.parquet"),
        )},
    }
    (reports / "prior/contract.json").write_text(json.dumps({
        "inputs": {name: source_fingerprint(path) for name, path in inputs.items()}, "code": {},
    }), encoding="utf-8")
    (reports / "prior/summary.json").write_text("{}", encoding="utf-8")
    (reports / "prior/manifest.json").write_text(json.dumps({
        "status": "complete",
        "processed": {p.name: source_fingerprint(p) for p in (parent / "prior").iterdir()},
        "outputs": {p.name: source_fingerprint(p) for p in (reports / "prior").iterdir()},
    }), encoding="utf-8")
    return {
        "project_root": ROOT, "number_of_folds": 1,
        "paths": {"raw": raw, "processed": processed, "folds": folds},
        "mondo": {"ontology_file": mondo}, "hpo": {"annotation_file": hpoa},
        "background_expansion": {"data_dir": background},
        "gene_validity_audit": {"processed_dir": parent, "outputs_dir": reports},
        "phenotype_gap_audit": {
            "source_run_id": "prior", "processed_dir": tmp_path / "gap_data",
            "outputs_dir": tmp_path / "gap_outputs", "hierarchy_transfer": "forbidden",
            "external_validation_policy": "never_read",
        },
    }


@pytest.mark.parametrize("include_recovery", [True, False])
def test_end_to_end_exact_recovery_and_independent_recount(
    tmp_path: Path, include_recovery: bool,
) -> None:
    config = fixture_config(tmp_path, include_recovery)
    result = run_gap_audit(config, "synthetic", logging.getLogger(__name__))
    assert result["gap_pairs"] == 2
    assert result["recoverable_dg_pairs"] == int(include_recovery)
    assert result["folds"][0]["newly_annotated_candidates"] == int(include_recovery)
    assert result["folds"][0]["gap_pairs_with_existing_same_gene_subtype_support"] == 1
    verifier = runpy.run_path(str(ROOT / "scripts/verify_phenotype_gaps.py"))["verify"]
    assert verifier(config, "synthetic")["status"] == "passed"
    with pytest.raises(FileExistsError, match="overwrite"):
        run_gap_audit(config, "synthetic", logging.getLogger(__name__))
    altered = tmp_path / "gap_data/synthetic/gap_pair_audit.parquet"
    frame = pd.read_parquet(altered)
    frame["primary_reason"] = "fake"
    frame.to_parquet(altered, index=False)
    with pytest.raises(ValueError, match="Artifact changed"):
        verifier(config, "synthetic")
    # Re-signing an artifact is not enough to fool the independent diagnosis.
    manifest_path = tmp_path / "gap_outputs/synthetic/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["processed"]["gap_pair_audit.parquet"] = source_fingerprint(altered)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Pair diagnosis"):
        verifier(config, "synthetic")


def test_frozen_input_changes_and_protected_destinations_are_rejected(tmp_path: Path) -> None:
    config = fixture_config(tmp_path)
    settings = config["phenotype_gap_audit"]
    original = settings["processed_dir"]
    settings["processed_dir"] = Path(config["paths"]["raw"]) / "new_outputs"
    with pytest.raises(ValueError, match="protected"):
        run_gap_audit(config, "new", logging.getLogger(__name__))
    settings["processed_dir"] = original
    Path(config["mondo"]["ontology_file"]).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen parent input"):
        run_gap_audit(config, "new", logging.getLogger(__name__))
    assert not (original / "new").exists()


@pytest.mark.parametrize("run_id", ["../escape", ".", "bad/name"])
def test_unsafe_run_ids_fail_before_reading_inputs(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        run_gap_audit({}, run_id, logging.getLogger(__name__))
