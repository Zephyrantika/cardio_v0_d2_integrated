from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
import shutil

import pandas as pd
import pytest

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.evaluation.cross_species_coverage import prepare, verify


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def synthetic_project(root: Path):
    raw, mouse = root / "data/raw/new", root / "data/raw/mouse"
    raw.mkdir(parents=True)
    mouse.mkdir(parents=True)
    sources = {
        "gene_info": {"filename": "Homo_sapiens.gene_info.gz"},
        "gene_history": {"filename": "gene_history.gz"},
        "mp": {"filename": "mp.obo"},
        "upheno": {"filename": "upheno.obo"},
    }
    for key, content in (
        ("gene_info", "#tax_id\tGeneID\tSymbol\ttype_of_gene\n9606\t1\tA\tprotein-coding\n"
         "9606\t2\tB\tncRNA\n9606\t3\tC\tpseudo\n"),
        ("gene_history", "#tax_id\tGeneID\tDiscontinued_GeneID\n9606\t1\t10\n10090\t100\t200\n"),
    ):
        with gzip.open(raw / sources[key]["filename"], "wt", encoding="utf-8") as stream:
            stream.write(content)
    (raw / "mp.obo").write_text("[Term]\nid: MP:0000001\nname: mouse heart phenotype\n", encoding="utf-8")
    (raw / "upheno.obo").write_text(
        "[Term]\nid: UPHENO:1\nname: root\n"
        "[Term]\nid: UPHENO:2\nis_a: UPHENO:1\n"
        "[Term]\nid: UPHENO:3\nis_a: UPHENO:1\n"
        "[Term]\nid: HP:0000001\nis_a: UPHENO:2\n"
        "[Term]\nid: HP:0000002\nis_a: UPHENO:3\n"
        "[Term]\nid: MP:0000001\nis_a: UPHENO:2\n", encoding="utf-8",
    )
    for key, spec in sources.items():
        path = raw / spec["filename"]
        spec.update(url=f"https://example.invalid/{key}", maximum_bytes=10000)
        write_json(raw / f"{spec['filename']}.receipt.json", {
            "specification": spec, "fingerprint": source_fingerprint(path),
        })
    assertion = mouse / "genotype-phenotype-assertions-IMPC.release-24.0.csv.gz"
    with gzip.open(assertion, "wt", encoding="utf-8") as stream:
        stream.write("marker_accession_id,mp_term_id,p_value,statistical_method,resource_name,"
                     "allele_accession_id,sex,zygosity,colony_id,procedure_stable_id,parameter_stable_id\n"
                     "MGI:1,MP:0000001,0.00001,GLS,IMPC,MGI:11,male,homozygote,c,IMPC_ECG_001,IMPC_ECG_001_001\n")
    orth = mouse / "HOM_ProteinCoding.2026-10-19.rpt"
    orth.write_text("MGI:1\tOne\t11\tHGNC:1\tONE\t10\n", encoding="utf-8")
    alignment = mouse / "mp_hp_mgi_all.2026-10-19.sssom.tsv"
    alignment.write_text("subject_id\tobject_id\tpredicate_id\tconfidence\tmapping_justification\n"
                         "MP:0000001\tHP:0000001\tskos:exactMatch\t1\tsemapv:ManualMappingCuration\n",
                         encoding="utf-8")
    write_json(mouse / "download_manifest.json", {"sources": {
        key: {"fingerprint": source_fingerprint(path)} for key, path in (
            ("assertions", assertion), ("orthologs", orth), ("alignments", alignment),
        )
    }})
    candidates = root / "data/folds/candidate_gene_universe.parquet"
    queries = root / "data/processed/cardiovascular_disease_phenotypes.parquet"
    write_table(candidates, pd.DataFrame({"gene_id": ["2"]}))
    write_table(queries, pd.DataFrame({"disease_id": ["held"], "hpo_id": ["HP:0000001"]}))
    parent_inputs = {"candidates": source_fingerprint(candidates), "queries": source_fingerprint(queries)}
    folder = root / "data/folds/fold_0"
    folder.mkdir(parents=True)
    for key, value in (
        ("train", "trainA\ntrainB\ntrainC\ntrainD\n"), ("val", "val\n"), ("test", "held\n"),
    ):
        path = folder / f"{key}_diseases.txt"
        path.write_text(value, encoding="utf-8")
        parent_inputs[f"fold_0_{key}"] = source_fingerprint(path)
    blocked = root / "data/processed/background_expansion/fold_0/embargo.parquet"
    write_table(blocked, pd.DataFrame({"disease_id": ["held", "val", "held_family"]}))
    parent_inputs["fold_0_blocked"] = source_fingerprint(blocked)
    parent_data = root / "data/processed/background_scope/source"
    profile_path = parent_data / "fold_0/all_disease/phenotype_sources.parquet"
    write_table(profile_path, pd.DataFrame({
        "disease_id": ["trainA", "trainB", "trainC", "trainD"],
        "hpo_id": ["HP:0000001", "HP:0000001", "HP:0000002", "HP:0000002"],
        "evidence_decision": ["eligible_positive_parent"] * 4,
    }))
    edge_path = parent_data / "fold_0/all_disease/phenotype_gene_edges.parquet"
    write_table(edge_path, pd.DataFrame({
        "hpo_id": ["HP:0000002"], "gene_id": ["2"], "contributing_disease_ids": [["trainC"]],
    }))
    parent_out = root / "outputs/background_scope/source"
    write_json(parent_out / "contract.json", {"policy": {"fold_count": 1}, "inputs": parent_inputs})
    write_json(parent_out / "preparation.json", {"artifacts": {
        path.relative_to(parent_data).as_posix(): source_fingerprint(path) for path in (profile_path, edge_path)
    }})
    write_json(parent_out / "manifest.json", {"status": "complete", "artifacts": {
        name: source_fingerprint(parent_out / name) for name in ("contract.json", "preparation.json")
    }})
    return {"cross_species_evidence": {
        "source_run": "source", "raw_dir": raw, "mouse_raw_dir": mouse, "sources": sources,
        "maximum_p_value": 1e-4, "minimum_mapping_confidence": .9,
        "supplied_policy": "upstream_assertion_binary", "minimum_training_disease_count": 2,
        "maximum_training_prevalence": .5,
    }}


def test_synthetic_end_to_end_without_any_disease_gene_answer_file(tmp_path: Path) -> None:
    config = synthetic_project(tmp_path)
    output = prepare(config, tmp_path, "small", logger=logging.getLogger(__name__))
    checked = verify(config, tmp_path, "small")
    assert checked["status"] == "passed"
    assert checked["candidates"] == 3
    assert checked["evaluation_labels_read"] is False
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["folds"][0]["test_diseases_with_new_gene_support"] == 1
    assert summary["catalogue"]["new_candidates"] == 2
    assert not (tmp_path / "data/processed/cardiovascular_disease_genes.parquet").exists()
    with pytest.raises(FileExistsError, match="Experiment exists"):
        prepare(config, tmp_path, "small", logger=logging.getLogger(__name__))


def test_experiment_relocates_without_editing_frozen_contracts(tmp_path: Path) -> None:
    root = tmp_path / "old"
    config = synthetic_project(root)
    prepare(config, root, "small", logger=logging.getLogger(__name__))
    new = tmp_path / "server"
    shutil.copytree(root, new)
    config["cross_species_evidence"]["raw_dir"] = new / "data/raw/new"
    config["cross_species_evidence"]["mouse_raw_dir"] = new / "data/raw/mouse"
    assert verify(config, new, "small")["status"] == "passed"


def test_output_tampering_is_detected(tmp_path: Path) -> None:
    config = synthetic_project(tmp_path)
    prepare(config, tmp_path, "small", logger=logging.getLogger(__name__))
    path = tmp_path / "data/processed/cross_species_evidence/small/mouse_mp_gene_edges.parquet"
    frame = pd.read_parquet(path)
    frame["weight"] = 9.0
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Output artifact changed"):
        verify(config, tmp_path, "small")


def test_source_tampering_is_detected(tmp_path: Path) -> None:
    config = synthetic_project(tmp_path)
    prepare(config, tmp_path, "small", logger=logging.getLogger(__name__))
    path = tmp_path / "data/folds/fold_0/test_diseases.txt"
    path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Input allowlist"):
        verify(config, tmp_path, "small")
