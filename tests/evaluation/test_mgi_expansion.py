from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil

import pandas as pd
import pytest
import yaml

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.mgi_phenotypes import MGI_COLUMNS
from phenotype_network_v0.evaluation import mgi_expansion as module

ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def table(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value.to_parquet(path, index=False)


def project(root: Path) -> dict:
    settings = yaml.safe_load((ROOT / "configs/mgi_evidence.yaml").read_text(encoding="utf-8"))
    settings.update(catalogue_run="source", candidate_run="source", raw_dir="data/raw/mgi")
    cd, co = root / "data/processed/cross_species_evidence/source", root / "outputs/cross_species_evidence/source"
    dd, do = root / "data/processed/candidate_scope/source", root / "outputs/candidate_scope/source"
    table(cd / "mouse_orthologs.parquet", pd.DataFrame({
        "mouse_id": ["MGI:1", "MGI:2"], "gene_id": ["1", "2"], "source_row": [1, 2],
    }))
    table(cd / "mp_nodes.parquet", pd.DataFrame({"term_id": ["MP:0000001", "MP:0000002"]}))
    table(cd / "mp_edges.parquet", pd.DataFrame({
        "child_id": ["MP:0000002"], "parent_id": ["MP:0000001"], "relation": ["is_a"],
    }))
    table(cd / "mp_replacements.parquet", pd.DataFrame({"original_id": ["MP:0000099"], "replacement_id": ["MP:0000002"]}))
    table(cd / "mouse_mp_gene_edges.parquet", pd.DataFrame({
        "mp_id": ["MP:0000002"], "gene_id": ["1"], "source_rows": [[10]], "weight": [1.],
    }))
    table(dd / "candidates.parquet", pd.DataFrame({"gene_id": ["1", "2", "3"]}))
    for data, output, code in ((cd, co, module.CATALOGUE_CODE), (dd, do, module.CANDIDATE_CODE)):
        save(output / "contract.json", {
            "code": {name: source_fingerprint(ROOT / name) for name in code},
            "inputs": {}, "policy": {"source_run": "source"},
        })
        save(output / "summary.json", {"gate_passed": True})
        save(output / "manifest.json", {"status": "complete", "artifacts": module._files(root, data, output)})
    raw = root / settings["raw_dir"]
    raw.mkdir(parents=True)
    (raw / "MGI_GenePheno.rpt").write_text(
        "A/A\tA\tMGI:10\tbackground\tMP:0000002\t1234\tMGI:1\tMGI:20\n"
        "B/B\tB\tMGI:11\tbackground\tMP:0000099\t2345\tMGI:2\tMGI:21\n", encoding="utf-8",
    )
    (raw / "reports_index.html").write_text(
        "Genotypes and Mammalian Phenotype Annotations for Marker Type Genes excluding conditional mutations "
        "Allele ID(s) PubMed ID MGI Marker Accession ID MGI Genotype Accession ID MGI_GenePheno.rpt", encoding="utf-8",
    )
    for kind, spec in settings["sources"].items():
        path = raw / spec["filename"]
        save(Path(str(path) + ".receipt.json"), {
            "specification": spec, "fingerprint": source_fingerprint(path),
            "actual_url": spec["url"], "expected_bytes": path.stat().st_size, "etag": '"version"',
            "completeness": "all_exact_206_ranges_same_strong_ETag_and_final_HEAD",
        })
    return settings


def test_end_to_end_label_free_full_candidates_binary_union_and_overwrite(tmp_path: Path) -> None:
    settings = project(tmp_path)
    module.prepare(tmp_path, "small", settings, logger=LOGGER)
    checked = module.verify(tmp_path, "small", settings, logger=LOGGER)
    assert checked["status"] == "passed" and checked["gate_passed"]
    assert checked["newly_covered_genes"] == 1 and checked["union_edges"] == 2
    assert checked["overlapping_edges"] == 1 and checked["baseline_edges_removed"] == 0
    assert checked["candidate_genes"] == 3 and checked["remaining_zero_evidence_genes"] == 1
    union = pd.read_parquet(tmp_path / "data/processed/mgi_evidence/small/union_mp_gene_edges.parquet")
    assert union.weight.eq(1.).all()
    assert list(union.iloc[0].sources) == ["IMPC_release_24.0", "MGI_GenePheno"]
    # No disease label, query profile, or external validation file exists in this fixture.
    assert not (tmp_path / "data/folds").exists()
    with pytest.raises(FileExistsError):
        module.prepare(tmp_path, "small", settings, logger=LOGGER)


def test_portable_data_root(tmp_path: Path) -> None:
    old, new = tmp_path / "local", tmp_path / "server"
    settings = project(old)
    module.prepare(old, "small", settings, logger=LOGGER)
    shutil.copytree(old, new)
    assert module.verify(new, "small", settings, logger=LOGGER)["status"] == "passed"


@pytest.mark.parametrize("kind", ["input", "output", "extra", "rehashed_output", "rehashed_summary"])
def test_tampering_even_with_updated_manifest_is_rejected(tmp_path: Path, kind: str) -> None:
    settings = project(tmp_path)
    module.prepare(tmp_path, "small", settings, logger=LOGGER)
    data, output = tmp_path / "data/processed/mgi_evidence/small", tmp_path / "outputs/mgi_evidence/small"
    if kind == "input":
        (tmp_path / settings["raw_dir"] / "MGI_GenePheno.rpt").write_text("modified", encoding="utf-8")
    elif kind in {"output", "rehashed_output"}:
        path = data / "union_mp_gene_edges.parquet"
        frame = pd.read_parquet(path)
        frame.loc[0, "weight"] = 10.
        frame.to_parquet(path, index=False)
    elif kind == "extra":
        (data / "unexpected.txt").write_text("unexpected", encoding="utf-8")
    else:
        path = output / "summary.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["comparison"]["newly_covered_genes"] = 999
        save(path, saved)
    if kind.startswith("rehashed"):
        save(output / "manifest.json", {"status": "complete", "artifacts": module._files(tmp_path, data, output)})
    with pytest.raises(ValueError):
        module.verify(tmp_path, "small", settings, logger=LOGGER)


@pytest.mark.parametrize("kind", ["schema", "disease_source", "weak_etag", "outside_root", "lineage", "parent_artifact"])
def test_invalid_sources_and_parents_fail_before_new_run(tmp_path: Path, kind: str) -> None:
    settings = project(tmp_path)
    if kind == "schema":
        path = tmp_path / settings["raw_dir"] / "reports_index.html"
        path.write_text("Wrong schema", encoding="utf-8")
        receipt = Path(str(path) + ".receipt.json")
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        saved["fingerprint"] = source_fingerprint(path)
        save(receipt, saved)
    elif kind == "disease_source":
        settings["sources"]["annotations"]["url"] = "https://www.informatics.jax.org/downloads/reports/MGI_Geno_DiseaseDO.rpt"
    elif kind == "weak_etag":
        path = tmp_path / settings["raw_dir"] / "MGI_GenePheno.rpt.receipt.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["etag"] = 'W/"version"'
        save(path, saved)
    elif kind == "outside_root":
        settings["raw_dir"] = "../escape"
    elif kind == "parent_artifact":
        table(tmp_path / "data/processed/candidate_scope/source/candidates.parquet", pd.DataFrame({"gene_id": ["wrong"]}))
    else:
        output = tmp_path / "outputs/candidate_scope/source"
        path = output / "contract.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["policy"]["source_run"] = "wrong"
        save(path, saved)
        save(output / "manifest.json", {"status": "complete", "artifacts": module._files(
            tmp_path, tmp_path / "data/processed/candidate_scope/source", output,
        )})
    with pytest.raises(ValueError):
        module.prepare(tmp_path, "small", settings, logger=LOGGER)
    assert not (tmp_path / "outputs/mgi_evidence/small").exists()


def test_malformed_source_is_audited_and_gate_blocked(tmp_path: Path) -> None:
    settings = project(tmp_path)
    path = tmp_path / settings["raw_dir"] / "MGI_GenePheno.rpt"
    path.write_text(path.read_text(encoding="utf-8") + "truncated\n", encoding="utf-8")
    receipt = Path(str(path) + ".receipt.json")
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    saved.update(fingerprint=source_fingerprint(path), expected_bytes=path.stat().st_size)
    save(receipt, saved)
    module.prepare(tmp_path, "small", settings, logger=LOGGER)
    assert module.verify(tmp_path, "small", settings, logger=LOGGER)["gate_passed"] is False
    summary = json.loads((tmp_path / "outputs/mgi_evidence/small/summary.json").read_text(encoding="utf-8"))
    assert summary["source"]["input_records"] == 3 and summary["source"]["removed_records"] == 1


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/b", ""])
def test_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        module._name(name)
