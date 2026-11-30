"""Safe download publication and exclusion tests with tiny synthetic responses."""

import logging
import runpy
import json
import urllib.error
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from phenotype_network_v0.data.gene_validity import audit_fold, run_audit
from phenotype_network_v0.data.background_expansion import build_disease_embargo, source_fingerprint

ROOT = Path(__file__).resolve().parents[2]
HELPERS = runpy.run_path(str(ROOT / "scripts/run_gene_validity_audit.py"))


class Response(BytesIO):
    status = 200
    url = "https://official.test/data"

    def __init__(self, data: bytes, length: int | None = None) -> None:
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}


def config(tmp_path: Path) -> dict[str, Any]:
    return {"gene_validity_audit": {
        "snapshot": "synthetic", "raw_dir": tmp_path / "raw",
        "interim_dir": tmp_path / "interim",
        "sources": {"tiny": {
            "url": "https://official.test/data", "filename": "tiny.tsv",
            "max_bytes": 20, "terms_url": "https://official.test/terms", "license": "synthetic",
        }},
    }}


def test_fetch_never_overwrites_and_records_local_checksum(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: Response(b"tiny\n"))
    settings = config(tmp_path)
    HELPERS["fetch"](settings, logging.getLogger(__name__))
    original = (tmp_path / "raw/tiny.tsv").read_bytes()
    assert original == b"tiny\n"
    with pytest.raises(FileExistsError, match="refusing overwrite"):
        HELPERS["fetch"](settings, logging.getLogger(__name__))
    assert (tmp_path / "raw/tiny.tsv").read_bytes() == original
    manifest = json.loads((tmp_path / "raw/manifest.json").read_text())
    assert manifest["resources"]["tiny"]["checksum_policy"] == (
        "locally_computed_sha256_not_an_official_checksum"
    )
    assert (tmp_path / "interim/synthetic/tiny.tsv").read_bytes() == b"tiny\n"


@pytest.mark.parametrize("data,length,error", [
    (b"tiny\n", 100, "Incomplete"),
    (b"x" * 21, 21, "exceeds"),
    (b"", 0, "Empty"),
])
def test_failed_download_never_publishes_raw(
    tmp_path: Path, monkeypatch: Any, data: bytes, length: int, error: str,
) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: Response(data, length))
    with pytest.raises(ValueError, match=error):
        HELPERS["fetch"](config(tmp_path), logging.getLogger(__name__))
    assert not (tmp_path / "raw").exists()


@pytest.mark.parametrize("corrupt", ["", "etag", "range"])
def test_segmented_download_checks_range_and_server_identity(
    tmp_path: Path, monkeypatch: Any, corrupt: str,
) -> None:
    payload = b"synthetic ranged source\n"

    def urlopen(request: Any, **kwargs: Any) -> Response:
        response = Response(payload)
        response.headers.update({"ETag": '"frozen"', "Accept-Ranges": "bytes"})
        if request.get_method() != "HEAD":
            response.status = 206
            response.headers["Content-Range"] = f"bytes 0-{len(payload) - 1}/{len(payload)}"
            if corrupt == "etag":
                response.headers["ETag"] = '"changed"'
            if corrupt == "range":
                response.headers["Content-Range"] = "bytes 0-1/100"
        return response

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    settings = config(tmp_path)
    settings["gene_validity_audit"]["sources"]["tiny"]["max_bytes"] = 100
    if corrupt:
        with pytest.raises(ValueError, match="changed|range"):
            HELPERS["fetch"](settings, logging.getLogger(__name__))
        assert not (tmp_path / "raw").exists()
    else:
        HELPERS["fetch"](settings, logging.getLogger(__name__))
        assert (tmp_path / "raw/tiny.tsv").read_bytes() == payload
        manifest = json.loads((tmp_path / "raw/manifest.json").read_text())
        assert manifest["resources"]["tiny"]["segments"] == 1


def test_missing_and_zero_ic_are_audited_not_positive_edges() -> None:
    pairs = pd.DataFrame({"disease_id": ["MONDO:1"], "gene_id": ["10"]})
    phenotypes = pd.DataFrame({
        "disease_id": ["MONDO:1"] * 3, "hpo_id": ["HP:1", "HP:2", "HP:3"],
        "frequency_weight": [1., 1., 1.],
    })
    _, rows, qc = audit_fold(
        pairs, phenotypes, pd.DataFrame(columns=["disease_id", "gene_id"]),
        pd.DataFrame(columns=["gene_id", "hpo_id", "weight"]), {"10"},
        pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 0.]}), set(), set(), set(),
    )
    assert qc["new_positive_hpo_gene_pairs"] == 1
    assert qc["newly_annotated_candidates"] == 1
    assert rows.decision.eq("nonpositive_or_missing_training_ic").sum() == 2
    assert qc["hpo_projection"]["input_records"] == 3
    assert qc["hpo_projection"]["output_records"] == 1


def test_external_range_recovery_checks_identity_offset_and_size(tmp_path: Path) -> None:
    partial, payload, headers = [tmp_path / name for name in ("partial", "payload", "headers")]
    partial.write_bytes(b"ab")
    payload.write_bytes(b"cde")
    headers.write_text(
        'HTTP/1.1 206 Partial Content\nETag: "same"\n'
        'Content-Range: bytes 2-4/5\nContent-Length: 3\n\n',
    )
    append = HELPERS["append_validated_range"]
    with pytest.raises(ValueError, match="changed"):
        append(partial, payload, headers, 0, 2, 4, 5, '"other"')
    assert partial.read_bytes() == b"ab"
    payload.write_bytes(b"cdef")
    with pytest.raises(ValueError, match="oversized"):
        append(partial, payload, headers, 0, 2, 4, 5, '"same"')
    payload.write_bytes(b"cde")
    append(partial, payload, headers, 0, 2, 4, 5, '"same"')
    assert partial.read_bytes() == b"abcde"
    with pytest.raises(ValueError, match="duplicate append"):
        append(partial, payload, headers, 0, 2, 4, 5, '"same"')


def test_curl_timeout_preserves_only_validated_partial_progress(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    partial = tmp_path / "segment.partial"
    monkeypatch.setattr("shutil.which", lambda _: "curl")

    def run(arguments: list[str], **kwargs: Any) -> Any:
        Path(arguments[arguments.index("--dump-header") + 1]).write_text(
            'HTTP/1.1 206 Partial Content\nETag: "frozen"\n'
            'Content-Range: bytes 0-4/5\nContent-Length: 5\n\n',
        )
        Path(arguments[arguments.index("--output") + 1]).write_bytes(b"abc")
        return SimpleNamespace(returncode=28, stderr="synthetic timeout")

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(ConnectionError, match="code=28"):
        HELPERS["download_curl_range"]("https://official.test/data", partial, 0, 4, 5, '"frozen"')
    assert partial.read_bytes() == b"abc"


def test_curl_rate_limit_preserves_retry_after_and_never_appends(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    partial = tmp_path / "segment.partial"
    partial.with_suffix(".curl-body").write_bytes(b"stale")
    monkeypatch.setattr("shutil.which", lambda _: "curl")

    def run(arguments: list[str], **kwargs: Any) -> Any:
        Path(arguments[arguments.index("--dump-header") + 1]).write_text(
            'HTTP/1.1 429 Too Many Requests\nRetry-After: 42\n\n',
        )
        return SimpleNamespace(returncode=22, stderr="synthetic rate limit")

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(urllib.error.HTTPError) as error:
        HELPERS["download_curl_range"]("https://official.test/data", partial, 0, 4, 5, '"frozen"')
    assert error.value.headers["Retry-After"] == "42"
    assert not partial.exists()
    assert not partial.with_suffix(".curl-body").exists()


def test_official_rate_limit_is_persisted_and_blocks_immediate_retry(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    requests = []

    def urlopen(request: Any, **kwargs: Any) -> Any:
        requests.append(request)
        raise urllib.error.HTTPError(
            request.full_url, 429, "Synthetic limit", {"Retry-After": "600"}, None,
        )

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    settings = config(tmp_path)
    with pytest.raises(RuntimeError, match="Official rate limit"):
        HELPERS["fetch"](settings, logging.getLogger(__name__))
    assert len(requests) == 1
    retry = json.loads((tmp_path / "interim/synthetic/tiny.retry-after.json").read_text())
    assert retry["retry_after"] == "600"
    with pytest.raises(RuntimeError, match="Respecting official Retry-After"):
        HELPERS["fetch"](settings, logging.getLogger(__name__))
    assert len(requests) == 1
    assert not (tmp_path / "raw").exists()


def test_complete_synthetic_audit_independent_verification_and_tamper(tmp_path: Path) -> None:
    import pronto

    raw, processed, background, folds, interim = [
        tmp_path / name for name in ("raw", "processed", "background", "folds", "interim")
    ]
    for path in (raw, processed, background, folds / "fold_0",
                 background / "fold_0/expanded", interim):
        path.mkdir(parents=True, exist_ok=True)
    mondo = raw / "mondo.obo"
    mondo.write_text(
        "format-version: 1.2\nontology: mondo\n\n"
        "[Term]\nid: MONDO:4\nname: root\n\n" + "".join(
            f"[Term]\nid: MONDO:{i}\nname: disease {i}\nxref: OMIM:{i}\nis_a: MONDO:4\n\n"
            for i in (1, 2, 3, 5)
        ), encoding="utf-8",
    )
    hpoa = raw / "phenotype.hpoa"
    hpoa.write_text(
        "database_id\thpo_id\tqualifier\tfrequency\treference\tevidence\n"
        "OMIM:1\tHP:1\t\t\tPMID:1\tPCS\n"
        "OMIM:5\tHP:2\t\t\tPMID:2\tPCS\n"
        "OMIM:3\tHP:1\t\t\tPMID:3\tPCS\n", encoding="utf-8",
    )
    gencc, clingen, hgnc = [raw / name for name in ("gencc.tsv", "clingen.csv", "hgnc.tsv")]
    gencc.write_text(
        "sgc_id\tversion_number\tgene_curie\tdisease_curie\tclassification_title\tmoi_curie\t"
        "submitter_title\tsubmitted_as_date\n"
        "SGC-1\t1\tHGNC:1\tMONDO:1\tStrong\tHP:0000006\tLab\t2026-01-01\n"
        "SGC-2\t1\tHGNC:2\tMONDO:5\tModerate\tHP:0000006\tLab\t2026-01-01\n"
        "SGC-3\t1\tHGNC:3\tMONDO:3\tStrong\tHP:0000006\tLab\t2026-01-01\n",
        encoding="utf-8",
    )
    clingen.write_text(
        '"GENE ID (HGNC)","DISEASE ID (MONDO)","CLASSIFICATION","MOI","ONLINE REPORT"\n'
        '"HGNC:1","MONDO:1","Strong","AD","report"\n', encoding="utf-8",
    )
    hgnc.write_text(
        "hgnc_id\tstatus\tentrez_id\tsymbol\n"
        "HGNC:1\tApproved\t10\tONE\nHGNC:2\tApproved\t20\tTWO\nHGNC:3\tApproved\t30\tTHREE\n",
        encoding="utf-8",
    )
    (raw / "manifest.json").write_text(json.dumps({
        "resources": {name: {"resource": source_fingerprint(path)} for name, path in
                      (("gencc", gencc), ("clingen", clingen), ("hgnc", hgnc))},
    }), encoding="utf-8")
    source_p = pd.DataFrame({
        "original_disease_id": ["OMIM:1", "OMIM:5", "OMIM:3"],
        "disease_id": ["MONDO:1", "MONDO:5", "MONDO:3"],
        "hpo_id": ["HP:1", "HP:2", "HP:1"],
        "frequency_weight": [.5, .5, .5],
    })
    source_p.to_parquet(background / "source_phenotypes.parquet", index=False)
    source_g = pd.DataFrame({"disease_id": ["MONDO:1", "MONDO:3"], "gene_id": ["10", "30"]})
    source_g.to_parquet(background / "source_genes.parquet", index=False)
    source_g.to_parquet(processed / "cardiovascular_disease_genes.parquet", index=False)
    source_p.loc[source_p.disease_id.ne("MONDO:5")].to_parquet(
        processed / "cardiovascular_disease_phenotypes.parquet", index=False,
    )
    pd.DataFrame({"hpo_id": ["HP:1", "HP:2"]}).to_parquet(processed / "hpo_nodes.parquet", index=False)
    pd.DataFrame(columns=["original_hpo_id", "replacement_hpo_id"]).to_parquet(
        interim / "obsolete_hpo_mapping.parquet", index=False,
    )
    assignments = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:2", "MONDO:3"],
        "disease_family_id": ["MONDO:1", "MONDO:2", "MONDO:3"],
    })
    assignments.to_parquet(folds / "disease_fold_assignments.parquet", index=False)
    pd.DataFrame({"gene_id": ["10", "20", "30"]}).to_parquet(
        folds / "candidate_gene_universe.parquet", index=False,
    )
    for name, disease in (("train", "MONDO:1"), ("val", "MONDO:2"), ("test", "MONDO:3")):
        (folds / f"fold_0/{name}_diseases.txt").write_text(disease + "\n", encoding="utf-8")
    embargo = build_disease_embargo({"MONDO:2", "MONDO:3"}, assignments, pronto.Ontology(mondo))
    embargo.to_parquet(background / "fold_0/embargo.parquet", index=False)
    pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 1.]}).to_parquet(
        background / "fold_0/train_hpo_ic.parquet", index=False,
    )
    pd.DataFrame({"gene_id": ["10"], "hpo_id": ["HP:1"], "weight": [1.]}).to_parquet(
        background / "fold_0/expanded/phenotype_gene_edges.parquet", index=False,
    )
    pd.DataFrame({"disease_id": ["MONDO:1"]}).to_parquet(
        background / "fold_0/expanded/allowed_diseases.parquet", index=False,
    )
    (background / "manifest.json").write_text(json.dumps({
        "sources": {"mondo": source_fingerprint(mondo), "hpoa": source_fingerprint(hpoa)},
    }), encoding="utf-8")
    settings = {
        "project_root": ROOT, "number_of_folds": 1,
        "paths": {
            "raw": raw, "interim": interim, "processed": processed, "folds": folds,
        },
        "mondo": {"ontology_file": mondo}, "hpo": {"annotation_file": hpoa},
        "background_expansion": {"data_dir": background},
        "gene_validity_audit": {
            "raw_dir": raw, "processed_dir": tmp_path / "new_data",
            "outputs_dir": tmp_path / "new_outputs",
            "accepted_classifications": ["Definitive", "Strong", "Moderate"],
            "external_validation_policy": "never_read",
            "sources": {"gencc": {"filename": gencc.name}, "clingen": {"filename": clingen.name},
                        "hgnc": {"filename": hgnc.name}},
        },
    }
    run_audit(settings, "synthetic", logging.getLogger(__name__))
    verifier = runpy.run_path(str(ROOT / "scripts/verify_gene_validity_audit.py"))["verify"]
    result = verifier(settings, "synthetic")
    assert result["status"] == "passed"
    assert result["folds"][0]["new_positive_hpo_gene_pairs"] == 1
    assert result["folds"][0]["newly_annotated_candidates"] == 1
    assert result["folds"][0]["new_hpo_source_diseases_not_previously_allowed"] == 1
    with pytest.raises(FileExistsError, match="overwrite"):
        run_audit(settings, "synthetic", logging.getLogger(__name__))
    target = tmp_path / "new_data/synthetic/fold_0/pair_decisions.parquet"
    changed = pd.read_parquet(target)
    changed.loc[changed.disease_id.eq("MONDO:3"), "decision"] = "permitted"
    changed.to_parquet(target, index=False)
    with pytest.raises(ValueError, match="Artifact changed"):
        verifier(settings, "synthetic")
