"""Small synthetic source/mapping checks; no network access."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pandas as pd
import pytest

from cardio_mechanism_system.complex_sources import MEMBERS, acquire_complexes, hgnc_uniprot_map, parse_complexes
from cardio_mechanism_system.io import file_hash


def text_rows(updates: list[dict[str, str]]) -> str:
    base = {"#Complex ac":"CPX-1", "Recommended name":"Example", "Taxonomy identifier":"9606",
            MEMBERS:"P11111(1)|Q11111(1)", "Evidence Code":"ECO:0000353(physical evidence)",
            "Cross references":"pubmed:12345(see-also)"}
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(base), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for i, row in enumerate(updates):
        writer.writerow({**base, "#Complex ac":f"CPX-{i+1}", **row})
    return text.getvalue()


def test_whole_complex_removed_for_any_heldout_reference() -> None:
    data = text_rows([{}, {"Cross references":"pubmed:12345(x)|pubmed:777(x)"}])
    result = parse_complexes(data, {"P11111":"1", "Q11111":"2"}, excluded_pmids={"777"})
    assert set(result["memberships"].complex_id)=={"CPX-1"}
    assert result["complex_decisions"].iloc[1].reason=="functional_publication_overlap"
    assert len(result["source_records"])==2 and len(result["participant_audit"])==4


@pytest.mark.parametrize("update,reason", [
    ({"Taxonomy identifier":"10090"}, "nonhuman_taxonomy"),
    ({"Evidence Code":"ECO:0005544(x)"}, "not_physical_experimental_evidence"),
    ({"Cross references":"reactome:R-HSA-123"}, "no_resolvable_PMID_reference"),
    ({MEMBERS:"P11111(1)|CPX-2(1)"}, "unresolved_participant"),
    ({MEMBERS:"P11111-2(1)|Q11111(1)"}, "unresolved_participant"),
    ({MEMBERS:"P11111(2)"}, "fewer_than_two_distinct_genes"),
])
def test_ineligible_source_is_audited(update: dict[str, str], reason: str) -> None:
    result = parse_complexes(text_rows([update]), {"P11111":"1", "Q11111":"2"}, excluded_pmids=set())
    assert result["memberships"].empty
    assert result["complex_decisions"].reason.item()==reason


def test_ligand_not_gene_and_same_gene_subunits_do_not_multiply_membership() -> None:
    data = text_rows([{MEMBERS:"P11111(3)|Q11111(1)|P11112(2)|CHEBI:123(1)"}])
    result = parse_complexes(data, {"P11111":"1", "Q11111":"2", "P11112":"1"}, excluded_pmids=set())
    assert len(result["memberships"])==2
    assert "nonprotein_ligand_not_gene" in set(result["participant_audit"].reason)


def test_mapping_requires_unique_approved_identity() -> None:
    hgnc = pd.DataFrame(dict(status=["Approved"]*3+["Entry Withdrawn"], entrez_id=["1","2","3","4"],
                             uniprot_ids=["P11111|Q11111", "P11111", "P11113", "P11114"]))
    mapping, audit = hgnc_uniprot_map(hgnc, {"1", "2", "4"})
    assert mapping=={"Q11111":"1"}
    assert set(audit.reason)=={"ambiguous_UniProt_to_GeneID", "outside_candidates", "unapproved_HGNC"}


def test_unknown_protein_cannot_silently_create_partial_complex() -> None:
    result = parse_complexes(text_rows([{}]), {"P11111":"1"}, excluded_pmids=set())
    assert result["memberships"].empty
    assert result["complex_decisions"].unresolved_participants.item()==1


def test_cached_raw_bytes_must_match_receipt_without_network(tmp_path: Path) -> None:
    folder = tmp_path/"data/raw/example"; folder.mkdir(parents=True)
    raw = folder/"human.tsv"; raw.write_text(text_rows([{}]), encoding="utf-8")
    receipt = folder/"human.tsv.receipt.json"
    metadata = dict(url="https://example.test/human.tsv", sha256=file_hash(raw), acquired=True)
    receipt.write_text(json.dumps(metadata), encoding="utf-8")
    config = dict(raw="data/raw/example", source=dict(filename="human.tsv", url=metadata["url"], maximum_bytes=10000))
    assert acquire_complexes(tmp_path, config)[0]==raw
    raw.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        acquire_complexes(tmp_path, config)


def test_html_or_wrong_headers_rejected() -> None:
    with pytest.raises(ValueError, match="ComplexTab"):
        parse_complexes("<html>verification</html>", {}, excluded_pmids=set())


@pytest.mark.parametrize("truncated", [False, True])
def test_staged_transfer_requires_entire_http_range(tmp_path: Path, truncated: bool) -> None:
    stage = tmp_path/"data/interim/example"; stage.mkdir(parents=True)
    raw = stage/"download.tsv"; raw.write_text(text_rows([{}]), encoding="utf-8")
    size = raw.stat().st_size
    header = stage/"headers.txt"
    header.write_bytes((f"HTTP/1.1 206 Partial Content\r\nContent-Length: {size}\r\n"
                        f"Content-Range: bytes 0-{size-1}/{size+int(truncated)}\r\n\r\n").encode())
    config = dict(raw="data/raw/new", source=dict(filename="human.tsv", url="https://example.test/human.tsv", maximum_bytes=10000),
        staged_source=dict(path="data/interim/example/download.tsv", headers="data/interim/example/headers.txt",
                           sha256=file_hash(raw), transport="synthetic_complete_range"))
    path, metadata = acquire_complexes(tmp_path, config)
    assert metadata["acquired"] is (not truncated)
    if truncated:
        assert path is None and metadata["error"]=="incomplete_download_range_or_length"
        assert not (tmp_path/"data/raw/new/human.tsv").exists()
    else:
        assert path is not None and path.read_bytes()==raw.read_bytes()
