"""Source-qualified human Complex Portal memberships, without outcome labels."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import pandas as pd

from cardio_mechanism_system.io import file_hash

LOGGER = logging.getLogger(__name__)
UNIPROT = re.compile(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})")
MEMBERS = "Identifiers (and stoichiometry) of molecules in complex"
REQUIRED = {"#Complex ac", "Recommended name", "Taxonomy identifier", MEMBERS,
            "Evidence Code", "Cross references"}


def acquire_complexes(root: Path, config: dict[str, Any]) -> tuple[Path | None, dict[str, Any]]:
    """Use bounded native curl; create raw bytes exclusively and verify reuse."""
    source = config["source"]
    folder = (root/config["raw"]).resolve()
    if not folder.is_relative_to(root.resolve()/"data/raw"):
        raise ValueError("Complex source must have a separate raw directory")
    folder.mkdir(parents=True, exist_ok=True)
    path, receipt = folder/source["filename"], folder/(source["filename"]+".receipt.json")
    if Path(source["filename"]).name != source["filename"]:
        raise ValueError("Unsafe raw filename")
    if path.exists():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old["url"] != source["url"] or old["sha256"] != file_hash(path):
            raise ValueError("Raw complex source changed")
        return path, old
    staged = config.get("staged_source")
    if staged and (root/staged["path"]).exists():
        staged_path = (root/staged["path"]).resolve()
        header_path = (root/staged["headers"]).resolve()
        if (not staged_path.is_relative_to(root.resolve()/"data/interim")
                or not header_path.is_relative_to(root.resolve()/"data/interim")
                or file_hash(staged_path)!=staged["sha256"]):
            raise ValueError("Invalid staged source transport")
        output = header_path.read_bytes().rstrip(b"\r\n")+b"\r\n\r\n"+staged_path.read_bytes()
        result = subprocess.CompletedProcess(args=[], returncode=0, stdout=output, stderr=b"")
    else:
        result = None
    command = ["curl.exe" if os.name == "nt" else "curl", "--fail", "--silent", "--show-error", "--include",
               "--location", "--connect-timeout", "20", "--max-time", "45", "--max-filesize",
               str(source["maximum_bytes"]), "--range", "0-"+str(source["maximum_bytes"]-1), source["url"]]
    if result is None:
        try:
            result = subprocess.run(command, capture_output=True, timeout=55, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            return None, dict(url=source["url"], acquired=False, error=type(error).__name__,
                              created_utc=datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = dict(url=source["url"], acquired=False, exit_code=result.returncode,
        created_utc=datetime.now(timezone.utc).isoformat(), maximum_bytes=source["maximum_bytes"],
        error=result.stderr.decode("utf-8", errors="replace")[:2000],
        transport=staged["transport"] if staged and not result.args else "native_curl")
    if result.returncode or not result.stdout:
        return None, metadata
    body, header = result.stdout, b""
    while body.startswith(b"HTTP/") and b"\r\n\r\n" in body:
        header, body = body.split(b"\r\n\r\n", 1)
    if len(body)>source["maximum_bytes"]:
        return None, dict(metadata, error="over_size_cap")
    if not header:
        return None, dict(metadata, error="missing_response_headers")
    headers = header.decode("iso-8859-1")
    content_range = re.search(r"(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)\s*$", headers)
    length = re.search(r"(?im)^content-length:\s*(\d+)\s*$", headers)
    if (content_range and tuple(map(int, content_range.groups()))!=(0, len(body)-1, len(body))
            or length and int(length[1])!=len(body)
            or " 206 " in headers.splitlines()[0] and not content_range):
        return None, dict(metadata, error="incomplete_download_range_or_length")
    text = body.decode("utf-8-sig")
    if not REQUIRED<=set(text.splitlines()[0].split("\t")):
        return None, dict(metadata, error="wrong_schema_not_complextab")
    with path.open("xb") as stream:
        stream.write(body)
    metadata.update(acquired=True, path=path.relative_to(root).as_posix(), sha256=file_hash(path),
                    bytes=len(body), response_headers=headers)
    # This receipt belongs to newly acquired immutable raw bytes.
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    LOGGER.info("complex_source_acquired bytes=%d source=%s", len(body), source["url"])
    return path, metadata


def hgnc_uniprot_map(hgnc: pd.DataFrame, candidate_ids: set[str]) -> tuple[dict[str, str], pd.DataFrame]:
    """Only exact, approved HGNC UniProt accessions with a unique GeneID map."""
    if not {"status", "entrez_id", "uniprot_ids"}<=set(hgnc):
        raise ValueError("Incomplete HGNC mapping source")
    associations: dict[str, set[str]] = {}
    audit = []
    for index, row in hgnc.iterrows():
        if pd.isna(row.uniprot_ids):
            continue
        for accession in str(row.uniprot_ids).split("|"):
            gene = "" if pd.isna(row.entrez_id) else str(row.entrez_id)
            reason = ("unapproved_HGNC" if row.status!="Approved" else
                      "invalid_gene_id" if not re.fullmatch(r"[1-9][0-9]*", gene) else
                      "outside_candidates" if gene not in candidate_ids else
                      "noncanonical_UniProt" if not UNIPROT.fullmatch(accession) else "candidate_mapping")
            if reason=="candidate_mapping":
                associations.setdefault(accession, set()).add(gene)
            else:
                audit.append(dict(source_row=int(index)+2, original_id=accession, gene_id=gene, reason=reason))
    mapping = {}
    for accession, genes in sorted(associations.items()):
        if len(genes)==1:
            mapping[accession] = next(iter(genes))
        else:
            audit.append(dict(source_row=-1, original_id=accession, gene_id="|".join(sorted(genes)),
                              reason="ambiguous_UniProt_to_GeneID"))
    return mapping, pd.DataFrame(audit, columns=["source_row", "original_id", "gene_id", "reason"])


def parse_complexes(
    text: str, mapping: dict[str, str], *, excluded_pmids: set[str],
) -> dict[str, pd.DataFrame]:
    """Audit every source row and participant; exclude entire overlapping entries.

    Only human ECO:0000353 entries with PMID references and all protein
    participants exactly mapped qualify. Nonprotein ligands are recorded but
    not projected as genes. Nested complexes and molecule sets do not qualify.
    """
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    if not REQUIRED<=set(reader.fieldnames or []):
        raise ValueError("Not a ComplexTab table")
    records, decisions, participants, memberships = [], [], [], []
    seen: set[str] = set()
    for row in reader:
        line = reader.line_num
        complex_id = str(row.get("#Complex ac", ""))
        original = {k:v for k,v in row.items() if k is not None}
        records.append(dict(source_line=line, **original))
        citations = set(re.findall(r"pubmed:([0-9]+)", str(row.get("Cross references", "")), flags=re.I))
        overlap = sorted(citations & excluded_pmids)
        codes = sorted(set(re.findall(r"ECO:[0-9]{7}", str(row.get("Evidence Code", "")))))
        genes: set[str] = set()
        unresolved = 0
        nprotein = 0
        for token in str(row.get(MEMBERS, "")).split("|"):
            identifier = re.sub(r"\([^)]*\)$", "", token).strip()
            if identifier.startswith("CHEBI:"):
                reason, gene = "nonprotein_ligand_not_gene", ""
            elif UNIPROT.fullmatch(identifier):
                nprotein += 1
                gene = mapping.get(identifier, "")
                reason = "mapped" if gene else "unmapped_or_ambiguous_UniProt"
                unresolved += not bool(gene)
                if gene:
                    genes.add(gene)
            else:
                gene, reason = "", "unresolved_nested_set_isoform_or_nonprotein"
                unresolved += 1
            participants.append(dict(source_line=line, complex_id=complex_id, original_participant=token,
                original_identifier=identifier, gene_id=gene, reason=reason))
        reason = ("malformed_source_row" if None in row or any(row.get(c) is None for c in REQUIRED) else
                  "invalid_complex_id" if not re.fullmatch(r"CPX-[1-9][0-9]*", complex_id) else
                  "duplicate_complex_id" if complex_id in seen else
                  "nonhuman_taxonomy" if row.get("Taxonomy identifier")!="9606" else
                  "not_physical_experimental_evidence" if codes!=["ECO:0000353"] else
                  "no_resolvable_PMID_reference" if not citations else
                  "functional_publication_overlap" if overlap else
                  "unresolved_participant" if unresolved else
                  "fewer_than_two_distinct_genes" if len(genes)<2 else "included")
        seen.add(complex_id)
        decisions.append(dict(source_line=line, complex_id=complex_id, name=row.get("Recommended name"),
            included=reason=="included", reason=reason, mapped_gene_count=len(genes), protein_participants=nprotein,
            unresolved_participants=unresolved, evidence_codes=codes, reference_pmids=sorted(citations),
            excluded_reference_pmids=overlap, original_participants=row.get(MEMBERS),
            background_reference_overlap_unknown=True, cell_specific=False))
        if reason=="included":
            memberships.extend(dict(complex_id=complex_id, gene_id=g, source_line=line,
                                    reference_pmids=sorted(citations)) for g in sorted(genes, key=int))
    return dict(source_records=pd.DataFrame(records), complex_decisions=pd.DataFrame(decisions),
        participant_audit=pd.DataFrame(participants), memberships=pd.DataFrame(memberships,
            columns=["complex_id", "gene_id", "source_line", "reference_pmids"]))
