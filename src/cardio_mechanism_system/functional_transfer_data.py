"""Bounded official literature discovery; metadata never becomes screen labels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

import pandas as pd

from cardio_mechanism_system.data_chain_acquisition import PublicAcquisition
from cardio_mechanism_system.io import write_json


def canonical_doi(value: str) -> str:
    """Normalize DOI resolver prefixes for source-family checks."""
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value.strip(), flags=re.I).lower()


def discover(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Save official PubMed/Crossref metadata and transport failures immutably."""
    output = root / config["output"]
    marker = output / "discovery_complete.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    client = PublicAcquisition(root, config)
    client.interim = root / config["interim"]
    client.interim.mkdir(parents=True, exist_ok=True)
    terms = [
        '("LDL uptake"[tiab] OR "low density lipoprotein uptake"[tiab] OR "cholesterol uptake"[tiab]) AND ("genome-wide"[tiab] OR "genome scale"[tiab] OR RNAi[tiab] OR CRISPR[tiab])',
        '(cholesterol[tiab] OR lipoprotein[tiab]) AND ("genome-wide screen"[tiab] OR "genome-scale screen"[tiab]) AND ("2024"[dp]:"2026"[dp])',
    ]
    sources = [dict(id=f"pubmed_search_{i}", filename=f"pubmed_search_{i}.json",
        url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urlencode(dict(db="pubmed", term=term, retmax=30, retmode="json", sort="relevance")))
        for i, term in enumerate(terms)]
    sources.append(dict(id="crossref_search", filename="crossref_search.json",
        url="https://api.crossref.org/works?" + urlencode({"query.title":"genome wide LDL uptake screen", "rows":15,
            "filter":"type:journal-article"})))
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(client.fetch, sources))
    ids: set[str] = set()
    records: list[dict[str, Any]] = []
    for receipt in receipts:
        if not receipt.get("acquired"):
            continue
        payload = json.loads((root / receipt["path"]).read_text(encoding="utf-8"))
        if receipt["id"].startswith("pubmed"):
            ids.update(payload["esearchresult"]["idlist"])
        else:
            for item in payload["message"]["items"]:
                records.append(dict(source="Crossref", pmid="", pmcid="", doi=canonical_doi(item.get("DOI", "")),
                    title=" ".join(item.get("title", [])), abstract=re.sub("<[^>]+>", " ", item.get("abstract", "")),
                    publication_type=item.get("type", ""), year=str(item.get("published", {}).get("date-parts", [[""]])[0][0])))
    if ids:
        receipt = client.fetch(dict(id="pubmed_articles", filename="pubmed_articles.xml",
            url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urlencode(dict(db="pubmed", id=",".join(sorted(ids)), retmode="xml"))))
        receipts.append(receipt)
        if receipt.get("acquired"):
            for article in ET.parse(root / receipt["path"]).findall("PubmedArticle"):
                identifier = {e.attrib.get("IdType"):e.text for e in article.findall("PubmedData/ArticleIdList/ArticleId")}
                title = article.find("MedlineCitation/Article/ArticleTitle")
                records.append(dict(source="PubMed", pmid=article.findtext("MedlineCitation/PMID", ""),
                    pmcid=identifier.get("pmc", ""), doi=canonical_doi(identifier.get("doi", "")),
                    title="".join(title.itertext()) if title is not None else "",
                    abstract=" ".join("".join(e.itertext()) for e in article.findall("MedlineCitation/Article/Abstract/AbstractText")),
                    publication_type=";".join(e.text or "" for e in article.findall("MedlineCitation/Article/PublicationTypeList/PublicationType")),
                    year=article.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year", "")))
    frame = pd.DataFrame(records, columns=["source", "pmid", "pmcid", "doi", "title", "abstract", "publication_type", "year"])
    frame["record_id"] = frame.source + ":" + frame.pmid.where(frame.pmid.ne(""), frame.doi)
    frame["dedup_key"] = frame.doi.where(frame.doi.ne(""), frame.title.str.lower().str.replace(r"\W+", "", regex=True))
    frame["source_duplicate"] = frame.dedup_key.duplicated(keep=False)
    frame["functional_dataset_acquired"] = False
    frame["role"] = "discovery_metadata_only"
    path = output / "literature_discovery.parquet"
    frame.to_parquet(path, index=False)
    frame.drop(columns="abstract").to_csv(output / "literature_discovery.csv", index=False, encoding="utf-8-sig")
    summary = dict(resources=receipts, search_queries=terms, source_records=len(frame),
        unique_DOI_or_title_records=frame.dedup_key.nunique(), new_functional_datasets=0,
        MCP_available=False, fallback="official_PubMed_Eutilities_and_Crossref_HTTP",
        data_labels_created_from_metadata=False, blocked_ZORA_retried=False)
    write_json(marker, summary)
    return summary
