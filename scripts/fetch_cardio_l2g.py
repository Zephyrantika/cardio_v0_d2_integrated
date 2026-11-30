"""Acquire complete direct-CAD study/credible-set L2G pages with raw receipts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://api.platform.opentargets.org/api/v4/graphql"


def capture(folder: Path, name: str, query: str, variables: dict[str, Any]) -> dict[str, Any]:
    """Write immutable requests and successful/error responses for each request."""
    request_path = folder / f"{name}.request.json"
    payload = {"query": query, "variables": variables}
    with request_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    request = Request(ENDPOINT, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=45) as response:
            data, status = response.read(), response.status
    except HTTPError as error:
        data, status = error.read(), error.code
    response_path = folder / f"{name}.response.json"
    with response_path.open("xb") as stream:
        stream.write(data)
    write_json(folder / f"{name}.receipt.json", {"url": ENDPOINT, "http_status": status,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "sha256": file_hash(response_path), "bytes": len(data)})
    document = json.loads(data)
    if status != 200 or document.get("errors") or "data" not in document:
        raise ValueError(f"GraphQL acquisition failed for {name}: {document.get('errors')}")
    return document["data"]


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    logger = configure_logger()
    meta = capture(folder, "metadata", """query {meta{dataVersion{year month iteration} apiVersion{x y z suffix}}
        disease(efoId:"MONDO_0005010"){id name dbXRefs}}""", {})
    if meta["disease"]["id"] != "MONDO_0005010" or "EFO:0001645" not in meta["disease"]["dbXRefs"]:
        raise ValueError("Official legacy CAD identifier resolution failed")
    studies, expected, page = [], None, 0
    study_query = """query($page:Pagination!){studies(diseaseIds:["MONDO_0005010"],enableIndirect:false,page:$page){count
        rows{id pubmedId publicationTitle publicationDate publicationFirstAuthor traitFromSource
        traitFromSourceMappedIds cohorts nSamples nCases nControls qualityControls studyType}}}"""
    while expected is None or len(studies) < expected:
        response = capture(folder, f"studies_{page:03d}", study_query, {"page": {"index": page, "size": 100}})["studies"]
        if expected is None:
            expected = int(response["count"])
        if int(response["count"]) != expected or not response["rows"]:
            raise ValueError("Changing/truncated study pagination")
        studies.extend(response["rows"]); page += 1
    if len(studies) != expected or len({row["id"] for row in studies}) != expected:
        raise ValueError("Study pagination count/uniqueness mismatch")
    eligible = [row for row in studies if row["studyType"] == "gwas"]
    ids = [row["id"] for row in eligible]
    query = """query($ids:[String!]!,$page:Pagination!){credibleSets(studyIds:$ids,studyTypes:[gwas],page:$page){count
        rows{studyLocusId studyId chromosome position region finemappingMethod confidence qualityControls
        pValueMantissa pValueExponent variant{id}
        l2GPredictions(page:{index:0,size:100}){count rows{studyLocusId score target{id approvedSymbol}}}}}}"""
    credible, expected_cs, page, predictions = [], None, 0, 0
    while expected_cs is None or len(credible) < expected_cs:
        response = capture(folder, f"credible_sets_{page:03d}", query,
                           {"ids": ids, "page": {"index": page, "size": 50}})["credibleSets"]
        if expected_cs is None:
            expected_cs = int(response["count"])
        if int(response["count"]) != expected_cs or (not response["rows"] and expected_cs):
            raise ValueError("Changing/truncated credible-set pagination")
        for row in response["rows"]:
            group = row["l2GPredictions"]
            if int(group["count"]) > len(group["rows"]):
                extra_query = """query($id:String!){credibleSet(studyLocusId:$id){
                    l2GPredictions(page:{index:0,size:1000}){count rows{studyLocusId score target{id approvedSymbol}}}}}"""
                group = capture(folder, f"overflow_{row['studyLocusId']}", extra_query,
                    {"id": row["studyLocusId"]})["credibleSet"]["l2GPredictions"]
                row["l2GPredictions"] = group
            if int(group["count"]) != len(group["rows"]):
                raise ValueError("Nested L2G page truncated; no partial channel may be promoted")
            predictions += len(group["rows"])
        credible.extend(response["rows"]); page += 1
        logger.info("stage=l2g_download credible_sets=%s total=%s predictions=%s", len(credible), expected_cs, predictions)
    if len(credible) != expected_cs or len({row["studyLocusId"] for row in credible}) != expected_cs:
        raise ValueError("Credible-set pagination count/uniqueness mismatch")
    if any(row["studyId"] not in ids for row in credible):
        raise ValueError("Credible set outside declared CAD studies")
    write_json(folder / "collected_studies.json", studies)
    write_json(folder / "collected_credible_sets.json", credible)
    write_json(folder / "acquisition_complete.json", {"status": "complete", "endpoint": ENDPOINT,
        "meta": meta, "study_count": len(studies), "gwas_studies": len(eligible),
        "excluded_non_gwas_studies": len(studies) - len(eligible), "credible_sets": len(credible),
        "prediction_rows": predictions, "enableIndirect": False,
        "disease_scope": "broader_parent_CAD_not_exact_target_equivalence", "independent_validation": False,
        "quality_policy": "Preserve API QC annotations; no bespoke reinterpretation or claim of clean independent validation",
        "raw_file_sha256": {p.name: file_hash(p) for p in folder.iterdir() if p.is_file()}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="fusion_20261027_v1")
    parser.add_argument("--snapshot", default="l2g_v2")
    args = parser.parse_args()
    if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value) for value in (args.run_id, args.snapshot)):
        raise ValueError("Unsafe run identifier")
    fetch(ROOT / "data/raw/cardio_fusion" / args.run_id / args.snapshot)


if __name__ == "__main__":
    main()
