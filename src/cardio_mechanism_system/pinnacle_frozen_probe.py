"""Bounded, immutable official-resource inspection before a PINNACLE experiment.

This module does not train models or turn unavailable embeddings into scores.
Normal liver contexts are explicitly insufficient for an exact HuH7 experiment.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from cardio_mechanism_system.io import configure_logger, file_hash


RUN_ID = "model_feasibility_20261125_v1"
OFFICIAL_SOURCES = {
    "official_readme": "https://raw.githubusercontent.com/mims-harvard/PINNACLE/main/README.md",
    "figshare_api": "https://api.figshare.com/v2/articles/22708126",
    "figshare_page": "https://figshare.com/articles/software/PINNACLE/22708126",
}
MAXIMUM_METADATA_BYTES = 2 * 1024 * 1024


def exclusive_json(path: Path, value: Any) -> None:
    """Create an immutable receipt, refusing to replace existing content."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                         allow_nan=False).encode("utf-8") + b"\n"
    with path.open("xb") as stream:
        stream.write(payload)


def capture_resource(
    name: str, url: str, raw: Path, *, opener: Callable[..., Any] = urlopen,
    maximum_bytes: int = MAXIMUM_METADATA_BYTES, timeout: float = 18.0,
) -> dict[str, Any]:
    """Save at most two bounded GET responses, including HTTP error bodies.

    A receipt with validated response hashes is reused without another request.
    Redirects are followed by urllib's normal public HTTP behaviour only.
    """
    if not name.replace("_", "").isalnum() or not url.startswith("https://"):
        raise ValueError("Expected a simple resource name and public HTTPS URL")
    if not 1 <= maximum_bytes <= MAXIMUM_METADATA_BYTES or timeout <= 0:
        raise ValueError("Resource bounds exceed the metadata protocol")
    raw.mkdir(parents=True, exist_ok=True)
    receipt = raw / f"{name}.receipt.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if previous["url"] != url:
            raise ValueError("Existing receipt belongs to a different URL")
        for attempt in previous["attempts"]:
            if attempt.get("body_file") and file_hash(raw / attempt["body_file"]) != attempt["sha256"]:
                raise ValueError("Immutable official response hash mismatch")
        return previous
    attempts: list[dict[str, Any]] = []
    for number in (1, 2):
        item: dict[str, Any] = {"attempt": number, "utc": datetime.now(timezone.utc).isoformat()}
        body: bytes | None = None
        try:
            request = Request(url, headers={"User-Agent": "CardioModelFeasibility/1.0"})
            with opener(request, timeout=timeout) as response:
                item.update(http_status=response.status,
                            content_type=response.headers.get("Content-Type", ""),
                            final_url=response.geturl())
                body = response.read(maximum_bytes + 1)
            item["status"] = "success" if body and item["http_status"] == 200 else "empty_or_incomplete_response"
        except HTTPError as error:
            item.update(status="http_error", http_status=error.code,
                        content_type=error.headers.get("Content-Type", "") if error.headers else "",
                        final_url=error.geturl())
            body = error.read(maximum_bytes + 1)
        except (URLError, TimeoutError, OSError) as error:
            item.update(status="transport_error", error_type=type(error).__name__,
                        error_message=str(error)[:500])
        if body is not None:
            item["truncated"] = len(body) > maximum_bytes
            body = body[:maximum_bytes]
            destination = raw / f"{name}.attempt{number}.bin"
            with destination.open("xb") as stream:
                stream.write(body)
            item.update(body_file=destination.name, bytes=len(body),
                        sha256=hashlib.sha256(body).hexdigest())
            if item["truncated"]:
                item["status"] = "size_limit"
        attempts.append(item)
        # A denied endpoint is not retried or bypassed; a complete success also ends.
        if item["status"] in {"success", "size_limit", "empty_or_incomplete_response"} or item.get("http_status") in {401, 403, 404, 429}:
            break
    result = {"url": url, "name": name, "attempts": attempts,
              "status": attempts[-1]["status"], "maximum_attempts": 2,
              "maximum_response_bytes": maximum_bytes}
    exclusive_json(receipt, result)
    return result


def figshare_metadata(body: bytes) -> dict[str, Any]:
    """Accept only the specified article metadata, never a 200 challenge page."""
    try:
        item = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Official response is not JSON article metadata") from error
    if not isinstance(item, dict) or item.get("id") != 22708126:
        raise ValueError("Unexpected Figshare article identifier")
    if "PINNACLE" not in str(item.get("title", "")).upper() or not isinstance(item.get("files"), list):
        raise ValueError("Missing official PINNACLE title or file inventory")
    return item


def exact_context_match(context: str) -> bool:
    """Recognise the named cell line, without promoting liver tissue to HuH7."""
    normalised = context.casefold().replace("-", "").replace(" ", "").replace(".", "")
    return normalised in {"huh7", "huh7cells", "huh7cellline"}


def local_resource_search(root: Path, excluded: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit the bounded local name search without treating other vectors as PINNACLE.

    This identifies named local resources; an unlabelled binary elsewhere is not
    declared absent or valid. The current run cannot count its own receipts.
    """
    rows: list[dict[str, Any]] = []
    visited = 0
    for relative in (".cache", "external", "data/raw", "outputs"):
        base = root / relative
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_relative_to(excluded) or not path.is_file():
                continue
            visited += 1
            if "pinnacle" in path.name.casefold() or any("pinnacle" in part.casefold() for part in path.relative_to(base).parts[:-1]):
                rows.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                             "qualification": "name_match_only_requires_official_provenance_and_schema"})
    return pd.DataFrame(rows, columns=["path", "bytes", "qualification"]), {
        "searched_roots": [".cache", "external", "data/raw", "outputs"],
        "scope": "file_or_parent_directory_name_contains_PINNACLE",
        "files_inspected_by_name": visited, "named_resources_found": len(rows),
        "unlabelled_binaries_inspected": False,
    }


def interpretation_receipt(root: Path, raw: Path, output: Path, summary: dict[str, Any]) -> None:
    """Clarify initial HTTP labels without replacing raw or first-run receipts."""
    destination = output / "interpretation_receipt.json"
    if destination.exists():
        return
    rows: list[dict[str, Any]] = []
    for row in summary["resource_attempts"]:
        usable = row.get("http_status") == 200 and row.get("bytes", 0) > 0 and not row.get("truncated", False)
        reason = "nonempty_HTTP200_requires_content_specific_schema_validation" if usable else "empty_or_incomplete_response" if row.get("http_status") == 202 or row.get("bytes") == 0 else "http_or_transport_failure"
        rows.append({"source": row["source"], "http_status": row.get("http_status"),
                     "bytes": row.get("bytes"), "original_status_preserved": row["status"],
                     "interpretation": reason, "potentially_usable_text": usable})
    code_files = ["src/cardio_mechanism_system/pinnacle_frozen_probe.py",
                  "scripts/probe_cardio_pinnacle_resources.py",
                  "tests/cardio_system/test_pinnacle_frozen_probe.py"]
    exclusive_json(destination, {
        "first_probe_summary_sha256": file_hash(output / "summary.json"),
        "raw_sha256_verified": all(file_hash(raw / name) == digest for name, digest in summary["raw_sha256"].items()),
        "interpretations": rows, "new_requests_for_interpretation": 0,
        "raw_and_initial_summary_preserved": True,
        "implementation_note": "Initial probe labelled an empty HTTP202 page success at transport level. Final adapter labels future such responses empty_or_incomplete_response. Existing qualification gate already rejected it; no predictions were generated. This receipt is derived from saved responses, not a new request.",
        "final_code_sha256": {name: file_hash(root / name) for name in code_files},
    })


def run_probe(root: Path) -> dict[str, Any]:
    """Inspect three official entries and emit explicit experiment prerequisites."""
    root = root.resolve()
    raw = root / "data/raw/cardio_model_feasibility" / RUN_ID / "pinnacle"
    processed = root / "data/processed/cardio_model_feasibility" / RUN_ID / "pinnacle"
    output = root / "outputs/cardio_model_feasibility" / RUN_ID / "pinnacle"
    for path in (raw, processed, output):
        path.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        for name, digest in summary["raw_sha256"].items():
            if file_hash(raw / name) != digest:
                raise ValueError("Immutable probe input changed")
        if not (output / "local_resource_search.json").exists():
            local, local_counts = local_resource_search(root, root / "data/raw/cardio_model_feasibility")
            local = local.loc[~local.path.str.startswith(("outputs/cardio_model_feasibility/", "outputs\\cardio_model_feasibility\\"))]
            local_counts["named_resources_found"] = len(local)
            local.to_parquet(processed / "local_resource_search.parquet", index=False)
            exclusive_json(output / "local_resource_search.json", local_counts)
        interpretation_receipt(root, raw, output, summary)
        return summary
    logger = configure_logger()
    local, local_counts = local_resource_search(root, root / "data/raw/cardio_model_feasibility")
    # Processed/output probe records likewise cannot serve as model resources.
    local = local.loc[~local.path.str.startswith(("outputs/cardio_model_feasibility/", "outputs\\cardio_model_feasibility\\"))]
    local_counts["named_resources_found"] = len(local)
    local.to_parquet(processed / "local_resource_search.parquet", index=False)
    exclusive_json(output / "local_resource_search.json", local_counts)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(capture_resource, name, url, raw) for name, url in OFFICIAL_SOURCES.items()]
        receipts = [future.result() for future in futures]
    metadata: dict[str, Any] | None = None
    metadata_error = "official_article_metadata_unavailable"
    api = next(receipt for receipt in receipts if receipt["name"] == "figshare_api")
    if api["status"] == "success":
        attempt = api["attempts"][-1]
        try:
            metadata = figshare_metadata((raw / attempt["body_file"]).read_bytes())
            metadata_error = ""
        except ValueError as error:
            metadata_error = str(error)
    files: list[dict[str, Any]] = []
    if metadata:
        for item in metadata["files"]:
            files.append({"file_id": str(item.get("id", "")), "name": str(item.get("name", "")),
                          "size": item.get("size"), "download_url": str(item.get("download_url", "")),
                          "computed_md5": item.get("computed_md5"),
                          "within_single_file_budget": isinstance(item.get("size"), int) and item["size"] <= 500 * 1024**2})
    inventory = pd.DataFrame(files, columns=["file_id", "name", "size", "download_url",
                                           "computed_md5", "within_single_file_budget"])
    inventory.to_parquet(processed / "official_file_inventory.parquet", index=False)
    # No cell label or protein vector may be inferred from promotional prose.
    qualification = pd.DataFrame([
        {"requirement": "official_article_inventory", "status": "passed" if metadata else "unavailable",
         "reason": metadata_error, "required_for_trial": True},
        {"requirement": "precomputed_numeric_embeddings", "status": "not_acquired",
         "reason": "file_inventory_review_required" if metadata else "official_inventory_unavailable",
         "required_for_trial": True},
        {"requirement": "exact_HuH7_context", "status": "unknown",
         "reason": "no_author_cell_label_table_acquired;normal_liver_is_proxy_only", "required_for_trial": True},
        {"requirement": "NCBI_gene_mapping_and_coverage", "status": "not_estimable",
         "reason": "requires_actual_numeric_vectors_and_protein_identifier_table", "required_for_trial": True},
        {"requirement": "resource_license", "status": "known" if metadata and metadata.get("license") else "unknown",
         "reason": json.dumps(metadata.get("license"), ensure_ascii=False) if metadata and metadata.get("license") else "no_authoritative_license_received",
         "required_for_trial": True},
        {"requirement": "pretraining_source_overlap", "status": "unresolved",
         "reason": "published_pretraining_is_not_independent_functional_validation", "required_for_trial": False},
    ])
    qualification.to_parquet(processed / "qualification.parquet", index=False)
    source_rows: list[dict[str, Any]] = []
    for receipt in receipts:
        for attempt in receipt["attempts"]:
            source_rows.append({"source": receipt["name"], "url": receipt["url"], **attempt})
    pd.DataFrame(source_rows).to_parquet(processed / "resource_attempts.parquet", index=False)
    summary = {
        "run_id": RUN_ID, "module": "PINNACLE", "status": "stopped_input_gate",
        "target_task": "HuH7_LDL_uptake", "trained": False, "rankings_generated": False,
        "candidate_coverage": None, "exact_cell_context_verified": False,
        "official_metadata_available": metadata is not None, "official_file_count": len(inventory),
        "article_license": metadata.get("license") if metadata else None,
        "article_version": metadata.get("version") if metadata else None,
        "local_resource_search": local_counts,
        "input_counts": {"official_entries": len(OFFICIAL_SOURCES), "http_attempts": len(source_rows)},
        "output_counts": {"response_receipts": len(receipts), "file_inventory_rows": len(inventory),
                          "qualification_rows": len(qualification), "unresolved_identifiers": None},
        "removed_records": 0, "unresolved_identifier_reason": "not_estimable_without_protein_rows",
        "stop_reasons": qualification.loc[qualification.required_for_trial & ~qualification.status.isin(["passed", "known"]), "requirement"].tolist(),
        "raw_sha256": {path.name: file_hash(path) for path in sorted(raw.iterdir()) if path.is_file()},
        "resource_attempts": source_rows,
        "scientific_claim": "No functional improvement or mechanism validation established.",
    }
    exclusive_json(output / "summary.json", summary)
    interpretation_receipt(root, raw, output, summary)
    logger.info("stage=pinnacle_probe status=%s metadata=%s files=%d attempts=%d",
                summary["status"], metadata is not None, len(inventory), len(source_rows))
    return summary
