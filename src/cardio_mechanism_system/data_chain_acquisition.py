"""Bounded public resource acquisition with immutable raw files and receipts."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
import logging
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen

from cardio_mechanism_system.io import file_hash, write_json

LOGGER = logging.getLogger(__name__)


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href" and value)


def resource_links(text: str, base: str) -> list[str]:
    """Resolve HTML links, ignoring sort controls and directory parent links."""
    parser = _Links()
    parser.feed(text)
    return sorted({urljoin(base, link) for link in parser.links
        if not link.startswith(("?", "#")) and link not in {"../", "/"}})


class PublicAcquisition:
    """Keep successes immutable; failed and oversized acquisitions stay explicit."""

    def __init__(self, root: Path, config: dict[str, Any]) -> None:
        self.root, self.config = root.resolve(), config
        self.raw = self.root / config["raw"]
        self.out = self.root / config["output"]
        self.interim = self.root / "data/interim/cardio_data_chain" / config["run_id"]
        for folder in (self.raw, self.out, self.interim):
            if not folder.resolve().is_relative_to(self.root):
                raise ValueError("Acquisition path escapes workspace")
            folder.mkdir(parents=True, exist_ok=True)
        self.settings = config["acquisition"]

    def fetch(self, source: dict[str, str], *, metadata: bool = True) -> dict[str, Any]:
        """Use exclusive final writes after a bounded complete response, never clobber raw."""
        filename = source["filename"]
        if Path(filename).name != filename or "/" in filename or "\\" in filename:
            raise ValueError("Unsafe resource filename")
        path = self.raw / filename
        receipt = self.raw / (filename + ".receipt.json")
        if path.exists():
            old = json.loads(receipt.read_text(encoding="utf-8"))
            if (old["sha256"] != file_hash(path) or old["requested_url"] != source["url"]
                    or old.get("range") != source.get("range")):
                raise ValueError("Raw resource changed or URL differs: " + filename)
            return old
        limit = self.settings["maximum_metadata_bytes" if metadata else "maximum_file_bytes"]
        attempts: list[dict[str, Any]] = []
        for attempt in range(self.settings["attempts"]):
            partial = self.interim / (filename + f".attempt{attempt}.partial")
            if partial.exists():
                attempts.append({"attempt": attempt + 1, "error": "prior_partial_preserved"})
                continue
            total = 0
            try:
                headers = {"User-Agent": "cardio-public-data/1.0", "Accept-Encoding": "identity"}
                if source.get("range"):
                    headers["Range"] = source["range"]
                request = Request(source["url"], headers=headers)
                with urlopen(request, timeout=self.settings["timeout_seconds"]) as response:
                    if source.get("range") and response.status != 206:
                        raise ValueError("Server did not honor HTTP Range")
                    content_range = response.headers.get("Content-Range")
                    if source.get("range"):
                        actual = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", str(content_range))
                        requested = re.fullmatch(r"bytes=(\d+)-(\d+)", source["range"])
                        if actual is None or requested is None:
                            raise ValueError("Missing or malformed Content-Range")
                        begin, finish = int(actual[1]), int(actual[2])
                        requested_end = int(requested[2])
                        expected_end = min(requested_end, int(actual[3]) - 1) if actual[3] != "*" else requested_end
                        if begin != int(requested[1]) or finish != expected_end:
                            raise ValueError("Returned Content-Range differs from requested bytes")
                    size = response.headers.get("Content-Length")
                    if size and int(size) > limit:
                        return {**source, "status": "over_size_cap", "declared_bytes": int(size),
                            "maximum_bytes": limit, "attempts": attempts, "acquired": False}
                    with partial.open("xb") as stream:
                        while block := response.read(1024 * 1024):
                            total += len(block)
                            if total > limit:
                                raise ValueError("Response exceeded registered size cap")
                            stream.write(block)
                    final_url = response.url
                    if size and total != int(size):
                        raise ValueError("Truncated response")
                if filename.endswith(".gz"):
                    with partial.open("rb") as stream:
                        if stream.read(2) != b"\x1f\x8b":
                            raise ValueError("Expected gzip, received other content")
                # Copy to a new raw path, preserving any interrupted acquisition separately.
                with partial.open("rb") as incoming, path.open("xb") as outgoing:
                    while block := incoming.read(1024 * 1024):
                        outgoing.write(block)
                value = {**source, "status": "acquired", "acquired": True,
                    "requested_url": source["url"], "final_url": final_url,
                    "server_content_range": content_range,
                    "path": path.relative_to(self.root).as_posix(), "bytes": total,
                    "sha256": file_hash(path), "created_utc": datetime.now(timezone.utc).isoformat(),
                    "attempts": attempts}
                with receipt.open("x", encoding="utf-8") as stream:
                    json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                partial.unlink()
                LOGGER.info("public_source_acquired id=%s bytes=%d", source["id"], total)
                return value
            except Exception as error:
                attempts.append({"attempt": attempt + 1, "error": type(error).__name__,
                    "detail": str(error), "received_bytes": total})
        return {**source, "status": "unavailable", "acquired": False, "attempts": attempts}

    def reconciled(self, result: dict[str, Any]) -> dict[str, Any]:
        """Resolve a prior failed attempt only when an exact immutable success exists."""
        path = self.raw / result["filename"]
        receipt = self.raw / (result["filename"] + ".receipt.json")
        if not result.get("acquired") and path.exists() and receipt.exists():
            success = json.loads(receipt.read_text(encoding="utf-8"))
            if success["requested_url"] == result["url"] and success["sha256"] == file_hash(path):
                return {**success, "prior_manifest_status": result["status"], "reconciled_from_exact_success_receipt": True}
        if result.get("acquired") and file_hash(self.root / result["path"]) != result["sha256"]:
            raise ValueError("Acquisition result hash differs")
        return result

    def run(self) -> list[dict[str, Any]]:
        """Inspect sources then acquire a bounded number of exact-trait data files."""
        manifest = self.out / "acquisition_manifest.json"
        if manifest.exists():
            old = json.loads(manifest.read_text(encoding="utf-8"))
            for item in old["resources"]:
                if item.get("acquired") and file_hash(self.root / item["path"]) != item["sha256"]:
                    raise ValueError("Acquired resource hash differs")
            return old["resources"]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(self.fetch, self.config["sources"]))
        # A canonical GitHub API response is an alternative transport for the same metadata.
        if not any(r["id"] == "eqtl_metadata" and r.get("acquired") for r in results):
            results.append(self.fetch({"id": "eqtl_metadata_api",
                "url": "https://api.github.com/repos/eQTL-Catalogue/eQTL-Catalogue-resources/contents/data_tables/dataset_metadata_r7.tsv?ref=master",
                "filename": "eqtl_dataset_metadata_r7_api.json"}))
        dynamic: list[dict[str, str]] = []
        for result in results:
            if not result.get("acquired") or result["id"] not in {"glgc_credible", "glgc_ancestry"}:
                continue
            text = (self.root / result["path"]).read_text(encoding="utf-8", errors="replace")
            links = resource_links(text, result["final_url"])
            readme = [u for u in links if "readme" in u.lower()]
            files = [u for u in links if re.search(r"\.(gz|txt|tsv|csv|zip)$", urlparse(u).path, re.I)
                and re.search(r"(^|[^a-z])ldl([^a-z]|$)", unquote(urlparse(u).path).lower())]
            if result["id"] == "glgc_ancestry":
                files = [u for u in files if "eur" in u.lower() and "noukb" not in u.lower()]
            for i, url in enumerate(readme[:1] + files[:1]):
                filename = result["id"] + "_" + unquote(Path(urlparse(url).path).name)
                dynamic.append({"id": result["id"] + f"_data_{i}", "url": url, "filename": filename})
        for source in dynamic[:self.settings["maximum_dynamic_files"]]:
            results.append(self.fetch(source, metadata="readme" in source["filename"].lower()))
        write_json(manifest, {"resources": results, "configuration": self.settings,
            "new_blind_validation": False, "colocalization_computed": False})
        return results

    def followups(self) -> list[dict[str, Any]]:
        """Use actual metadata to find liver QTLs and small exact-LDL resources."""
        all_results = []
        plans = [
            ("supplemental_acquisition_manifest.json", [
                dict(id="eqtl_metadata_mirror", url="https://cdn.jsdelivr.net/gh/eQTL-Catalogue/eQTL-Catalogue-resources@master/data_tables/dataset_metadata_r7.tsv", filename="eqtl_metadata_mirror.tsv"),
                dict(id="glgc_credible_retry", url="https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/credible_sets", filename="glgc_credible_retry.html"),
                dict(id="glgc_EUR_index", url="https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/ancestry_specific/LDL_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz.tbi", filename="glgc_EUR_LDL.tbi"),
                *[dict(id="LDLR_" + build, url=f"https://{'grch37.rest' if build == 'GRCh37' else 'rest'}.ensembl.org/lookup/symbol/homo_sapiens/LDLR?content-type=application/json", filename="LDLR_" + build + ".json") for build in ("GRCh37", "GRCh38")],
            ]),
            ("liver_acquisition_manifest.json", [
                dict(id="glgc_LDL_credible_sets", url="https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/credible_sets/LDL_95prct_cred_set.tar.gz", filename="GLGC_LDL_95prct_cred_set.tar.gz"),
                dict(id="glgc_credible_readme", url="https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/credible_sets/README.txt", filename="GLGC_credible_README.txt"),
                dict(id="eqtl_liver_nominal_directory", url="https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/sumstats/QTS000015/QTD000266/", filename="eqtl_liver_nominal_directory.html"),
                dict(id="eqtl_liver_susie_directory", url="https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS000015/QTD000266/", filename="eqtl_liver_susie_directory.html"),
                dict(id="glgc_EUR_index_retry", url="https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/ancestry_specific/LDL_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz.tbi?download=1", filename="glgc_EUR_LDL_retry.tbi"),
            ]),
        ]
        for filename, sources in plans:
            path = self.out / filename
            if path.exists():
                results = json.loads(path.read_text(encoding="utf-8"))["resources"]
            else:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results = list(pool.map(self.fetch, sources))
                write_json(path, {"resources": results})
            results = [self.reconciled(result) for result in results]
            all_results += results
        # Verify tissue/quantification from the actual public inventory before assigning files.
        metadata = next((r for r in all_results if r["id"] == "eqtl_metadata_mirror" and r.get("acquired")), None)
        if metadata:
            import pandas as pd
            table = pd.read_csv(self.root / metadata["path"], sep="\t")
            matched = table.loc[table.study_label.eq("GTEx") & table.tissue_label.eq("liver") & table.quant_method.eq("ge")]
            if len(matched) != 1 or matched.iloc[0].dataset_id != "QTD000266" or matched.iloc[0].study_id != "QTS000015":
                raise ValueError("Pinned liver dataset identity changed")
            path = self.out / "liver_QTL_files_manifest.json"
            if path.exists():
                results = json.loads(path.read_text(encoding="utf-8"))["resources"]
            else:
                sources = [
                    dict(id="liver_eQTL_permuted", url="https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/sumstats/QTS000015/QTD000266/QTD000266.permuted.tsv.gz", filename="QTD000266.permuted.tsv.gz"),
                    dict(id="liver_eQTL_index", url="https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/sumstats/QTS000015/QTD000266/QTD000266.all.tsv.gz.tbi", filename="QTD000266.all.tsv.gz.tbi"),
                    dict(id="liver_eQTL_credible_sets", url="https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/susie/QTS000015/QTD000266/QTD000266.credible_sets.tsv.gz", filename="QTD000266.credible_sets.tsv.gz"),
                ]
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results = list(pool.map(self.fetch, sources))
                write_json(path, {"resources": results, "dataset_metadata": matched.iloc[0].to_dict()})
            results = [self.reconciled(result) for result in results]
            all_results += results
        return all_results
