"""Fetch only the public archive entries needed for D2 reproduction, with CRC audits."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import logging
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/"data/raw/cardio_undergraduate_reproduction/author_full_20261128_v1"
URL = "https://github.com/Zephyrantika/cvd_v1_d2/releases/download/v1.0/cvd_v1_d2_full_delivery_2026-11-14.zip"
SIZE = 1248132107
LOGGER = logging.getLogger(__name__)
CURL = shutil.which("curl.exe") or shutil.which("curl") or "curl"


def write_receipt(path: Path, value: object) -> None:
    """Preserve raw metadata across resumes and reject a different receipt."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError("Existing raw receipt differs: "+str(path))
        return
    path.write_text(json.dumps(value,ensure_ascii=True,indent=2)+"\n",encoding="utf-8")


def request_range(start: int, end: int) -> bytes:
    """Reject an HTTP server that ignores the requested byte interval."""
    if end-start+1 > 1024*1024:
        chunks = [(a,min(end,a+1024*1024-1)) for a in range(start,end+1,1024*1024)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            return b"".join(pool.map(lambda bounds:request_range(*bounds),chunks))
    for attempt in range(4):
        try:
            with tempfile.TemporaryDirectory() as temporary:
                headers = Path(temporary)/"headers.txt"
                result = subprocess.run([CURL,"-L","--fail","--silent","--show-error",
                    "--connect-timeout","10","--max-time","60","--range",f"{start}-{end}",
                    "--dump-header",str(headers),URL],capture_output=True,check=True)
                text = headers.read_text(encoding="latin1").lower()
                if f"content-range: bytes {start}-{end}/{SIZE}" not in text:
                    raise ValueError("Unexpected HTTP range response")
                data = result.stdout
            if len(data) != end-start+1:
                raise ValueError("Truncated range")
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(min(2**attempt,8))
    raise AssertionError("unreachable")


class RangeFile(io.RawIOBase):
    """Minimal seekable file for reading the ZIP central directory only."""
    def __init__(self) -> None:
        self.position = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset if whence == 0 else self.position+offset if whence == 1 else SIZE+offset
        return self.position

    def tell(self) -> int:
        return self.position

    def read(self, size: int = -1) -> bytes:
        size = min(SIZE-self.position,size if size >= 0 else SIZE)
        if size <= 0:
            return b""
        data = request_range(self.position,self.position+size-1)
        self.position += len(data)
        return data


def catalog() -> list[dict]:
    """Save the immutable central-directory inventory, avoiding large raw databases."""
    path = RAW/"v1_archive_catalog.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    with zipfile.ZipFile(RangeFile()) as archive:
        rows = [dict(name=i.filename,size=i.file_size,compressed_size=i.compress_size,
            offset=i.header_offset,crc=i.CRC,compression=i.compress_type) for i in archive.infolist() if not i.is_dir()]
    write_receipt(path,rows)
    return rows


def extract_one(row: dict) -> dict:
    """Decode one original entry after checking its ZIP CRC and safe target path."""
    relative = Path(row["name"])
    if relative.anchor or ".." in relative.parts:
        raise ValueError("Unsafe ZIP member")
    target = RAW/"v1_entries"/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        data = target.read_bytes()
    else:
        # A local header normally fits within 4 KiB. Read its payload in the same request.
        start = row["offset"]
        end = min(SIZE-1,start+row["compressed_size"]+4095)
        block = request_range(start,end)
        header = struct.unpack("<4s5H3L2H",block[:30])
        if header[0] != b"PK\x03\x04":
            raise ValueError("Bad ZIP local header")
        offset = 30+header[-2]+header[-1]
        if offset+row["compressed_size"] > len(block):
            block = request_range(start,start+offset+row["compressed_size"]-1)
        payload = block[offset:offset+row["compressed_size"]]
        data = zlib.decompress(payload,-15) if row["compression"] == 8 else payload
        if row["compression"] not in (0,8):
            raise ValueError("Unsupported ZIP encoding")
        if len(data) != row["size"] or zlib.crc32(data) != row["crc"]:
            raise ValueError("Entry integrity failure: "+row["name"])
        target.write_bytes(data)
    if len(data) != row["size"] or zlib.crc32(data) != row["crc"]:
        raise ValueError("Existing raw entry integrity failure")
    LOGGER.info("event=asset_ready bytes=%d member=%s",len(data),row["name"])
    return dict(**row,sha256=hashlib.sha256(data).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["catalog","foundation","runtime"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    RAW.mkdir(parents=True,exist_ok=True)
    if args.stage == "runtime":
        repo = ROOT/".external_sources/cvd_v1_d2_09af266"
        names = subprocess.check_output(["git","-c","core.quotePath=false","ls-tree","-r","--name-only","v1.0"],cwd=repo).decode("utf-8").splitlines()
        names = [n for n in names if n.startswith("03_代码/") and (n.endswith(".py") or "/configs/" in n)]
        def fetch(name: str) -> dict:
            path = RAW/"runtime_v1"/name.removeprefix("03_代码/")
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                url = "https://raw.githubusercontent.com/Zephyrantika/cvd_v1_d2/v1.0/"+urllib.parse.quote(name)
                result = subprocess.run([CURL,"-L","--fail","--silent","--show-error",
                    "--connect-timeout","10","--max-time","45","--retry","4","--retry-all-errors",url],capture_output=True,check=True)
                path.write_bytes(result.stdout)
            return dict(path=path.relative_to(RAW).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with ThreadPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(fetch,names))
        write_receipt(RAW/"runtime_receipt.json",rows)
        LOGGER.info("event=runtime_ready files=%d",len(rows))
        return
    rows = catalog()
    if args.stage == "catalog":
        for row in rows:
            if any(key in row["name"] for key in ["folds/","graphs/","processed/","scores/","consensus/","modules_doc/","src/"]):
                LOGGER.info("member=%s size=%d compressed=%d",row["name"],row["size"],row["compressed_size"])
        LOGGER.info("event=catalog_complete entries=%d",len(rows))
        return
    selected = [r for r in rows if (
        (r["name"].startswith("./04_") and (any(s in r["name"] for s in ["/folds/","/graphs/"])
            or ("/processed/" in r["name"] and Path(r["name"]).name in {
                "cardiovascular_disease_genes.parquet","cardiovascular_disease_phenotypes.parquet",
                "go_gene_annotations.parquet","string_gene_edges_700.parquet","string_gene_edges_900.parquet"})))
        or ("/v0/" in r["name"] and ("/modules/" in r["name"] or r["name"].endswith("rwr_qc.json")))
        or ("/direction2/" in r["name"] and any(s in r["name"] for s in ["/scores/","/consensus/","/modules_doc/","/audit/"])))]
    selected.sort(key=lambda r:r["compressed_size"])
    LOGGER.info("event=fetch_selected entries=%d compressed_bytes=%d",len(selected),sum(r["compressed_size"] for r in selected))
    with ThreadPoolExecutor(max_workers=4) as pool:
        extracted = list(pool.map(extract_one,selected))
    write_receipt(RAW/"foundation_receipt.json",dict(archive_url=URL,
        whole_archive_digest_verified=False,entries=extracted))


if __name__ == "__main__":
    main()
