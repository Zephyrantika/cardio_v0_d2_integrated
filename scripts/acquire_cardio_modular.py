"""Fetch the explicitly budgeted public author assets for the modular pilot."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import acquire_asset, save_json


def main() -> None:
    """Acquire independent sources concurrently, retaining individual failures."""
    logger = configure_logger()
    c = json.loads((ROOT / "configs/cardio_modular_pilot.json").read_text(encoding="utf-8"))
    raw, out = ROOT / c["raw"], ROOT / c["output"]
    assets = [
        ("cvd_adata.h5ad", "https://zenodo.org/api/records/15744294/files/cvd_adata.h5ad/content",
         "ab6f6dd965b5ef4feeb85498d6a14bc3", 275047134),
        ("demo_count_adata.h5ad", "https://zenodo.org/api/records/15744294/files/demo_count_adata.h5ad/content",
         "2818cee8c71a037239d5802794e124dd", 26858610),
        ("bulkformer_latest_manifest.json", "https://raw.githubusercontent.com/KangBoming/bulkformer-latest/main/model/downloads/bulkformer-latest.json", None, None),
        ("bulkformer_latest_source.zip", "https://codeload.github.com/KangBoming/bulkformer-latest/zip/refs/heads/main", None, None),
        ("cvd_atlas_dataset_metadata.txt", "https://ngdc.cncb.ac.cn/cvd/download/file/Dataset_meta.txt", None, None),
    ]
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(acquire_asset, url, raw / name, expected_md5=md5,
                               expected_bytes=size, attempts=c["source_download_attempts"]): name
                   for name, url, md5, size in assets}
        for future in as_completed(futures):
            name = futures[future]
            try:
                result = {"asset": name, "status": "downloaded_verified", **future.result()}
            except Exception as exc:
                result = {"asset": name, "status": "unavailable", "error": str(exc)}
            results.append(result)
            logger.info(json.dumps({"event": "asset_complete", "asset": name, "status": result["status"]}))
            save_json(out / "acquisition_status.json", results)


if __name__ == "__main__":
    main()
