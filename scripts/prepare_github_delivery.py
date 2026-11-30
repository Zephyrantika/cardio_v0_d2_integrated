"""Export compact public experiment results without changing sealed runs."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
MAX_SUMMARY_BYTES = 1024 * 1024


def prepare(root: Path = ROOT) -> None:
    """Copy public summaries and complete latest module evaluation tables."""
    destination = root/"docs/results"
    destination.mkdir(parents=True,exist_ok=True)
    selected: dict[Path, str] = {}
    # Human-readable historical reports and compact aggregate metrics only.
    names = {"report_zh.md","report.md","summary.csv","summary.json",
        "comparison.csv","metrics_summary.csv","overall_metrics.csv","decision.json"}
    for path in (root/"outputs").rglob("*"):
        if path.is_file() and path.name in names and path.stat().st_size <= MAX_SUMMARY_BYTES:
            selected[path] = "historical_summary"
    latest_outputs = [
        "outputs/cardio_undergraduate_reproduction/author_full_20261128_v1",
        "outputs/cardio_undergraduate_reproduction/author_full_20261128_v1_acceptance",
        "outputs/cardio_undergraduate_integration/undergraduate_20261128_v1",
    ]
    for directory in latest_outputs:
        for path in (root/directory).glob("*"):
            if (path.is_file() and path.suffix in {".md",".csv",".json",".parquet"}
                    and path.stat().st_size <= MAX_SUMMARY_BYTES):
                selected[path] = "latest_module_experiment"
    for directory in [
        "data/processed/cardio_undergraduate_reproduction/author_full_20261128_v1",
        "data/processed/cardio_undergraduate_integration/undergraduate_20261128_v1",
    ]:
        for path in (root/directory).glob("*.parquet"):
            if path.stat().st_size <= 10*1024**2:
                selected[path] = "latest_per_disease_evaluation"
    manifest = []
    for source,kind in sorted(selected.items(),key=lambda pair:pair[0].as_posix()):
        relative = source.relative_to(root)
        target = destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("Snapshot copy differs: "+str(relative))
        manifest.append(dict(source=relative.as_posix(),snapshot=target.relative_to(root).as_posix(),
            bytes=target.stat().st_size,sha256=digest,kind=kind))
    receipt = dict(date="2026-11-28",files=manifest,count=len(manifest),
        total_bytes=sum(row["bytes"] for row in manifest),raw_data_included=False,
        sealed_sources_modified=False,complete_runtime_backup=False)
    (destination/"snapshot_manifest.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    LOGGER.info("event=github_results_prepared files=%d bytes=%d",len(manifest),receipt["total_bytes"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    prepare()
