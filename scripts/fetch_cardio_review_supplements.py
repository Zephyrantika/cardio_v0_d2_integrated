"""Acquire the two XML-discovered public attachments of preselected CAD studies."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml

from cardio_mechanism_system.io import configure_logger, write_json
from fetch_cardio_review_sources import acquire_one

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Retain acquisition URLs and never replace existing raw supplementary files."""
    settings = yaml.safe_load((ROOT / "configs/cardio_evidence_review.yaml").read_text(encoding="utf-8"))
    raw = ROOT / settings["raw"]
    tasks = [
        (raw / "vascular_ppi_2024.xlsx", "https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs42003-023-05705-1/MediaObjects/42003_2023_5705_MOESM4_ESM.xlsx"),
        (raw / "smc_trajectories_2026.xlsx", "https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-026-70530-z/MediaObjects/41467_2026_70530_MOESM3_ESM.xlsx"),
    ]
    receipt_path = raw / "supplemental_receipts.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(acquire_one, tasks))
    write_json(receipt_path, {"scope": "two_attachments_of_the_three_preselected_studies_no_new_study",
                              "receipts": receipts})
    configure_logger().info("stage=review_supplements total=%s downloaded=%s", len(receipts),
        sum(r["status"] == "downloaded" for r in receipts))


if __name__ == "__main__":
    main()
