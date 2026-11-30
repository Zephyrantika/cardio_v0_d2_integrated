"""Resume the authorized bounded public-data cycle through verification and delivery."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def run_script(name: str) -> None:
    """Stop on a concrete failed stage while retaining completed checkpoints."""
    configure_logger().info("stage=public_cycle step=%s", name)
    subprocess.run([sys.executable, str(ROOT / "scripts" / (name + ".py"))], cwd=ROOT, check=True)


def main() -> None:
    """Continue without routine prompts; honor immutable completed experiments."""
    config = yaml.safe_load((ROOT / "configs/cardio_new_sources.yaml").read_text(encoding="utf-8"))
    out, data = [ROOT / config[k] for k in ("output", "processed")]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "completion_manifest.json").exists():
        run_script("finalize_cardio_new_sources")
        return
    if not (out / "protocol.json").exists():
        run_script("fetch_cardio_new_source_metadata")
        run_script("freeze_cardio_new_sources")
    else:
        run_script("freeze_cardio_new_sources")
    if not (out / "supplement_acquisition.json").exists():
        run_script("fetch_cardio_new_source_tables")
    if not (out / "analysis_status.json").exists():
        run_script("run_cardio_new_sources")
    if not (data / "identifier_sensitivity/joint90_metrics.parquet").exists():
        run_script("run_cardio_identifier_sensitivity")
    run_script("verify_cardio_new_sources")
    code = sorted(set((ROOT / "src").rglob("*.py")) | set((ROOT / "tests").rglob("*.py")) |
                  set((ROOT / "scripts").glob("*.py")))
    hashes = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code}
    receipt_path = out / "pytest_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    if receipt.get("exit_code") != 0 or receipt.get("tested_code_sha256") != hashes:
        started = datetime.now(timezone.utc).isoformat()
        log = out / "pytest_full.txt"
        configure_logger().info("stage=public_cycle step=full_pytest")
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8")
        counts = re.findall(r"(\d+) passed", text)
        receipt = {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_code": result.returncode, "tests_passed": int(counts[-1]) if counts else 0,
            "command": "python -X utf8 -m pytest -q -p no:cacheprovider",
            "tested_code_sha256": hashes, "log_sha256": file_hash(log)}
        write_json(receipt_path, receipt)
        if result.returncode:
            raise RuntimeError("Full tests failed; see " + str(log))
    configure_logger().info("stage=public_cycle tests_passed=%s", receipt["tests_passed"])
    run_script("report_cardio_new_sources")
    run_script("finalize_cardio_new_sources")


if __name__ == "__main__":
    main()
