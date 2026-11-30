"""Freeze bounded new-source evaluation before reading its gene result tables."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/cardio_new_sources.yaml"


def main() -> None:
    """Persist protocol, prediction hashes, exposure, and execution checkpoint."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    target = out / "protocol.json"
    if target.exists():
        frozen = json.loads(target.read_text(encoding="utf-8"))
        if frozen["config_sha256"] != file_hash(CONFIG):
            raise ValueError("Frozen configuration changed")
        for item in frozen["frozen_rankings"].values():
            if file_hash(ROOT / item["path"]) != item["sha256"]:
                raise ValueError("Frozen prediction changed")
        return
    write_json(target, {"frozen_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": config, "config_sha256": file_hash(CONFIG),
        "candidate_sha256": file_hash(ROOT / config["candidates"]),
        "frozen_rankings": {k: {"path": v, "sha256": file_hash(ROOT / v)}
                            for k, v in config["rankings"].items()},
        "title_abstract_methods_and_some_maintext_results_exposed": True,
        "gene_level_supplement_tables_read_before_freeze": False,
        "blind_or_preregistered_test": False,
        "exposed_examples": ["LDLR", "MYLIP", "MVK", "LTBR", "HMGCR", "FDPS", "FASN"],
        "maintext_exposure": "cholesterol_Screen1_368_Screen2_359_Screen3_227_author_hits_and_selected_gene_examples",
        "old_functional_and_CAD_results_are_development_material": True,
        "academic_MCP": "unavailable_public_EuropePMC_publisher_interfaces_used",
        "sources_added_to_graph": False,
        "known_access_failures": [
            "EuropePMC PMC12011201 fullTextXML returned HTTP500",
            "PMC web returned recaptcha; route stopped",
            "Atherosclerosis publisher fulltext web returned403; route stopped"],
        "scope": "bounded_two_candidate_source_audit_not_systematic_review",
        "clinical_patient_data": False})
    write_json(out / "execution_status.json", {"phase": "evaluation_frozen",
        "completed": ["autonomous_plan", "candidate_methods_audit", "prediction_and_protocol_freeze"],
        "remaining": ["acquire_gene_tables", "map_and_evaluate", "independent_verification",
                      "full_pytest", "report_seal_package"],
        "routine_continue_from_user_required": False})
    configure_logger().info("stage=new_sources_protocol status=frozen")


if __name__ == "__main__":
    main()
