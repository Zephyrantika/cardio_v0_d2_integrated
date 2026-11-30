"""Synthetic guards for the postfreeze two-case reconciliation."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from run_cardio_two_case_bridge import checked_sources, reconcile, report
from cardio_mechanism_system.io import file_hash


def example_frames() -> dict[str, pd.DataFrame]:
    return {
        "dhcr24_card": pd.DataFrame([{
            "gene_id": "1718", "target": "DHCR24", "original_module_phenotype_gate": False,
            "selection_guard_pass": False, "independent_validation": False,
            "complete_mechanism_evidence": False,
        }]),
        "dhcr24_programs": pd.DataFrame([{
            "target": "DHCR24", "pathway_id": f"R-HSA-{index}", "pathway_name": f"Program {index}",
            "evaluable": True, "independent_replication": False, "statistically_significant": None,
            "measured_genes": 3, "requested_genes": 4, "delta_log2": 0.1,
            "drop_one_each_min": 0.05, "drop_one_each_max": 0.2,
            "same_direction_all_9": True,
        } for index in range(4)]),
        "dhcr24_effects": pd.DataFrame([{
            "gene_id": "1718", "perturbed_target": "DHCR24", "delta_log2": -3.2,
        }]),
        "dhcr24_samples": pd.DataFrame([{
            "target": "DHCR24", "primary_analysis": True, "cell_line": "HepG2",
        } for _ in range(3)]),
        "dhcr24_uptake": pd.DataFrame([{
            "gene_id": "1718", "study_id": "StudyA", "pmid": "101", "source_row": 2,
            "cell_context": "HuH7", "perturbation": "RNAi", "condition": "first",
            "effect": -0.2, "effect_scale": "z", "binary_defined": True,
            "detection_status": "measured_not_detected", "independence_established": False,
        }]),
        "hmgcr_card": pd.DataFrame([{
            "gene_id": "3156", "target": "HMGCR", "original_phenotype_gate_any_pass": False,
            "selection_guard_any_pass": False, "specificity_independent_validation": False,
            "new_complete_mechanism": False, "core_uptake_binary_hit_study_count": 1,
            "LDL_L2G_if_record_available": 0.82,
        }]),
        "hmgcr_uptake": pd.DataFrame([{
            "gene_id": "3156", "symbol": "HMGCR", "query": "lipid",
            "study_id": study, "pmid": str(index), "source_row": index,
            "cell_context": "HuH7", "perturbation": "RNAi", "condition": "first",
            "effect": 0.1, "effect_scale": "z", "binary_defined": True,
            "detection_status": "increase" if index == 1 else "measured_not_detected",
            "independent_validation": False,
        } for index, study in enumerate(("StudyB", "Goedeke2021", "StudyC"))]),
    }


def test_all_stages_keep_missing_not_negative_and_conditions() -> None:
    tables, summary = reconcile(example_frames())
    assert len(tables["case_steps"]) == 8
    assert "not_a_negative" in tables["case_steps"].iloc[1].status
    assert tables["uptake_rows"].detection_status.value_counts().to_dict() == {
        "measured_not_detected": 3, "increase": 1,
    }
    assert summary["hmgcr"]["detected_studies"] == ["Goedeke2021"]
    assert summary["new_independent_validations"] == summary["new_complete_mechanisms"] == 0
    assert "StudyC" in report(tables, summary)


@pytest.mark.parametrize("table,column", [
    ("dhcr24_card", "independent_validation"),
    ("hmgcr_card", "original_phenotype_gate_any_pass"),
    ("dhcr24_uptake", "independence_established"),
    ("hmgcr_uptake", "independent_validation"),
])
def test_approval_or_gate_cannot_be_silently_promoted(table: str, column: str) -> None:
    frames = example_frames()
    frames[table].loc[0, column] = True
    with pytest.raises(ValueError):
        reconcile(frames)


def test_missing_candidate_and_detected_study_change_are_rejected() -> None:
    frames = example_frames()
    frames["dhcr24_card"] = frames["dhcr24_card"].iloc[0:0]
    with pytest.raises(ValueError, match="Expected one"):
        reconcile(frames)
    frames = example_frames()
    frames["hmgcr_uptake"].loc[0, "detection_status"] = "increase"
    with pytest.raises(ValueError, match="detected study"):
        reconcile(frames)


def test_parent_manifest_hash_is_required_and_portable(tmp_path: Path) -> None:
    relative = "data/processed/example/table.parquet"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    pd.DataFrame({"gene_id": ["1718"]}).to_parquet(path, index=False)
    parent = "outputs/example/completion_manifest.json"
    manifest = tmp_path / parent
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "status": "complete", "outputs": {"D:\\old-host\\project\\" +
                                            relative.replace("/", "\\"): file_hash(path)},
    }), encoding="utf-8")
    settings = {"parents": [parent], "inputs": {"case": relative}}
    assert checked_sources(tmp_path, settings)[relative] == file_hash(path)
    pd.DataFrame({"gene_id": ["3156"]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Frozen source"):
        checked_sources(tmp_path, settings)
