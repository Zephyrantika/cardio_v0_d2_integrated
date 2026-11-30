"""Meaningful data-role and provenance contracts for the finite model pilot."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cardio_mechanism_system.io import file_hash
from cardio_mechanism_system.model_feasibility import branch_decision, functional_inventory, project_path, validate_hashes


def test_missing_model_is_not_evaluated_as_zero_performance() -> None:
    result = branch_decision("PINNACLE", dict(status="stopped_input_gate", trained=False,
        rankings_generated=False, candidate_coverage=None, stop_reasons=["embeddings_unavailable"]))
    assert result["functional_improvement"] == "not_estimated_no_new_ranking"
    assert result["mechanism_validation"] == "not_established"


@pytest.mark.parametrize("field", ["trained", "rankings_generated", "mechanism_independently_validated"])
def test_unapproved_model_or_scientific_claim_cannot_enter_receipt(field: str) -> None:
    with pytest.raises(ValueError):
        branch_decision("model", dict(status="complete", stop_reasons=[], **{field: True}))


def test_inventory_retains_continuous_assay_and_unmapped_genes() -> None:
    facts = pd.DataFrame(dict(study_id=["A", "A", "B"], assay_id=["screen", "screen", "continuous"],
        gene_id=["1", "2", "3"], binary_kind=["author", "author", "none"],
        detected_increase=[True, False, None], detected_decrease=[False, False, None],
        confirmed_biological_negative=[False] * 3))
    result = functional_inventory(facts, {"1", "3"}).set_index("assay_id")
    assert result.loc["screen", "input_count"] == result.loc["screen", "output_count"] == 2
    assert result.loc["screen", "unresolved_identifiers"] == 1
    assert pd.isna(result.loc["continuous", "any_author_hits"])
    assert not result.new_blind_validation.any() and not result.used_to_train.any()
    with pytest.raises(ValueError, match="Duplicate"):
        functional_inventory(pd.concat([facts, facts.iloc[:1]]), {"1", "2", "3"})


def test_receipt_rejects_tampering_and_path_escape(tmp_path: Path) -> None:
    item = tmp_path / "response.bin"
    item.write_bytes(b"original response")
    record = {"response.bin": file_hash(item)}
    validate_hashes(tmp_path, record)
    item.write_bytes(b"changed response")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_hashes(tmp_path, record)
    with pytest.raises(ValueError, match="leaves"):
        project_path(tmp_path, "../external.bin")
