"""Artificial calibration fixtures; values are not medical thresholds."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.clinical_signal import (
    calibrate_clinical_query, clinical_calibration_template, require_matching_hiphive_terms,
)
from cardio_mechanism_system.query import seed_vector
from cardio_mechanism_system.simplified import clamped_diffusion


@pytest.fixture
def fixture() -> tuple:
    hpo = pd.DataFrame({"hpo_id": ["HP:0000001", "HP:0000002"], "is_obsolete": [False, False], "replaced_by": [None, None]})
    nodes = pd.DataFrame({"node_index": range(4), "node_type": ["phenotype", "phenotype", "gene", "gene"],
                          "node_id": ["HP:0000001", "HP:0000002", "1", "2"]})
    payload = {"query_id": "synthetic_not_a_patient", "fold": 0,
        "phenotypes": [{"id": "HP:0000001", "weight": 1.}],
        "clinical_measurements": [{"feature": "ldl_c", "value": 3., "unit": "mmol/L", "source": "synthetic_fixture"}]}
    calibration = {"schema_version": 1, "rules": [{"feature": "ldl_c", "unit": "mmol/L",
        "hpo_id": "HP:0000002", "center": 1., "scale": 1., "weight_cap": 5., "direction": "above",
        "approved": True, "reviewer": "synthetic_test_only", "reference_id": "synthetic_not_medical",
        "population": "synthetic_fixture"}]}
    return payload, calibration, hpo, nodes


def test_pending_template_cannot_activate(fixture: tuple) -> None:
    payload, _, hpo, nodes = fixture
    result, audit, qc = calibrate_clinical_query(payload, clinical_calibration_template(), hpo, nodes)
    assert result.hpo_ids == ("HP:0000001",)
    assert qc["activated_measurements"] == 0 and not result.measurements.used_by_models.any()
    assert audit.iloc[0].status == "no_approved_calibration"


def test_continuous_measurement_changes_seeds_and_actual_diffusion(fixture: tuple) -> None:
    payload, calibration, hpo, nodes = fixture
    off, _, _ = calibrate_clinical_query(payload, {"schema_version": 1, "rules": []}, hpo, nodes)
    on, audit, qc = calibrate_clinical_query(payload, calibration, hpo, nodes)
    ic = pd.DataFrame({"hpo_id": hpo.hpo_id, "ic": [1., 1.]})
    a, b = seed_vector(off, nodes, ic), seed_vector(on, nodes, ic)
    assert not np.array_equal(a, b) and b[1] > 0
    names = ["hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway"]
    relations = {name: csr_matrix((4, 4)) for name in names}
    relations["hpo_gene"] = csr_matrix(([1., 1.], ([0, 1], [2, 3])), shape=(4, 4))
    relations["gene_hpo"] = relations["hpo_gene"].T.tocsr()
    budget = {"phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6, "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3}}
    before, after = clamped_diffusion(relations, a, budget), clamped_diffusion(relations, b, budget)
    assert before.scores[3] == 0 and after.scores[3] > 0
    assert qc["hpo_set_changed"] and on.measurements.used_by_models.all()
    with pytest.raises(ValueError, match="recomputed"):
        require_matching_hiphive_terms(on, list(off.hpo_ids))
    require_matching_hiphive_terms(on, list(on.hpo_ids))


@pytest.mark.parametrize("change", [{"scale": 0.}, {"center": float("nan")}, {"weight_cap": -1.},
    {"reviewer": ""}, {"reference_id": ""}, {"population": ""}, {"direction": "unknown"},
    {"hpo_id": "HP:9999999"}, {"approved": "true"}, {"unit": "mg/dL"},
    {"center": None}, {"feature": "unknown"}])
def test_invalid_or_unreviewed_calibration_rejected(fixture: tuple, change: dict) -> None:
    payload, calibration, hpo, nodes = fixture
    calibration["rules"][0].update(change)
    with pytest.raises(ValueError):
        calibrate_clinical_query(payload, calibration, hpo, nodes)


def test_missing_no_imputation_and_duplicate_observations_fail(fixture: tuple) -> None:
    payload, calibration, hpo, nodes = fixture
    empty = deepcopy(payload); empty["clinical_measurements"] = []
    result, audit, qc = calibrate_clinical_query(empty, calibration, hpo, nodes)
    assert qc["missing_approved_rule_measurements"] == 1
    assert audit.iloc[0].status == "missing_measurement_no_imputation" and result.measurements.empty
    payload["clinical_measurements"] *= 2
    with pytest.raises(ValueError, match="Repeated"):
        calibrate_clinical_query(payload, calibration, hpo, nodes)


def test_monotonicity_cap_and_no_change_below_reference(fixture: tuple) -> None:
    payload, calibration, hpo, nodes = fixture
    weights = []
    for value in [0., 1., 2., 4., 1000.]:
        payload["clinical_measurements"][0]["value"] = value
        calibration["rules"][0]["weight_cap"] = 2.
        _, audit, _ = calibrate_clinical_query(payload, calibration, hpo, nodes)
        weights.append(audit.iloc[0].derived_weight)
    assert weights == sorted(weights) and weights[0] == 0 and weights[-1] == 2.
