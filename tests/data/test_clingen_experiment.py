"""Small matched-source fixtures; no downloads or clinical data."""

import numpy as np
import pandas as pd
import pytest

from phenotype_network_v0.data.background_expansion import build_background_edges
from phenotype_network_v0.data.clingen_experiment import ARMS, METRICS, assemble_sources, paired_intervals


def inputs() -> list:
    base_p = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:3"], "hpo_id": ["HP:1", "HP:1"],
        "frequency_weight": [1., 1.],
    })
    source_p = pd.DataFrame({
        "disease_id": ["MONDO:4", "MONDO:5", "MONDO:6"],
        "hpo_id": ["HP:1", "HP:2", "HP:2"], "frequency_weight": [1., .5, 1.],
    })
    base_g = pd.DataFrame({"disease_id": ["MONDO:1", "MONDO:3"], "gene_id": ["10", "30"]})
    source_g = pd.DataFrame({"disease_id": ["MONDO:4", "MONDO:4"], "gene_id": ["10", "10"]})
    decisions = pd.DataFrame({
        "disease_id": ["MONDO:4", "MONDO:5", "MONDO:3"],
        "gene_id": ["10", "20", "30"], "existing_disease_gene_pair": [True, False, False],
        "decision": ["permitted", "permitted", "held_out"],
        "assertion_keys": [["clingen:1"], ["clingen:2"], ["clingen:3"]],
    })
    return [base_p, source_p, base_g, source_g, decisions,
            {"MONDO:1", "MONDO:2", "MONDO:3"}, {"MONDO:1"},
            {"MONDO:1", "MONDO:4"}, {"MONDO:2", "MONDO:3", "MONDO:6"}]


def test_same_gate_only_new_pairs_and_preserved_provenance() -> None:
    arms, extra, qc = assemble_sources(*inputs())
    assert extra.assertion_keys.tolist() == [["clingen:2"]]
    control_p, control_g, control_scope = arms[ARMS[0]]
    plus_p, plus_g, plus_scope = arms[ARMS[1]]
    assert set(control_p.disease_id) == {"MONDO:1", "MONDO:4"}
    assert set(plus_p.disease_id) == {"MONDO:1", "MONDO:4", "MONDO:5"}
    assert control_scope < plus_scope
    assert set(plus_g.loc[plus_g.evidence_role.eq("new_clingen")].gene_id) == {"20"}
    assert len(plus_g) == len(control_g) + 1
    assert qc[ARMS[0]]["genes"]["source_duplicate_pairs"] == 1
    assert qc[ARMS[1]]["new_clingen_dg_pairs"] == 1


@pytest.mark.parametrize("kind", ["blocked", "test", "no_phenotype", "duplicate", "existing", "negative"])
def test_unqualified_or_leaky_increment_rejected(kind: str) -> None:
    args = inputs()
    if kind == "blocked":
        args[-1].add("MONDO:5")
    elif kind == "test":
        args[4].loc[1, "disease_id"] = "MONDO:3"
    elif kind == "no_phenotype":
        args[1] = args[1].loc[args[1].disease_id.ne("MONDO:5")]
    elif kind == "duplicate":
        args[4] = pd.concat([args[4], args[4].iloc[[1]]], ignore_index=True)
    elif kind == "existing":
        args[4].loc[0, "existing_disease_gene_pair"] = False
    else:
        args[1].loc[0, "frequency_weight"] = -1
    with pytest.raises(ValueError):
        assemble_sources(*args)


def test_source_duplicates_do_not_multiply_weights() -> None:
    arms, _, _ = assemble_sources(*inputs())
    pheno, genes, scope = arms[ARMS[1]]
    ic = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 1.]})
    first, _, _ = build_background_edges(pheno, genes, scope, ic, {"10", "20", "30"}, .99)
    other, _, _ = build_background_edges(
        pheno, genes.drop_duplicates(["disease_id", "gene_id"]), scope, ic, {"10", "20", "30"}, .99,
    )
    pd.testing.assert_frame_equal(first, other)
    assert set(first.gene_id) == {"10", "20"}


def bootstrap_rows() -> pd.DataFrame:
    records = []
    for arm, sign in zip(ARMS, (0, 1)):
        for i in range(4):
            records.append({
                "arm": arm, "disease_id": f"MONDO:{i}",
                "disease_family_id": f"family:{i // 2}",
                "best_positive_rank": 10 - sign,
                **{m: .1 + sign * .01 for m in METRICS},
            })
    return pd.DataFrame(records)


def test_bootstrap_paired_cluster_determinism_and_sign() -> None:
    rows = bootstrap_rows()
    first = paired_intervals(rows, seed=42, iterations=40)
    assert first == paired_intervals(rows, seed=42, iterations=40)
    assert first["families"] == 2
    assert first["delta_95_percentile_ci"]["mrr"]["delta"] == pytest.approx(.01)
    assert first["delta_95_percentile_ci"]["median_first_positive_rank"]["delta"] == -1
    rows.loc[4, "disease_family_id"] = "different"
    with pytest.raises(ValueError, match="families"):
        paired_intervals(rows, seed=42, iterations=40)


def test_bootstrap_all_missing_rank_has_explicit_null_interval() -> None:
    rows = bootstrap_rows()
    rows["best_positive_rank"] = np.nan
    result = paired_intervals(rows, seed=42, iterations=10)
    assert result["delta_95_percentile_ci"]["median_first_positive_rank"] == {
        "delta": None, "low": None, "high": None,
    }
