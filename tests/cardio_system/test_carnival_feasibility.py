"""Small fixtures prove heldout responses cannot enter regulatory input scoring."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.carnival_feasibility import (
    prepare_expression_inputs, qualify_signed_pkn, split_response_roles,
)


def test_response_split_is_order_independent_and_excludes_perturbed_target() -> None:
    genes = [str(i) for i in range(80)]
    first = split_response_roles(genes, perturbed_gene_id="10", seed=8).set_index("gene_id")
    second = split_response_roles(genes[::-1], perturbed_gene_id="10", seed=8).set_index("gene_id")
    pd.testing.assert_frame_equal(first.sort_index(), second.sort_index())
    assert first.loc["10", "role"] == "target_self_QC_excluded"
    with pytest.raises(ValueError):
        split_response_roles(["1", "1"], perturbed_gene_id="1")


def test_heldout_changes_do_not_change_activity_or_input_network() -> None:
    rng = np.random.default_rng(4)
    genes = [str(i) for i in range(90)]
    expr = pd.DataFrame(rng.normal(size=(90, 6)), columns=list("abcdef"))
    expr.insert(0, "gene_id", genes)
    samples = pd.DataFrame({"sample_id": list("abcdef"), "target": ["Native"] * 3 + ["X"] * 3,
                            "role": ["control"] * 3 + ["gene_KO"] * 3})
    net = pd.DataFrame({"source": ["TF"] * 90, "target": genes, "weight": np.resize([1., -1.], 90)})
    original = prepare_expression_inputs(expr, samples, net, target="X", target_gene_id="8")
    roles = original["response_roles"].set_index("gene_id").role
    altered = expr.copy()
    changed = altered.gene_id.map(roles).ne("activity_input")
    altered.loc[changed, list("abcdef")] += 10000
    rerun = prepare_expression_inputs(altered, samples, net, target="X", target_gene_id="8")
    pd.testing.assert_frame_equal(original["TF_activity_samples"], rerun["TF_activity_samples"])
    assert not set(original["activity_network"].target) & set(roles.index[roles.ne("activity_input")])


def test_direction_sign_and_identifier_exclusions_are_audited() -> None:
    catalog = pd.DataFrame({"gene_id": ["1", "2"], "gene_symbol": ["A", "B"], "Synonyms": ["-", "-"]})
    frame = pd.DataFrame({"source": ["P1"] * 5, "target": ["P2"] * 5,
        "source_genesymbol": ["A"] * 5, "target_genesymbol": ["B", "B", "B", "NO", "B"],
        "is_directed": [1, 0, 1, 1, 1], "is_stimulation": [1, 1, 1, 1, 1], "is_inhibition": [0, 0, 1, 0, 0]})
    edges, audit = qualify_signed_pkn(frame, catalog)
    assert len(edges) == 1
    assert len(audit) == 5
    assert audit.exclusion_reason.tolist() == ["", "not_directed", "unknown_or_conflicting_sign", "unresolved_or_ambiguous_identifier", ""]
    frame["is_directed"] = frame.is_directed.astype(object)
    frame.loc[0, "is_directed"] = "unknown"
    with pytest.raises(ValueError, match="Malformed"):
        qualify_signed_pkn(frame, catalog)


def test_opposing_pkn_signs_cannot_become_unambiguous_solver_edges() -> None:
    catalog = pd.DataFrame({"gene_id": ["1", "2"], "gene_symbol": ["A", "B"], "Synonyms": ["-", "-"]})
    frame = pd.DataFrame({"source": ["P1", "P1"], "target": ["P2", "P2"],
        "source_genesymbol": ["A", "A"], "target_genesymbol": ["B", "B"],
        "is_directed": [1, 1], "is_stimulation": [1, 0], "is_inhibition": [0, 1]})
    edges, audit = qualify_signed_pkn(frame, catalog)
    assert edges.empty
    assert audit.exclusion_reason.eq("opposing_signs_same_directed_pair").all()
