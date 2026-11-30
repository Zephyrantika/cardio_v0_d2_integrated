"""Synthetic recovery, compatibility and complete-paper training safeguards."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.conditional_functional import annotate_cultures, compatibility_matrix, directional_prior
from cardio_mechanism_system.condition_recovery_cycle import ConditionRecoveryCycle
from cardio_mechanism_system.identity_recovery import recover_identities


def references():
    catalog = pd.DataFrame(dict(gene_id=["1", "2", "3"], gene_symbol=["A", "B", "C"],
        Synonyms=["shared|oldA", "shared", "-"]))
    history = pd.DataFrame(dict(tax_id=["9606"]*4, GeneID=["11", "1", "-", "21"],
        Discontinued_GeneID=["10", "11", "20", "21"], Discontinued_Symbol=["historicA", "midA", "gone", "cycle"]))
    hgnc = pd.DataFrame(dict(entrez_id=["1", "2"], prev_symbol=["renamedA", "renamedB"]))
    return catalog, history, hgnc


def raw(symbols, ids, *, old_genes=None, old_eligible=None):
    n = len(symbols)
    return pd.DataFrame(dict(source_record=[str(i) for i in range(n)], original_symbol=symbols,
        original_explicit_id=ids, gene_id=old_genes or [None]*n,
        eligible_audit=old_eligible or [False]*n, numeric_valid=[True]*n, author_hit=[True]*n))


def test_explicit_current_id_disambiguates_its_own_shared_alias():
    result = recover_identities(raw(["shared"], ["1"]), *references())
    assert result.recovered_eligible.tolist() == [True]
    assert result.gene_id.tolist() == ["1"]
    assert result.identity_decision.iloc[0] == "explicit_current_disambiguates_supported_alias"
    assert result.all_symbol_candidates.iloc[0] == ["1", "2"]


def test_official_replacement_chain_and_source_name_preserved():
    result = recover_identities(raw(["historicA"], ["10"]), *references())
    assert result.gene_id.tolist() == ["1"] and result.recovered_eligible.all()
    assert result.official_history_chain.iloc[0] == ["10", "11", "1"]
    assert result.original_explicit_id.iloc[0] == "10" and result.original_symbol.iloc[0] == "historicA"


@pytest.mark.parametrize("symbol,identifier,reason", [
    ("B", "1", "explicit_ID_true_symbol_conflict"),
    ("gone", "20", "withdrawn_without_replacement"),
    ("cycle", "21", "history_cycle"),
    ("A", "999", "no_current_or_history_replacement"),
    ("B", "10", "history_replacement_source_symbol_unconfirmed"),
])
def test_unresolved_or_contradictory_identity_never_silently_rescued(symbol, identifier, reason):
    result = recover_identities(raw([symbol], [identifier]), *references())
    assert not result.recovered_eligible.iloc[0] and result.recovery_exclusion.iloc[0] == reason
    assert len(result) == 1


def test_forked_history_is_rejected():
    catalog, history, hgnc = references()
    history = pd.concat([history, pd.DataFrame([dict(tax_id="9606", GeneID="2", Discontinued_GeneID="10", Discontinued_Symbol="historicA")])])
    result = recover_identities(raw(["historicA"], ["10"]), catalog, history, hgnc)
    assert result.recovery_exclusion.iloc[0] == "multiple_history_replacements"


def test_unique_HGNC_previous_symbol_recovery_does_not_guess_unknowns():
    result = recover_identities(raw(["renamedA", "shared", "unknown"], ["", "", ""]), *references())
    assert result.recovered_eligible.tolist() == [True, False, False]
    assert result.gene_id.iloc[0] == "1"


def test_replacement_collision_can_remove_legacy_record_and_all_rows_are_audited():
    source = raw(["A", "historicA"], ["1", "10"], old_genes=["1", None], old_eligible=[True, False])
    source["author_hit"] = [False, True]
    result = recover_identities(source, *references())
    assert result.new_duplicate_canonical.all() and not result.recovered_eligible.any()
    assert result.lost_legacy_record.tolist() == [True, False]
    assert result.author_hit.tolist() == [False, True]
    assert len(result) == 2


def test_controls_do_not_create_primary_duplicates():
    source = raw(["A", "A"], ["1", "1"])
    source["classified_noncontrol"] = [True, False]
    result = recover_identities(source, *references())
    assert result.recovered_eligible.tolist() == [True, False]
    assert not result.new_duplicate_canonical.any()


def test_recovery_decisions_do_not_depend_on_hit_labels():
    source = raw(["historicA", "B"], ["10", "2"])
    first = recover_identities(source, *references())
    source["author_hit"] = ~source.author_hit
    second = recover_identities(source, *references())
    pd.testing.assert_frame_equal(first.drop(columns="author_hit"), second.drop(columns="author_hit"))


@pytest.mark.parametrize("bad", ["nonhuman", "duplicate_source"])
def test_nonhuman_history_and_duplicate_source_fail(bad):
    c, h, g = references()
    source = raw(["A"], ["1"])
    if bad == "nonhuman":
        h.loc[0, "tax_id"] = "10090"
    else:
        source = pd.concat([source, source])
    with pytest.raises(ValueError):
        recover_identities(source, c, h, g)


def registry():
    return pd.DataFrame([
        dict(assay_id="a", study_id="A", cell_context="HuH7", perturbation="KO", endpoint="LDL_uptake", binary_kind="FDR", study_role="core_hepatic"),
        dict(assay_id="a2", study_id="A", cell_context="HuH7", perturbation="KO", endpoint="LDL_uptake", binary_kind="FDR", study_role="core_hepatic"),
        dict(assay_id="b", study_id="B", cell_context="HuH7", perturbation="RNAi", endpoint="LDL_uptake", binary_kind="Active", study_role="core_hepatic"),
        dict(assay_id="c", study_id="C", cell_context="HepG2", perturbation="KO", endpoint="LDL_uptake", binary_kind="FDR", study_role="auxiliary_targeted_library"),
        dict(assay_id="d", study_id="D", cell_context="HuH7", perturbation="RNAi", endpoint="LDL_uptake", binary_kind="none", study_role="core_hepatic"),
    ])


def test_cultures_require_provenance_and_do_not_fill_other_studies():
    evidence = pd.DataFrame([dict(assay_id="a", verified_culture="DMEM_FBS", source_path="source.html",
        source_sha256="a"*64, source_locator="primary.p1", source_excerpt="Primary screen in DMEM and FBS.")])
    result = annotate_cultures(registry(), evidence)
    assert result.assay_id.tolist() == registry().assay_id.tolist()
    assert result.loc[result.assay_id.eq("a"), "verified_culture"].item() == "DMEM_FBS"
    assert result.loc[result.assay_id.ne("a"), "verified_culture"].eq("unknown").all()
    evidence.loc[0, "source_excerpt"] = ""
    with pytest.raises(ValueError, match="provenance"):
        annotate_cultures(registry(), evidence)


def test_compatibility_keeps_all_pairs_and_unknown_culture_is_not_a_match():
    r = registry()
    matrix = compatibility_matrix(r)
    assert len(matrix) == 25 and not matrix.strict_eligible.any()
    same = matrix.loc[matrix.target_assay.eq("a") & matrix.source_assay.eq("a2")].iloc[0]
    assert not same.pooled_diagnostic_eligible and not same.same_cell_exploratory_eligible
    cross = matrix.loc[matrix.target_assay.eq("a") & matrix.source_assay.eq("b")].iloc[0]
    assert cross.same_cell_exploratory_eligible and not cross.same_perturbation
    assert not matrix.loc[matrix.source_assay.eq("d"), "pooled_diagnostic_eligible"].any()


def test_strict_match_requires_full_metadata_and_targeted_library_stays_auxiliary():
    r = registry()
    r["verified_culture"] = "same_medium"
    r.loc[r.assay_id.eq("b"), "perturbation"] = "KO"
    matrix = compatibility_matrix(r)
    assert matrix.loc[matrix.target_assay.eq("a") & matrix.source_assay.eq("b"), "strict_eligible"].item()
    assert not matrix.loc[matrix.source_assay.eq("c"), "same_cell_exploratory_eligible"].any()


def training():
    return pd.DataFrame([
        dict(study_id=s, assay_id=a, gene_id=g, binary_defined=True, detected_increase=inc, detected_decrease=dec)
        for s, a, g, inc, dec in [("A", "a", "1", True, False), ("A", "a2", "1", False, False),
            ("B", "b", "1", False, True), ("B", "b", "2", False, False)]])


def test_direction_specific_prior_equalizes_papers_and_preserves_unknown_state():
    t = training()
    genes = pd.Series(["1", "2", "3"])
    inc, info = directional_prior(t, genes, heldout_study="T", allowed_assays=["a", "a2", "b"], direction="increase")
    dec, _ = directional_prior(t, genes, heldout_study="T", allowed_assays=["a", "a2", "b"], direction="decrease")
    assert inc.source_value.tolist() == [.25, 0, 0]
    assert dec.source_value.tolist() == [.5, 0, 0]
    assert inc.measured_source_studies.tolist() == [2, 1, 0]
    assert inc.training_any_positive.tolist() == [True, False, False]
    assert info["available"] and info["heldout_label_rows"] == 0


@pytest.mark.parametrize("bad", ["heldout", "unqualified", "continuous", "duplicate"])
def test_prior_rejects_leakage_and_invalid_source_states(bad):
    t = training()
    heldout, allowed = "T", ["a", "a2", "b"]
    if bad == "heldout":
        heldout = "A"
    elif bad == "unqualified":
        allowed = ["a"]
    elif bad == "continuous":
        t.loc[0, "binary_defined"] = False
    else:
        t = pd.concat([t, t.iloc[:1]])
    with pytest.raises(ValueError):
        directional_prior(t, pd.Series(["1", "2", "3"]), heldout_study=heldout, allowed_assays=allowed, direction="any")


def test_empty_qualified_source_is_explicitly_unavailable():
    prior, details = directional_prior(training().iloc[:0], pd.Series(["1", "2"]),
        heldout_study="T", allowed_assays=[], direction="any")
    assert not details["available"] and details["reason"] == "no_qualified_training_study"
    assert prior.source_value.eq(0).all() and not prior.training_any_positive.any()


def test_predict_never_reads_heldout_labels_and_recovery_null_is_paired(tmp_path: Path, monkeypatch):
    data, proc = tmp_path/"data", tmp_path/"processed"
    data.mkdir()
    proc.mkdir()
    genes = ["1", "2", "3"]
    pd.DataFrame(dict(gene_id=genes, degree_stratum=["pc"]*3)).to_parquet(data/"context_features.parquet", index=False)
    pd.DataFrame(dict(node_index=[0, 1, 2], node_id=genes, node_type=["gene"]*3)).to_parquet(data/"node_map.parquet", index=False)
    save_npz(data/"A_gene_gene.npz", csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]]))
    r = registry().iloc[:4]
    r.to_parquet(proc/"assay_registry.parquet", index=False)
    compatibility_matrix(r).to_parquet(proc/"condition_compatibility.parquet", index=False)
    t = training()
    for version in ["historical", "repaired"]:
        t.to_parquet(proc/(version+"_facts.parquet"), index=False)
    config = tmp_path/"config.json"
    config.write_text(json.dumps(dict(processed="processed", output="output", graph="data", context_processed="data",
        seed=4, solver=dict(continuation=.7, tolerance=1e-12, max_iterations=500))), encoding="utf-8")
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        if Path(path).name in {"historical_facts.parquet", "repaired_facts.parquet"}:
            assert "filters" in kwargs
            assert kwargs["filters"][0][0] == "assay_id"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    cycle = ConditionRecoveryCycle(tmp_path, config)
    cycle.predict()
    ledger = original(proc/"training_source_ledger.parquet")
    assert ledger.heldout_label_rows.eq(0).all()
    for row in ledger.itertuples(index=False):
        assert row.target_study not in row.source_studies
    index = original(proc/"prediction_index.parquet")
    def scores(version):
        name = index.loc[index.data_version.eq(version)&index.target_assay.eq("a")&index.direction.eq("any"), "prediction_id"].item()
        return original(proc/"predictions"/(name+".parquet"))
    a, b = scores("historical"), scores("repaired")
    np.testing.assert_array_equal(a.same_cell_shuffled_PPI, b.same_cell_shuffled_PPI)
    assert not a.strict_available.any() and a.strict_PPI.eq(0).all()
    assert len(a) == 3 and not a.heldout_study_used_for_training.any()
