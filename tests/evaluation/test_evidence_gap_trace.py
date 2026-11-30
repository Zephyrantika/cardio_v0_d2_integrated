"""Small synthetic evidence-policy and provenance tests; no external data."""

from pathlib import Path
import json
import logging
import runpy

import pandas as pd
import pytest

from phenotype_network_v0.evaluation.evidence_gap_trace import (
    assemble_trace_sources, classify_trace_gap, select_trace_targets, trace_fold,
)

ROOT = Path(__file__).resolve().parents[2]
RUNNER = runpy.run_path(str(ROOT / "scripts/trace_background_annotation_gaps.py"))


def test_target_selection_retains_multiple_and_outside_candidate_positives() -> None:
    diseases = pd.DataFrame({
        "arm": ["all_disease"] * 4, "fold": [0] * 4,
        "disease_id": ["D1", "D2", "D3", "D4"], "disease_name": ["a", "b", "c", "d"],
        "candidate_positives": [1, 1, 0, 1], "annotated_positives": [0, 1, 0, 0],
        "best_positive_rank": [501., 700., float("nan"), 500.],
    })
    positives = pd.DataFrame({
        "arm": ["all_disease"] * 3, "fold": [0] * 3,
        "disease_id": ["D1", "D1", "D2"], "gene_id": ["10", "20", "30"],
        "background_hpo_annotations": [0, 0, 1],
    })
    targets, selection = select_trace_targets(diseases, positives)
    assert set(targets.gene_id) == {"10", "20"}
    assert selection.trace_selected.sum() == 1
    assert selection.selection_reason.tolist() == [
        "unannotated_and_missed500", "some_positive_annotated",
        "outside_candidates", "first_positive_in_top500",
    ]
    with pytest.raises(ValueError, match="Duplicate positive"):
        select_trace_targets(diseases, pd.concat([positives, positives.iloc[:1]]))


@pytest.mark.parametrize(
    ("raw", "mapped", "positive", "effective", "expected"),
    [
        (0, set(), set(), set(), "gene_absent_from_raw_source"),
        (1, set(), set(), set(), "no_policy_retained_gene_disease"),
        (1, {"Q"}, set(), set(), "no_eligible_positive_parent_hpo"),
        (1, {"Q"}, {"Q"}, set(), "no_positive_training_ic_hpo"),
        (1, {"Q"}, {"Q"}, {"Q"}, "only_query_disease_evidence_embargoed"),
        (1, {"Q", "V"}, {"Q", "V"}, {"Q", "V"}, "query_and_other_heldout_evidence_embargoed"),
        (1, {"F"}, {"F"}, {"F"}, "also_family_or_ancestor_evidence_embargoed"),
        (1, {"A"}, {"A"}, {"A"}, "allowed_positive_source_but_missing_edge"),
        (1, {"X"}, {"X"}, {"X"}, "unexplained_source_selection_exclusion"),
    ],
)
def test_reason_precedence(raw, mapped, positive, effective, expected) -> None:
    assert classify_trace_gap(
        raw_records=raw, mapped=mapped, positive=positive, effective=effective,
        allowed={"A"}, blocked={"Q", "V", "F"}, heldout={"Q", "V"}, query="Q",
    ) == expected


def fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    targets = pd.DataFrame({
        "fold": [0], "disease_id": ["Q"], "disease_name": ["query"],
        "gene_id": ["10"], "gene_symbol": ["ABC"], "rank": [700.],
        "background_hpo_annotations": [0],
    })
    p = pd.DataFrame({
        "disease_id": ["Q", "V", "F", "A", "Z"], "original_disease_id": ["OQ", "OV", "OF", "OA", "OZ"],
        "hpo_id": ["HP:1", "HP:1", "HP:1", "HP:1", "HP:0"], "frequency_weight": [1.] * 5,
        "evidence_decision": ["eligible_positive_parent"] * 3
        + ["conflicting_parent_assertions", "eligible_positive_parent"],
    })
    g = pd.DataFrame({
        "disease_id": ["Q", "V", "F", "A", "Z"], "gene_id": ["10"] * 5,
        "original_disease_id": ["OQ", "OV", "OF", "OA", "OZ"], "policy_input": ["source_genes"] * 5,
    })
    raw = pd.DataFrame({
        "gene_id": ["10", "10"], "original_disease_id": ["OQ", "OX"],
        "canonical_source_disease_id": ["Q", None], "source_row": [2, 3],
        "source_retained": [True, False], "source_removal_reason": ["", "unresolved_disease"],
    })
    return targets, p, g, raw


def fold_trace(targets, p, g, raw):
    return trace_fold(
        targets, p, g, raw,
        pd.DataFrame({"hpo_id": ["HP:1", "HP:0"], "ic": [1., 0.]}),
        {"A", "Z"}, pd.DataFrame({
            "disease_id": ["Q", "V", "F"], "exclusion_reasons": [
                ["heldout_disease"], ["heldout_disease"], ["heldout_ancestor"],
            ],
        }), {"Q", "V"}, pd.DataFrame({"gene_id": ["20"], "weight": [1.]}),
    )


def test_trace_keeps_raw_unresolved_alternative_and_gate_zero_ic_distinct() -> None:
    targets, p, g, raw = fixture()
    relations, sources, records = fold_trace(targets, p, g, raw)
    assert relations.primary_reason.iloc[0] == "also_family_or_ancestor_evidence_embargoed"
    assert relations.effective_source_diseases.iloc[0] == ["F", "Q", "V"]
    assert relations.unresolved_alternative_source_ids.iloc[0] == ["OX"]
    assert relations.unresolved_alternative_records.iloc[0] == 1
    source = sources.set_index("source_disease_id")
    assert source.loc["A", "eligible_parent_hpo_records"] == 0  # NOT/conflict veto.
    assert source.loc["Z", "eligible_parent_hpo_records"] == 1
    assert source.loc["Z", "positive_ic_hpo_records"] == 0
    assert source.loc["F", "is_family_or_ancestor_not_heldout"]
    assert len(records) == 2
    assert records.loc[records.source_row.eq(3), "canonical_source_disease_id"].isna().all()


def test_trace_rejects_allowed_positive_source_missing_edge() -> None:
    targets, p, g, raw = fixture()
    p.loc[p.disease_id.eq("A"), "evidence_decision"] = "eligible_positive_parent"
    with pytest.raises(ValueError, match="allowed_positive_source_but_missing_edge"):
        fold_trace(targets, p, g, raw)


@pytest.mark.parametrize("has_raw", [False, True])
def test_trace_with_no_retained_gene_source_keeps_output_schema(has_raw: bool) -> None:
    targets, p, g, raw = fixture()
    relations, sources, records = fold_trace(
        targets, p, g.iloc[:0], raw if has_raw else raw.iloc[:0],
    )
    assert relations.primary_reason.iloc[0] == (
        "no_policy_retained_gene_disease" if has_raw else "gene_absent_from_raw_source"
    )
    assert sources.empty
    assert "effective_before_embargo" in sources and "is_allowed" in sources
    assert len(records) == (2 if has_raw else 0)
    assert "source_retained" in records and "source_row" in records


def test_assemble_does_not_substitute_global_sources_for_benchmark_policy() -> None:
    _, p, g, _ = fixture()
    source_p, source_g = p.copy(), g.copy()
    base_p = p.loc[p.disease_id.eq("Q")].copy()
    base_p["frequency_weight"] = 0.
    base_p["evidence_decision"] = "negative_or_zero_parent_assertion"
    base_g = g.loc[g.disease_id.eq("Q")].copy()
    base_g["gene_id"] = "99"  # Global 10 must not overwrite frozen benchmark 99.
    allp, allg, excluded, counts = assemble_trace_sources(
        source_p, base_p, source_g, base_g, {"Q"},
    )
    assert allg.loc[allg.disease_id.eq("Q"), "gene_id"].tolist() == ["99"]
    assert len(allp) == 5 and len(allg) == 5
    assert allp.loc[allp.disease_id.eq("Q"), "frequency_weight"].tolist() == [0.]
    assert len(excluded) == 2
    assert counts["source_genes"] == {
        "input_records": 5, "output_records": 4, "removed_records": 1, "unresolved_identifiers": 0,
    }


def test_no_data_parsed_before_diagnostic_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed(*args):
        raise ValueError("diagnostic not verified")

    def forbidden(*args, **kwargs):
        raise AssertionError("parsed data before verifying diagnostic")

    monkeypatch.setitem(RUNNER["analyze"].__globals__, "verify_upstream", failed)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    with pytest.raises(ValueError, match="diagnostic not verified"):
        RUNNER["analyze"]({"data_root": tmp_path}, "s", "d", "new", logging.getLogger(__name__))
    assert not (tmp_path / "outputs").exists()


def test_output_path_safety_and_no_overwrite(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        RUNNER["run_path"](tmp_path, "../raw")
    path = RUNNER["run_path"](tmp_path, "existing")
    path.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        RUNNER["analyze"]({"data_root": tmp_path}, "s", "d", "existing", logging.getLogger(__name__))


def test_upstream_scope_source_tamper_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(RUNNER["DIAG"], "verify", lambda *args: {"status": "passed"})
    settings = {"data_root": tmp_path}
    data, _, output = RUNNER["SCOPE"]["roots"](settings, "synthetic")
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    source = data / "gene_sources.txt"
    source.write_text("frozen", encoding="utf-8")
    (output / "preparation.json").write_text(json.dumps({
        "artifacts": {source.name: RUNNER["source_fingerprint"](source)},
    }), encoding="utf-8")
    RUNNER["verify_upstream"](settings, "synthetic", "diagnostic")
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Artifact mismatch"):
        RUNNER["verify_upstream"](settings, "synthetic", "diagnostic")


def test_verify_rejects_output_input_and_code_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    helpers = RUNNER["verify"].__globals__
    output = RUNNER["run_path"](tmp_path, "tiny")
    output.mkdir(parents=True)
    source, artifact = tmp_path / "input.txt", output / "trace.txt"
    source.write_text("source", encoding="utf-8")
    artifact.write_text("result", encoding="utf-8")
    monkeypatch.setitem(helpers, "verify_upstream", lambda *args: None)
    monkeypatch.setitem(helpers, "input_paths", lambda *args: {"raw": source})
    monkeypatch.setitem(helpers, "check_sources", lambda *args: None)
    code = RUNNER["code_identity"]()
    contract = output / "contract.json"
    contract.write_text(json.dumps({
        "source_run": "s", "diagnostic_run": "d",
        "inputs": RUNNER["SCOPE"]["fingerprints"]({"raw": source}), "code": code,
    }), encoding="utf-8")
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps({
        "status": "complete", "artifacts": {
            p.name: RUNNER["source_fingerprint"](p) for p in (artifact, contract)
        },
    }), encoding="utf-8")
    assert RUNNER["verify"]({"data_root": tmp_path}, "s", "d", "tiny")["status"] == "passed"
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="drift"):
        RUNNER["verify"]({"data_root": tmp_path}, "s", "d", "tiny")
    source.write_text("source", encoding="utf-8")
    monkeypatch.setitem(helpers, "code_identity", lambda: {})
    with pytest.raises(ValueError, match="drift"):
        RUNNER["verify"]({"data_root": tmp_path}, "s", "d", "tiny")
    monkeypatch.setitem(helpers, "code_identity", lambda: code)
    artifact.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Artifact mismatch"):
        RUNNER["verify"]({"data_root": tmp_path}, "s", "d", "tiny")


def test_tiny_raw_to_report_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from phenotype_network_v0.data.background_expansion import _read_source
    from phenotype_network_v0.data.human_knowledge import qualify_parent_phenotypes

    paths = {}
    raw_g = tmp_path / "genes.txt"
    raw_g.write_text(
        "ncbi_gene_id\tgene_symbol\tdisease_id\tassociation_type\tsource\n"
        "10\tABC\tOMIM:1\tMENDELIAN\ttest\n20\tDEF\tOMIM:2\tMENDELIAN\ttest\n",
        encoding="utf-8",
    )
    raw_p = tmp_path / "phenotype.hpoa"
    raw_p.write_text(
        "#database_id\thpo_id\tqualifier\tfrequency\treference\tevidence\n"
        "OMIM:1\tHP:1\t\t1/1\tPMID:1\tTAS\nOMIM:2\tHP:1\t\t1/1\tPMID:2\tTAS\n",
        encoding="utf-8",
    )
    mondo = tmp_path / "mondo.obo"
    mondo.write_text(
        "[Term]\nid: Q\nname: query\nxref: OMIM:1\n\n"
        "[Term]\nid: A\nname: allowed\nxref: OMIM:2\n\n", encoding="utf-8",
    )
    paths.update({"raw_genes": raw_g, "raw_hpoa": raw_p, "raw_mondo": mondo})
    g = _read_source(raw_g, {"ncbi_gene_id", "disease_id"})[0].rename(
        columns={"disease_id": "original_disease_id"},
    )
    g["gene_id"] = g.ncbi_gene_id
    g["disease_id"] = ["Q", "A"]
    p = _read_source(raw_p, {"database_id", "hpo_id"})[0].rename(
        columns={"database_id": "original_disease_id", "hpo_id": "original_hpo_id"},
    )
    p["hpo_id"] = p.original_hpo_id
    p["disease_id"] = ["Q", "A"]
    p["frequency_weight"] = 1.
    nodes = pd.DataFrame({"hpo_id": ["HP:1"]})
    obsolete = pd.DataFrame(columns=["original_hpo_id", "replacement_hpo_id"])
    bp, bg = p.iloc[:1].copy(), g.iloc[:1].copy()
    source_parent = qualify_parent_phenotypes(p, raw_p, nodes, obsolete)[0]
    base_parent = qualify_parent_phenotypes(bp, raw_p, nodes, obsolete)[0]
    selection = pd.DataFrame({
        "arm": ["all_disease"], "fold": [0], "disease_id": ["Q"], "disease_name": ["query"],
        "candidate_positives": [1], "annotated_positives": [0], "best_positive_rank": [700.],
    })
    positives = fixture()[0].assign(arm="all_disease")
    tables = {
        "source_g": g, "source_p": p, "base_g": bg, "base_p": bp,
        "source_parent": source_parent, "base_parent": base_parent,
        "source_audit": pd.DataFrame(columns=sorted(set(g.columns) | set(p.columns) | {"reason"})),
        "disease_mapping": pd.DataFrame({
            "original_disease_id": ["OMIM:1", "OMIM:2"], "disease_id": ["Q", "A"],
            "mapping_method": ["test", "test"], "mapping_candidates": [["Q"], ["A"]], "reason": ["", ""],
        }),
        "hpo_nodes": nodes, "obsolete_hpo_mapping": obsolete,
        "assignments": pd.DataFrame({"disease_id": ["Q"]}),
        "disease_diagnostics": selection, "positive_diagnostics": positives,
        "fold_0_allowed": pd.DataFrame({"disease_id": ["A"]}),
        "fold_0_embargo": pd.DataFrame({
            "disease_id": ["Q", "V"], "exclusion_reasons": [["heldout_disease"]] * 2,
        }),
        "fold_0_g": g.iloc[1:].copy(),
        "fold_0_p": source_parent.iloc[1:].copy(),
        "fold_0_ic": pd.DataFrame({"hpo_id": ["HP:1"], "ic": [1.]}),
        "fold_0_edges": pd.DataFrame({"gene_id": ["20"], "weight": [1.]}),
    }
    for name, table in tables.items():
        path = tmp_path / f"{name}.parquet"
        table.to_parquet(path, index=False)
        paths[name] = path
    for part, value in (("val", "V\n"), ("test", "Q\n")):
        path = tmp_path / f"{part}.txt"
        path.write_text(value, encoding="utf-8")
        paths[f"fold_0_{part}"] = path
    helpers = RUNNER["analyze"].__globals__
    monkeypatch.setitem(helpers, "verify_upstream", lambda *args: None)
    monkeypatch.setitem(helpers, "input_paths", lambda *args: paths)
    monkeypatch.setitem(helpers, "check_sources", lambda *args: None)
    settings = {"data_root": tmp_path, "fold_count": 1}
    output = RUNNER["analyze"](settings, "s", "d", "tiny", logging.getLogger(__name__))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["target_diseases"] == 1
    assert summary["primary_reasons"] == {"only_query_disease_evidence_embargoed": 1}
    assert summary["allowed_effective_supports"] == 0
    assert summary["raw_source_partitions"]["genes"]["unaccounted_records"] == 0
    hpo_trace = pd.read_parquet(output / "phenotype_source_trace.parquet")
    assert len(hpo_trace) == 1 and hpo_trace.raw_parent_source_rows.iloc[0].tolist() == [2]
    assert RUNNER["verify"](settings, "s", "d", "tiny")["status"] == "passed"
