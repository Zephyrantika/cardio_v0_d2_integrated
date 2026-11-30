"""Real stage interfaces with synthetic cross-source identifiers and features."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.conditional_functional import METHODS, annotate_cultures
from cardio_mechanism_system.condition_recovery_cycle_v2 import ConditionRecoveryCycle
from cardio_mechanism_system.context_effect import frozen_scores


@pytest.fixture
def prepared(tmp_path: Path, monkeypatch):
    assays = ["LDL_rich", "LDL_depleted", "goedeke2021"]
    registry = pd.DataFrame([dict(assay_id=a, study_id="Goedeke2021" if a == "goedeke2021" else "Emmer2021",
        cell_context="HuH7", perturbation="RNAi" if a == "goedeke2021" else "CRISPR_KO", condition=a,
        study_role="core_hepatic", binary_kind="author_hit_signed" if a == "goedeke2021" else "directional_fdr",
        endpoint="LDL_uptake") for a in assays])
    catalog = pd.DataFrame(dict(gene_id=["1", "2", "3"], gene_symbol=["A", "B", "C"], Synonyms=["-"]*3))
    info = pd.DataFrame(dict(GeneID=["1", "2", "3"], type_of_gene=["protein-coding"]*3))
    history = pd.DataFrame(columns=["tax_id", "GeneID", "Discontinued_GeneID", "Discontinued_Symbol"])
    raw = pd.DataFrame(dict(source_record=[10, 11, 12, 13], source_row=[10, 11, 12, 13], source_excel_row=[10, 11, 12, 13],
        original_symbol=["A", "oldB", "C", "oldC"], original_explicit_id=["1", "", "3", ""],
        eligible_audit=[True, False, True, False], numeric_valid=[True]*4, gene_id=["1", None, "3", None],
        author_hit=[True, False, False, False], effect=[-1., 1., 1., 1.],
        **{"neg|lfc":[-1., 1., 1., 1.], "neg|fdr":[.01, 1., 1., 1.], "pos|fdr":[1.]*4}))
    facts = pd.DataFrame([dict(assay_id=a, gene_id=g, source_record=str(r), source_symbol=s,
        author_hit=g == "1", detected_decrease=g == "1", detected_increase=False,
        effect=-1. if g == "1" else 1.) for a in assays for g, r, s in [("1", 10, "A"), ("3", 12, "C")]])
    hgnc = tmp_path/"hgnc.tsv"
    hgnc.write_text("entrez_id\tprev_symbol\n2\toldB\n3\toldC\n", encoding="utf-8")
    config = tmp_path/"config.json"
    config.write_text(json.dumps(dict(processed="proc", output="out", catalog="catalog.parquet", gene_info="info.gz",
        gene_history="history.gz", hgnc="hgnc.tsv", data_processed="data", audit_processed="audit",
        context_processed="contexts", queries=["lipid"], historical_metrics="old.parquet", evaluation={"top_k":[10, 20, 100, 500]})), encoding="utf-8")
    cycle = ConditionRecoveryCycle(tmp_path, config)
    original_read = cycle.read
    def read(name):
        path = Path(name)
        if path.name == "catalog.parquet":
            return catalog.copy()
        if path.name == "functional_endpoint_facts.parquet":
            return facts.copy()
        if path.name == "functional_assay_registry.parquet":
            return registry.copy()
        if path.parent.name == "raw_audit":
            return raw.copy()
        return original_read(name)
    cycle.read = read
    original_input = cycle.input
    cycle.input = lambda name: tmp_path/Path(name) if Path(name).suffix == ".gz" else original_input(name)
    qc = dict(input_records=3, output_records=3, unresolved_identifiers=0)
    monkeypatch.setattr("cardio_mechanism_system.condition_recovery_cycle_v2.read_human_gene_table",
        lambda path, **kwargs: (info if path.name == "info.gz" else history, pd.DataFrame(), qc))
    evidence = pd.DataFrame(columns=["assay_id", "verified_culture", "source_path", "source_sha256", "source_locator", "source_excerpt"])
    monkeypatch.setattr(cycle, "_verified_cultures", lambda r: (annotate_cultures(r, evidence), evidence))
    cycle.prepare()
    return cycle


def test_prepare_writes_added_numeric_and_removed_text_record_ids(prepared):
    changes = pd.read_parquet(prepared.proc/"membership_changes.parquet")
    assert changes.source_record.map(type).eq(str).all()
    assert set(changes.membership_action) == {"added", "removed"}
    counts = pd.read_parquet(prepared.proc/"recovery_accounting.parquet")
    assert counts.added_genes.eq(1).all() and counts.removed_genes.eq(1).all()
    assert pd.read_parquet(prepared.proc/"common_source_checks.parquet").author_states_unchanged.all()


def test_evaluate_keeps_gene_column_for_existing_score_interface(prepared, monkeypatch):
    cycle = prepared
    (cycle.out/"predictions_frozen.json").write_text(json.dumps(dict(inputs={}, outputs={})), encoding="utf-8")
    cycle.save("prediction_index", pd.DataFrame([dict(data_version=v, target_assay=a, direction=d, prediction_id="p")
        for v in ["historical", "repaired"] for a in ["LDL_rich", "LDL_depleted", "goedeke2021"]
        for d in ["any", "increase", "decrease"]]))
    p = pd.DataFrame(dict(gene_id=["1", "2", "3"], training_any_positive=False))
    for method in METHODS:
        if not method.startswith("C0_"):
            p[method] = np.arange(3, dtype=float)
    for policy in ["pooled", "same_cell", "strict"]:
        p[policy+"_available"] = True
    cycle.save("predictions/p", p)
    folder = cycle.root/"contexts/features"
    folder.mkdir(parents=True)
    features = pd.DataFrame(dict(gene_id=["1", "2", "3"], C0_score=[.3, .2, .1], PPI_degree=[1., 2., 1.],
        expression_percentile_HuH7=[.2]*3, conditioned_percentile_HuH7=[.2]*3,
        conditioned_percentile_HepG2=[.2]*3, conditioned_percentile_primary_hepatocyte=[.2]*3, degree_percentile=[.5]*3))
    features.to_parquet(folder/"lipid.parquet", index=False)
    def verified_interface(frame, **kwargs):
        scores, _ = frozen_scores(frame, **kwargs)
        assert np.array_equal(scores["C0_original"], [.3, .2, .1])
        raise RuntimeError("baseline interface verified")
    monkeypatch.setattr("cardio_mechanism_system.condition_recovery_cycle_v2.frozen_scores", verified_interface)
    with pytest.raises(RuntimeError, match="baseline interface verified"):
        cycle.evaluate()
