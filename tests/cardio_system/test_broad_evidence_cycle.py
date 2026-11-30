"""Offline source-to-report integration with frozen predictions and tamper QA."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.broad_evidence_cycle import BroadEvidenceCycle
from cardio_mechanism_system.complex_sources import MEMBERS
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.task_evidence import task_boundary
from cardio_mechanism_system.typed_graph import typed_solve


def test_offline_broad_evidence_pipeline_preserves_sources_and_seals_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reuse the small graph fixture, not any downloaded biomedical resource.
    spec = importlib.util.spec_from_file_location("seed_cycle_synthetic_fixture", Path(__file__).with_name("test_seed_recovery.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.synthetic_cycle(tmp_path)

    def parquet(path: str, table: pd.DataFrame) -> None:
        target = tmp_path/path
        target.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(target, index=False)

    nodes, relations, settings = original.graph()
    queries = [dict(name="lipid", hpo_ids=["HP:0003141"], weights=[1.]),
               dict(name="lipid_inflammation", hpo_ids=["HP:0003141", "HP:0011227"], weights=[.5, .5])]
    for query in queries:
        reference = typed_solve(original.kernel_c0, task_boundary(nodes, query["hpo_ids"], query["weights"]), np.zeros(len(nodes)))
        parquet("data/processed/cardio_typed_graph/typed_graph_20261119_v1/potentials/" + query["name"] + "/C0.parquet",
                pd.DataFrame(dict(node_index=range(len(nodes)), score=reference.scores)))
    registry = pd.DataFrame([
        dict(assay_id=assay, study_id=study, pmid=pmid, doi=doi, cell_context="HuH7",
             perturbation="CRISPR_KO", endpoint="LDL_uptake", binary_kind=binary,
             study_role="core_hepatic", verified_culture="FBS")
        for assay, study, pmid, doi, binary in [
            ("LDL_rich", "LDL_rich", "111", "10.1/emmer", "author"),
            ("goedeke2021", "goedeke2021", "222", "10.1/goedeke", "author"),
            ("hamilton", "Hamilton2023", "333", "10.1/hamilton", "none")]])
    parquet("recovery/assay_registry.parquet", registry)
    facts = pd.read_parquet(tmp_path/"recovery/repaired_facts.parquet")
    facts["effect"] = np.arange(len(facts), dtype=float)
    additional = facts.loc[facts.assay_id.eq("LDL_rich")].copy()
    additional["assay_id"] = "hamilton"; additional["study_id"] = "Hamilton2023"
    additional["binary_defined"] = False
    facts = pd.concat([facts, additional], ignore_index=True)
    parquet("recovery/repaired_facts.parquet", facts)
    ledger = pd.DataFrame(dict(gene_id=[str(i) for i in range(1, 13)], gene_symbol=["G"+str(i) for i in range(1, 13)],
        type_of_gene=["protein-coding"]*12, graph_isolated=[False]*12, direct_LDL_HPO=[False]*12,
        selected_task_Reactome_member=[True]*2+[False]*10))
    parquet("seed/gene_evidence_ledger.parquet", ledger)
    parquet("completion/goedeke_QC_field_availability.parquet", pd.DataFrame(dict(
        field=["valid_cell_counts", "final_toxicity_exclusion_flags"], available=[False, False])))
    parquet("completion/all_batch_program_responses.parquet", pd.DataFrame(dict(
        gene_id=["1"], target=["G1"], pathway_id=["R-HSA-1"], evaluable=[True],
        target_excluded=[True], culture_condition_verified=[True])))
    phenotype = pd.DataFrame(dict(disease_id=["MONDO:0000001"], hpo_id=["HP:0003141"]))
    gene = pd.DataFrame(dict(disease_id=["MONDO:0000001"], gene_id=["1"]))
    allowed = pd.DataFrame(dict(disease_id=["MONDO:0000001"]))
    embargo = pd.DataFrame(dict(disease_id=["MONDO:0000002"]))
    lineage = pd.DataFrame(dict(hpo_id=["HP:0003141"], gene_id=["1"], contributing_disease_ids=[["MONDO:0000001"]]))
    for name, table in [("phenotypes", phenotype), ("genes", gene), ("allowed", allowed),
                        ("embargo", embargo), ("lineage", lineage), ("candidates", ledger[["gene_id"]]),
                        ("benchmark", embargo)]:
        parquet("scope/" + name + ".parquet", table)
    for fold in range(5):
        parquet(f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet", allowed)
        parquet(f"data/processed/background_expansion/fold_{fold}/embargo.parquet", embargo)
    hgnc = tmp_path/"hgnc.tsv"
    pd.DataFrame(dict(status=["Approved"]*3, entrez_id=["1", "2", "3"],
                      uniprot_ids=["P11111", "Q11111", "P11113"])).to_csv(hgnc, sep="\t", index=False)
    raw = tmp_path/"data/raw/new_complex.tsv"; raw.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"#Complex ac":"CPX-1", "Recommended name":"Independent complex", "Taxonomy identifier":"9606",
         MEMBERS:"P11111(1)|Q11111(1)", "Evidence Code":"ECO:0000353(physical evidence)", "Cross references":"pubmed:444(see-also)"},
        {"#Complex ac":"CPX-2", "Recommended name":"Overlapping functional source", "Taxonomy identifier":"9606",
         MEMBERS:"P11111(1)|P11113(1)", "Evidence Code":"ECO:0000353(physical evidence)", "Cross references":"pubmed:111(see-also)"},
    ]).to_csv(raw, sep="\t", index=False)
    receipt = dict(acquired=True, url="https://example.test/complex.tsv", bytes=raw.stat().st_size, sha256=file_hash(raw))
    write_json(Path(str(raw)+".receipt.json"), receipt)
    monkeypatch.setattr("cardio_mechanism_system.broad_evidence_cycle.acquire_complexes", lambda root, config: (raw, receipt))
    config = dict(run_id="offline_broad", processed="broad_proc", output="broad_out", task_config="task.json",
        recovery="recovery", completion="completion", seed_processed="seed", hgnc="hgnc.tsv", queries=queries,
        methods=["C0", "C0_complex_all", "C0_complex_task"], complex_fraction=.1,
        primary_endpoints=[dict(assay="LDL_rich", direction="any"), dict(assay="goedeke2021", direction="decrease")],
        scope={name:"scope/"+name+".parquet" for name in ["phenotypes", "genes", "allowed", "embargo", "lineage", "candidates", "benchmark"]},
        solver=dict(continuation=.7, tolerance=1e-10, max_iterations=500, trajectory_steps=20),
        evaluation=dict(top_k=[10, 20, 100, 500]))
    write_json(tmp_path/"broad.json", config)
    cycle = BroadEvidenceCycle(tmp_path, tmp_path/"broad.json")
    cycle.complete("freeze", [], synthetic_only=True)
    cycle.prepare(); cycle.predict()
    assert (cycle.out/"predictions_frozen.json").exists()
    assert not (cycle.proc/"functional_metrics.parquet").exists()
    cycle.evaluate(); cycle.audit()
    write_json(cycle.out/"pytest_receipt.json", dict(summary="offline integration; full pytest runs separately"))
    cycle.complete("test", [cycle.out/"pytest_receipt.json"])
    cycle.report(); cycle.seal(); cycle.verify()
    decisions = pd.read_parquet(cycle.proc/"complex_decisions.parquet")
    assert decisions.reason.tolist() == ["included", "functional_publication_overlap"]
    members = pd.read_parquet(cycle.proc/"memberships.parquet")
    assert set(members.gene_id) == {"1", "2"}
    assert pd.read_parquet(cycle.proc/"functional_metrics.parquet").shape[0] == 2*2*3*3
    assert pd.read_parquet(cycle.proc/"continuous_metrics.parquet").shape[0] == 2*3
    assert pd.read_parquet(cycle.proc/"baseline_reproduction.parquet").exact.all()
    assert len(pd.read_parquet(cycle.proc/"condition/functional_evidence.parquet")) == len(facts)
    assert pd.read_parquet(cycle.proc/"pretraining/shared_diseases.parquet").disease_id.tolist() == ["MONDO:0000001"]
    decision = json.loads((cycle.out/"decision.json").read_text(encoding="utf-8"))
    assert not decision["default_changed"]
    (cycle.proc/"predictions/lipid.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        cycle.verify()
