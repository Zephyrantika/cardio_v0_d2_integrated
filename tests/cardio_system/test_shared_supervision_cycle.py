"""A complete offline cross-fitting cycle detects label and protocol regressions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.shared_supervision import SharedSupervisionCycle


def _write_table(root: Path, name: str, records: list[dict[str, Any]]) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(path, index=False)
    return path


def _synthetic_cycle(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[SharedSupervisionCycle, list[str]]:
    """Provide nine distinct disease families, independent query terms and five test folds."""
    shared = "data/processed/shared"
    diseases = [f"MONDO:{2000000+i:07d}" for i in range(1, 19)]
    hpo_root = "HP:0000001"
    categories = [f"HP:{10+i:07d}" for i in range(3)]
    family_hpos = [f"HP:{100+i:07d}" for i in range(1, 10)]
    private_hpos = [f"HP:{1000+i:07d}" for i in range(1, 19)]
    hpos = [hpo_root, *categories, *family_hpos, *private_hpos]
    phenotype_rows, gene_rows = [], []
    ontology = [{"child_hpo_id": term, "parent_hpo_id": hpo_root} for term in categories]
    mondo = ["format-version: 1.2", "", "[Term]", "id: MONDO:0000001", "name: disease", ""]
    for family in range(9):
        anchor = f"MONDO:{1000001+family:07d}"
        mondo.extend(["[Term]", f"id: {anchor}", "is_a: MONDO:0000001", ""])
        ontology.append({"child_hpo_id": family_hpos[family], "parent_hpo_id": categories[family % 3]})
        for within in range(2):
            index = family*2+within
            disease = diseases[index]
            mondo.extend(["[Term]", f"id: {disease}", f"is_a: {anchor}", ""])
            ontology.append({"child_hpo_id": private_hpos[index], "parent_hpo_id": family_hpos[family]})
            for term in (categories[family % 3], family_hpos[family], private_hpos[index]):
                phenotype_rows.append({"disease_id": disease, "hpo_id": term, "frequency_weight": 1.})
            gene_rows.append({"disease_id": disease, "gene_id": str(1+family % 3),
                              "association_type": "MENDELIAN", "source_database": "toy_positive"})
    # Retain an outside-candidate positive in evaluation and a separate unknown assertion.
    gene_rows.extend([
        {"disease_id": diseases[0], "gene_id": "99", "association_type": "MENDELIAN", "source_database": "toy_positive"},
        {"disease_id": diseases[0], "gene_id": "12", "association_type": "UNKNOWN", "source_database": "toy_unknown"},
    ])
    _write_table(root, shared+"/shared_phenotypes.parquet", phenotype_rows)
    _write_table(root, shared+"/shared_genes.parquet", gene_rows)
    _write_table(root, "data/processed/hpo_edges.parquet", ontology)
    mondo_path = root / "data/raw/toy_mondo.obo"
    mondo_path.parent.mkdir(parents=True, exist_ok=True)
    mondo_path.write_text("\n".join(mondo)+"\n", encoding="utf-8")

    graph = root / "data/graphs/toy"
    graph.mkdir(parents=True)
    node_ids = hpos+[str(i) for i in range(1, 13)]
    _write_table(root, "data/graphs/toy/node_map.parquet", [
        {"node_index": i, "node_id": value, "node_type": "phenotype" if i < len(hpos) else "gene"}
        for i, value in enumerate(node_ids)])
    node_index = {value: i for i, value in enumerate(node_ids)}
    shape = (len(node_ids), len(node_ids))
    hpo_matrix = csr_matrix((np.ones(len(ontology)),
        ([node_index[row["child_hpo_id"]] for row in ontology],
         [node_index[row["parent_hpo_id"]] for row in ontology])), shape=shape)
    gene_rows_index, gene_cols_index = [], []
    for i in range(1, 12):
        gene_rows_index.extend([node_index[str(i)], node_index[str(i+1)]])
        gene_cols_index.extend([node_index[str(i+1)], node_index[str(i)]])
    ppi = csr_matrix((np.ones(len(gene_rows_index)), (gene_rows_index, gene_cols_index)), shape=shape)
    for relation in ("hpo_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway"):
        matrix = hpo_matrix if relation == "hpo_hpo" else ppi if relation == "gene_gene" else csr_matrix(shape)
        save_npz(graph / f"A_{relation}.npz", matrix)

    baseline = root / "configs/toy_baseline.json"
    baseline.parent.mkdir(parents=True)
    baseline.write_text(json.dumps({"graph_dir": "data/graphs/toy", "relation_budget": {
        "phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6,
                 "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3}}}), encoding="utf-8")
    benchmark_rows, original_queries, current_queries, benchmark_genes = [], [], [], []
    for fold in range(5):
        disease = f"MONDO:{3000001+fold:07d}"
        benchmark_rows.append({"disease_id": disease, "fold": fold, "disease_family_id": f"benchmark_family_{fold}"})
        for term in (categories[fold % 3], family_hpos[fold]):
            original_queries.append({"disease_id": disease, "hpo_id": term, "frequency_weight": 1.})
        current_queries.append({"disease_id": disease, "hpo_id": categories[fold % 3], "frequency_weight": 1.})
        benchmark_genes.append({"disease_id": disease, "gene_id": str(1+fold % 3)})
        if fold == 0:
            benchmark_genes.append({"disease_id": disease, "gene_id": "99"})
        _write_table(root, f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet",
                     [{"disease_id": d} for d in diseases])
        _write_table(root, f"data/processed/background_expansion/fold_{fold}/embargo.parquet", [{"disease_id": disease}])
    for name, records in (("assignments", benchmark_rows), ("phenotypes", current_queries),
                          ("original_queries", original_queries), ("genes", benchmark_genes),
                          ("original_labels", benchmark_genes),
                          ("candidates", [{"gene_id": str(i)} for i in range(1, 7)])):
        _write_table(root, "benchmark/"+name+".parquet", records)
    plan = root / "plan.md"
    plan.write_text("Synthetic source-isolated cycle contract\n", encoding="utf-8")
    config = {"run_id": "toy_complete", "seed": 17, "processed": "data/processed/toy_complete",
        "output": "outputs/toy_complete", "plan": "plan.md", "shared_input": shared,
        "baseline_config": "configs/toy_baseline.json", "hpo_edges": "data/processed/hpo_edges.parquet",
        "mondo": "data/raw/toy_mondo.obo",
        "families": {"root": "MONDO:0000001", "anchor_depth": 2, "maximum_anchor_diseases": 2,
            "exclude_structural_giants": True, "folds": 3, "maximum_group_fraction": .35, "minimum_queries_per_fold": 1},
        "model": {"l2": .01, "unlabelled_per_positive": 4}, "crossfit_folds": 3, "batch_size": 4,
        "solver": {"continuation": .7, "tolerance": 1e-10, "max_iterations": 500, "trajectory_steps": 20},
        "benchmark": {name: "benchmark/"+name+".parquet" for name in
            ("assignments", "phenotypes", "original_queries", "genes", "original_labels", "candidates")}}
    config_path = root / "configs/toy_cycle.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    cycle = SharedSupervisionCycle(root, config_path)
    # Installed implementation is outside tmp_path. Replace only the registry's
    # source-file enumeration; real freeze, all algorithms and verification run.
    inputs = [p for p in root.rglob("*") if p.is_file()]
    monkeypatch.setattr(cycle, "input_paths", lambda: inputs)
    return cycle, diseases


def test_complete_shared_supervision_cycle_has_true_oof_and_retained_denominators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cycle, diseases = _synthetic_cycle(tmp_path, monkeypatch)
    cycle.run()
    cycle.verify()
    proc, output = cycle.proc, cycle.out
    decision = json.loads((output/"decision.json").read_text(encoding="utf-8"))
    assert decision["model_trained"] and not decision["default_changed"]
    assert json.loads((output/"locked_model.json").read_text(encoding="utf-8"))["fixed_before_benchmark"]
    development = pd.read_parquet(proc/"per_disease_metrics.parquet")
    assert development.disease_id.nunique() == 18
    assert set(development.method) == {"semantic_max", "C0", "pairwise_linear"}
    outside = development.loc[development.disease_id.eq(diseases[0])]
    assert outside.positive_genes.eq(2).all() and outside.outside_candidate_positives.eq(1).all()
    assert np.allclose(outside.recall_at_500, .5)
    for outer in range(3):
        assignments = pd.read_parquet(proc/f"outer_{outer}/crossfit_assignment.parquet")
        for inner in range(3):
            folder = proc/f"outer_{outer}/inner_{inner}"
            embargo = set(pd.read_parquet(folder/"embargo.parquet").disease_id)
            allowed = set(pd.read_parquet(folder/"allowed_diseases.parquet").disease_id)
            query = set(assignments.loc[assignments.inner_fold.eq(inner), "disease_id"])
            samples = pd.read_parquet(folder/"sampled_comparisons.parquet")
            contributors = {d for values in pd.read_parquet(folder/"phenotype_gene_edges.parquet").contributing_disease_ids for d in values}
            assert set(samples.disease_id) == query
            assert not allowed & embargo and not contributors & query
            assert contributors <= allowed
            # Private HPO annotations of each cross-fitted query never contribute
            # to its training information content, even though ontology is public.
            ic = pd.read_parquet(folder/"train_hpo_ic.parquet").set_index("hpo_id")
            for disease in query:
                private = f"HP:{1000+diseases.index(disease)+1:07d}"
                assert ic.loc[private, "annotation_disease_count"] == 0
    retrospective = pd.read_parquet(proc/"retrospective_metrics.parquet")
    assert retrospective.disease_id.nunique() == 5
    assert set(retrospective.candidate_scope) == {"original_16606", "expanded_65692"}
    assert retrospective.loc[retrospective.candidate_scope.eq("original_16606"), "candidate_genes"].eq(6).all()
    assert retrospective.loc[retrospective.candidate_scope.eq("expanded_65692"), "candidate_genes"].eq(12).all()
    first = retrospective.loc[retrospective.disease_id.eq("MONDO:3000001")]
    assert first.positive_genes.eq(2).all() and first.outside_candidate_positives.eq(1).all()
    identity = pd.read_parquet(proc/"retrospective_query_identity.parquet")
    assert len(identity) == 10
    assert identity.used_as_query.all() and identity.in_source_expansion.sum() == 5
    label_identity = pd.read_parquet(proc/"retrospective_label_identity.parquet")
    assert label_identity.in_source_expansion.all() and label_identity.in_original_benchmark.all()
    # Bytes-changing a frozen source must fail before a sealed run is accepted.
    original_config = cycle.config_path.read_bytes()
    cycle.config_path.write_bytes(original_config+b"\n")
    with pytest.raises(ValueError, match="Changed sealed|Frozen"):
        cycle.verify()
    cycle.config_path.write_bytes(original_config)
    cycle.verify()
    metrics_path = proc/"per_disease_metrics.parquet"
    metrics_path.write_bytes(metrics_path.read_bytes()+b"tamper")
    with pytest.raises(ValueError, match="Changed sealed"):
        cycle.verify()
