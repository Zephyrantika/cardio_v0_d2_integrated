"""Read-only, label-exposed feasibility audit; never build a new model."""
from __future__ import annotations

from collections import defaultdict
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files
from cardio_mechanism_system.shared_supervision import ancestor_sets

LOGGER = logging.getLogger(__name__)


def run_review(root: Path) -> None:
    """Link frozen source decisions to P0 gaps without changing their roles."""
    root = root.resolve()
    run = Path("data/processed/cardio_evidence_resolution/evidence_resolution_20261124_v1")
    output = root/run/"diagnostics/source_requalification"
    output.mkdir(parents=True, exist_ok=True)
    reference = root/"data/processed/cardio_expanded_donors/expanded_donor_supervision_20261124_v1"
    config_path = root/"configs/cardio_evidence_resolution_qualification.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_paths = [root/run/"qualification/sources"/(spec["name"]+".parquet")
                    for spec in config["sources"] if spec["kind"] == "gene"]
    shared_hp_path = root/config["shared"]/"shared_phenotypes.parquet"
    positive_path = root/run/"audit/positive_evidence_trace.parquet"
    donor_path = root/run/"audit/donor_evidence_trace.parquet"
    support_path = root/run/"qualification/new_source_positive_support.parquet"
    qualified_path = reference/"qualified_positive_pairs.parquet"
    ontology_path = root/config["hpo_edges"]
    ic_paths = [reference/f"outer_{i}/validation_background/train_hpo_ic.parquet" for i in range(3)]
    inputs = relative_files(root, [Path(__file__).resolve(), config_path, *source_paths,
        shared_hp_path, positive_path, donor_path, support_path, qualified_path, ontology_path,
        *ic_paths, root/"src/cardio_mechanism_system/shared_supervision.py"])
    manifest_path = output/"completion_manifest.json"
    if manifest_path.exists():
        record = json.loads(manifest_path.read_text(encoding="utf-8"))
        if record["inputs"] != inputs:
            raise ValueError("Diagnostic inputs changed")
        verify_files(root, record["outputs"])
        return
    write_json(output/"input_freeze.json", dict(inputs=inputs, read_only_posthoc_diagnostic=True,
        label_exposed=True, no_model_fit=True, no_source_role_change=True))

    qualified = pd.read_parquet(qualified_path)
    qualified_pairs = set(zip(qualified.disease_id, qualified.gene_id, strict=True))
    sources, counts = [], []
    for path in source_paths:
        table = pd.read_parquet(path)
        selected = table.loc[table.resolution_decision.eq("already_in_shared_input")].copy()
        selected = selected.loc[[(d, g) not in qualified_pairs
            for d, g in zip(selected.disease_id, selected.gene_id, strict=True)]].copy()
        counts.append(dict(source=path.stem, input_records=len(table),
            output_records=len(selected), removed_records=len(table)-len(selected),
            unresolved_identifiers=0, retained_unique_pairs=len(selected[["disease_id", "gene_id"]].drop_duplicates())))
        sources.append(selected)
    assertions = pd.concat(sources, ignore_index=True, sort=False)
    assertions.to_parquet(output/"source_specific_requalification_candidates.parquet", index=False)
    pd.DataFrame(counts).to_parquet(output/"source_counts.parquet", index=False)
    assert assertions.source_eligible.all() and assertions.canonical_valid.all()
    assert assertions.common_original_five_fold_allowed.all()
    assert assertions.reliable_mondo_root_path.all() and not assertions.original_query_or_embargo.any()
    keys = assertions[["disease_id", "gene_id", "resolution_source", "resolution_source_row"]].rename(
        columns={"disease_id": "donor_disease_id", "gene_id": "positive_gene_id"})
    trace = pd.read_parquet(positive_path)
    focus = trace.loc[trace.main_reason.eq("other_assertions_not_qualified_mendelian")].copy()
    donors = pd.read_parquet(donor_path).merge(focus[["disease_id", "gene_id"]].rename(
        columns={"disease_id": "query_disease_id", "gene_id": "positive_gene_id"}),
        on=["query_disease_id", "positive_gene_id"], validate="many_to_one")
    evidence = donors.merge(keys, on=["donor_disease_id", "positive_gene_id"], validate="many_to_many")
    evidence["fold_legal_positive_projection_feasible"] = (
        ~evidence.is_query_answer_disease & evidence.has_mapped_phenotypes &
        evidence.original_scope_allowed & evidence.reliable_mondo_root_path &
        ~evidence.current_query_family_ancestor_embargoed &
        evidence.positive_frequency_and_ic_hpo_terms.gt(0))

    hpo_parents: dict[str, set[str]] = defaultdict(set)
    for row in pd.read_parquet(ontology_path).itertuples(index=False):
        hpo_parents[str(row.child_hpo_id)].add(str(row.parent_hpo_id))
    hp = pd.read_parquet(shared_hp_path)
    phenotype_sets = {str(d): set(part.hpo_id.astype(str)) for d, part in hp.groupby("disease_id")}
    ancestors = ancestor_sets(hpo_parents, set(hp.hpo_id.astype(str)))
    expanded = {d: {a for h in terms for a in ancestors.get(h, {h})}
                for d, terms in phenotype_sets.items()}
    similarities: dict[tuple[int, str, str], float] = {}
    for outer, ic_path in enumerate(ic_paths):
        part = evidence.loc[evidence.outer_fold.eq(outer)]
        ic = pd.read_parquet(ic_path).set_index("hpo_id").ic.to_dict()
        terms = set(part.query_disease_id) | set(part.donor_disease_id)
        vectors = {d: {h: ic[h] for h in expanded.get(d, set()) if ic.get(h, 0.) > 0.}
                   for d in terms}
        norms = {d: float(np.sqrt(sum(v*v for v in vec.values()))) for d, vec in vectors.items()}
        for query, donor in set(zip(part.query_disease_id, part.donor_disease_id, strict=True)):
            dot = sum(v*vectors[donor].get(h, 0.) for h, v in vectors[query].items())
            denominator = norms[query]*norms[donor]
            similarities[(outer, query, donor)] = float(dot/denominator) if denominator else 0.
    evidence["fixed_reference_ic_query_similarity"] = [similarities[(int(o), q, d)]
        for o, q, d in zip(evidence.outer_fold, evidence.query_disease_id, evidence.donor_disease_id, strict=True)]
    evidence["fold_legal_semantic_support_feasible"] = (
        evidence.fold_legal_positive_projection_feasible & evidence.fixed_reference_ic_query_similarity.gt(0.))
    evidence["diagnostic_only_not_model_effect"] = True
    evidence.to_parquet(output/"focus_393_source_donor_evidence.parquet", index=False)

    pair_keys = ["query_disease_id", "positive_gene_id"]
    feasible = evidence.loc[evidence.fold_legal_positive_projection_feasible]
    semantic = evidence.loc[evidence.fold_legal_semantic_support_feasible]
    covered_pairs = set(map(tuple, feasible[pair_keys].to_numpy()))
    sem_pairs = set(map(tuple, semantic[pair_keys].to_numpy()))
    source_pair_keys = set(map(tuple, evidence[pair_keys].to_numpy()))
    focus["source_requalification_candidate_exists"] = [(d, g) in source_pair_keys
        for d, g in zip(focus.disease_id, focus.gene_id, strict=True)]
    focus["fold_legal_positive_projection_feasible"] = [(d, g) in covered_pairs
        for d, g in zip(focus.disease_id, focus.gene_id, strict=True)]
    focus["fold_legal_semantic_support_feasible"] = [(d, g) in sem_pairs
        for d, g in zip(focus.disease_id, focus.gene_id, strict=True)]
    support = pd.read_parquet(support_path)[["disease_id", "after_any"]]
    focus = focus.merge(support, on="disease_id", validate="many_to_one")
    focus.to_parquet(output/"focus_393_positive_summary.parquet", index=False)
    source_summary = feasible.groupby("resolution_source").agg(
        eligible_donor_rows=("donor_disease_id", "size"),
        donor_diseases=("donor_disease_id", "nunique"),
        covered_query_diseases=("query_disease_id", "nunique")).reset_index()
    source_summary.to_parquet(output/"source_focus_support_summary.parquet", index=False)
    summary = dict(status="complete_read_only_posthoc_feasibility_diagnostic",
        source_unique_requalification_pairs=len(assertions[["disease_id", "gene_id"]].drop_duplicates()),
        original_focus_positive_pairs=len(focus), original_focus_diseases=focus.disease_id.nunique(),
        with_reliable_source_pair_candidates=len(source_pair_keys),
        with_fold_legal_positive_projection=len(covered_pairs),
        with_fold_legal_positive_semantic=len(sem_pairs),
        legal_donor_diseases=feasible.donor_disease_id.nunique(),
        feasible_diseases=feasible.query_disease_id.nunique(),
        feasible_diseases_already_supported_by_raw_increment=int(focus.loc[
            focus.fold_legal_positive_projection_feasible & focus.after_any, "disease_id"].nunique()),
        feasible_diseases_still_unsupported_after_raw_increment=int(focus.loc[
            focus.fold_legal_positive_projection_feasible & ~focus.after_any, "disease_id"].nunique()),
        labels_used_for_diagnostic=True, labels_used_for_model_selection=False,
        source_reclassification_performed=False, formal_ranking_run=False,
        fixed_reference_ic=True, ic_recomputation_performed=False,
        source_contributions_overlap=True, default_changed=False)
    write_json(output/"summary.json", summary)
    outputs = [p for p in output.iterdir() if p.is_file() and p != manifest_path]
    write_json(manifest_path, dict(inputs=inputs, outputs=relative_files(root, outputs), **summary))
    verify_files(root, inputs)
    verify_files(root, relative_files(root, outputs))
    LOGGER.info("source_requalification_review_complete summary=%s", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run_review(Path(__file__).resolve().parents[1])
