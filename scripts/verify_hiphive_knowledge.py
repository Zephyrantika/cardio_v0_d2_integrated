"""Independently recount a completed HiPhive human-knowledge difference audit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import runpy
from typing import Any

import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging


def _keys(frame: pd.DataFrame, columns: list[str]) -> set[tuple]:
    return set(frame[columns].itertuples(index=False, name=None))


def _account(frame: pd.DataFrame, qc: dict[str, Any], decision: str = "decision") -> None:
    counts = {str(k): int(v) for k, v in frame[decision].value_counts().items()}
    if (qc["input_records"] != len(frame)
            or qc["output_records"] != counts.get("eligible", 0)
            or qc["removed_records"] != len(frame) - counts.get("eligible", 0)
            or qc["decisions"] != counts or qc["unaccounted_records"] != 0):
        raise ValueError("Row accounting mismatch")


def verify(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Check source fields, exact identities, polarity, embargoes and set increments."""
    root = Path(config["project_root"])
    runner = runpy.run_path(str(root / "scripts/audit_hiphive_knowledge.py"))
    data, output = runner["roots"](config, run_id)
    contract = json.loads((output / "contract.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    paths = runner["input_paths"](config, contract["export_id"])
    if manifest["status"] != "complete":
        raise ValueError("Incomplete audit")
    checked = 0
    for name, folder in (("processed", data), ("outputs", output)):
        for relative, expected in manifest[name].items():
            if source_fingerprint(folder / relative) != expected:
                raise ValueError(f"Changed artifact: {relative}")
            checked += 1
    if contract["inputs"] != {name: source_fingerprint(path) for name, path in paths.items()}:
        raise ValueError("Frozen inputs changed")
    for name, fingerprint in contract["code"].items():
        if source_fingerprint(root / name) != fingerprint:
            raise ValueError(f"Frozen implementation changed: {name}")
    runner["validate_export"](config, paths["export_contract"].parent)
    raw_g = pd.read_parquet(paths["export_disease"])
    raw_p = pd.read_parquet(paths["export_disease_hp"])
    g = pd.read_parquet(data / "gene_decisions.parquet")
    p = pd.read_parquet(data / "phenotype_decisions.parquet")
    triples = pd.read_parquet(data / "triple_decisions.parquet")
    gaps = pd.read_parquet(data / "gap_recovery.parquet")
    for frame, name in ((g, "genes"), (p, "phenotypes"), (triples, "triples")):
        _account(frame, summary[name])
    if g[raw_g.columns].to_dict("records") != raw_g.to_dict("records"):
        raise ValueError("Disease-gene source fields were lost")
    export_folder = paths["export_contract"].parent
    for name in ("disease", "disease_hp", "metadata"):
        csv = pd.read_csv(export_folder / f"{name}.csv", dtype=str, keep_default_na=False)
        parquet = pd.read_parquet(export_folder / f"{name}.parquet")
        if not csv.equals(parquet):
            raise ValueError("Export CSV/Parquet mismatch")
    expected_tokens = []
    for source_row, row in enumerate(raw_p.itertuples(index=False), start=2):
        expected_tokens.extend(
            (source_row, ordinal, row.DISEASE_ID, token.strip())
            for ordinal, token in enumerate(row.HP_ID.split(","))
        )
    if p[["source_row", "phenotype_ordinal", "database_original_disease_id", "original_hpo_id"]].apply(
        tuple, axis=1,
    ).tolist() != expected_tokens:
        raise ValueError("Phenotype token conservation mismatch")
    parents = pd.read_parquet(data / "corroborating_parent_assertions.parquet")
    parent_states, parent_keys = defaultdict(set), defaultdict(set)
    for row in parents.itertuples(index=False):
        key = (row.original_disease_id, row.hpo_id)
        parent_states[key].add(row.parent_status)
        parent_keys[key].add(row.source_record_key)
    valid_p = p.loc[p.decision.eq("eligible")]
    for row in p.itertuples(index=False):
        key = (row.original_disease_id, row.hpo_id)
        if (row.parent_positive != ("positive" in parent_states[key])
                or row.parent_negative != ("negative_or_zero" in parent_states[key])
                or row.parent_unresolved != ("unresolved" in parent_states[key])
                or set(row.corroborating_parent_keys) != parent_keys[key]):
            raise ValueError("Frozen parent assertion flags mismatch")
    if (valid_p.canonical_parent_veto.any() or valid_p.parent_negative.any()
            or valid_p.parent_unresolved.any() or not valid_p.parent_positive.all()
            or not valid_p.is_phenotypic_abnormality.all()
            or valid_p.duplicated(["original_disease_id", "hpo_id"]).any()):
        raise ValueError("Positive phenotype qualification mismatch")
    valid_g = g.loc[g.decision.eq("eligible")]
    if (not valid_g.TYPE.eq("D").all() or not valid_g.existing_prior_dg.all()
            or valid_g.adverse_pair.any()
            or valid_g.duplicated(["original_disease_id", "gene_id"]).any()):
        raise ValueError("Disease-gene qualification mismatch")
    # Independently build expected raw join cardinality and row identities.
    terms_by_original = defaultdict(list)
    for row in p.itertuples(index=False):
        terms_by_original[row.original_disease_id].append((
            row.source_row, row.phenotype_ordinal, row.hpo_id, row.decision,
        ))
    expected_join = Counter()
    expected_eligible = set()
    for row in g.itertuples(index=False):
        for source_row, ordinal, hpo, decision in terms_by_original[row.original_disease_id]:
            expected_join[(row.source_row, source_row, ordinal)] += 1
            if row.decision == "eligible" and decision == "eligible":
                expected_eligible.add((row.original_disease_id, row.disease_id, row.gene_id, hpo))
    actual_join = Counter(triples[[
        "gene_source_row", "phenotype_source_row", "phenotype_ordinal",
    ]].itertuples(index=False, name=None))
    usable_triples = triples.loc[triples.decision.eq("eligible")]
    if actual_join != expected_join or _keys(
        usable_triples, ["original_disease_id", "disease_id", "gene_id", "hpo_id"],
    ) != expected_eligible:
        raise ValueError("Exact-original disease join mismatch")
    genes_by_row = g.set_index("source_row")
    pheno_by_row = p.set_index(["source_row", "phenotype_ordinal"])
    for row in triples.itertuples(index=False):
        original_g = genes_by_row.loc[row.gene_source_row].original_disease_id
        original_p = pheno_by_row.loc[(row.phenotype_source_row, row.phenotype_ordinal)].original_disease_id
        if original_g != original_p or row.original_disease_id != original_g:
            raise ValueError("Cross-identity phenotype transfer detected")
    listed_terms, abnormality_terms, valid_terms = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in p.itertuples(index=False):
        if pd.notna(row.disease_id) and re.fullmatch(r"HP:\d{7}", row.hpo_id):
            listed_terms[row.disease_id].add(row.hpo_id)
            if row.is_phenotypic_abnormality:
                abnormality_terms[row.disease_id].add(row.hpo_id)
            if row.decision == "eligible":
                valid_terms[row.disease_id].add(row.hpo_id)
    model_pairs = _keys(g.loc[g.disease_id.notna() & g.gene_id.notna()], ["disease_id", "gene_id"])
    listed_pairs = _keys(triples.loc[
        triples.disease_id.notna() & triples.gene_id.notna()
        & triples.hpo_id.str.fullmatch(r"HP:\d{7}"),
    ], ["disease_id", "gene_id"])
    recovered_pairs = _keys(usable_triples, ["disease_id", "gene_id"])
    original_gaps = pd.read_parquet(paths["gap_pairs"])
    if (len(gaps) != len(original_gaps)
            or _keys(gaps, ["disease_id", "gene_id"]) != _keys(original_gaps, ["disease_id", "gene_id"])):
        raise ValueError("Gap records not conserved")
    for row in gaps.itertuples(index=False):
        pair = (row.disease_id, row.gene_id)
        if (row.database_listed_hpo_count != len(listed_terms[row.disease_id])
                or row.database_listed_abnormality_count != len(abnormality_terms[row.disease_id])
                or row.verified_same_disease_hpo_count != len(valid_terms[row.disease_id])
                or row.exact_database_dg_model != (pair in model_pairs)
                or row.exact_database_model_with_listed_hpo != (pair in listed_pairs)
                or row.recovered_verified_exact_model != (pair in recovered_pairs)):
            raise ValueError("Raw listing vs verified gap recovery mismatch")
    if summary["global"]["gap_pairs_recovered_verified"] != int(gaps.recovered_verified_exact_model.sum()):
        raise ValueError("Global gap count mismatch")
    benchmark = set(pd.read_parquet(paths["assignments"]).disease_id)
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    results = []
    for fold, qc in enumerate(summary["folds"]):
        folder = data / f"fold_{fold}"
        actual = pd.read_parquet(folder / "projection_decisions.parquet")
        blocked = set(pd.read_parquet(paths[f"fold_{fold}_blocked"]).disease_id)
        train = set(paths[f"fold_{fold}_train"].read_text().split()) - blocked
        if len(actual) != len(triples) or _keys(actual, [
            "gene_source_row", "phenotype_source_row", "phenotype_ordinal",
        ]) != _keys(triples, ["gene_source_row", "phenotype_source_row", "phenotype_ordinal"]):
            raise ValueError("Fold source record conservation failed")
        expected_scope = [
            "embargoed_disease_or_family" if d in blocked else
            "benchmark_not_training" if d in benchmark - train else "permitted"
            for d in actual.disease_id
        ]
        if actual.scope_decision.tolist() != expected_scope:
            raise ValueError("Fold scope mismatch")
        ic = pd.read_parquet(paths[f"fold_{fold}_ic"]).set_index("hpo_id").ic.to_dict()
        decisions = [
            "unqualified_source_assertion" if d != "eligible" else
            "embargoed_or_not_training" if scope != "permitted" else
            "outside_fixed_candidates" if gene not in candidates else
            "nonpositive_or_missing_training_ic" if ic.get(hpo, 0) <= 0 else "eligible"
            for d, scope, gene, hpo in actual[[
                "decision", "scope_decision", "gene_id", "hpo_id",
            ]].itertuples(index=False, name=None)
        ]
        if actual.projection_decision.tolist() != decisions:
            raise ValueError("Projection qualification/embargo/candidate/IC mismatch")
        _account(actual, qc, "projection_decision")
        eligible = actual.loc[actual.projection_decision.eq("eligible")]
        if set(eligible.disease_id) & (blocked | (benchmark - train)):
            raise ValueError("Forbidden positive projection")
        support = _keys(eligible, ["hpo_id", "gene_id"])
        comparisons = {}
        for name in ("control", "clingen"):
            old = pd.read_parquet(paths[f"fold_{fold}_{name}_edges"])
            comparisons[name] = _keys(old.loc[old.weight.gt(0)], ["hpo_id", "gene_id"])
        comparisons["all_prior"] = set(comparisons["clingen"])
        for name in ("orpha", "g2p"):
            old = pd.read_parquet(paths[f"{name}_fold_{fold}_projections"])
            comparisons["all_prior"] |= _keys(old.loc[old.decision.eq("eligible")], ["hpo_id", "gene_id"])
        counts = {}
        for name, old in comparisons.items():
            counts["new_support_vs_" + name] = len(support - old)
            counts["new_annotated_candidates_vs_" + name] = len(
                {g for _, g in support} - {g for _, g in old},
            )
            if actual["existing_" + name + "_support"].tolist() != [
                key in old for key in actual[["hpo_id", "gene_id"]].itertuples(index=False, name=None)
            ]:
                raise ValueError("Overlap flags mismatch")
        fold_gap = pd.read_parquet(folder / "gap_scope.parquet")
        effective = _keys(eligible, ["disease_id", "gene_id"])
        expected_gap_effective = [
            pair in effective for pair in fold_gap[["disease_id", "gene_id"]].itertuples(index=False, name=None)
        ]
        if fold_gap.effective_candidate_support.tolist() != expected_gap_effective:
            raise ValueError("Fold gap support mismatch")
        counts["gap_pairs_with_effective_support"] = sum(expected_gap_effective)
        if any(qc[key] != value for key, value in counts.items()):
            raise ValueError("Independent support recount differs")
        results.append({"fold": fold, "projection_rows": len(actual), **counts})
    return {
        "status": "passed", "artifacts_verified": checked,
        "gene_source_rows_verified": len(g), "phenotype_tokens_verified": len(p),
        "exact_original_join_rows_verified": len(triples), "gap_pairs_verified": len(gaps),
        "folds": results, "graphs_or_rankings_created": False,
        "method": "Independent source conservation, exact-original identity, parent polarity and set recount",
    }


def main() -> None:
    """Verify without rewriting completed audit artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hiphive_knowledge_audit.yaml"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-file", type=Path)
    args = parser.parse_args()
    result = verify(load_config(args.config), args.run_id)
    if args.report_file:
        with args.report_file.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
    configure_logging(logger_name=__name__).info("Verification result=%s", json.dumps(result))


if __name__ == "__main__":
    main()
