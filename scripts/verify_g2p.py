"""Independently verify G2P conservation, assertion scope and incremental support."""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging


def _keys(frame: pd.DataFrame, columns: list[str]) -> set[tuple]:
    return set(frame[columns].itertuples(index=False, name=None))


def _account(frame: pd.DataFrame, qc: dict[str, Any]) -> None:
    expected = {str(k): int(v) for k, v in frame.decision.value_counts().items()}
    if (qc["input_records"] != len(frame) or qc["output_records"] != expected.get("eligible", 0)
            or qc["removed_records"] != len(frame) - expected.get("eligible", 0)
            or qc["decisions"] != expected):
        raise ValueError("Row accounting mismatch")


def verify(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Recount with Python sets, not importer joins or increment functions."""
    root = Path(config["project_root"])
    runner = runpy.run_path(str(root / "scripts/audit_g2p.py"))
    data, output = runner["roots"](config, run_id)
    paths = runner["input_paths"](config)
    contract = json.loads((output / "contract.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Incomplete G2P audit")
    checked = 0
    for name, folder in (("processed", data), ("outputs", output)):
        for relative, fingerprint in manifest[name].items():
            if source_fingerprint(folder / relative) != fingerprint:
                raise ValueError(f"Changed artifact: {relative}")
            checked += 1
    if contract["inputs"] != {name: source_fingerprint(path) for name, path in paths.items()}:
        raise ValueError("Frozen input changed")
    for relative, fingerprint in contract["code"].items():
        if source_fingerprint(root / relative) != fingerprint:
            raise ValueError(f"Frozen implementation changed: {relative}")
    assertions = pd.read_parquet(data / "assertion_decisions.parquet")
    phenotypes = pd.read_parquet(data / "phenotype_decisions.parquet")
    malformed = pd.read_parquet(data / "malformed_rows.parquet")
    _account(assertions, summary["assertions"])
    _account(phenotypes, summary["phenotypes"])
    # Check all source columns survived unchanged, including MOI and mechanism.
    with paths["g2p_cardiac"].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        raw = list(reader)
        columns = list(reader.fieldnames or [])
    if len(raw) != len(assertions) + len(malformed):
        raise ValueError("Source record conservation failed")
    if len(malformed):
        raise ValueError("Real snapshot unexpectedly contains malformed records")
    if assertions[columns].to_dict("records") != raw:
        raise ValueError("Source fields were lost or mutated")
    parents = assertions.set_index("assertion_key").to_dict("index")
    expected_terms = []
    for key, row in parents.items():
        terms = row["phenotypes"].split(";") if row["phenotypes"].strip() else [""]
        expected_terms.extend((key, ordinal, term.strip()) for ordinal, term in enumerate(terms))
    if _keys(phenotypes, ["assertion_key", "phenotype_ordinal", "original_hpo_id"]) != set(expected_terms):
        raise ValueError("Phenotype explosion conservation failed")
    for row in phenotypes.itertuples(index=False):
        parent = parents[row.assertion_key]
        if row.disease_id != parent["disease_id"] or row.gene_id != parent["gene_id"]:
            # Pandas nulls from unresolved identities may be None or NaN.
            if not ((row.disease_id == parent["disease_id"]
                     or pd.isna(row.disease_id) and pd.isna(parent["disease_id"]))
                    and (row.gene_id == parent["gene_id"]
                         or pd.isna(row.gene_id) and pd.isna(parent["gene_id"]))):
                raise ValueError("Assertion phenotype transferred to a different identity")
        if row.decision == "eligible" and parent["decision"] != "eligible":
            raise ValueError("Ineligible assertion produced positive HPO")
    eligible_a = assertions.loc[assertions.decision.eq("eligible")]
    if (eligible_a["g2p id"].duplicated().any()
            or not set(eligible_a.confidence_normalized) <= {"definitive", "strong", "moderate"}
            or eligible_a.adverse_pair.any()):
        raise ValueError("Confidence/conflict/duplicate gate failed")
    eligible_p = phenotypes.loc[phenotypes.decision.eq("eligible")]
    pair_terms: dict[tuple, set[str]] = defaultdict(set)
    disease_terms: dict[str, set[str]] = defaultdict(set)
    for d, g, h in eligible_p[["disease_id", "gene_id", "hpo_id"]].itertuples(index=False, name=None):
        pair_terms[(d, g)].add(h)
        disease_terms[d].add(h)
    gaps = pd.read_parquet(data / "gap_recovery.parquet")
    for row in gaps.itertuples(index=False):
        if (row.exact_assertion_hpo_count != len(pair_terms[(row.disease_id, row.gene_id)])
                or row.same_disease_listed_hpo_count != len(disease_terms[row.disease_id])
                or row.recovered_exact_pair != bool(pair_terms[(row.disease_id, row.gene_id)])):
            raise ValueError("Exact-pair vs disease-listing gap accounting mismatch")
    if int(gaps.recovered_exact_pair.sum()) != summary["global"]["gap_pairs_recovered_exact_assertion"]:
        raise ValueError("Global gap count mismatch")
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    benchmark = set(pd.read_parquet(paths["assignments"]).disease_id)
    results = []
    for fold, qc in enumerate(summary["folds"]):
        folder = data / f"fold_{fold}"
        blocked = set(pd.read_parquet(paths[f"fold_{fold}_blocked"]).disease_id)
        train = set(paths[f"fold_{fold}_train"].read_text().split()) - blocked
        permitted_p, permitted_a = None, None
        for name, source in (("assertion", eligible_a), ("phenotype", eligible_p), ("gap", gaps)):
            frame = pd.read_parquet(folder / f"{name}_scope.parquet")
            expected_scope = [
                "embargoed_disease_or_family" if d in blocked else
                "benchmark_not_training" if d in benchmark - train else "permitted"
                for d in frame.disease_id
            ]
            if len(frame) != len(source) or frame.scope_decision.tolist() != expected_scope:
                raise ValueError("Fold source conservation/scope mismatch")
            if name == "phenotype":
                permitted_p = frame.loc[frame.scope_decision.eq("permitted")]
            if name == "assertion":
                permitted_a = frame.loc[frame.scope_decision.eq("permitted")]
        actual = pd.read_parquet(folder / "projection_decisions.parquet")
        direct = actual.loc[actual.origin.eq("g2p_assertion_phenotype")]
        identity_columns = [
            "assertion_key", "disease_id", "gene_id", "hpo_id",
            "molecular_mechanism", "allelic_requirement",
        ]
        if (permitted_p is None or len(direct) != len(permitted_p)
                or _keys(direct, identity_columns) != _keys(permitted_p, identity_columns)):
            raise ValueError("Assertion-scoped projection mismatch")
        control_p = pd.read_parquet(paths[f"fold_{fold}_control_p"])
        expected_profiles = {
            (d, h, "frozen_hpoa_canonical_profile", "g2p_dg_frozen_hpoa")
            for d, h in _keys(control_p, ["disease_id", "hpo_id"])
        }
        orpha_p = pd.read_parquet(paths["orpha_phenotype_decisions"])
        expected_profiles.update(
            (d, h, original, "g2p_dg_frozen_orphadata")
            for d, h, original in orpha_p.loc[orpha_p.decision.eq("eligible"), [
                "disease_id", "hpo_id", "original_disease_id",
            ]].itertuples(index=False, name=None)
            if d not in blocked and d not in benchmark - train
        )
        stored_profiles = pd.read_parquet(folder / "existing_qualified_profiles.parquet")
        if _keys(stored_profiles, ["disease_id", "hpo_id", "profile_identity", "profile_origin"]) != expected_profiles:
            raise ValueError("Existing qualified profile scope mismatch")
        by_disease = defaultdict(set)
        for d, h, profile, origin in expected_profiles:
            by_disease[d].add((h, profile, origin))
        expected_projection = set()
        if permitted_a is None:
            raise ValueError("Missing scoped assertions")
        for row in permitted_a.to_dict("records"):
            for hpo, profile, origin in by_disease[row["disease_id"]]:
                expected_projection.add((
                    row["assertion_key"], row["disease_id"], row["gene_id"], hpo,
                    row["molecular mechanism"], row["allelic requirement"], profile, origin,
                ))
        inherited = actual.loc[actual.origin.ne("g2p_assertion_phenotype")]
        if (len(inherited) != len(expected_projection)
                or _keys(inherited, [*identity_columns, "profile_identity", "origin"])
                != expected_projection):
            raise ValueError("Existing profile projected to the wrong assertion")
        if set(actual.disease_id) & (blocked | (benchmark - train)):
            raise ValueError("Forbidden fold evidence")
        ic = pd.read_parquet(paths[f"fold_{fold}_ic"]).set_index("hpo_id").ic.to_dict()
        decisions = [
            "outside_fixed_candidates" if g not in candidates else
            "nonpositive_or_missing_training_ic" if ic.get(h, 0) <= 0 else "eligible"
            for g, h in actual[["gene_id", "hpo_id"]].itertuples(index=False, name=None)
        ]
        if actual.decision.tolist() != decisions:
            raise ValueError("Candidate/IC gates inconsistent")
        _account(actual, qc)
        support = _keys(actual.loc[actual.decision.eq("eligible")], ["hpo_id", "gene_id"])
        comparisons = {}
        for name in ("control", "clingen"):
            edges = pd.read_parquet(paths[f"fold_{fold}_{name}_edges"])
            comparisons[name] = _keys(edges.loc[edges.weight.gt(0)], ["hpo_id", "gene_id"])
        old_orpha = pd.read_parquet(paths[f"orpha_fold_{fold}_projections"])
        comparisons["prior_combined"] = comparisons["clingen"] | _keys(
            old_orpha.loc[old_orpha.decision.eq("eligible")], ["hpo_id", "gene_id"],
        )
        counts = {}
        for name, old in comparisons.items():
            novel = support - old
            counts["new_support_vs_" + name] = len(novel)
            counts["new_annotated_candidates_vs_" + name] = len(
                {g for _, g in novel} - {g for _, g in old},
            )
            flags = [key in old for key in actual[["hpo_id", "gene_id"]]
                     .itertuples(index=False, name=None)]
            if actual["existing_" + name].tolist() != flags:
                raise ValueError("Stored source overlap flags inconsistent")
        if any(qc[k] != value for k, value in counts.items()):
            raise ValueError("Independent incremental recount differs")
        results.append({"fold": fold, "projection_rows": len(actual), **counts})
    return {"status": "passed", "artifacts_verified": checked,
            "source_records_verified": len(raw), "folds": results,
            "method": "Independent source-field conservation, assertion identity and Python-set support recount",
            "graphs_or_rankings_created": False}


def main() -> None:
    """Check completed files without rewriting them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/g2p_audit.yaml"))
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    result = verify(load_config(args.config), args.run_id)
    configure_logging(logger_name=__name__).info("Verification result=%s", json.dumps(result))


if __name__ == "__main__":
    main()
