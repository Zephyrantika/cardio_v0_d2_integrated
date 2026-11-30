"""Independently recount Orphadata support using sets, without importer joins."""

from __future__ import annotations

import argparse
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


def _project(p: pd.DataFrame, g: pd.DataFrame, same_orpha: bool = False) -> set[tuple]:
    keys = ["original_disease_id", "disease_id"] if same_orpha else ["disease_id"]
    genes: dict[tuple, set[str]] = defaultdict(set)
    for row in g[[*keys, "gene_id"]].drop_duplicates().itertuples(index=False, name=None):
        genes[row[:-1]].add(row[-1])
    triples = set()
    for row in p[[*keys, "hpo_id"]].drop_duplicates().itertuples(index=False, name=None):
        for gene in genes.get(row[:-1], ()):
            triples.add((row[-2], gene, row[-1]))
    return triples


def verify(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Check input/code/artifact hashes and independently reconstruct all projections."""
    runner = runpy.run_path(str(Path(config["project_root"]) / "scripts/audit_orphadata.py"))
    data, output = runner["roots"](config, run_id)
    contract = json.loads((output / "contract.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Incomplete Orphadata audit")
    checked = 0
    for name, folder in (("processed", data), ("outputs", output)):
        for relative, fingerprint in manifest[name].items():
            if source_fingerprint(folder / relative) != fingerprint:
                raise ValueError(f"Changed artifact: {relative}")
            checked += 1
    paths = runner["input_paths"](config)
    if contract["inputs"] != {name: source_fingerprint(p) for name, p in paths.items()}:
        raise ValueError("Frozen input changed")
    for relative, fingerprint in contract["code"].items():
        if source_fingerprint(Path(config["project_root"]) / relative) != fingerprint:
            raise ValueError(f"Implementation changed: {relative}")
    for name, summary_key in (("phenotype", "phenotypes"), ("gene", "genes")):
        frame = pd.read_parquet(data / f"{name}_decisions.parquet")
        qc = summary[summary_key]
        if (len(frame) != qc["input_records"]
                or int(frame.decision.eq("eligible").sum()) != qc["output_records"]
                or qc["input_records"] != qc["output_records"] + qc["removed_records"]
                or {str(k): int(v) for k, v in frame.decision.value_counts().items()} != qc["decisions"]):
            raise ValueError(f"Inconsistent {name} accounting")
    gaps = pd.read_parquet(data / "gap_recovery.parquet")
    eligible_p = pd.read_parquet(data / "phenotype_decisions.parquet")
    eligible_p = eligible_p.loc[eligible_p.decision.eq("eligible")]
    pheno_diseases = set(eligible_p.disease_id)
    if set(gaps.loc[gaps.recovered_same_identity, "disease_id"]) != set(gaps.disease_id) & pheno_diseases:
        raise ValueError("Gap recovery identity mismatch")
    if int(gaps.recovered_same_identity.sum()) != summary["global"]["gap_pairs_recovered"]:
        raise ValueError("Gap recovery count mismatch")
    candidates = set(pd.read_parquet(paths["candidates"]).gene_id.astype(str))
    benchmark = set(pd.read_parquet(paths["assignments"]).disease_id)
    results = []
    for fold, qc in enumerate(summary["folds"]):
        prefix, folder = f"fold_{fold}_", data / f"fold_{fold}"
        blocked = set(pd.read_parquet(paths[prefix + "blocked"]).disease_id)
        train = set(paths[prefix + "train"].read_text().split()) - blocked
        scoped = {}
        for name in ("phenotype", "gene", "clingen", "gap"):
            table = pd.read_parquet(folder / f"{name}_scope.parquet")
            expected = [
                "embargoed_disease_or_family" if d in blocked else
                "benchmark_not_training" if d in benchmark - train else "permitted"
                for d in table.disease_id
            ]
            if table.scope_decision.tolist() != expected:
                raise ValueError("Stored scope decisions inconsistent")
            scoped[name] = table.loc[table.scope_decision.eq("permitted")]
        old_p = pd.read_parquet(paths[prefix + "control_p"])
        old_g = pd.read_parquet(paths[prefix + "control_g"])
        all_existing_g = pd.concat([old_g, scoped["clingen"]], ignore_index=True)
        actual = pd.read_parquet(folder / "projection_decisions.parquet")
        expected_by_origin = {
            "orphadata_p_existing_dg": _project(scoped["phenotype"], all_existing_g),
            "orphadata_dg_existing_p": _project(old_p, scoped["gene"]),
            "orphadata_same_orpha": _project(scoped["phenotype"], scoped["gene"], True),
            "clingen_dg_existing_p": _project(old_p, scoped["clingen"]),
        }
        for origin, expected_set in expected_by_origin.items():
            stored = actual.loc[actual.origin.eq(origin)]
            if _keys(stored, ["disease_id", "gene_id", "hpo_id"]) != expected_set:
                raise ValueError(f"Projection mismatch fold={fold} origin={origin}")
        if len(actual) != sum(len(x) for x in expected_by_origin.values()):
            raise ValueError("Duplicate or unexpected projected source")
        if set(actual.disease_id) & (blocked | (benchmark - train)):
            raise ValueError("Forbidden projected evidence")
        ic = pd.read_parquet(paths[prefix + "ic"]).set_index("hpo_id").ic.to_dict()
        expected_decision = [
            "outside_fixed_candidates" if g not in candidates else
            "nonpositive_or_missing_training_ic" if ic.get(h, 0) <= 0 else "eligible"
            for g, h in actual[["gene_id", "hpo_id"]].itertuples(index=False, name=None)
        ]
        if actual.decision.tolist() != expected_decision:
            raise ValueError("Projection IC/candidate gates mismatch")
        usable = actual.loc[actual.decision.eq("eligible")]
        old_triples = _project(old_p, old_g)
        novel_triples = _keys(usable, ["disease_id", "gene_id", "hpo_id"]) - old_triples
        if qc["new_control_canonical_triples"] != len(novel_triples):
            raise ValueError("Novel triple count mismatch")
        counts = {}
        for name in ("control", "clingen"):
            edges = pd.read_parquet(paths[prefix + name + "_edges"])
            edges = edges.loc[edges.weight.gt(0)]
            old_edges = _keys(edges, ["hpo_id", "gene_id"])
            relevant = usable if name == "control" else usable.loc[
                usable.origin.ne("clingen_dg_existing_p")
            ]
            novel = _keys(relevant, ["hpo_id", "gene_id"]) - old_edges
            new_genes = {g for _, g in novel} - set(edges.gene_id)
            counts[f"new_hpo_gene_support_pairs_{'vs_control' if name == 'control' else 'beyond_clingen'}"] = len(novel)
            counts[f"newly_annotated_candidates_{'vs_control' if name == 'control' else 'beyond_clingen'}"] = len(new_genes)
            if any(value != qc[key] for key, value in counts.items()):
                raise ValueError("Incremental support count mismatch")
        gap = scoped["gap"]
        if int(gap.recovered_same_identity.sum()) != qc["gap_pairs_recovered_and_scope_permitted"]:
            raise ValueError("Scoped gap recovery mismatch")
        results.append({"fold": fold, "projection_rows": len(actual), **counts})
    return {"status": "passed", "artifacts_verified": checked, "folds": results,
            "method": "Independent Python-set projection and coverage recount",
            "rankings_or_graphs_created": False}


def main() -> None:
    """Verify without modifying a completed audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/orphadata_audit.yaml"))
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    result = verify(load_config(args.config), args.run_id)
    configure_logging(logger_name=__name__).info("Verification result=%s", json.dumps(result))


if __name__ == "__main__":
    main()
