"""Independently check saved mouse-repair ranks, graph normalization and audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.graph.graph_builder import _sparse_hash
from phenotype_network_v0.logging_utils import configure_logging


def recompute_metrics(
    ranking: pd.DataFrame, queries: set[str], candidates: set[str], known: dict[str, set[str]],
) -> pd.DataFrame:
    """Recompute requested metrics directly, without calling the report evaluator."""
    if set(ranking.disease_id) != queries:
        raise ValueError("Ranking query cohort differs")
    rows = []
    for disease, group in ranking.groupby("disease_id", sort=True):
        if (
            len(group) != len(candidates) or set(group.gene_id) != candidates
            or sorted(group["rank"]) != list(range(1, len(candidates) + 1))
        ):
            raise ValueError("Ranking candidates or rank permutation differs")
        positives = known[str(disease)]
        if not positives:
            raise ValueError("Reference-labelled verification requires nonempty positives")
        ranks = group.loc[group.gene_id.isin(positives), "rank"].to_numpy(dtype=float)
        first = float(ranks.min()) if len(ranks) else None
        row = {
            "disease_id": str(disease), "mrr": 1 / first if first is not None else 0.,
            "best_positive_rank": first, "reference_positives": len(positives),
            "candidate_positives": len(ranks),
        }
        for cutoff in (10, 20, 500):
            found = int((ranks <= cutoff).sum())
            row[f"recall_at_{cutoff}"] = found / len(positives)
            if cutoff != 500:
                row[f"hit_at_{cutoff}"] = float(found > 0)
        rows.append(row)
    return pd.DataFrame(rows)


def verify(config: dict[str, Any]) -> dict[str, Any]:
    """Fail closed on changed data, count imbalance, bad graphs or metric mismatch."""
    settings = config["mouse_phenotype_expansion"]
    data, graphs, outputs = (Path(settings[key]) for key in ("data_dir", "graphs_dir", "outputs_dir"))
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for name, fingerprint in manifest["artifacts"].items():
        if source_fingerprint(data / name) != fingerprint:
            raise ValueError(f"Prepared artifact changed: {name}")
    for name, spec in settings["sources"].items():
        if source_fingerprint(Path(settings["raw_dir"]) / spec["filename"]) != manifest["identity"]["source_files"][name]:
            raise ValueError(f"Raw input changed: {name}")
        counts = manifest["qc"][name]
        if counts["input_records"] != counts["output_records"] + counts["removed_records"]:
            raise ValueError(f"Source counts do not balance: {name}")
    repairs = pd.read_parquet(data / "row_repair_audit.parquet")
    rejected = pd.read_parquet(data / "source_audit.parquet")
    if not repairs.action.eq("repaired").all() or rejected.get("action", pd.Series(dtype=str)).eq("repaired").any():
        raise ValueError("Repaired records were counted as rejected")
    edges = pd.read_parquet(data / "mouse_edges.parquet")
    evidence = pd.read_parquet(data / "evidence.parquet")
    expected_edges = evidence.groupby(["hpo_id", "gene_id"], as_index=False).agg(
        assertion_count=("source_row", "nunique"),
    )
    if edges.duplicated(["hpo_id", "gene_id"]).any() or not edges.weight.eq(1.).all():
        raise ValueError("Repeated assertions changed binary edge weights")
    pd.testing.assert_frame_equal(
        edges[["hpo_id", "gene_id", "assertion_count"]].sort_values(["hpo_id", "gene_id"]).reset_index(drop=True),
        expected_edges.sort_values(["hpo_id", "gene_id"]).reset_index(drop=True),
    )
    supplied = evidence.loc[evidence.statistical_method.eq("Supplied as data")]
    if len(supplied) and (
        "statistical_p_value" not in supplied or supplied.statistical_p_value.notna().any()
        or not supplied.evidence_class.eq("upstream_supplied_assertion").all()
    ):
        raise ValueError("Supplied evidence was treated as measured statistical significance")
    folds, processed = (Path(config["paths"][key]) for key in ("folds", "processed"))
    candidates = set(pd.read_parquet(folds / "candidate_gene_universe.parquet").gene_id.astype(str))
    labels = pd.read_parquet(processed / "cardiovascular_disease_genes.parquet")
    known = {str(disease): set(group.gene_id.astype(str)) for disease, group in labels.groupby("disease_id")}
    saved = pd.read_parquet(outputs / "per_disease_metrics.parquet")
    checked, maximum_error = [], 0.
    for fold in range(int(config["number_of_folds"])):
        folder, graph_dir = outputs / f"fold_{fold}", graphs / f"fold_{fold}"
        qc = json.loads((folder / "rwr_qc.json").read_text(encoding="utf-8"))
        if (
            not qc["converged"] or qc["maximum_final_difference"] > qc["tolerance"]
            or qc["maximum_mass_error"] > 1e-10
            or source_fingerprint(folder / "rankings.parquet")["sha256"] != qc["ranking_sha256"]
        ):
            raise ValueError(f"Ranking or RWR QC mismatch: fold={fold}")
        matrix = load_npz(graph_dir / "transition_matrix.npz").tocsr()
        nodes = pd.read_parquet(graph_dir / "node_map.parquet")
        if matrix.shape != (len(nodes), len(nodes)) or _sparse_hash(matrix) != qc["transition_sha256"]:
            raise ValueError(f"Graph dimensions or checksum mismatch: fold={fold}")
        error = float(np.abs(np.asarray(matrix.sum(axis=1)).ravel() - 1).max())
        if error > 1e-10 or not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError(f"Invalid transition matrix: fold={fold}")
        maximum_error = max(maximum_error, error)
        queries = set((folds / f"fold_{fold}/test_diseases.txt").read_text(encoding="utf-8").split())
        control = Path(config["background_expansion"]["outputs_dir"]) / f"fold_{fold}/expanded/rankings.parquet"
        if source_fingerprint(control) != qc["control_rankings"]:
            raise ValueError("Control ranking checksum mismatch")
        for arm, path in (("strict_expanded", control), ("mouse_augmented", folder / "rankings.parquet")):
            ranking = pd.read_parquet(path, columns=["disease_id", "gene_id", "rank"])
            actual = recompute_metrics(ranking, queries, candidates, known).set_index("disease_id").sort_index()
            expected = saved.loc[saved.fold.eq(fold) & saved.arm.eq(arm)].set_index("disease_id").sort_index()
            pd.testing.assert_frame_equal(actual, expected[list(actual)], check_exact=False, atol=1e-12, rtol=0)
            checked.append({"fold": fold, "arm": arm, "diseases": len(actual)})
    if sum(row["diseases"] for row in checked) != len(saved):
        raise ValueError("Saved disease metrics contain extra rows")
    return {
        "status": "complete", "source_counts_balanced": True,
        "binary_edges_and_evidence_verified": True, "repaired_rows": len(repairs),
        "supplied_evidence_records": len(supplied), "candidate_count": len(candidates),
        "maximum_transition_row_sum_error": maximum_error, "checked": checked,
        "comparison_sha256": source_fingerprint(outputs / "comparison.json")["sha256"],
        "per_disease_metrics_sha256": source_fingerprint(outputs / "per_disease_metrics.parquet")["sha256"],
        "strict_discovery_allowed": False,
    }


def main() -> None:
    """Save a new immutable verification report beside each completed experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    result = verify(config)
    path = Path(config["mouse_phenotype_expansion"]["outputs_dir"]) / "independent_verification.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing verification differs; do not overwrite historical verification")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True, indent=2)
            stream.write("\n")
    configure_logging(logger_name=__name__).info("Independent mouse verification passed: %s", path)


if __name__ == "__main__":
    main()
