"""Independently recompute frozen fusion arithmetic, counts and background ranks."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def document(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def hashes_match(items: dict[str, str]) -> bool:
    return all(digest(Path(path)) == expected for path, expected in items.items())


def tied_ranks(mapping: dict[str, float]) -> dict[str, float]:
    """Compute mean ranks with explicit score groups, independently of pandas."""
    groups = defaultdict(list)
    for gene, value in mapping.items():
        groups[value].append(gene)
    ranks, consumed = {}, 0
    for value in sorted(groups, reverse=True):
        members = groups[value]
        mean_rank = (consumed + 1 + consumed + len(members)) / 2
        ranks.update({gene: mean_rank for gene in members})
        consumed += len(members)
    return ranks


def verify(run_id: str) -> dict[str, Any]:
    out = ROOT / "outputs/cardio_fusion" / run_id
    data = ROOT / "data/processed/cardio_fusion" / run_id
    frozen, protocol = document(out / "prediction_freeze.json"), document(out / "protocol.json")
    settings = protocol["configuration"]
    checks: dict[str, bool] = {}
    checks["protocol_identity"] = digest(out / "protocol.json") == frozen["protocol_sha256"] and hashes_match(protocol["input_sha256"])
    for key in ("code_sha256", "input_sha256", "prediction_sha256"):
        checks["frozen_" + key] = hashes_match(frozen[key])
    parent = document(ROOT / settings["parent_run"] / "completion_manifest.json")
    checks["parent_code_and_artifacts_preserved"] = all(hashes_match(parent[key]) for key in ("code_sha256", "input_raw_sha256", "artifact_sha256"))
    base = pd.read_parquet(ROOT / settings["parent_data"] / "hiphive_baseline.parquet").sort_values("rank")
    genes, old_ranks = base.gene_id.tolist(), base.set_index("gene_id")["rank"].to_dict()
    channels = {"hiphive": tied_ranks(dict(zip(base.loc[base.scored, "gene_id"], base.loc[base.scored, "score"])))}
    for name, filename in [("pops", "pops_evidence.parquet"), ("l2g", "l2g_gene_evidence.parquet")]:
        path = data / filename
        if path.exists():
            evidence = pd.read_parquet(path)
            channels[name] = tied_ranks(evidence.set_index("gene_id").evidence_score.to_dict())
    rankings = {}
    for method, metadata in frozen["methods"].items():
        table = pd.read_parquet(out / "rankings" / f"{method}.parquet").sort_values("rank")
        rankings[method] = table
        expected_scores = {gene: sum(1. / (60 + channels[name][gene]) if gene in channels[name] else 0.
                                    for name in metadata["channels"]) for gene in genes}
        expected = genes if method == "hiphive" else sorted(genes, key=lambda gene: (-expected_scores[gene], old_ranks[gene]))
        checks[method + "_independent_order"] = table.gene_id.tolist() == expected
        checks[method + "_same_candidates"] = len(table) == 65692 and set(table.gene_id) == set(genes)
        checks[method + "_primary_scores_preserved"] = np.array_equal(table.set_index("gene_id").loc[genes, "hiphive_score"], base.score)
        if method != "hiphive":
            checks[method + "_independent_scores"] = np.allclose(table.score, [expected_scores[gene] for gene in table.gene_id], rtol=0., atol=1e-17)
    chosen = pd.read_parquet(out / "primary_ranking.parquet")
    checks["declared_primary_is_two_channel_RRF"] = chosen.equals(rankings["rrf_hiphive_cad2022"])
    raw = ROOT / settings["raw_root"] / run_id / "l2g_v2"
    if raw.exists():
        acquisition = document(raw / "acquisition_complete.json")
        checks["l2g_raw_snapshot_identity"] = hashes_match({str(raw / name): value for name, value in acquisition["raw_file_sha256"].items()})
        studies = document(raw / "collected_studies.json")
        loci = document(raw / "collected_credible_sets.json")
        checks["l2g_full_pagination_counts"] = len(studies) == acquisition["study_count"] == 212 and len(loci) == acquisition["credible_sets"] == 3480
        inputs = sum(len(row["l2GPredictions"]["rows"]) for row in loci)
        line = pd.read_parquet(data / "l2g_record_lineage.parquet")
        audit = pd.read_parquet(data / "l2g_identifier_audit.parquet")
        checks["l2g_row_accounting"] = inputs == len(line) + len(audit) == 7969
        study_map = {row["id"]: row for row in studies}
        allowed = {"EFO_0001645", "MONDO_0005010", "MONDO_0021661"}
        checks["l2g_mixed_traits_excluded"] = all(set(study_map[s]["traitFromSourceMappedIds"]) <= allowed for s in line.study_id.unique())
        flags = {"Palindrome alleles - cannot harmonize", "Variant not found in LD reference"}
        checks["l2g_harmonization_ld_failures_excluded"] = all(not flags.intersection(values) for values in line.locus_quality_controls)
        evidence = pd.read_parquet(data / "l2g_gene_evidence.parquet")
        observed = evidence.set_index("gene_id").evidence_score.sort_index()
        expected = line.groupby("gene_id").evidence_score.max().sort_index()
        checks["l2g_maximum_not_sum"] = np.array_equal(observed.index, expected.index) and np.array_equal(observed, expected)
        checks["l2g_shared_source_flagged"] = not evidence.independent_validation.any() and line.pmid.eq("36474045").any()
    checks["background_artifact_identity"] = hashes_match(document(out / "background_prediction_freeze.json")["files"])
    for method in ("clamped", "rwr"):
        target_frame = pd.read_parquet(data / f"{method}_target_signal.parquet")
        matrix_frame = pd.read_parquet(data / f"{method}_gene_control_signals.parquet")
        signal = np.stack(matrix_frame.control_signals.to_numpy(), axis=1)
        target = target_frame.target_signal.to_numpy()
        adjusted = pd.read_parquet(out / f"{method}_background_adjusted.parquet")
        aligned = adjusted.set_index("gene_id").loc[target_frame.gene_id]
        checks[method + "_100_background_vectors"] = signal.shape == (100, 65692) and matrix_frame.gene_id.tolist() == target_frame.gene_id.tolist()
        checks[method + "_background_normalization"] = np.allclose(signal.sum(axis=1), 1.) and np.isclose(target.sum(), 1.) and np.isfinite(signal).all()
        tail = np.array([(1 + np.count_nonzero(signal[:, i] >= value)) / 101 for i, value in enumerate(target)])
        excess = target - signal.mean(axis=0)
        checks[method + "_independent_tail_counts"] = np.array_equal(tail, aligned.empirical_tail_fraction)
        checks[method + "_independent_excess"] = np.allclose(excess, aligned.signal_excess, rtol=0., atol=1e-15)
        expected_order = sorted(range(len(target)), key=lambda i: (target[i] <= 0, tail[i], -excess[i], int(target_frame.iloc[i].gene_id)))
        checks[method + "_background_order"] = adjusted.gene_id.tolist() == target_frame.iloc[expected_order].gene_id.tolist()
        std = signal.std(axis=0, ddof=1)
        checks[method + "_undefined_z_preserved"] = np.array_equal(aligned.z_score.isna().to_numpy(), std == 0)
        for name in (method + "_raw_mechanism", method + "_background_adjusted"):
            if name.endswith("raw_mechanism"):
                table = target_frame.copy()
                table["numeric_id"] = table.gene_id.astype("int64")
                table = table.sort_values(["target_signal", "numeric_id"], ascending=[False, True], kind="stable")
                table["rank"] = np.arange(1, len(table) + 1)
            else:
                table = adjusted
            rankings[name] = table
    labels = pd.read_parquet(data / "evaluation_positive_rank_lineage.parquet")
    metrics = pd.read_parquet(out / "evaluation_metrics.parquet").set_index("method")
    checks["all_30_labels_and_unresolved_retained"] = len(labels) == 30 and labels.gene_id.eq("").sum() == 1
    for method, table in rankings.items():
        positions = dict(zip(table.gene_id, table["rank"]))
        positive = sorted(int(positions[gene]) for gene in labels.gene_id if gene in positions)
        values = {f"recall_at_{k}": sum(rank <= k for rank in positive) / 30 for k in (5, 10, 20, 50, 100)}
        values["mrr"] = 1. / min(positive)
        values["average_precision"] = sum((i + 1) / rank for i, rank in enumerate(positive)) / 30
        values["auprc"] = sum(.5 * ((i + 1) / rank + (i / (rank - 1) if rank > 1 else 1.)) for i, rank in enumerate(positive)) / 30
        checks[method + "_independent_metrics"] = all(np.isclose(value, metrics.loc[method, key], rtol=0., atol=1e-14) for key, value in values.items())
    paths = pd.read_parquet(out / "fusion_mechanism_paths.parquet")
    nodes = pd.read_parquet(ROOT / "data/graphs/evidence_channels/channels_20261023/fold_0/human_complete/node_map.parquet")
    graph_folder = ROOT / "data/graphs/evidence_channels/channels_20261023/fold_0/human_complete"
    adjacency = sum((load_npz(graph_folder / f"A_{name}.npz") for name in ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")))
    target_potential = pd.read_parquet(ROOT / settings["baseline_run"] / "node_potentials.parquet").potential.to_numpy()
    paths_ok = True
    for row in paths.itertuples(index=False):
        ids = list(map(int, row.node_indices))
        paths_ok &= nodes.iloc[ids[0]].node_id == "HP:0001677" and nodes.iloc[ids[-1]].node_id == row.gene_id
        paths_ok &= all(adjacency[a, b] > 0 and target_potential[a] > target_potential[b] for a, b in zip(ids, ids[1:]))
        paths_ok &= all(float(current) > 0 for current in row.edge_currents)
    checks["all_model_paths_have_real_edges_and_descending_potential"] = bool(paths_ok)
    summary = document(out / "evaluation_summary.json")
    checks["no_independent_or_clinical_claim"] = not summary["independent_improvement_established"] and summary["approved_independent_validation_records"] == 0 and summary["patient_observations_used"] == 0
    checks["new_engine_global_default_not_changed"] = not summary["global_default_changed"]
    completion = out / "completion_manifest.json"
    if completion.exists():
        manifest = document(completion)
        for key in ("code_sha256", "artifact_sha256"):
            checks["completion_" + key] = hashes_match(manifest[key])
    result = {"all_passed": bool(all(checks.values())), "check_count": len(checks),
        "checks": {name: bool(value) for name, value in checks.items()},
        "scope": "software/arithmetic/provenance_verification_not_independent_biomedical_validation"}
    if not result["all_passed"]:
        raise AssertionError({key: value for key, value in result["checks"].items() if not value})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="fusion_20261027_v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.run_id)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
    else:
        from cardio_mechanism_system.io import configure_logger
        configure_logger().info("stage=fusion_verification passed=%s checks=%s", result["all_passed"], result["check_count"])


if __name__ == "__main__":
    main()
