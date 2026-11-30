"""Frozen public-data baselines, case migration, and actionable data queues.

Predictions use only inherited fold-local inputs. Reference labels and GWAS
review records are opened only after the prediction artifacts are frozen.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, diags, load_npz
import yaml

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.background_scope import verify_edge_sources
from phenotype_network_v0.data.mechanism_background import (
    audit_case_input, check_recorded_files, safe_path,
)
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.models.evidence_channels import (
    CUTOFFS, fuse_channels, mouse_query_max_scores, score_ranks, tie_diagnostics,
)
from phenotype_network_v0.models.rwr import build_seed_matrix, run_rwr
from phenotype_network_v0.models.cross_species import CrossSpeciesIndex

ARMS = ("human_rwr", "human_mouse_fusion", "direct_hpo", "direct_rwr_mix", "direct_dual_mix")
NEW_ARMS = ARMS[2:]
CODE = (
    "src/phenotype_network_v0/evaluation/public_data_milestone.py",
    "scripts/run_public_data_milestone.py", "configs/public_data_milestone.yaml",
    "src/phenotype_network_v0/models/cross_species.py",
    "src/phenotype_network_v0/data/phenotype_ontology.py",
    "src/phenotype_network_v0/models/evidence_channels.py",
    "src/phenotype_network_v0/models/rwr.py",
    "src/phenotype_network_v0/evaluation/ranking_metrics.py",
    "src/phenotype_network_v0/data/mechanism_background.py",
    "src/phenotype_network_v0/data/background_expansion.py",
    "src/phenotype_network_v0/data/background_scope.py",
)


def read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 contract."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Write deterministic, strict JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False), encoding="utf-8")


def identities(root: Path, paths: list[Path]) -> dict[str, Any]:
    """Freeze repository-relative file identities."""
    return {p.relative_to(root).as_posix(): source_fingerprint(p) for p in sorted(set(paths))}


def check_parent_records(root: Path, expected: dict[str, Any]) -> None:
    """Accept both historical identity schemas while enforcing recorded hashes."""
    for name, identity in expected.items():
        actual = source_fingerprint(safe_path(root, name))
        if (not isinstance(identity, dict) or not {"bytes", "sha256"} <= set(identity)
                or any(actual.get(key) != value for key, value in identity.items())):
            raise ValueError(f"Frozen artifact changed: {name}")


def destinations(root: Path, run_id: str) -> tuple[Path, Path]:
    """Reject path escapes and resolve dedicated, nonhistorical run trees."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("Invalid run ID")
    return (root / "data/processed/public_data_milestone" / run_id,
            root / "outputs/public_data_milestone" / run_id)


def one_hop_scores(relation: csr_matrix, seeds: np.ndarray, gene_indices: np.ndarray) -> np.ndarray:
    """Project normalized queries through the same HPO-gene edges exactly once."""
    matrix = relation.tocsr()
    values = np.asarray(seeds, dtype=float)
    indices = np.asarray(gene_indices)
    if (matrix.shape[0] != matrix.shape[1] or values.ndim != 2
            or values.shape[0] != matrix.shape[0] or not np.isfinite(values).all()
            or (values < 0).any() or not np.allclose(values.sum(axis=0), 1.)
            or not np.isfinite(matrix.data).all() or (matrix.data < 0).any()
            or indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or len(set(indices)) != len(indices) or (indices < 0).any()
            or (indices >= matrix.shape[0]).any()):
        raise ValueError("Invalid one-hop graph, query or gene indices")
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1., sums, out=np.zeros_like(sums), where=sums > 0)
    normalized = diags(inverse) @ matrix
    return np.asarray(normalized.T @ values)[indices]


def assert_isolation(
    splits: dict[str, set[str]], allowed: set[str], blocked: set[str],
    sources: set[str], case_blocked: set[str] | None = None,
) -> None:
    """Prevent held-out and equivalent case diseases from entering source edges."""
    if (any(splits[a] & splits[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
            or not splits["val"] | splits["test"] <= blocked
            or allowed & blocked or not sources <= allowed):
        raise ValueError("Fold source isolation failed")
    if case_blocked and (case_blocked & allowed or case_blocked & (splits["train"] - blocked)):
        raise ValueError("Case family requires graph/IC/semantics rebuilding")


def task_eligibility(counts: pd.DataFrame) -> pd.DataFrame:
    """Count potential support/test splits; no claim of independent evidence."""
    if counts.disease_id.duplicated().any() or counts.reference_positives.lt(0).any():
        raise ValueError("Invalid disease label counts")
    out = counts[["disease_id", "reference_positives", "candidate_positives"]].copy()
    out["zero_shot_count_eligible"] = out.candidate_positives.ge(1)
    out["one_shot_count_eligible"] = out.candidate_positives.ge(2)
    out["five_shot_count_eligible"] = out.candidate_positives.ge(6)
    out["independence_reviewed"] = False
    out["patient_shot_available"] = False
    return out


def family_bootstrap(frame: pd.DataFrame, before: str, after: str, seed: int, iterations: int) -> dict[str, Any]:
    """Bootstrap complete disease families, retaining disease-macro weighting."""
    a = frame.loc[frame.arm.eq(before)].set_index("disease_id")
    b = frame.loc[frame.arm.eq(after)].set_index("disease_id").reindex(a.index)
    if b.mrr.isna().any() or iterations < 1:
        raise ValueError("Incomplete paired comparison")
    groups = pd.DataFrame({"family": a.disease_family_id, "delta": b.mrr - a.mrr})
    aggregate = groups.groupby("family").delta.agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(aggregate), size=(iterations, len(aggregate)))
    diffs = aggregate["sum"].to_numpy()[samples].sum(axis=1) / aggregate["count"].to_numpy()[samples].sum(axis=1)
    return {"before": before, "after": after, "mrr_delta": float(groups.delta.mean()),
            "ci95": np.quantile(diffs, [.025, .975]).tolist(), "families": len(aggregate),
            "improved_diseases": int(groups.delta.gt(0).sum()),
            "worsened_diseases": int(groups.delta.lt(0).sum()),
            "unchanged_diseases": int(groups.delta.eq(0).sum()),
            "seed": seed, "iterations": iterations, "independent_validation": False}


def input_paths(root: Path, s: dict[str, Any]) -> dict[str, Path]:
    """Enumerate prediction inputs and separately named report-only inputs."""
    paths = {
        "config": root / "configs/public_data_milestone.yaml",
        "candidates": root / f"data/processed/candidate_scope/{s['candidate_run']}/candidates.parquet",
        "queries": root / "data/processed/cardiovascular_disease_phenotypes.parquet",
        "assignments": root / "data/folds/disease_fold_assignments.parquet",
        "phenotypes": root / f"data/processed/coronary_case_packets/{s['case_run']}/phenotypes.parquet",
        "case_query": root / f"outputs/cases/coronary_case_packets/{s['case_run']}/minimal_query.yaml",
        "case_manifest": root / f"outputs/cases/coronary_case_packets/{s['case_run']}/manifest.json",
        "case_embargo": root / f"data/processed/mechanism_background/{s['mechanism_run']}/case_embargo.parquet",
        "case_matches": root / f"data/processed/mechanism_background/{s['mechanism_run']}/query_hpo_mp_matches.parquet",
        "mouse_edges": root / f"data/processed/mgi_evidence/{s['mgi_run']}/union_mp_gene_edges.parquet",
        "case_neutral_ic": root / f"data/processed/cross_species_evidence/{s['catalogue_run']}/fold_{s['case_fold']}/neutral_ic.parquet",
        "report_positive_ranks": root / f"outputs/mgi_ranking/{s['ranking_run']}/positive_ranks.parquet",
        "report_metrics": root / f"outputs/mgi_ranking/{s['ranking_run']}/per_disease_metrics.parquet",
    }
    for name in ("upheno_nodes", "upheno_edges", "upheno_replacements"):
        paths[name] = root / f"data/processed/cross_species_evidence/{s['catalogue_run']}/{name}.parquet"
    for fold in range(5):
        key = f"fold_{fold}"
        graph = root / f"data/graphs/evidence_channels/{s['channels_run']}/{key}/human_complete"
        for name in ("node_map.parquet", "transition_matrix.npz", "A_hpo_gene.npz"):
            paths[f"{key}_{name}"] = graph / name
        paths[f"{key}_scores"] = root / f"outputs/mgi_ranking/{s['ranking_run']}/{key}/scores.parquet"
        paths[f"{key}_ic"] = root / f"data/processed/background_expansion/{key}/train_hpo_ic.parquet"
        paths[f"{key}_blocked"] = root / f"data/processed/background_expansion/{key}/embargo.parquet"
        paths[f"{key}_edges"] = root / f"data/processed/evidence_channels/{s['channels_run']}/{key}/phenotype_gene_edges.parquet"
        paths[f"{key}_genes"] = root / f"data/processed/evidence_channels/{s['channels_run']}/{key}/gene_sources.parquet"
        paths[f"{key}_allowed"] = root / f"data/processed/background_scope/{s['scope_run']}/{key}/all_disease/allowed_diseases.parquet"
        paths[f"{key}_alpha"] = root / f"outputs/rankings/{key}/rwr/validation_metrics.json"
        for part in ("train", "val", "test"):
            paths[f"{key}_{part}"] = root / f"data/folds/{key}/{part}_diseases.txt"
    for name in ("study_inventory", "raw_target_gwas", "gwas_gene_candidates"):
        paths[f"report_{name}"] = root / f"data/processed/mechanism_validation_audit/{s['validation_run']}/{name}.parquet"
    return paths


def validate_parents(root: Path, s: dict[str, Any], logger: logging.Logger) -> list[Path]:
    """Check prior recorded hashes before trusting any reused public artifact."""
    files = []
    for kind, name in (("mgi_ranking", s["ranking_run"]), ("evidence_channels", s["channels_run"]),
                       ("mechanism_background", s["mechanism_run"]),
                       ("mechanism_validation_audit", s["validation_run"])):
        folder = root / "outputs" / kind / name
        contract, manifest = read_json(folder / "contract.json"), read_json(folder / "manifest.json")
        if manifest["status"] != "complete":
            raise ValueError(f"Incomplete parent: {kind}")
        for records in (contract["code"], contract["inputs"], manifest["artifacts"]):
            check_parent_records(root, records)
        files.extend([folder / "contract.json", folder / "manifest.json"])
        logger.info("stage=parent_verified kind=%s run=%s", kind, name)
    ranking = read_json(root / f"outputs/mgi_ranking/{s['ranking_run']}/contract.json")["policy"]
    parent = ranking["parent_policy"]
    if (ranking["parent_run"] != s["channels_run"] or ranking["mgi_run"] != s["mgi_run"]
            or any(parent[k] != s[k] for k in ("candidate_run", "scope_run", "reactome_run", "catalogue_run"))):
        raise ValueError("Parent run lineage mismatch")
    return files


def prepare(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> dict[str, Path]:
    """Freeze code/data and fail before writing if the destination already exists."""
    data, output = destinations(root, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("Run exists; use verify or a new run ID")
    if tuple(s["arms"]) != ARMS or s["seed"] != 42 or s["case_fold"] != 0:
        raise ValueError("Unexpected preregistered policy")
    for key, value in s.items():
        if key.endswith("_run") and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
            raise ValueError("Invalid parent run name")
    parent_files = validate_parents(root, s, logger)
    paths = input_paths(root, s)
    candidates = pd.read_parquet(paths["candidates"])
    if (candidates.gene_id.duplicated().any() or not candidates.tax_id.eq("9606").all()
            or not candidates.gene_id.str.fullmatch(r"[1-9][0-9]*").all()):
        raise ValueError("Candidates must be unique canonical human GeneIDs")
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write_json(output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": s,
        "inputs": identities(root, list(paths.values()) + parent_files),
        "logical_inputs": {k: p.relative_to(root).as_posix() for k, p in paths.items()},
        "code": identities(root, [root / name for name in CODE]),
        "report_only_inputs": [k for k in paths if k.startswith("report_")],
        "patient_data_used": False, "default_modified": False,
    })
    return paths


def predict(root: Path, s: dict[str, Any], run_id: str, paths: dict[str, Path], logger: logging.Logger) -> None:
    """Compute label-free full-candidate baselines and a fresh coronary case."""
    data, output = destinations(root, run_id)
    candidates = pd.read_parquet(paths["candidates"])
    ids = tuple(sorted(candidates.gene_id, key=int))
    queries = pd.read_parquet(paths["queries"])
    duplicates = queries.loc[queries.duplicated(["disease_id", "hpo_id"], keep=False)].copy()
    duplicates["decision"] = "max_frequency_per_disease_hpo_as_in_frozen_seed_builder"
    duplicates.to_parquet(data / "query_duplicate_audit.parquet", index=False)
    input_queries = len(queries)
    queries = queries.groupby(["disease_id", "hpo_id"], as_index=False).frequency_weight.max()
    write_json(output / "query_transform.json", {"input_count": input_queries, "output_count": len(queries),
               "removed_count": input_queries - len(queries), "unresolved_identifiers": 0,
               "duplicate_source_rows_audited": len(duplicates), "policy": "inherited_max_frequency_no_change"})
    assignments = pd.read_parquet(paths["assignments"])
    if assignments.disease_id.duplicated().any():
        raise ValueError("Duplicate split assignments")
    payload = yaml.safe_load(paths["case_query"].read_text(encoding="utf-8"))
    phenotype_audit, case_qc = audit_case_input(payload, pd.read_parquet(paths["phenotypes"]), read_json(paths["case_manifest"]))
    phenotype_audit.to_parquet(data / "phenotype_decisions.parquet", index=False)
    case_blocked = set(pd.read_parquet(paths["case_embargo"]).disease_id)
    diagnostics, seen = [], []
    for fold in range(5):
        key = f"fold_{fold}"
        splits = {part: set(paths[f"{key}_{part}"].read_text().split()) for part in ("train", "val", "test")}
        if set.union(*splits.values()) != set(assignments.disease_id):
            raise ValueError("Split coverage mismatch")
        families = [set(assignments.loc[assignments.disease_id.isin(splits[p]), "disease_family_id"]) for p in ("train", "val", "test")]
        if any(families[a] & families[b] for a, b in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Disease families cross split boundaries")
        allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
        blocked = set(pd.read_parquet(paths[f"{key}_blocked"]).disease_id)
        genes = pd.read_parquet(paths[f"{key}_genes"])
        assert_isolation(splits, allowed, blocked, set(genes.disease_id), case_blocked if fold == s["case_fold"] else None)
        edges = pd.read_parquet(paths[f"{key}_edges"])
        verify_edge_sources(edges, allowed, blocked, set(ids))
        nodes = pd.read_parquet(paths[f"{key}_node_map.parquet"])
        if not np.array_equal(nodes.node_index.to_numpy(), np.arange(len(nodes))):
            raise ValueError("Noncontiguous graph indices")
        gene_rows = nodes.loc[nodes.node_type.eq("gene")]
        if tuple(gene_rows.node_id) != ids:
            raise ValueError("Candidate and graph order differ")
        relation = load_npz(paths[f"{key}_A_hpo_gene.npz"])
        ic = pd.read_parquet(paths[f"{key}_ic"])
        tests = tuple(sorted(splits["test"]))
        seen.extend(tests)
        seeds, seed_qc = build_seed_matrix(tests, queries, ic, nodes)
        direct = one_hop_scores(relation, seeds, gene_rows.node_index.to_numpy())
        parent = pq.ParquetFile(paths[f"{key}_scores"])
        if parent.num_row_groups != len(tests):
            raise ValueError("Parent prediction coverage mismatch")
        with pq.ParquetWriter(data / f"{key}_scores.parquet", pa.schema([
            ("disease_id", pa.string()), ("gene_id", pa.string()),
            *((arm, pa.float64()) for arm in NEW_ARMS),
        ]), compression="zstd") as writer:
            for i, disease in enumerate(tests):
                frame = parent.read_row_group(i).to_pandas()
                if tuple(frame.gene_id) != ids or set(frame.disease_id) != {disease}:
                    raise ValueError("Inherited query or candidate order changed")
                writer.write_table(pa.Table.from_pydict({
                    "disease_id": [disease] * len(ids), "gene_id": list(ids), "direct_hpo": direct[:, i],
                    "direct_rwr_mix": fuse_channels(direct[:, i], frame.human_complete.to_numpy()),
                    "direct_dual_mix": fuse_channels(direct[:, i], frame.dual_union.to_numpy()),
                }))
        diagnostics.append({"fold": fold, "queries": len(tests), "candidates": len(ids),
                            "seed_qc": seed_qc, "input_edges": len(edges), "removed_edges": 0,
                            "unresolved_identifiers": 0, "output_rows": len(ids) * len(tests),
                            "source_isolation_passed": True})
        logger.info("stage=prediction fold=%d queries=%d candidates=%d", fold, len(tests), len(ids))
        if fold == s["case_fold"]:
            case_queries = pd.DataFrame([{"disease_id": payload["disease_id"], "hpo_id": p["id"],
                                           "frequency_weight": p["weight"]} for p in payload["phenotypes"]])
            case_seeds, _ = build_seed_matrix((payload["disease_id"],), case_queries, ic, nodes)
            transition = load_npz(paths[f"{key}_transition_matrix.npz"])
            alpha = float(read_json(paths[f"{key}_alpha"])["selected_alpha"])
            result = run_rwr(transition, case_seeds, alpha=alpha, tolerance=1e-10, max_iterations=500)
            if not result.converged:
                raise ValueError("Coronary RWR failed to converge")
            human = result.scores[gene_rows.node_index.to_numpy(), 0]
            one = one_hop_scores(relation, case_seeds, gene_rows.node_index.to_numpy())[:, 0]
            replacements = pd.read_parquet(paths["upheno_replacements"])
            index = CrossSpeciesIndex(PhenotypeOntology(
                pd.read_parquet(paths["upheno_nodes"]), pd.read_parquet(paths["upheno_edges"]),
                dict(zip(replacements.original_id, replacements.replacement_id, strict=True)), pd.DataFrame(), {},
            ))
            mouse_edges = pd.read_parquet(paths["mouse_edges"])
            matches = index.match(sorted(set(case_queries.hpo_id)), sorted(set(mouse_edges.mp_id)),
                                  pd.read_parquet(paths["case_neutral_ic"]))
            old_matches = pd.read_parquet(paths["case_matches"])
            rebuilt_old = matches.merge(old_matches[["hpo_id", "mp_id"]], on=["hpo_id", "mp_id"], how="inner")
            pd.testing.assert_frame_equal(rebuilt_old.sort_values(["hpo_id", "mp_id"]).reset_index(drop=True),
                                          old_matches.sort_values(["hpo_id", "mp_id"]).reset_index(drop=True), check_exact=True)
            matches.to_parquet(data / "coronary_union_hpo_mp_matches.parquet", index=False)
            mouse = mouse_query_max_scores(matches, mouse_edges,
                                           tuple(case_queries.hpo_id), np.array([1.]), ids)
            dual = fuse_channels(human, mouse)
            case = pd.DataFrame({"gene_id": ids, "gene_symbol": candidates.set_index("gene_id").loc[list(ids), "gene_symbol"].to_numpy(),
                                 "human_rwr": human, "mouse_support": mouse, "human_mouse_fusion": dual,
                                 "direct_hpo": one, "direct_rwr_mix": fuse_channels(one, human),
                                 "direct_dual_mix": fuse_channels(one, dual)})
            for arm in ARMS:
                case[f"{arm}_rank"] = score_ranks(ids, case[arm].to_numpy())
            case.to_parquet(data / "coronary_ranking.parquet", index=False)
            top_ids = set.union(*(set(case.nsmallest(100, f"{arm}_rank").gene_id) for arm in ARMS))
            case.loc[case.gene_id.isin(top_ids)].sort_values("human_rwr_rank").to_csv(output / "冠脉各方法Top100并集.csv", index=False, encoding="utf-8-sig")
            support = edges.loc[edges.hpo_id.isin(set(case_queries.hpo_id))].copy()
            support.to_parquet(data / "coronary_direct_sources.parquet", index=False)
            case_qc.update({"candidate_count": len(ids), "human_positive_score_genes": int((human > 0).sum()),
                            "direct_supported_genes": int((one > 0).sum()), "mouse_supported_genes": int((mouse > 0).sum()),
                            "rwr_iterations": result.iterations, "rwr_alpha": alpha,
                            "rwr_final_difference": float(result.final_differences.max()),
                            "rwr_mass_error": float(abs(result.scores.sum() - 1.)),
                            "case_family_excluded_diseases": len(case_blocked),
                            "case_family_in_allowed": len(case_blocked & allowed),
                            "gene_recovery_accuracy": None, "clinical_measurements_used": False,
                            "original_mouse_semantic_matches": len(old_matches), "union_mouse_semantic_matches": len(matches),
                            "mouse_semantics": "rebuilt_for_all_union_MP_terms_from_frozen_UPHENO_and_fold_IC; no_label_or_patient_input"})
    if len(seen) != len(set(seen)) or set(seen) != set(assignments.disease_id):
        raise ValueError("Outer test diseases must occur exactly once")
    write_json(output / "prediction.json", {"folds": diagnostics, "case": case_qc,
               "reference_labels_read": False, "validation_records_read": False,
               "artifacts": identities(root, list(data.glob("*.parquet")) + list(output.glob("*.csv")))})


def evaluate(root: Path, s: dict[str, Any], run_id: str, paths: dict[str, Path], logger: logging.Logger) -> dict[str, Any]:
    """Open known labels only after predictions; preserve uncovered references."""
    data, output = destinations(root, run_id)
    check_recorded_files(root, read_json(output / "prediction.json")["artifacts"])
    old = pd.read_parquet(paths["report_metrics"])
    counts = old.loc[old.scope.eq("all_human") & old.arm.eq("human_complete")].copy()
    positives = pd.read_parquet(paths["report_positive_ranks"])
    positives = positives.loc[positives.scope.eq("all_human") & positives.arm.eq("human_complete")]
    groups = {d: set(g.gene_id) for d, g in positives.groupby("disease_id")}
    rows, failures = [], []
    for fold in range(5):
        key = f"fold_{fold}"
        parent, actual = pq.ParquetFile(paths[f"{key}_scores"]), pq.ParquetFile(data / f"{key}_scores.parquet")
        for i in range(actual.num_row_groups):
            frame, inherited = actual.read_row_group(i).to_pandas(), parent.read_row_group(i).to_pandas()
            disease = frame.disease_id.iloc[0]
            baseline = counts.loc[counts.disease_id.eq(disease)].iloc[0]
            ids = tuple(frame.gene_id)
            if tuple(inherited.gene_id) != ids or not inherited.disease_id.eq(disease).all():
                raise ValueError("Report prediction order differs")
            mask = np.array([g in groups.get(disease, set()) for g in ids])
            if mask.sum() != int(baseline.candidate_positives):
                raise ValueError("Reference candidate coverage differs")
            scores = {"human_rwr": inherited.human_complete.to_numpy(), "human_mouse_fusion": inherited.dual_union.to_numpy(),
                      **{arm: frame[arm].to_numpy() for arm in NEW_ARMS}}
            ranks = {arm: score_ranks(ids, scores[arm]) for arm in ARMS}
            for arm in ARMS:
                metrics = evaluate_positive_ranks(ranks[arm][mask], candidate_gene_count=len(ids),
                           reference_positive_count=int(baseline.reference_positives), recall_ks=CUTOFFS)
                rows.append({"fold": fold, "disease_id": disease, "disease_family_id": baseline.disease_family_id,
                             "arm": arm, "reference_positives": int(baseline.reference_positives),
                             "candidate_positives": int(mask.sum()), **metrics, **tie_diagnostics(scores[arm], mask)})
            for j in np.flatnonzero(mask):
                failures.append({"disease_id": disease, "gene_id": ids[j], "has_direct_query_evidence": bool(scores["direct_hpo"][j] > 0),
                                 **{f"{arm}_rank": int(ranks[arm][j]) for arm in ARMS},
                                 "direct_top500_lost_after_rwr": bool(scores["direct_hpo"][j] > 0 and ranks["direct_hpo"][j] <= 500 and ranks["human_rwr"][j] > 500)})
    metrics, failure = pd.DataFrame(rows), pd.DataFrame(failures)
    for old_arm, new_arm in (("human_complete", "human_rwr"), ("dual_union", "human_mouse_fusion")):
        expected = old.loc[old.scope.eq("all_human") & old.arm.eq(old_arm)].set_index("disease_id").sort_index()
        actual = metrics.loc[metrics.arm.eq(new_arm)].set_index("disease_id").sort_index()
        for col in ("mrr", "recall_at_20", "recall_at_500", "hit_at_10"):
            if not np.array_equal(expected[col].to_numpy(), actual[col].to_numpy()):
                raise ValueError(f"Historical metric not reproduced: {new_arm}/{col}")
    metrics.to_parquet(data / "per_disease_metrics.parquet", index=False)
    failure.to_parquet(data / "positive_failure_audit.parquet", index=False)
    failure.to_csv(output / "参考阳性逐项诊断.csv", index=False, encoding="utf-8-sig")
    summary = metrics.groupby("arm", sort=False)[["mrr", "recall_at_20", "recall_at_500", "hit_at_10", "mrr_tie_optimistic", "mrr_tie_pessimistic"]].mean()
    summary["diseases"] = metrics.groupby("arm", sort=False).size()
    summary.to_csv(output / "同数据算法对照.csv", encoding="utf-8-sig")
    eligibility = task_eligibility(counts)
    eligibility.to_parquet(data / "fewshot_eligibility.parquet", index=False)
    eligibility.to_csv(output / "小样本任务数量清单.csv", index=False, encoding="utf-8-sig")
    comparisons = [family_bootstrap(metrics, before, after, s["seed"], s["bootstrap_iterations"])
                   for before, after in (("human_rwr", "direct_rwr_mix"), ("human_mouse_fusion", "direct_dual_mix"),
                                         ("human_rwr", "direct_hpo"), ("human_rwr", "human_mouse_fusion"))]
    result = {"arms": json.loads(summary.to_json(orient="index", double_precision=15)), "comparisons": comparisons,
              "historical_metrics_reproduced_exactly": True, "diseases": len(counts),
              "reference_pairs": int(counts.reference_positives.sum()), "covered_reference_pairs": len(failure),
              "positives_without_direct_query_evidence": int((~failure.has_direct_query_evidence).sum()),
              "direct_top500_positives_lost_after_rwr": int(failure.direct_top500_lost_after_rwr.sum()),
              "one_shot_count_eligible": int(eligibility.one_shot_count_eligible.sum()),
              "five_shot_count_eligible": int(eligibility.five_shot_count_eligible.sum()),
              "independent_validation": False, "default_modified": False}
    write_json(output / "comparison.json", result)
    logger.info("stage=evaluation diseases=%d covered_positives=%d", len(counts), len(failure))
    return result


def readiness(root: Path, run_id: str, paths: dict[str, Path]) -> dict[str, Any]:
    """Export review queues without promoting unreviewed GWAS/phenotypes."""
    data, output = destinations(root, run_id)
    phenotypes = pd.read_parquet(data / "phenotype_decisions.parquet")
    pending = phenotypes.loc[phenotypes.decision.eq("quarantined")].copy()
    for name in ("reviewer", "reviewed_on", "decision_reason", "observation_or_cohort_source"):
        pending[name] = ""
    pending.to_parquet(data / "phenotype_review_queue.parquet", index=False)
    pending.drop(columns=["reference_ids"]).to_csv(output / "待审表型.csv", index=False, encoding="utf-8-sig")
    studies = pd.read_parquet(paths["report_study_inventory"])
    studies["next_action"] = "review_exact_trait_definition;functional_V2G;knowledge_overlap;sample_overlap;exposure_status"
    studies["reviewer"] = ""
    studies.to_parquet(data / "study_review_queue.parquet", index=False)
    studies.to_csv(output / "GWAS研究待审清单.csv", index=False, encoding="utf-8-sig")
    gwas = pd.read_parquet(paths["report_raw_target_gwas"])
    mapped = pd.read_parquet(paths["report_gwas_gene_candidates"])
    mapped_ids = set(mapped.loc[mapped.gene_id.fillna("").ne(""), "record_id"])
    unmapped = gwas.loc[gwas.trait.eq("Coronary atherosclerosis (PheCode 411.4)") & ~gwas.record_id.isin(mapped_ids)].copy()
    unmapped["next_action"] = "verify_study_build_and_variant_context_before_functional_V2G;no_nearest_gene_substitution"
    unmapped.to_parquet(data / "exact_trait_unmapped.parquet", index=False)
    unmapped.drop(columns="raw_fields_json").to_csv(output / "精确性状未映射记录.csv", index=False, encoding="utf-8-sig")
    clinical_columns = ["participant_id", "visit_id", "sampled_at", "feature", "value", "unit", "missing_reason",
                        "reference_low", "reference_high", "reference_source", "treatment_at_sampling",
                        "source_record_id", "disease_definition", "outcome_time", "review_status"]
    pd.DataFrame(columns=clinical_columns).to_csv(output / "脱敏临床数据空模板.csv", index=False, encoding="utf-8-sig")
    result = {"phenotype_queue": {"input_count": len(phenotypes), "output_count": len(pending),
                "removed_count": len(phenotypes) - len(pending), "unresolved_identifiers": 0},
              "study_queue": {"input_count": len(studies), "output_count": len(studies), "removed_count": 0, "unresolved_identifiers": 0},
              "exact_trait_unmapped_queue": {"input_count": len(gwas), "output_count": len(unmapped),
                "removed_count": len(gwas) - len(unmapped), "unresolved_identifiers": len(unmapped)},
              "approved_independent_evidence": int(mapped.usable_as_independent_evidence.sum()),
              "clinical_patient_rows": 0, "reviewed_or_approved_by_this_run": 0}
    write_json(output / "readiness.json", result)
    return result


def verify(root: Path, run_id: str) -> dict[str, Any]:
    """Reject input/code/output drift and check run completeness."""
    data, output = destinations(root, run_id)
    contract, manifest = read_json(output / "contract.json"), read_json(output / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Incomplete public-data milestone")
    for records in (contract["inputs"], contract["code"], manifest["artifacts"]):
        check_recorded_files(root, records)
    prediction = read_json(output / "prediction.json")
    comparison = read_json(output / "comparison.json")
    actual = sum(pq.ParquetFile(p).metadata.num_rows for p in data.glob("fold_*_scores.parquet"))
    expected = sum(f["output_rows"] for f in prediction["folds"])
    if (actual != expected or comparison["diseases"] != sum(f["queries"] for f in prediction["folds"])
            or prediction["reference_labels_read"] or prediction["validation_records_read"]):
        raise ValueError("Incomplete prediction coverage or invalid stage separation")
    return {"status": "verified", "prediction_rows": actual, "diseases": comparison["diseases"],
            "input_code_output_hashes_passed": True}


def run(root: Path, run_id: str, logger: logging.Logger) -> dict[str, Any]:
    """Execute one isolated public-data milestone; all previous runs are immutable."""
    config = root / "configs/public_data_milestone.yaml"
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    paths = prepare(root, settings, run_id, logger)
    predict(root, settings, run_id, paths, logger)
    evaluate(root, settings, run_id, paths, logger)
    readiness(root, run_id, paths)
    data, output = destinations(root, run_id)
    contract = read_json(output / "contract.json")
    check_recorded_files(root, contract["inputs"])
    check_recorded_files(root, contract["code"])
    write_json(output / "manifest.json", {"status": "complete", "artifacts": identities(root,
        [p for folder in (data, output) for p in folder.rglob("*") if p.is_file() and p.name != "manifest.json"])})
    result = verify(root, run_id)
    logger.info("stage=verified diseases=%d prediction_rows=%d", result["diseases"], result["prediction_rows"])
    return result
