"""Immutable comparison of frozen human scores and original/expanded mouse data."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.channel_inputs import identity_lookup
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology
from phenotype_network_v0.evaluation.cross_species_coverage import fold_profiles
from phenotype_network_v0.evaluation import mgi_expansion as MGI
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.models.compiled_mouse import CompiledMouseScores
from phenotype_network_v0.models.cross_species import CrossSpeciesIndex
from phenotype_network_v0.models.evidence_channels import (
    CUTOFFS, SCOPES, fuse_channels, score_ranks, tie_diagnostics,
)
from phenotype_network_v0.models.rwr import build_seed_matrix

ROOT = Path(__file__).resolve().parents[3]
PARENT = runpy.run_path(str(ROOT / "scripts/run_evidence_channels.py"))
ARMS = ("human_complete", "mouse_impc", "mouse_union", "dual_impc", "dual_union")
PAIRS = (("mouse_impc", "mouse_union"), ("dual_impc", "dual_union"),
         ("human_complete", "dual_union"))
CODE_FILES = tuple(sorted(set((
    *PARENT["CODE_FILES"], *MGI.CODE_FILES,
    "src/phenotype_network_v0/models/cross_species.py",
    "src/phenotype_network_v0/evaluation/cross_species_coverage.py",
    "src/phenotype_network_v0/models/compiled_mouse.py",
    "src/phenotype_network_v0/evaluation/mgi_ranking.py",
    "scripts/run_mgi_ranking.py",
))))
read, write, safe = MGI._read, MGI._write, MGI._safe


def folders(root: Path, run_id: str) -> tuple[Path, Path]:
    """Resolve two dedicated trees; never write to a parent experiment."""
    name = MGI._name(run_id)
    return (root / "data/processed/mgi_ranking" / name,
            root / "outputs/mgi_ranking" / name)


def configuration(root: Path, values: dict[str, Any]) -> dict[str, Any]:
    """Inherit all numerical parameters rather than expose new tuning knobs."""
    if set(values) != {"parent_run", "mgi_run"}:
        raise ValueError("Only the frozen parent run IDs may be configured")
    for value in values.values():
        MGI._name(value)
    parent = read(root / "outputs/evidence_channels" / values["parent_run"] / "contract.json")
    return {**values, "parent_policy": parent["policy"]}


def policy(s: dict[str, Any]) -> dict[str, Any]:
    """Freeze the source-only intervention before any new answers are read."""
    return {
        **s, "arms": list(ARMS), "scopes": list(SCOPES), "cutoffs": list(CUTOFFS),
        "human_scores": "byte_exact_inheritance_from_verified_frozen_parent_not_new_RWR",
        "mouse_scores": "unchanged_query_weighted_max_Resnik; sparse_exact_compilation",
        "neutral_ic": "rebuild_from_same_allowed_training_profiles_min2_maxprevalence0.5",
        "fusion": "unchanged_equal_L1_active_channels; no_new_weight_tuning",
        "source_intervention": "binary_IMPC_union_MGI_edges_only; no_new_candidates",
        "ties": "score_desc_then_numeric_GeneID; optimistic_and_pessimistic_MRR_also",
        "labels": "report_only_after_all_predictions_reconstructed",
        "external_validation_read": False, "default_modified": False,
        "evaluation": "reused_development_folds_not_independent_validation",
    }


def source_paths(root: Path, s: dict[str, Any]) -> dict[str, Path]:
    """Validate immutable parents and reject lineage or policy changes."""
    base = root / "outputs/evidence_channels" / s["parent_run"]
    parent = read(base / "contract.json")
    if parent["policy"] != s["parent_policy"]:
        raise ValueError("Parent policy changed")
    inherited = parent["policy"]
    if (inherited["seed"] != 42 or inherited["bootstrap_iterations"] != 2000
            or inherited["cutoffs"] != list(CUTOFFS) or inherited["scopes"] != list(SCOPES)):
        raise ValueError("Unexpected baseline evaluation policy")
    PARENT["assert_contract"](root, inherited, s["parent_run"])
    manifest = read(base / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Incomplete ranking parent")
    PARENT["check_files"](root, manifest["artifacts"])
    paths = PARENT["source_paths"](root, inherited)
    paths.update({f"ranking_{name}": base / f"{name}.json"
                  for name in ("contract", "preparation", "manifest", "comparison")})
    md = root / "data/processed/mgi_evidence" / s["mgi_run"]
    mo = root / "outputs/mgi_evidence" / s["mgi_run"]
    mgi = MGI._check_run(root, md, mo, MGI.CODE_FILES)
    if (mgi["policy"]["catalogue_run"] != inherited["catalogue_run"]
            or mgi["policy"]["candidate_run"] != inherited["candidate_run"]):
        raise ValueError("MGI candidate/ontology lineage mismatch")
    paths.update({f"mgi_{name}": mo / f"{name}.json"
                  for name in ("contract", "manifest", "summary")})
    paths["union_edges"] = md / "union_mp_gene_edges.parquet"
    paths["baseline_edges"] = md / "baseline_mp_gene_edges.parquet"
    cat = root / "data/processed/cross_species_evidence" / inherited["catalogue_run"]
    for name in ("upheno_nodes", "upheno_edges", "upheno_replacements"):
        paths[name] = cat / f"{name}.parquet"
    for fold in range(inherited["fold_count"]):
        key = f"fold_{fold}"
        paths[f"{key}_parent_scores"] = base / key / "scores.parquet"
        paths[f"{key}_parent_qc"] = base / key / "prediction_qc.json"
        paths[f"{key}_nodes"] = (
            root / "data/graphs/evidence_channels" / s["parent_run"] / key
            / "human_complete/node_map.parquet"
        )
        for name in ("neutral_ic", "train_profiles"):
            paths[f"{key}_{name}"] = cat / key / f"{name}.parquet"
    return paths


def _identities(root: Path, paths: list[Path]) -> dict[str, Any]:
    return {p.relative_to(root).as_posix(): source_fingerprint(p) for p in paths}


def assert_contract(root: Path, s: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Require unchanged code, policy and inputs for every execution stage."""
    _, output = folders(root, run_id)
    contract = read(output / "contract.json")
    if (contract["policy"] != policy(s)
            or contract["code"] != _identities(ROOT, [ROOT / n for n in CODE_FILES])):
        raise ValueError("Ranking policy/code changed")
    PARENT["check_files"](root, contract["inputs"])
    return contract


def _same(path: Path, frame: pd.DataFrame) -> None:
    if not pq.read_table(path).equals(pa.Table.from_pandas(frame, preserve_index=False)):
        raise ValueError(f"Recomputed table differs: {path.name}")


def _index(paths: dict[str, Path]) -> CrossSpeciesIndex:
    replacements = pd.read_parquet(paths["upheno_replacements"])
    return CrossSpeciesIndex(PhenotypeOntology(
        pd.read_parquet(paths["upheno_nodes"]), pd.read_parquet(paths["upheno_edges"]),
        dict(zip(replacements.original_id, replacements.replacement_id, strict=True)), pd.DataFrame(), {},
    ))


def prepare(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Freeze inputs/code without opening disease-gene labels or overwriting."""
    data, output = folders(root, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("Ranking run exists; use run/verify or a new run ID")
    paths = source_paths(root, s)
    baseline, union = (pd.read_parquet(paths[n]) for n in ("baseline_edges", "union_edges"))
    original = pd.read_parquet(paths["mouse_edges"])
    if not baseline.equals(original):
        raise ValueError("MGI baseline is not the original IMPC table")
    keys = ["mp_id", "gene_id"]
    if (baseline.duplicated(keys).any() or union.duplicated(keys).any()
            or not union.weight.eq(1.).all()
            or set(map(tuple, baseline[keys].to_numpy())) - set(map(tuple, union[keys].to_numpy()))):
        raise ValueError("Invalid binary superset intervention")
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    write(output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": policy(s),
        "code": _identities(ROOT, [ROOT / n for n in CODE_FILES]),
        "logical_inputs": {k: p.relative_to(root).as_posix() for k, p in paths.items()},
        "inputs": _identities(root, list(paths.values())),
    })
    logger.info("mgi_ranking_frozen baseline_edges=%d union_edges=%d labels_read=false",
                len(baseline), len(union))


def rebuild_semantics(
    paths: dict[str, Path], fold: int, index: CrossSpeciesIndex,
    queries: pd.DataFrame, union: pd.DataFrame, baseline: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Re-estimate the same IC from allowed profiles and match every added MP."""
    key = f"fold_{fold}"
    split = {p: set(paths[f"{key}_{p}"].read_text(encoding="utf-8").split())
             for p in ("train", "val", "test")}
    if any(split[a] & split[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Overlapping disease split")
    allowed = set(pd.read_parquet(paths[f"{key}_allowed"]).disease_id)
    blocked = set(pd.read_parquet(paths[f"{key}_blocked"]).disease_id)
    raw = pd.read_parquet(paths[f"{key}_p"])
    if not set(raw.disease_id) <= allowed or allowed & blocked:
        raise ValueError("Invalid allowed training profiles")
    profiles = fold_profiles(raw, blocked, split["val"], split["test"])
    _same(paths[f"{key}_train_profiles"], profiles)
    ic = index.information_content(profiles, minimum_diseases=2, maximum_prevalence=.5)
    _same(paths[f"{key}_neutral_ic"], ic)
    matches = index.match(sorted(set(queries.hpo_id)), sorted(set(union.mp_id)), ic)
    old = matches.loc[matches.mp_id.isin(set(baseline.mp_id))].reset_index(drop=True)
    _same(paths[f"{key}_matches"], old)
    audit = pd.DataFrame([
        {"namespace": namespace, "term_id": term, "reason": "absent_from_frozen_UPHENO_zero_match"}
        for namespace, terms in (("query_hpo", set(queries.hpo_id)), ("union_mp", set(union.mp_id)))
        for term in sorted(terms - set(index.component))
    ], columns=["namespace", "term_id", "reason"])
    qc = {
        "fold": fold, "input_training_records": len(raw), "output_unique_training_profiles": len(profiles),
        "removed_duplicate_profiles": len(raw) - len(profiles), "training_diseases": int(profiles.disease_id.nunique()),
        "test_diseases": len(split["test"]), "heldout_profiles": 0,
        "input_query_hpo": int(queries.hpo_id.nunique()), "input_mp_terms": int(union.mp_id.nunique()),
        "original_matches": len(old), "union_matches": len(matches),
        "added_matches": len(matches) - len(old), "unresolved_identifiers": len(audit),
        "unmatched_mp_terms": len(set(union.mp_id) - set(matches.mp_id)),
        "unmatched_query_hpo": len(set(queries.hpo_id) - set(matches.hpo_id)),
        "removed_evidence_edges": 0, "label_or_external_validation_read": False,
    }
    return matches, audit, qc


def _query_scores(
    disease: str, frame: pd.DataFrame, nodes: pd.DataFrame, queries: pd.DataFrame,
    ic: pd.DataFrame, baseline: CompiledMouseScores, union: CompiledMouseScores,
) -> dict[str, np.ndarray]:
    candidates = baseline.candidate_ids
    if (tuple(frame.gene_id) != candidates
            or frame.disease_id.tolist() != [disease] * len(candidates)):
        raise ValueError("Parent candidate/query order differs")
    seeds, _ = build_seed_matrix((disease,), queries, ic, nodes)
    active = nodes.loc[nodes.node_type.eq("phenotype") & (seeds[:, 0] > 0)]
    weights = seeds[active.node_index.to_numpy(), 0]
    hpo_ids = tuple(active.node_id)
    human = frame.human_complete.to_numpy()
    mouse_before = baseline.score(hpo_ids, weights)
    if not np.array_equal(mouse_before, frame.mouse_only.to_numpy()):
        raise ValueError(f"Original mouse scores not reproduced exactly: {disease}")
    mouse_after = union.score(hpo_ids, weights)
    if (mouse_after < mouse_before).any():
        raise ValueError("Expanded raw mouse scores decreased")
    dual_before = fuse_channels(human, mouse_before)
    if not np.array_equal(dual_before, frame.dual_channel.to_numpy()):
        raise ValueError(f"Original dual scores not reproduced exactly: {disease}")
    return {
        "human_complete": human, "mouse_impc": mouse_before, "mouse_union": mouse_after,
        "dual_impc": dual_before, "dual_union": fuse_channels(human, mouse_after),
    }


def _run_fold(
    root: Path, s: dict[str, Any], run_id: str, paths: dict[str, Path], fold: int,
    index: CrossSpeciesIndex, logger: logging.Logger, *, check: bool,
) -> int:
    data, output = folders(root, run_id)
    key = f"fold_{fold}"
    folder, prepared = output / key, data / key
    queries = pd.read_parquet(paths["queries"])
    baseline, union = (pd.read_parquet(paths[n]) for n in ("baseline_edges", "union_edges"))
    logger.info("mgi_ranking_semantics fold=%d verification=%s", fold, check)
    matches, audit, semantic_qc = rebuild_semantics(paths, fold, index, queries, union, baseline)
    # Persist nonmatching endpoints as well as unknown identifiers: no silent trimming.
    unmatched = pd.DataFrame([
        {"namespace": namespace, "term_id": term, "reason": "no_eligible_positive_IC_match"}
        for namespace, terms, matched in (
            ("query_hpo", set(queries.hpo_id), set(matches.hpo_id)),
            ("union_mp", set(union.mp_id), set(matches.mp_id)),
        ) for term in sorted(terms - matched)
    ], columns=["namespace", "term_id", "reason"])
    if check:
        for name, frame in (("matches", matches), ("unresolved_terms", audit), ("unmatched_terms", unmatched)):
            _same(prepared / f"{name}.parquet", frame)
    else:
        prepared.mkdir()
        folder.mkdir()
        for name, frame in (("matches", matches), ("unresolved_terms", audit), ("unmatched_terms", unmatched)):
            frame.to_parquet(prepared / f"{name}.parquet", index=False)
    logger.info("mgi_ranking_compile fold=%d matches=%d", fold, len(matches))
    candidates = tuple(sorted(pd.read_parquet(paths["candidates"]).gene_id, key=int))
    old_matches = matches.loc[matches.mp_id.isin(set(baseline.mp_id))]
    compiled_before = CompiledMouseScores(old_matches, baseline, candidates)
    compiled_after = CompiledMouseScores(matches, union, candidates)
    del matches, old_matches
    nodes = pd.read_parquet(paths[f"{key}_nodes"])
    ic = pd.read_parquet(paths[f"{key}_ic"])
    tests = tuple(sorted(paths[f"{key}_test"].read_text(encoding="utf-8").split()))
    parent = pq.ParquetFile(paths[f"{key}_parent_scores"])
    if parent.num_row_groups != len(tests):
        raise ValueError("Incomplete parent scores")
    actual = pq.ParquetFile(folder / "scores.parquet") if check else None
    if actual is not None and actual.num_row_groups != len(tests):
        raise ValueError("Incomplete expanded scores")
    writer = None
    try:
        for row, disease in enumerate(tests):
            frame = parent.read_row_group(row).to_pandas()
            scores = _query_scores(disease, frame, nodes, queries, ic, compiled_before, compiled_after)
            table = pa.Table.from_pydict({
                "disease_id": [disease] * len(candidates), "gene_id": list(candidates), **scores,
            })
            if check:
                if not actual.read_row_group(row).equals(table):
                    raise ValueError(f"Scores differ from reconstruction: {disease}")
            else:
                if writer is None:
                    writer = pq.ParquetWriter(folder / "scores.parquet", table.schema, compression="zstd")
                writer.write_table(table)
            if row % 20 == 0:
                logger.info("mgi_ranking_scores fold=%d completed=%d total=%d verification=%s",
                            fold, row + 1, len(tests), check)
    finally:
        if writer is not None:
            writer.close()
    qc = {
        "semantics": semantic_qc, "queries": list(tests),
        "baseline_score_reproduced_bit_exact": True, "human_scores_inherited_bit_exact": True,
        "labels_read": False, "external_validation_read": False,
    }
    if check:
        saved = read(folder / "prediction_qc.json")
        PARENT["check_files"](root, saved["artifacts"])
        if {k: v for k, v in saved.items() if k != "artifacts"} != qc:
            raise ValueError("Reconstructed prediction diagnostics differ")
    else:
        write(folder / "prediction_qc.json", {
            **qc, "artifacts": _identities(root, [folder / "scores.parquet", *sorted(prepared.glob("*.parquet"))]),
        })
    return len(tests)


def predict(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Compute five arms; resume only after reconstructing an existing full fold."""
    contract = assert_contract(root, s, run_id)
    paths = {k: safe(root, p) for k, p in contract["logical_inputs"].items()}
    index = _index(paths)
    data, output = folders(root, run_id)
    for fold in range(s["parent_policy"]["fold_count"]):
        existing = (output / f"fold_{fold}").exists() or (data / f"fold_{fold}").exists()
        if existing and not (output / f"fold_{fold}/prediction_qc.json").exists():
            raise ValueError("Partial fold: preserve it and use a new run ID")
        _run_fold(root, s, run_id, paths, fold, index, logger, check=existing)
    assert_contract(root, s, run_id)


def verify(
    root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger, *, completed: bool = False,
) -> dict[str, Any]:
    """Rebuild semantics and every mouse/fusion score; check inherited human bytes."""
    contract = assert_contract(root, s, run_id)
    paths = source_paths(root, s)
    if contract["logical_inputs"] != {k: p.relative_to(root).as_posix() for k, p in paths.items()}:
        raise ValueError("Input allowlist changed")
    index, count = _index(paths), 0
    all_tests = []
    for fold in range(s["parent_policy"]["fold_count"]):
        count += _run_fold(root, s, run_id, paths, fold, index, logger, check=True)
        all_tests.extend(paths[f"fold_{fold}_test"].read_text(encoding="utf-8").split())
    if (len(all_tests) != len(set(all_tests))
            or set(all_tests) != set(pd.read_parquet(paths["assignments"]).disease_id)):
        raise ValueError("Test diseases must occur exactly once")
    result = {
        "status": "passed", "recomputed_queries": count, "arms": len(ARMS),
        "human_scores": "inherited_not_RWR_recomputed; exact_frozen_parent_equality",
        "original_mouse_and_dual": "bit_exact_reproduction",
        "labels_read": False, "external_validation_read": False,
    }
    if completed:
        data, output = folders(root, run_id)
        if read(output / "manifest.json") != {
            "status": "complete", "artifacts": MGI._files(root, data, output),
        }:
            raise ValueError("Completed artifact inventory differs")
        rebuilt, frames = evaluate(root, s, run_id, paths, result, logger)
        if read(output / "comparison.json") != rebuilt:
            raise ValueError("Recomputed report differs")
        for name, frame in frames.items():
            _same(output / f"{name}.parquet", frame)
    return result


def evaluate(
    root: Path, s: dict[str, Any], run_id: str, paths: dict[str, Path],
    verified: dict[str, Any], logger: logging.Logger,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Construct full metrics only after prediction verification has returned."""
    _, output = folders(root, run_id)
    label_path = root / "data/processed/cardiovascular_disease_genes.parquet"
    if source_fingerprint(label_path) != read(paths["scope_contract"])["inputs"]["labels_evaluation_only"]:
        raise ValueError("Development labels changed")
    logger.info("mgi_ranking_predictions_verified opening_development_labels=true")
    labels = pd.read_parquet(label_path)
    lookup = identity_lookup(pd.read_parquet(paths["catalogue"]), pd.read_parquet(paths["id_mapping"]))
    labels["pre_scope_gene_id"] = labels.gene_id.astype(str)
    labels["gene_id"] = labels.pre_scope_gene_id.map(lookup)
    labels["identity_decision"] = np.where(
        labels.gene_id.isna(), "unresolved_not_dropped",
        np.where(labels.gene_id.eq(labels.pre_scope_gene_id), "current_identifier", "unique_history_replacement"),
    )
    labels["evaluation_gene_id"] = labels.gene_id.fillna("UNRESOLVED:" + labels.pre_scope_gene_id)
    known = {d: set(g.evaluation_gene_id) for d, g in labels.groupby("disease_id")}
    candidates = pd.read_parquet(paths["candidates"])
    scopes = {
        "all_human": set(candidates.gene_id),
        "matched_legacy": set(candidates.loc[candidates.in_matched_legacy_scope, "gene_id"]),
        "protein_coding": set(candidates.loc[candidates.type_of_gene.eq("protein-coding"), "gene_id"]),
    }
    rows, positives, uncovered = [], [], []
    for fold in range(s["parent_policy"]["fold_count"]):
        parquet = pq.ParquetFile(output / f"fold_{fold}/scores.parquet")
        for row in range(parquet.num_row_groups):
            frame = parquet.read_row_group(row).to_pandas()
            disease = str(frame.disease_id.iloc[0])
            for scope, selected in scopes.items():
                sub = frame.loc[frame.gene_id.isin(selected)]
                ids = tuple(sub.gene_id)
                pos = sub.gene_id.isin(known[disease]).to_numpy()
                for gene in sorted(known[disease] - selected):
                    uncovered.append({"fold": fold, "disease_id": disease, "scope": scope,
                                      "gene_id": gene, "reason": "positive_outside_candidate_scope"})
                for arm in ARMS:
                    values = sub[arm].to_numpy()
                    ranks = score_ranks(ids, values)
                    metric = evaluate_positive_ranks(
                        ranks[pos], candidate_gene_count=len(ids), reference_positive_count=len(known[disease]),
                        recall_ks=CUTOFFS,
                    )
                    rows.append({
                        "fold": fold, "disease_id": disease, "scope": scope, "arm": arm, **metric,
                        "reference_positives": len(known[disease]), "candidate_positives": int(pos.sum()),
                        **tie_diagnostics(values, pos),
                    })
                    for gene, rank, score in zip(sub.gene_id[pos], ranks[pos], values[pos], strict=True):
                        positives.append({"fold": fold, "disease_id": disease, "scope": scope, "arm": arm,
                                          "gene_id": gene, "rank": int(rank), "score": float(score)})
        logger.info("mgi_ranking_evaluated fold=%d", fold)
    assignments = pd.read_parquet(paths["assignments"])[["disease_id", "disease_family_id"]]
    metrics = pd.DataFrame(rows).merge(assignments, on="disease_id", validate="m:1")
    if metrics.duplicated(["scope", "arm", "disease_id"]).any():
        raise ValueError("Repeated disease evaluation")
    folds = [
        {"scope": scope, "fold": int(fold), "arm": arm, **PARENT["summarize"](group)}
        for (scope, fold, arm), group in metrics.groupby(["scope", "fold", "arm"], sort=True)
    ]
    absolute, intervals, support = {}, {}, {}
    for scope in SCOPES:
        sub = metrics.loc[metrics.scope.eq(scope)]
        absolute[scope] = {arm: PARENT["summarize"](sub.loc[sub.arm.eq(arm)]) for arm in ARMS}
        intervals[scope] = [
            PARENT["paired_bootstrap"](
                sub, before, after, s["parent_policy"]["seed"], s["parent_policy"]["bootstrap_iterations"],
            ) for before, after in PAIRS
        ]
        support[scope] = {
            arm: {
                "positive_relations_with_nonzero_score": int(group.positive_genes_with_nonzero_score.sum()),
                "diseases_with_nonzero_positive": int(group.positive_genes_with_nonzero_score.gt(0).sum()),
            } for arm, group in sub.groupby("arm", sort=True)
        }
    result = {
        "absolute_metrics": absolute, "per_fold": folds, "paired_uncertainty": intervals,
        "positive_evidence_support": support, "verification": verified, "policy": policy(s),
        "candidate_counts": {k: len(v) for k, v in scopes.items()},
        "label_fingerprint": source_fingerprint(label_path),
        "label_identity_counts": labels.identity_decision.value_counts().to_dict(),
        "reference_relation_definition": "unique_disease_canonical_gene; unresolved_kept_in_denominator",
    }
    frames = {
        "evaluation_label_identity_audit": labels, "per_disease_metrics": metrics,
        "positive_ranks": pd.DataFrame(positives), "per_fold_metrics": pd.DataFrame(folds),
        "uncovered_positives": pd.DataFrame(
            uncovered, columns=["fold", "disease_id", "scope", "gene_id", "reason"],
        ),
    }
    return result, frames


def report(root: Path, s: dict[str, Any], run_id: str, logger: logging.Logger) -> None:
    """Write absolute results without promoting the expanded model by default."""
    data, output = folders(root, run_id)
    if (output / "comparison.json").exists():
        raise FileExistsError("Report exists")
    verified = verify(root, s, run_id, logger)
    contract = assert_contract(root, s, run_id)
    paths = {k: safe(root, p) for k, p in contract["logical_inputs"].items()}
    result, frames = evaluate(root, s, run_id, paths, verified, logger)
    for name, frame in frames.items():
        if (output / f"{name}.parquet").exists():
            raise FileExistsError("Partial report exists; preserve and use a new run ID")
        frame.to_parquet(output / f"{name}.parquet", index=False)
    write(output / "comparison.json", result)
    assert_contract(root, s, run_id)
    write(output / "manifest.json", {"status": "complete", "artifacts": MGI._files(root, data, output)})
    logger.info("mgi_ranking_report_complete output=%s", output)
