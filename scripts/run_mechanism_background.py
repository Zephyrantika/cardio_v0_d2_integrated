"""Case-input audit and immutable expanded mechanism graphs; no answer labels."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import pronto
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from scipy.sparse import load_npz

from cardio_mechanism_system.graph import FoldGraph, matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, load_settings, write_json
from cardio_mechanism_system.mechanism import learn_mechanism, module_stability
from cardio_mechanism_system.pipeline import run_system
from cardio_mechanism_system.query import normalize_query, seed_vector
from cardio_mechanism_system.ranking import load_frozen_hiphive, rank_scores
from phenotype_network_v0.data.background_expansion import (
    build_background_edges, build_disease_embargo, source_fingerprint,
)
from phenotype_network_v0.data.background_scope import edge_coverage, verify_edge_sources
from phenotype_network_v0.data.fold_builder import assign_mondo_family_anchors
from phenotype_network_v0.data.mechanism_background import (
    ARMS, audit_case_input, check_recorded_files, filter_graph_table,
    mouse_support_table, restrict_sources, safe_path,
)
from phenotype_network_v0.graph.graph_builder import build_heterogeneous_graph, write_graph_outputs
from phenotype_network_v0.models.rwr import run_rwr

ROOT = Path(__file__).resolve().parents[1]
CODE = (
    "scripts/run_mechanism_background.py",
    "src/phenotype_network_v0/data/mechanism_background.py",
    "src/phenotype_network_v0/data/background_expansion.py",
    "src/phenotype_network_v0/data/background_scope.py",
    "src/phenotype_network_v0/data/fold_builder.py",
    "src/phenotype_network_v0/graph/graph_builder.py",
    "src/phenotype_network_v0/models/rwr.py",
    "src/phenotype_network_v0/models/evidence_channels.py",
)
VIEWS = (
    "external_gene_symbol_mapping.parquet", "go_gene_annotations.parquet",
    "go_terms.parquet", "immunometabolic_pathway_registry.parquet",
)


def read_json(path: Path) -> dict[str, Any]:
    """Read frozen metadata without opening prediction answers."""
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprints(root: Path, paths: list[Path]) -> dict[str, Any]:
    """Use portable root-relative paths for all new contracts."""
    return {p.relative_to(root).as_posix(): source_fingerprint(p) for p in paths}


def assert_table(path: Path, expected: pd.DataFrame) -> None:
    """Compare exact Parquet values, including lists normalized by Arrow."""
    if not pq.read_table(path).equals(pa.Table.from_pandas(expected, preserve_index=False)):
        raise ValueError(f"Table differs from full recomputation: {path}")


def code_fingerprints() -> dict[str, Any]:
    """Freeze all reused mechanism algorithms without editing historical code."""
    return fingerprints(ROOT, [ROOT / n for n in CODE] + sorted(
        (ROOT / "src/cardio_mechanism_system").glob("*.py"),
    ))


def folders(root: Path, run_id: str) -> tuple[Path, Path, Path]:
    """Reject traversal and protect all historical/raw trees from overwrites."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id) or run_id in {".", ".."}:
        raise ValueError("Unsafe run ID")
    return tuple(safe_path(root, f"{prefix}/mechanism_background/{run_id}") for prefix in (
        "data/processed", "data/graphs", "outputs",
    ))


def parent(
    root: Path, kind: str, run_id: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Check frozen parent completion and original code, without reading metrics."""
    folders(root, run_id)  # Validate the parent ID too.
    folder = root / "outputs" / kind / run_id
    contract, manifest = read_json(folder / "contract.json"), read_json(folder / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError(f"Incomplete parent: {kind}/{run_id}")
    check_recorded_files(ROOT, contract["code"])
    extra = {}
    for name in ("preparation", "summary"):
        if (folder / f"{name}.json").exists():
            extra[name] = read_json(folder / f"{name}.json")
    if kind in {"reactome_snapshot", "mgi_evidence"} and not extra["summary"].get("gate_passed"):
        raise ValueError(f"Failed source-quality gate: {kind}")
    return contract, manifest, extra


def source_paths(root: Path, s: dict[str, Any]) -> dict[str, Path]:
    """Whitelist prediction-only inputs and check their *parent-recorded* hashes."""
    fold = s["fold"]
    scope, scope_manifest, scope_extra = parent(root, "background_scope", s["scope_run"])
    channels, _, channels_extra = parent(root, "evidence_channels", s["channels_run"])
    _, reactome_manifest, _ = parent(root, "reactome_snapshot", s["reactome_run"])
    _, mouse_manifest, _ = parent(root, "mgi_evidence", s["mgi_run"])
    if (
        channels["policy"]["scope_run"] != s["scope_run"]
        or channels["policy"]["reactome_run"] != s["reactome_run"]
        or channels["policy"]["catalogue_run"] != s["catalogue_run"]
        or channels_extra["preparation"]["labels_read"] is not False
        or s["clip_quantile"] != scope["policy"]["clip_quantile"]
    ):
        raise ValueError("Inconsistent parent lineage or source policy")
    paths: dict[str, Path] = {}

    def add(key: str, relative: str, expected: dict[str, Any] | None = None) -> None:
        path = safe_path(root, relative)
        if expected is not None and source_fingerprint(path) != expected:
            raise ValueError(f"Frozen input changed: {key}")
        paths[key] = path

    for key, relative in {
        "candidates": f"data/folds/fold_{fold}/candidate_gene_universe.parquet",
        "hpo_nodes": "data/processed/hpo_nodes.parquet",
        "hpo_edges": "data/processed/hpo_edges.parquet",
        "assignments": "data/folds/disease_fold_assignments.parquet",
        **{f"fold_{fold}_{n}": f"data/folds/fold_{fold}/{n}_diseases.txt" for n in ("train", "val", "test")},
        f"fold_{fold}_ic": f"data/processed/background_expansion/fold_{fold}/train_hpo_ic.parquet",
        f"fold_{fold}_blocked": f"data/processed/background_expansion/fold_{fold}/embargo.parquet",
    }.items():
        add(key, relative, scope["inputs"][key])
    scope_dir = f"data/processed/background_scope/{s['scope_run']}"
    for key, filename in (("phenotypes", "phenotype_sources"), ("allowed", "allowed_diseases")):
        relative = f"fold_{fold}/all_disease/{filename}.parquet"
        add(key, f"{scope_dir}/{relative}", scope_extra["preparation"]["artifacts"][relative])
    for key, tail in (
        ("genes", f"fold_{fold}/gene_sources.parquet"), ("string", "string_edges.parquet"),
    ):
        relative = f"data/processed/evidence_channels/{s['channels_run']}/{tail}"
        add(key, relative, channels_extra["preparation"]["artifacts"][relative])
    for arm, prefix in (("legacy", "legacy_recleaned_"), ("complete", "")):
        for name in ("gene_pathway", "pathways", "hierarchy"):
            relative = f"data/processed/reactome_snapshot/{s['reactome_run']}/{prefix}{name}.parquet"
            add(f"{arm}_{name}", relative, reactome_manifest["artifacts"][relative])
    relative = f"data/processed/mgi_evidence/{s['mgi_run']}/union_mp_gene_edges.parquet"
    add("mouse", relative, mouse_manifest["artifacts"][relative])
    relative = f"data/processed/cross_species_evidence/{s['catalogue_run']}/fold_{fold}/hpo_mp_matches.parquet"
    add("matches", relative, channels["inputs"][relative])
    case_dir = f"outputs/cases/coronary_case_packets/{s['case_run']}"
    add("case_manifest", f"{case_dir}/manifest.json")
    case = read_json(paths["case_manifest"])
    for key, relative in (
        ("query", f"{case_dir}/minimal_query.yaml"),
        ("case_hpo", f"data/processed/coronary_case_packets/{s['case_run']}/phenotypes.parquet"),
    ):
        if file_hash(safe_path(root, relative)) != case["output_sha256"][relative]:
            raise ValueError(f"Frozen case changed: {key}")
        add(key, relative)
    # The already frozen packet records this raw ontology hash. Never rewrite it.
    recorded_mondo = [value for name, value in case["input_sha256"].items()
                      if Path(name.replace("\\", "/")).name == Path(s["mondo"]).name]
    add("mondo", s["mondo"])
    if recorded_mondo != [file_hash(paths["mondo"])]:
        raise ValueError("Case ontology snapshot changed")
    for filename in ("manifest.json", "scores.parquet"):
        add(f"hiphive_{filename}", f"{s['hiphive_store']}/{filename}")
    add("reference_manifest", f"{s['reference_report']}/manifest.json")
    reference = read_json(paths["reference_manifest"])
    for name in ("primary_ranking.parquet",):
        relative = f"{s['reference_report']}/{name}"
        if file_hash(safe_path(root, relative)) != reference["output_sha256"][name]:
            raise ValueError("Historical primary ranking changed")
        add("reference_ranking", relative)
    # Optional display/annotation files are post-freeze context, never new evidence.
    for name in VIEWS:
        path = root / "data/processed" / name
        if path.exists():
            add(f"view_{name}", path.relative_to(root).as_posix())
    for kind, setting in (
        ("background_scope", "scope_run"), ("evidence_channels", "channels_run"),
        ("reactome_snapshot", "reactome_run"), ("mgi_evidence", "mgi_run"),
    ):
        folder = root / "outputs" / kind / s[setting]
        for name in ("contract", "manifest", "preparation", "summary"):
            path = folder / f"{name}.json"
            if path.exists():
                add(f"{kind}_{name}", path.relative_to(root).as_posix())
    return paths


def system_config(root: Path, s: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    """Reuse existing full stability/settings; explicitly prohibit evidence/label reads."""
    config = load_settings(safe_path(root, s["system_config"]), data_root=root)
    config["seed"] = s["seed"]
    if config["ranking"]["engine"] != "hiphive" or config["modules"]["feedback_strength"] != 0:
        raise ValueError("This adapter requires unchanged HiPhive with zero ranking feedback")
    config["evidence"]["gwas_disease_map"] = None
    config["evidence"]["independent_table"] = None
    config["resolved_paths"]["hiphive_store"] = paths["hiphive_manifest.json"].parent
    return config


def build_inputs(
    root: Path, s: dict[str, Any], paths: dict[str, Path], config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Any]]:
    """Rebuild every projected edge, case guard, source audit, and matched graph."""
    fold = s["fold"]
    payload = yaml.safe_load(paths["query"].read_text(encoding="utf-8"))
    case_audit, case_qc = audit_case_input(
        payload, pd.read_parquet(paths["case_hpo"]), read_json(paths["case_manifest"]),
    )
    if payload["fold"] != fold:
        raise ValueError("Configured fold differs from frozen query")
    candidates = pd.read_parquet(paths["candidates"])
    ids = set(candidates.gene_id.astype(str))
    if len(ids) != len(candidates) or not all(re.fullmatch(r"[1-9][0-9]*", g) for g in ids):
        raise ValueError("Invalid fixed candidate denominator")
    split_lines = [paths[f"fold_{fold}_{n}"].read_text(encoding="utf-8").splitlines()
                   for n in ("train", "val", "test")]
    if any(len(lines) != len(set(lines)) or any(not line.strip() for line in lines) for lines in split_lines):
        raise ValueError("Duplicate or empty split identifiers")
    splits = [set(lines) for lines in split_lines]
    train, validation, test = splits
    if train & validation or train & test or validation & test or payload["disease_id"] in train:
        raise ValueError("Query/split isolation failed")
    assignments = pd.read_parquet(paths["assignments"])
    if assignments.disease_id.duplicated().any() or set(assignments.disease_id) != train | validation | test:
        raise ValueError("Invalid assignment coverage")
    families = [set(assignments.loc[assignments.disease_id.isin(part), "disease_family_id"]) for part in splits]
    if any(families[i] & families[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Family split isolation failed")
    ontology = pronto.Ontology(paths["mondo"], import_depth=0, encoding="utf-8")
    anchors = assign_mondo_family_anchors({payload["disease_id"]}, ontology)
    case_blocked = build_disease_embargo({payload["disease_id"]}, anchors, ontology)
    fold_blocked = pd.read_parquet(paths[f"fold_{fold}_blocked"])
    blocked = set(fold_blocked.disease_id) | set(case_blocked.disease_id)
    if not (validation | test) <= blocked:
        raise ValueError("Missing held-out disease embargo")
    if (train - set(fold_blocked.disease_id)) & set(case_blocked.disease_id):
        raise ValueError("Case guard changes IC training population; rebuild IC before using this adapter")
    allowed = set(pd.read_parquet(paths["allowed"]).disease_id)
    if allowed & set(fold_blocked.disease_id):
        raise ValueError("Frozen fold embargo violated by allowed sources")
    effective = allowed - blocked
    hpo = pd.read_parquet(paths["hpo_nodes"])
    hpo_ids = set(hpo.hpo_id)
    ic = pd.read_parquet(paths[f"fold_{fold}_ic"])
    p, g = pd.read_parquet(paths["phenotypes"]), pd.read_parquet(paths["genes"])
    tables = {
        "case_input_audit": case_audit, "case_family_anchors": anchors,
        "case_embargo": case_blocked, "fold_embargo": fold_blocked,
    }
    results, summaries = {}, {}
    for arm in ARMS:
        selected_p, selected_g, audit, source_qc = restrict_sources(
            p, g, allowed, blocked, hpo_ids, cohort=train if arm == "cohort_legacy" else None,
        )
        scope = effective & train if arm == "cohort_legacy" else effective
        edges, outside, edge_qc = build_background_edges(
            selected_p, selected_g, scope, ic, ids, clip_quantile=s["clip_quantile"],
        )
        verify_edge_sources(edges, scope, blocked, ids)
        prefix = "complete" if arm == "expanded_complete" else "legacy"
        pathways = pd.read_parquet(paths[f"{prefix}_pathways"])
        pathway_ids = set(pathways.loc[pathways.included_in_primary_graph, "pathway_id"])
        graph_tables, graph_audits, graph_counts = {}, [], {}
        for name, source, keys, universes in (
            ("hpo_edges", paths["hpo_edges"], ["child_hpo_id", "parent_hpo_id"], [hpo_ids, hpo_ids]),
            ("string_edges", paths["string"], ["gene_a", "gene_b"], [ids, ids]),
            ("reactome_gene_pathway", paths[f"{prefix}_gene_pathway"],
             ["gene_id", "pathway_id"], [ids, pathway_ids]),
            ("pathway_hierarchy", paths[f"{prefix}_hierarchy"],
             ["parent_pathway_id", "child_pathway_id"], [pathway_ids, pathway_ids]),
        ):
            clean, removed, counts = filter_graph_table(pd.read_parquet(source), name, keys, universes)
            graph_tables[name] = clean
            # A compact standard audit accompanies full per-table rejected records.
            graph_audits.extend({
                "field": name, "original_id": "|".join(str(getattr(row, key)) for key in keys),
                "resolved_id": "", "reason": row.reason,
            } for row in removed.itertuples(index=False))
            tables[f"{arm}/{name}_audit"] = removed
            graph_counts[name] = counts
        result = build_heterogeneous_graph(
            hpo_nodes=hpo, candidates=candidates, hpo_gene_edges=edges,
            pathways=pathways, relation_budget=config["relation_budget"], **graph_tables,
        )
        manifest = {
            "fold": fold, "graph_sources": ["HPO", "STRING", "Reactome"],
            "graph_mode": "case_family_isolated_expanded_human_background",
            "background_arm": arm, "candidate_count": len(candidates),
            "train_diseases": len(scope), "validation_diseases": len(validation), "test_diseases": len(test),
            "background_diseases": sorted(scope), "query_disease": payload["disease_id"],
            "case_family_anchor": anchors.disease_family_id.iloc[0],
            "case_embargo_diseases": len(case_blocked), "case_embargo_removed_allowed": len(allowed & blocked),
            "leakage_checks_passed": True, "external_evidence_used_in_graph": False,
            "mouse_evidence_used_in_graph": False, "transition_sha256": result.qc["transition_sha256"],
            "transformation_counts": graph_counts, "source_counts": source_qc, "projection": edge_qc,
            "pathway_size_policy": "frozen_parent_all_human_5_to_500_not_retuned_for_candidate_subset",
            "input_sha256": {key: file_hash(value) for key, value in paths.items()},
        }
        graph = FoldGraph(
            result.node_map, result.relations, ic, frozenset(scope), frozenset(validation), frozenset(test),
            manifest, pd.DataFrame(graph_audits, columns=["field", "original_id", "resolved_id", "reason"]),
            result.qc,
        )
        query, _, _ = normalize_query(payload, hpo, graph.node_map)
        candidates_order = tuple(graph.node_map.loc[graph.node_map.node_type.eq("gene"), "node_id"])
        ranking, _, _ = load_frozen_hiphive(paths["hiphive_manifest.json"].parent, query, candidates_order, expected_params="")
        pd.testing.assert_frame_equal(ranking, pd.read_parquet(paths["reference_ranking"]), check_exact=True)
        tables.update({
            f"{arm}/phenotype_gene_edges": edges, f"{arm}/source_audit": audit,
            f"{arm}/outside_candidate_gene_sources": outside,
            f"{arm}/phenotype_sources": selected_p, f"{arm}/gene_sources": selected_g,
            f"{arm}/hpo_nodes": hpo, f"{arm}/reactome_pathways": pathways,
            f"{arm}/reactome_gene_pathway": graph_tables["reactome_gene_pathway"],
            f"{arm}/train_hpo_ic": ic,
        })
        summaries[arm] = {
            **edge_coverage(edges, list(query.hpo_ids)), "graph_nodes": len(graph.node_map),
            "graph_pathways": int(graph.node_map.node_type.eq("pathway").sum()),
            "gene_pathway_edges": result.relations["gene_pathway"].nnz,
            "transition_sha256": manifest["transition_sha256"], "primary_ranking_unchanged": True,
            "sources": source_qc, "projection": edge_qc, "graph_transformations": graph_counts,
        }
        results[arm] = (result, graph)
    mouse, mouse_audit, mouse_qc = filter_graph_table(
        pd.read_parquet(paths["mouse"]), "mouse_sidecar", ["mp_id", "gene_id"],
        [set(pd.read_parquet(paths["mouse"]).mp_id), ids],
    )
    matches = pd.read_parquet(paths["matches"])
    query, _, _ = normalize_query(payload, hpo, results["expanded_complete"][1].node_map)
    seed = seed_vector(query, results["expanded_complete"][1].node_map, ic)
    index = results["expanded_complete"][1].node_map.set_index("node_id").node_index
    weights = seed[index.loc[list(query.hpo_ids)].to_numpy(dtype=int)]
    tables["mouse_support"] = mouse_support_table(matches, mouse, query.hpo_ids, weights, candidates_order)
    tables["mouse_edge_audit"] = mouse_audit
    tables["mouse_edges"] = mouse
    tables["query_hpo_mp_matches"] = matches.loc[matches.hpo_id.isin(query.hpo_ids)].reset_index(drop=True)
    return results, tables, {
        "case": case_qc, "case_family_embargo_count": len(case_blocked),
        "case_family_removed_allowed_diseases": len(allowed & set(case_blocked.disease_id)),
        "arms": summaries, "mouse": mouse_qc,
        "mouse_supported_candidates": int(tables["mouse_support"].mouse_semantic_support.gt(0).sum()),
        "query_mouse_match_rows": len(tables["query_hpo_mp_matches"]),
        "evaluation_labels_read": False, "external_validation_read": False,
        "independent_validation_available": False, "primary_ranking_modified": False,
    }


def prepare(root: Path, s: dict[str, Any], config_path: Path, run_id: str) -> None:
    """Create a new contract before computing case results; never overwrite a run."""
    data, graphs, output = folders(root, run_id)
    if any(path.exists() for path in (data, graphs, output)):
        raise FileExistsError("Run exists; choose a new run ID")
    paths = source_paths(root, s)
    paths["adapter_config"] = config_path
    paths["system_config"] = safe_path(root, s["system_config"])
    config = system_config(root, s, paths)
    output.mkdir(parents=True)
    write_json(output / "contract.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "policy": s,
        "inputs": fingerprints(root, list(paths.values())),
        "logical_inputs": {k: v.relative_to(root).as_posix() for k, v in paths.items()},
        "code": code_fingerprints(),
    })
    write_json(output / "manifest.json", {"status": "preparing"})
    results, tables, summary = build_inputs(root, s, paths, config)
    for name, table in tables.items():
        destination = data / f"{name}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(destination, index=False)
    for arm, (result, graph) in results.items():
        write_graph_outputs(result, graphs / arm)
        write_json(graphs / arm / "input_manifest.json", graph.manifest)
        for key in VIEWS:
            if f"view_{key}" in paths:
                # Explicitly enumerated context only; labels/GWAS never enter this view.
                (data / arm / key).write_bytes(paths[f"view_{key}"].read_bytes())
    write_json(output / "preparation.json", {
        "summary": summary, "artifacts": fingerprints(root, [
            p for folder in (data, graphs) for p in sorted(folder.rglob("*")) if p.is_file()
        ]),
    })
    write_json(output / "manifest.json", {"status": "prepared"})
    configure_logger().info("stage=prepared run=%s summary=%s", run_id, summary)


def checked_run(
    root: Path, s: dict[str, Any], run_id: str,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Reject config/code/input/artifact drift on resume or verification."""
    _, _, output = folders(root, run_id)
    contract = read_json(output / "contract.json")
    if contract["policy"] != s or contract["code"] != code_fingerprints():
        raise ValueError("Adapter code or policy changed after freezing")
    check_recorded_files(root, contract["inputs"])
    check_recorded_files(root, read_json(output / "preparation.json")["artifacts"])
    return {k: safe_path(root, v) for k, v in contract["logical_inputs"].items()}, contract


def configured_arm(
    root: Path, s: dict[str, Any], paths: dict[str, Path], run_id: str, arm: str,
) -> dict[str, Any]:
    """Give the existing system a safe, label-free per-arm processed view."""
    data, graphs, output = folders(root, run_id)
    config = system_config(root, s, paths)
    config["resolved_paths"].update({
        "processed": data / arm, "output_root": output / "system",
        "system_graphs": graphs / "system",
    })
    return config


def run(root: Path, s: dict[str, Any], run_id: str) -> None:
    """Run the existing complete mechanism system for all three fixed data arms."""
    _, _, output = folders(root, run_id)
    if read_json(output / "manifest.json")["status"] != "prepared":
        raise ValueError("Run requires a freshly prepared immutable experiment")
    paths, _ = checked_run(root, s, run_id)
    config = system_config(root, s, paths)
    results, _, summary = build_inputs(root, s, paths, config)
    payload = yaml.safe_load(paths["query"].read_text(encoding="utf-8"))
    write_json(output / "manifest.json", {"status": "running"})
    for arm, (_, graph) in results.items():
        folder = run_system(
            configured_arm(root, s, paths, run_id, arm), payload,
            prepared_graph=graph, evaluate=False, live_service=False, run_id=arm,
        )
        ranking = pd.read_parquet(folder / "primary_ranking.parquet")
        pd.testing.assert_frame_equal(ranking, pd.read_parquet(paths["reference_ranking"]), check_exact=True)
        modules, ranked = pd.read_parquet(folder / "modules.parquet"), pd.read_parquet(folder / "ranking.parquet")
        summary["arms"][arm].update({
            "modules": len(modules),
            "distinct_module_genes": len({g for values in modules.gene_ids for g in values}),
            "primary_top10_with_bounded_path": int(ranked.head(10).has_mechanism_path.sum()),
            "primary_top10_in_module": int(ranked.head(10).in_discovered_module.sum()),
            "effective_module_stability_runs": sorted(set(modules.effective_stability_runs.astype(int))),
            "module_stability_mean_jaccard": modules.stability_mean_jaccard.tolist(),
        })
    write_json(output / "summary.json", summary)
    lines = [
        "# Expanded mechanism background — case results", "",
        "Fixed disease-level ontology query; no patient observations, labels, or independent validation.",
        "HiPhive primary ranking is exactly unchanged for every candidate.",
        "Network modules/paths are independent analyses, not explanations of HiPhive's internal decisions.", "",
        "| Arm | HPO–gene edges | Direct query genes | Pathway nodes | Gene–pathway edges | Modules | Top-10 with bounded path |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, counts in summary["arms"].items():
        lines.append(f"| {arm} | {counts['positive_hpo_gene_edges']} | {counts['direct_query_genes']} | "
                     f"{counts['graph_pathways']} | {counts['gene_pathway_edges']} | {counts['modules']} | "
                     f"{counts['primary_top10_with_bounded_path']}/10 |")
    lines.extend([
        "", "Mouse evidence is a separate exploratory sidecar, not a direct human HPO relation or independent validation.",
        "One active HPO means HPO-dropout is ineffective; report only effective perturbations.",
        "Bounded path coverage is not exhaustive reachability, accuracy, or biological causality.",
        "New ClinGen/Orphadata/G2P audits are not automatically harmonized into this background.",
        "The historical saved case is descriptive only: its IC/embargo/cleanup differ from these matched arms.", "",
    ])
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    data, graphs, _ = folders(root, run_id)
    write_json(output / "manifest.json", {
        "status": "complete", "artifacts": fingerprints(root, [
            p for folder in (data, graphs, output) for p in sorted(folder.rglob("*"))
            if p.is_file() and p != output / "manifest.json" and p.name != "verification.json"
        ]),
    })


def verify(root: Path, s: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Recompute sources, matrices, primary/RWR/mechanism scores and stability."""
    data, graphs, output = folders(root, run_id)
    paths, _ = checked_run(root, s, run_id)
    manifest = read_json(output / "manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Cannot verify an incomplete system run")
    check_recorded_files(root, manifest["artifacts"])
    results, tables, _ = build_inputs(root, s, paths, system_config(root, s, paths))
    for name, expected in tables.items():
        assert_table(data / f"{name}.parquet", expected)
    payload = yaml.safe_load(paths["query"].read_text(encoding="utf-8"))
    for arm, (rebuilt, graph) in results.items():
        config = configured_arm(root, s, paths, run_id, arm)
        folder = output / "system" / arm / payload["query_id"]
        for graph_dir in (graphs / arm, graphs / "system" / arm / payload["query_id"]):
            pd.testing.assert_frame_equal(pd.read_parquet(graph_dir / "node_map.parquet"), graph.node_map)
            for name, matrix in graph.relations.items():
                if matrix_hash(load_npz(graph_dir / f"A_{name}.npz")) != matrix_hash(matrix):
                    raise ValueError(f"Recomputed relation differs: {arm}/{name}")
            if matrix_hash(load_npz(graph_dir / "transition_matrix.npz")) != matrix_hash(rebuilt.transition):
                raise ValueError(f"Recomputed transition differs: {arm}")
        query, _, _ = normalize_query(payload, pd.read_parquet(paths["hpo_nodes"]), graph.node_map)
        seeds = seed_vector(query, graph.node_map, graph.hpo_ic)
        gene_nodes = graph.node_map.loc[graph.node_map.node_type.eq("gene")]
        candidates = tuple(gene_nodes.node_id)
        indices = gene_nodes.node_index.to_numpy(dtype=int)
        primary, _, _ = load_frozen_hiphive(paths["hiphive_manifest.json"].parent, query, candidates, expected_params="")
        pd.testing.assert_frame_equal(pd.read_parquet(folder / "primary_ranking.parquet"), primary, check_exact=True)
        baseline = run_rwr(rebuilt.transition, seeds, **{
            "alpha": float(config["propagation"]["alpha"]),
            "tolerance": float(config["propagation"]["tolerance"]),
            "max_iterations": int(config["propagation"]["max_iterations"]),
        })
        if not baseline.converged:
            raise ValueError("Recomputed RWR did not converge")
        pd.testing.assert_frame_equal(
            pd.read_parquet(folder / "rwr_ranking.parquet"),
            rank_scores(candidates, baseline.scores[indices, 0]), check_exact=True,
        )
        mechanism = learn_mechanism(graph.relations, graph.node_map, seeds, config, seed=s["seed"])
        modules, stability = module_stability(
            mechanism, graph.relations, graph.node_map, seeds, config, seed=s["seed"],
        )
        for filename, expected in (
            ("mechanism_ranking", rank_scores(candidates, mechanism.scores[indices])),
            ("modules", modules), ("stability_runs", stability),
        ):
            assert_table(folder / f"{filename}.parquet", expected)
        provenance = read_json(folder / "manifest.json")
        if provenance["known_labels_read_after_prediction_freeze"] or provenance["evaluation_labels_sha256"]:
            raise ValueError("Unexpected answer-label read")
    return {
        "status": "verified", "artifacts_checked": len(manifest["artifacts"]),
        "recomputed_arms": list(ARMS), "primary_ranking_exactly_unchanged": True,
        "recomputed_sources_matrices_scores_modules_stability": True,
        "labels_read": False, "external_validation_read": False,
    }


def main() -> None:
    """Run or verify this bounded case upgrade on Windows or a migrated server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mechanism_background.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("prepare", "run", "verify", "all"), default="all")
    args = parser.parse_args()
    config_path = args.config.resolve()
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (args.data_root or config_path.parent / settings["project_root"]).resolve()
    logger = configure_logger()
    if args.stage in {"prepare", "all"}:
        prepare(root, settings, config_path, args.run_id)
    if args.stage in {"run", "all"}:
        run(root, settings, args.run_id)
    if args.stage in {"verify", "all"}:
        result = verify(root, settings, args.run_id)
        write_json(folders(root, args.run_id)[2] / "verification.json", result)
        logger.info("stage=verified result=%s", result)


if __name__ == "__main__":
    main()
