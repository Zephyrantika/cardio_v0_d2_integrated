"""Freeze IMPC evidence and compare mouse-augmented RWR with strict expanded RWR."""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import load_npz

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.mouse_phenotypes import (
    ORTHOLOG_COLUMNS,
    build_mouse_evidence,
    read_source_table,
)
from phenotype_network_v0.evaluation.ranking_metrics import evaluate_positive_ranks
from phenotype_network_v0.graph.graph_builder import (
    RELATION_BUDGET_KEYS,
    GraphResult,
    _sparse_hash,
    write_graph_outputs,
)
from phenotype_network_v0.graph.mouse_evidence import add_mouse_evidence
from phenotype_network_v0.logging_utils import configure_logging
from phenotype_network_v0.models.rwr import build_seed_matrix, rank_rwr_query, run_rwr, rwr_config_hash

METRICS = ("mrr", "hit_at_10", "hit_at_20", "recall_at_10", "recall_at_20", "recall_at_500")
ARMS = ("strict_expanded", "mouse_augmented")


def _write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _roots(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    settings = config["mouse_phenotype_expansion"]
    return tuple(Path(settings[key]) for key in ("data_dir", "graphs_dir", "outputs_dir"))


def _check_destinations(config: dict[str, Any]) -> None:
    """Reject output roots that overlap raw data, baseline artifacts, or one another."""
    destinations = [path.resolve() for path in _roots(config)]
    protected = [Path(config["paths"][key]).resolve() for key in
                 ("raw", "interim", "processed", "graphs", "outputs", "folds")]
    baseline = [Path(config["background_expansion"][key]).resolve() for key in
                ("data_dir", "graphs_dir", "outputs_dir")]
    for i, path in enumerate(destinations):
        if any(path == root or root.is_relative_to(path) for root in protected):
            raise ValueError(f"Unsafe output destination: {path}")
        if path.is_relative_to(protected[0]) or path.is_relative_to(protected[-1]):
            raise ValueError("Experiment output cannot be inside raw or folds")
        if any(path.is_relative_to(root) or root.is_relative_to(path) for root in baseline):
            raise ValueError("Experiment destination overlaps baseline expansion")
        if any(path.is_relative_to(other) or other.is_relative_to(path)
               for other in destinations[i + 1:]):
            raise ValueError("Experiment destinations overlap")
    raw = Path(config["mouse_phenotype_expansion"]["raw_dir"]).resolve()
    if raw == protected[0] or not raw.is_relative_to(protected[0]):
        raise ValueError("Mouse download root must be a new subdirectory under data/raw")


def download_sources(config: dict[str, Any], *, logger: Any) -> None:
    """Download three small public files once; never replace an existing raw file."""
    settings = config["mouse_phenotype_expansion"]
    raw = Path(settings["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "download_manifest.json"
    if manifest_path.exists():
        manifest = _json(manifest_path)
        for name, spec in settings["sources"].items():
            actual = source_fingerprint(raw / spec["filename"])
            saved = manifest["sources"][name]
            if actual != saved["fingerprint"] or saved["url"] != spec["url"]:
                raise ValueError(f"Frozen source changed: {name}")
            if spec.get("sha256") and actual["sha256"] != spec["sha256"]:
                raise ValueError(f"Source differs from configured checksum: {name}")
        logger.info("Verified frozen raw source hashes; no downloads needed")
        return
    metadata = {}
    for name, spec in settings["sources"].items():
        filename = spec["filename"]
        if Path(filename).name != filename:
            raise ValueError("Source filename must not contain directories")
        path = raw / filename
        headers: dict[str, Any] = {}
        if path.exists():
            if not spec.get("sha256") or source_fingerprint(path)["sha256"] != spec["sha256"]:
                raise FileExistsError(f"Unmanifested raw file; refusing to overwrite or trust: {path}")
        else:
            logger.info("Downloading source=%s url=%s", name, spec["url"])
            temporary = path.with_suffix(path.suffix + ".part")
            request = urllib.request.Request(spec["url"], headers={"User-Agent": "phenotype-network-v0/0.1"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response, temporary.open("xb") as output:
                    headers = {key: response.headers.get(key) for key in
                               ("Last-Modified", "ETag", "Content-Length")}
                    size = 0
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        size += len(chunk)
                        if size > 32 * 1024 * 1024:
                            raise ValueError("Unexpectedly large source (>32 MiB); stopping")
                        output.write(chunk)
                fingerprint = source_fingerprint(temporary)
                if spec.get("sha256") and fingerprint["sha256"] != spec["sha256"]:
                    raise ValueError(f"Upstream changed: {name}; obtain the frozen snapshot")
                if path.exists():
                    raise FileExistsError(f"Raw destination appeared during download: {path}")
                temporary.rename(path)
            except Exception:
                if temporary.exists():
                    temporary.unlink()
                raise
        metadata[name] = {
            **spec, "fingerprint": source_fingerprint(path), "response_headers": headers,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        logger.info("Frozen source=%s bytes=%d sha256=%s", name,
                    metadata[name]["fingerprint"]["bytes"], metadata[name]["fingerprint"]["sha256"])
    # Exclusive creation: the raw manifest is immutable too.
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump({"sources": metadata}, stream, indent=2, sort_keys=True)


def _preparation_identity(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["mouse_phenotype_expansion"]
    processed, folds = (Path(config["paths"][key]) for key in ("processed", "folds"))
    raw = Path(settings["raw_dir"])
    source_files = {
        name: source_fingerprint(raw / spec["filename"])
        for name, spec in settings["sources"].items()
    }
    acquisition = _json(raw / "download_manifest.json")
    for name, spec in settings["sources"].items():
        if (source_files[name] != acquisition["sources"][name]["fingerprint"]
                or acquisition["sources"][name]["url"] != spec["url"]
                or (spec.get("sha256") and source_files[name]["sha256"] != spec["sha256"])):
            raise ValueError(f"Raw source differs from frozen acquisition: {name}")
    identity = {
        "source_files": source_files,
        "inputs": {name: source_fingerprint(path) for name, path in {
            "candidates": folds / "candidate_gene_universe.parquet",
            "hpo_nodes": processed / "hpo_nodes.parquet",
            "obsolete_hpo_mapping": Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet",
        }.items()},
        "maximum_p_value": float(settings["maximum_p_value"]),
        "minimum_mapping_confidence": float(settings["minimum_mapping_confidence"]),
        "mouse_fraction": float(settings["mouse_fraction"]),
        "policy_version": "impc_experimental_exact_one_to_one_v1",
    }
    if settings.get("data_repair", False):
        identity.update({
            "policy_version": "impc_data_repair_v1",
            "repair_trailing_optional": bool(settings.get("repair_trailing_optional", False)),
            "supplied_policy": settings.get("supplied_policy", "exclude"),
            "implementation": {
                "preparation_script": source_fingerprint(Path(__file__)),
                "cleaning_module": source_fingerprint(
                    Path(__file__).resolve().parents[1] /
                    "src/phenotype_network_v0/data/mouse_phenotypes.py"
                ),
            },
        })
        if identity["supplied_policy"] != "exclude":
            spec = settings["sources"]["assertions"]
            if (spec["filename"] != "genotype-phenotype-assertions-IMPC.release-24.0.csv.gz"
                    or spec["sha256"] !=
                    "c2deebc2eb56afee09f0801ce384c5375ed77728472224f5cb372dcf2742134c"):
                raise ValueError("Supplied policy is approved only for the frozen IMPC 24.0 assertion export")
    elif settings.get("repair_trailing_optional", False) or settings.get("supplied_policy", "exclude") != "exclude":
        raise ValueError("Data repair options require an explicit new data_repair experiment")
    return identity


def prepare(config: dict[str, Any], *, logger: Any) -> None:
    """Build label-independent mouse edges and full source audits."""
    data, _, outputs = _roots(config)
    identity = _preparation_identity(config)
    manifest_path = data / "manifest.json"
    if manifest_path.exists():
        saved = _json(manifest_path)
        if saved["identity"] != identity:
            raise ValueError("Prepared mouse data is stale; choose fresh experiment directories")
        for filename, expected in saved["artifacts"].items():
            if source_fingerprint(data / filename) != expected:
                raise ValueError(f"Prepared mouse artifact changed: {filename}")
        logger.info("Verified prepared mouse evidence; skipping preparation")
        return
    if data.exists() and any(data.iterdir()):
        raise FileExistsError("Partial preparation exists; select a new data_dir to avoid overwriting")
    raw = Path(config["mouse_phenotype_expansion"]["raw_dir"])
    settings = config["mouse_phenotype_expansion"]
    frames, malformed, repairs, parsed_counts = {}, [], [], {}
    for name, spec in settings["sources"].items():
        table, audit, count = read_source_table(
            raw / spec["filename"], source=name,
            columns=ORTHOLOG_COLUMNS if name == "orthologs" else None,
            repair_trailing_optional=(
                name == "alignments" and identity.get("repair_trailing_optional", False)
            ),
        )
        frames[name], parsed_counts[name] = table, count
        repairs.append(audit.loc[audit.action.eq("repaired")].copy())
        malformed.append(audit.loc[~audit.action.eq("repaired")].copy())
    result = build_mouse_evidence(
        frames["assertions"], frames["orthologs"], frames["alignments"],
        set(pd.read_parquet(Path(config["paths"]["processed"]) / "hpo_nodes.parquet").hpo_id),
        pd.read_parquet(Path(config["paths"]["interim"]) / "obsolete_hpo_mapping.parquet"),
        set(pd.read_parquet(Path(config["paths"]["folds"]) /
                            "candidate_gene_universe.parquet").gene_id.astype(str)),
        maximum_p_value=identity["maximum_p_value"],
        minimum_mapping_confidence=identity["minimum_mapping_confidence"],
        supplied_policy=identity.get("supplied_policy", "exclude"),
    )
    data.mkdir(parents=True, exist_ok=True)
    tables = {
        "mouse_edges.parquet": result.edges, "evidence.parquet": result.evidence,
        "orthologs.parquet": result.orthologs, "alignments.parquet": result.alignments,
        "source_audit.parquet": pd.concat([result.audit, *malformed], ignore_index=True, sort=False),
    }
    if settings.get("data_repair", False):
        tables["row_repair_audit.parquet"] = pd.concat(repairs, ignore_index=True, sort=False)
    for filename, table in tables.items():
        table.to_parquet(data / filename, index=False)
    qc = result.qc
    qc["parsed_source_rows"] = parsed_counts
    qc["malformed_rows"] = {name: int(sum(a.source.eq(name).sum() for a in malformed))
                            for name in settings["sources"]}
    for name in settings["sources"]:
        counts = qc[name]
        counts["input_records"] = parsed_counts[name]
        counts["removed_records"] += qc["malformed_rows"][name]
        if counts["input_records"] != counts["output_records"] + counts["removed_records"]:
            raise ValueError(f"Source count mismatch: {name}")
    qc["impc_human_disease_model_matches_used"] = False
    qc["hiphive_overlap"] = "source overlap with official HiPhive knowledge not verified"
    qc["mapping_limitations"] = "curated theme-biased exact mappings; no MP ancestor expansion"
    if settings.get("data_repair", False):
        qc["repaired_source_rows"] = len(tables["row_repair_audit.parquet"])
        qc["repair_audit_is_not_removed_records"] = True
        supplied = frames["assertions"].loc[
            frames["assertions"].statistical_method.eq("Supplied as data")
        ].copy()
        supplied["retained"] = supplied.source_row.isin(result.evidence.source_row)
        assertion_audit = result.audit.loc[result.audit.source.eq("assertions")]
        supplied = supplied.merge(
            assertion_audit[["source_row", "reason"]], on="source_row", how="left", validate="1:1",
        )
        supplied["reason"] = supplied.reason.fillna("retained_as_upstream_assertion")
        tables["supplied_assertion_review.parquet"] = supplied
        supplied.to_parquet(data / "supplied_assertion_review.parquet", index=False)
        qc["supplied_review"] = {
            "input": len(supplied), "retained": int(supplied.retained.sum()),
            "removed": int((~supplied.retained).sum()),
            "source_documentation": settings["sources"]["assertions"]["documentation"],
            "decision": "Uniform source/provenance policy; no reference human gene labels read.",
        }
    _write_json(outputs / "preparation_qc.json", qc)
    _write_json(manifest_path, {
        "identity": identity, "qc": qc,
        "artifacts": {name: source_fingerprint(data / name) for name in tables},
        "acquisition": _json(raw / "download_manifest.json"),
    })
    logger.info("Prepared mouse edges=%d genes=%d HPO=%d accepted_assertions=%d",
                len(result.edges), result.qc["connected_candidate_genes"],
                result.qc["mapped_hpo_terms"], result.qc["assertions"]["output_records"])


def _control(
    config: dict[str, Any], fold: int,
) -> tuple[GraphResult, dict[str, Any], Path]:
    """Verify that the cached strict expanded control matches all current inputs."""
    settings = config["background_expansion"]
    folder = Path(settings["outputs_dir"]) / f"fold_{fold}" / "expanded"
    qc = _json(folder / "rwr_qc.json")
    graphs = Path(settings["graphs_dir"]) / f"fold_{fold}" / "expanded"
    graph_qc = _json(graphs / "graph_qc.json")
    if not qc["converged"] or qc["ranking_sha256"] != source_fingerprint(
        folder / "rankings.parquet"
    )["sha256"]:
        raise ValueError(f"Unverified control rankings: fold={fold}")
    processed, folds = (Path(config["paths"][key]) for key in ("processed", "folds"))
    common_paths = {
        "hpo_nodes": processed / "hpo_nodes.parquet",
        "hpo_edges": processed / "hpo_edges.parquet",
        "string": processed / "string_gene_edges_700.parquet",
        "reactome": processed / "reactome_gene_pathway.parquet",
        "pathways": processed / "reactome_pathways.parquet",
        "hierarchy": processed / "reactome_pathway_hierarchy.parquet",
        "candidates": folds / "candidate_gene_universe.parquet",
        "queries": processed / "cardiovascular_disease_phenotypes.parquet",
        "test_ids": folds / f"fold_{fold}" / "test_diseases.txt",
    }
    for name, path in common_paths.items():
        if source_fingerprint(path) != qc["common_inputs"][name]:
            raise ValueError(f"Control input changed: {name}")
    data = Path(settings["data_dir"])
    for name, path in {
        "ic": data / f"fold_{fold}" / "train_hpo_ic.parquet",
        "edges": data / f"fold_{fold}" / "expanded" / "phenotype_gene_edges.parquet",
        "source_manifest": data / "manifest.json",
    }.items():
        if source_fingerprint(path) != qc[name]:
            raise ValueError(f"Control source changed: {name}")
    historical_alpha = _json(Path(config["paths"]["outputs"]) / "rankings" /
                             f"fold_{fold}" / "rwr" / "validation_metrics.json")["selected_alpha"]
    if (qc["alpha"] != historical_alpha or qc["relation_budget"] != config["relation_budget"]
            or qc["tolerance"] != float(config["rwr"]["tolerance"])
            or qc["max_iterations"] != int(config["rwr"]["max_iterations"])):
        raise ValueError("Control propagation settings differ from requested settings")
    edges = pd.read_parquet(data / f"fold_{fold}" / "expanded" / "phenotype_gene_edges.parquet")
    contributors = {str(disease) for values in edges.contributing_disease_ids for disease in values}
    blocked = set(pd.read_parquet(data / f"fold_{fold}" / "embargo.parquet").disease_id)
    if contributors & blocked:
        raise ValueError("Embargoed human disease labels present in the control")
    relations = {name: load_npz(graphs / f"A_{name}.npz").tocsr() for name in RELATION_BUDGET_KEYS}
    transition = load_npz(graphs / "transition_matrix.npz").tocsr()
    if (_sparse_hash(transition) != graph_qc["transition_sha256"]
            or graph_qc["transition_sha256"] != qc["transition_sha256"]):
        raise ValueError("Control transition matrix changed")
    for name, matrix in relations.items():
        if _sparse_hash(matrix) != graph_qc["relation_sha256"][name]:
            raise ValueError(f"Control relation changed: {name}")
    nodes = pd.read_parquet(graphs / "node_map.parquet")
    candidates = tuple(pd.read_parquet(common_paths["candidates"]).gene_id.astype(str))
    if tuple(nodes.loc[nodes.node_type.eq("gene")].node_id.astype(str)) != candidates:
        raise ValueError("Control candidate order changed")
    if set(nodes.loc[nodes.node_type.eq("phenotype")].node_id) != set(
        pd.read_parquet(common_paths["hpo_nodes"]).hpo_id
    ):
        raise ValueError("Control HPO node universe changed")
    return GraphResult(nodes, relations, transition, graph_qc), qc, folder / "rankings.parquet"


def run_experiment(config: dict[str, Any], folds: list[int], *, logger: Any) -> None:
    """Run only the added-evidence arm; reuse the hash-verified identical control."""
    data, graphs, outputs = _roots(config)
    manifest = _json(data / "manifest.json")
    if manifest["identity"] != _preparation_identity(config):
        raise ValueError("Prepared data settings or inputs changed")
    for filename, fingerprint in manifest["artifacts"].items():
        if source_fingerprint(data / filename) != fingerprint:
            raise ValueError(f"Prepared evidence changed: {filename}")
    mouse_edges = pd.read_parquet(data / "mouse_edges.parquet")
    if mouse_edges.empty:
        raise ValueError("No usable mouse evidence; no propagation experiment is justified")
    phenotypes = pd.read_parquet(Path(config["paths"]["processed"]) /
                                 "cardiovascular_disease_phenotypes.parquet")
    candidates = tuple(pd.read_parquet(Path(config["paths"]["folds"]) /
                                       "candidate_gene_universe.parquet").gene_id.astype(str))
    for fold in folds:
        base, control_qc, control_path = _control(config, fold)
        effective = {
            "fold": fold, "alpha": control_qc["alpha"],
            "tolerance": control_qc["tolerance"], "max_iterations": control_qc["max_iterations"],
            "mouse_fraction": manifest["identity"]["mouse_fraction"],
            "source_manifest": source_fingerprint(data / "manifest.json"),
            "mouse_edges": source_fingerprint(data / "mouse_edges.parquet"),
            "control_rankings": source_fingerprint(control_path),
            "control_config_hash": control_qc["config_hash"],
            "baseline_transition_sha256": base.qc["transition_sha256"],
            "ic": control_qc["ic"], "relation_budget": config["relation_budget"],
        }
        config_hash = rwr_config_hash(effective)
        destination, graph_dir = outputs / f"fold_{fold}", graphs / f"fold_{fold}"
        path, qc_path = destination / "rankings.parquet", destination / "rwr_qc.json"
        if qc_path.exists():
            saved = _json(qc_path)
            if (saved["config_hash"] != config_hash or not saved["converged"]
                    or saved["ranking_sha256"] != source_fingerprint(path)["sha256"]):
                raise ValueError(f"Stale/incomplete experiment: {destination}")
            logger.info("Verified completed mouse fold=%d; skipping", fold)
            continue
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"Partial result: {destination}; use fresh experiment roots")
        graph = add_mouse_evidence(
            base, mouse_edges, config["relation_budget"], mouse_fraction=effective["mouse_fraction"],
        )
        if graph_dir.exists() and any(graph_dir.iterdir()):
            saved_graph = _json(graph_dir / "graph_qc.json")
            if saved_graph["transition_sha256"] != graph.qc["transition_sha256"]:
                raise ValueError("Partial graph does not match current experiment")
        else:
            write_graph_outputs(graph, graph_dir)
        test_path = Path(config["paths"]["folds"]) / f"fold_{fold}" / "test_diseases.txt"
        test = tuple(sorted(test_path.read_text(encoding="utf-8").split()))
        ic = pd.read_parquet(Path(config["background_expansion"]["data_dir"]) /
                             f"fold_{fold}" / "train_hpo_ic.parquet")
        seeds, seed_qc = build_seed_matrix(test, phenotypes, ic, graph.node_map)
        if seed_qc != control_qc["seed_qc"]:
            raise ValueError("Query seeding changed from the control")
        logger.info("Running mouse fold=%d alpha=%.2f queries=%d genes=%d mouse_fraction=%.2f",
                    fold, effective["alpha"], len(test), len(candidates), effective["mouse_fraction"])
        result = run_rwr(
            graph.transition, seeds, alpha=effective["alpha"], tolerance=effective["tolerance"],
            max_iterations=effective["max_iterations"],
        )
        if not result.converged:
            raise RuntimeError(f"Mouse RWR failed to converge: fold={fold}")
        destination.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".parquet.tmp")
        gene_indices = graph.node_map.loc[graph.node_map.node_type.eq("gene")].node_index.to_numpy()
        writer = None
        try:
            for column, disease in enumerate(test):
                ranking = rank_rwr_query(
                    disease, result.scores[gene_indices, column], candidates,
                    alpha=effective["alpha"], iterations=result.iterations,
                    final_difference=float(result.final_differences[column]), config_hash=config_hash,
                )
                table = pa.Table.from_pandas(ranking, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        temporary.replace(path)
        _write_json(qc_path, {
            **effective, "config_hash": config_hash, "converged": True,
            "iterations": result.iterations, "seed_qc": seed_qc,
            "transition_sha256": graph.qc["transition_sha256"],
            "candidate_genes": len(candidates), "test_queries": len(test),
            "maximum_final_difference": float(result.final_differences.max()),
            "maximum_mass_error": float(np.abs(result.scores.sum(axis=0) - 1).max()),
            "ranking_sha256": source_fingerprint(path)["sha256"],
            "no_new_human_disease_labels": True, "no_external_validation_inputs": True,
        })
        logger.info("Completed mouse fold=%d iterations=%d mass_error=%.3g",
                    fold, result.iterations, np.abs(result.scores.sum(axis=0) - 1).max())


def ranking_metrics(
    path: Path, queries: set[str], candidates: set[str], known: dict[str, set[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate full rankings; count candidate-excluded reference positives in recall."""
    frame = pd.read_parquet(path, columns=["disease_id", "gene_id", "rank"])
    if set(frame.disease_id) != queries:
        raise ValueError("Ranking query set differs from fixed test split")
    rows, positive_rows = [], []
    for disease, group in frame.groupby("disease_id", sort=True):
        if (len(group) != len(candidates) or set(group.gene_id) != candidates
                or group["rank"].duplicated().any()
                or group["rank"].min() != 1 or group["rank"].max() != len(candidates)):
            raise ValueError(f"Incomplete, duplicated or invalid ranking for {disease}")
        positives = known[str(disease)]
        ranks = group.loc[group.gene_id.isin(positives), ["gene_id", "rank"]]
        metrics = evaluate_positive_ranks(
            ranks["rank"], candidate_gene_count=len(candidates),
            reference_positive_count=len(positives), recall_ks=(10, 20, 500),
        )
        rows.append({"disease_id": disease, **metrics, "reference_positives": len(positives),
                     "candidate_positives": len(ranks)})
        positive_rows.extend({"disease_id": disease, "gene_id": row.gene_id, "rank": row.rank}
                             for row in ranks.itertuples(index=False))
    return pd.DataFrame(rows), pd.DataFrame(positive_rows)


def aggregate(frame: pd.DataFrame) -> dict[str, Any]:
    """Report disease macro metrics and the explicit denominator for rank medians."""
    return {
        **{metric: float(frame[metric].mean()) for metric in METRICS},
        "median_first_positive_rank": float(frame.best_positive_rank.median()),
        "queries": len(frame),
        "queries_with_candidate_positive": int(frame.best_positive_rank.notna().sum()),
        "reference_positive_relations": int(frame.reference_positives.sum()),
        "candidate_positive_relations": int(frame.candidate_positives.sum()),
    }


def exact_query_overlap(
    pairs: pd.DataFrame, mouse_edges: pd.DataFrame, phenotypes: pd.DataFrame,
) -> pd.DataFrame:
    """Retrospective exact-term overlap, not ontology-semantic similarity or training input."""
    by_gene = {str(gene): set(group.hpo_id) for gene, group in mouse_edges.groupby("gene_id")}
    by_disease = {str(disease): set(group.hpo_id) for disease, group in phenotypes.groupby("disease_id")}
    result = pairs.copy()
    result["mouse_query_exact_hpo_overlap_count"] = [
        len(by_gene.get(str(row.gene_id), set()) & by_disease.get(str(row.disease_id), set()))
        for row in result.itertuples(index=False)
    ]
    return result


def paired_intervals(rows: pd.DataFrame, *, seed: int, iterations: int) -> dict[str, Any]:
    """Resample original MONDO anchor clusters with paired disease differences."""
    if iterations < 1:
        raise ValueError("Bootstrap iterations must be positive")
    base = rows.loc[rows.arm.eq(ARMS[0])].set_index("disease_id")
    mouse = rows.loc[rows.arm.eq(ARMS[1])].set_index("disease_id").loc[base.index]
    groups = list(base.groupby("disease_family_id").indices.values())
    delta = mouse[list(METRICS)].to_numpy() - base[list(METRICS)].to_numpy()
    sums = np.array([delta[group].sum(axis=0) for group in groups])
    sizes = np.array([len(group) for group in groups])
    rng = np.random.default_rng(seed)
    draws = np.empty((iterations, len(METRICS)))
    for i in range(iterations):
        sampled = rng.integers(0, len(groups), len(groups))
        draws[i] = sums[sampled].sum(axis=0) / sizes[sampled].sum()
    return {
        "method": "paired_original_anchor_family_cluster_bootstrap",
        "seed": seed, "iterations": iterations, "families": len(groups),
        "delta_95_percentile_ci": {
            metric: {"delta": float(delta[:, i].mean()),
                     "low": float(np.quantile(draws[:, i], .025)),
                     "high": float(np.quantile(draws[:, i], .975))}
            for i, metric in enumerate(METRICS)
        },
        "limitations": "Exploratory: reused benchmark, overlapping training folds and possibly overlapping families.",
    }


def report(config: dict[str, Any], *, logger: Any) -> None:
    """Report absolute results and retrospective evidence-gap coverage without tuning."""
    data, graphs, outputs = _roots(config)
    manifest = _json(data / "manifest.json")
    if manifest["identity"] != _preparation_identity(config):
        raise ValueError("Prepared inputs or fixed experiment settings changed")
    for filename, expected in manifest["artifacts"].items():
        if source_fingerprint(data / filename) != expected:
            raise ValueError(f"Prepared artifact changed: {filename}")
    processed, folds = (Path(config["paths"][key]) for key in ("processed", "folds"))
    assignments = pd.read_parquet(folds / "disease_fold_assignments.parquet")
    candidates = set(pd.read_parquet(folds / "candidate_gene_universe.parquet").gene_id.astype(str))
    genes = pd.read_parquet(processed / "cardiovascular_disease_genes.parquet")
    known = {str(d): set(group.gene_id.astype(str)) for d, group in genes.groupby("disease_id")}
    mouse_edges = pd.read_parquet(data / "mouse_edges.parquet")
    phenotypes = pd.read_parquet(processed / "cardiovascular_disease_phenotypes.parquet")
    query_hpo_pairs = phenotypes[["disease_id", "hpo_id"]].drop_duplicates()
    mouse_genes = set(mouse_edges.gene_id)
    metric_tables, positive_tables, coverage, fold_metrics, checks = [], [], [], [], []
    for fold in range(int(config["number_of_folds"])):
        base, base_qc, base_path = _control(config, fold)
        path, qc_path = outputs / f"fold_{fold}" / "rankings.parquet", outputs / f"fold_{fold}" / "rwr_qc.json"
        qc = _json(qc_path)
        graph_qc = _json(graphs / f"fold_{fold}" / "graph_qc.json")
        effective = {key: qc[key] for key in (
            "fold", "alpha", "tolerance", "max_iterations", "mouse_fraction", "source_manifest",
            "mouse_edges", "control_rankings", "control_config_hash", "baseline_transition_sha256",
            "ic", "relation_budget",
        )}
        if (not qc["converged"] or qc["ranking_sha256"] != source_fingerprint(path)["sha256"]
                or qc["source_manifest"] != source_fingerprint(data / "manifest.json")
                or qc["mouse_edges"] != source_fingerprint(data / "mouse_edges.parquet")
                or qc["control_rankings"] != source_fingerprint(base_path)
                or qc["config_hash"] != rwr_config_hash(effective)
                or qc["alpha"] != base_qc["alpha"] or qc["ic"] != base_qc["ic"]
                or qc["relation_budget"] != base_qc["relation_budget"]
                or qc["tolerance"] != base_qc["tolerance"]
                or qc["max_iterations"] != base_qc["max_iterations"]
                or qc["mouse_fraction"] != manifest["identity"]["mouse_fraction"]
                or qc["seed_qc"] != base_qc["seed_qc"]):
            raise ValueError(f"Unverified mouse result: fold={fold}")
        current = add_mouse_evidence(
            base, mouse_edges, config["relation_budget"], mouse_fraction=qc["mouse_fraction"],
        )
        if current.qc["transition_sha256"] != qc["transition_sha256"]:
            raise ValueError("Mouse propagation does not match frozen sources")
        if (_sparse_hash(load_npz(graphs / f"fold_{fold}" / "transition_matrix.npz"))
                != current.qc["transition_sha256"]):
            raise ValueError("Saved mouse graph changed")
        pd.testing.assert_frame_equal(base.node_map, pd.read_parquet(graphs / f"fold_{fold}" / "node_map.parquet"))
        for relation in set(RELATION_BUDGET_KEYS) - {"hpo_gene", "gene_hpo"}:
            if graph_qc["relation_sha256"][relation] != base.qc["relation_sha256"][relation]:
                raise ValueError(f"Non-background relation changed: {relation}")
        for relation in RELATION_BUDGET_KEYS:
            saved_relation = load_npz(graphs / f"fold_{fold}" / f"A_{relation}.npz")
            if _sparse_hash(saved_relation) != current.qc["relation_sha256"][relation]:
                raise ValueError(f"Saved mouse graph relation changed: {relation}")
        expected = set((folds / f"fold_{fold}" / "test_diseases.txt").read_text().split())
        edges = pd.read_parquet(Path(config["background_expansion"]["data_dir"]) /
                                f"fold_{fold}" / "expanded" / "phenotype_gene_edges.parquet")
        connected = set(edges.loc[edges.weight.gt(0)].gene_id)
        all_positives = {(disease, gene) for disease in expected for gene in known[disease] & candidates}
        coverage.append({
            "fold": fold, "baseline_connected_genes": len(connected),
            "mouse_connected_genes": len(mouse_genes),
            "combined_connected_genes": len(connected | mouse_genes),
            "newly_annotated_genes": len(mouse_genes - connected),
            "candidate_positive_relations": len(all_positives),
            "baseline_annotated_positive_relations": sum(g in connected for _, g in all_positives),
            "combined_annotated_positive_relations": sum(g in connected | mouse_genes for _, g in all_positives),
            "newly_annotated_positive_relations": sum(g in mouse_genes - connected for _, g in all_positives),
            "mouse_unique_edges": len(mouse_edges),
            "new_mouse_pairs": int((~mouse_edges.set_index(["hpo_id", "gene_id"]).index.isin(
                edges.loc[edges.weight.gt(0)].set_index(["hpo_id", "gene_id"]).index)).sum()),
        })
        for arm, rankings in zip(ARMS, (base_path, path), strict=True):
            metrics, positives = ranking_metrics(rankings, expected, candidates, known)
            metrics = metrics.merge(assignments[["disease_id", "disease_family_id"]],
                                    on="disease_id", validate="1:1")
            metrics["arm"], metrics["fold"] = arm, fold
            positives["arm"], positives["fold"] = arm, fold
            metric_tables.append(metrics)
            positive_tables.append(positives)
            fold_metrics.append({"fold": fold, "arm": arm, **aggregate(metrics)})
        checks.append({"fold": fold, "fixed_nodes_candidates_queries_ic_alpha": True,
                       "non_hpo_gene_relations_unchanged": True, "control_sha256_verified": True,
                       "no_embargoed_human_disease_contributors": True,
                       "mouse_inputs_have_no_human_disease_labels": True})
    rows, positives = pd.concat(metric_tables, ignore_index=True), pd.concat(positive_tables, ignore_index=True)
    if rows.duplicated(["arm", "disease_id"]).any() or set(rows.disease_id) != set(assignments.disease_id):
        raise ValueError("Test diseases missing or repeated")
    absolute = {arm: aggregate(rows.loc[rows.arm.eq(arm)]) for arm in ARMS}
    intervals = paired_intervals(
        rows, seed=int(config["random_seed"]),
        iterations=int(config["mouse_phenotype_expansion"]["bootstrap_iterations"]),
    )
    positive_ranks = positives.pivot(index=["fold", "disease_id", "gene_id"], columns="arm", values="rank").reset_index()
    gaps = []
    for fold in range(int(config["number_of_folds"])):
        background = pd.read_parquet(Path(config["background_expansion"]["data_dir"]) /
                                     f"fold_{fold}" / "expanded" / "phenotype_gene_edges.parquet")
        connected = set(background.loc[background.weight.gt(0)].gene_id)
        part = positive_ranks.loc[positive_ranks.fold.eq(fold) & ~positive_ranks.gene_id.isin(connected)].copy()
        part["mouse_direct_annotation"] = part.gene_id.isin(mouse_genes)
        gaps.append(part)
    gap_table = pd.concat(gaps, ignore_index=True)
    gap_table = exact_query_overlap(gap_table, mouse_edges, phenotypes)
    gap_table.to_parquet(outputs / "previously_unannotated_positives.parquet", index=False)
    paired_mrr = rows.pivot(index="disease_id", columns="arm", values="mrr")
    difference = paired_mrr[ARMS[1]] - paired_mrr[ARMS[0]]
    result = {
        "absolute_metrics": absolute, "paired_uncertainty": intervals,
        "per_fold": fold_metrics, "coverage": coverage, "consistency_checks": checks,
        "disease_mrr_changes": {"improved": int((difference > 0).sum()),
                                "worsened": int((difference < 0).sum()),
                                "unchanged": int((difference == 0).sum())},
        "previously_unannotated_positives": {
            "relations": len(gap_table), "genes": int(gap_table.gene_id.nunique()),
            "new_mouse_annotated_relations": int(gap_table.mouse_direct_annotation.sum()),
            "new_mouse_annotated_genes": int(gap_table.loc[gap_table.mouse_direct_annotation].gene_id.nunique()),
            "control_top500": int(gap_table[ARMS[0]].le(500).sum()),
            "mouse_top500": int(gap_table[ARMS[1]].le(500).sum()),
            "new_mouse_annotation_with_exact_query_hpo_overlap": int(
                (gap_table.mouse_direct_annotation &
                 gap_table.mouse_query_exact_hpo_overlap_count.gt(0)).sum()),
            "exact_overlap_caveat": "No exact term overlap does not exclude ancestor or semantic similarity.",
        },
        "mouse_query_coverage": {
            "query_disease_hpo_pairs": len(query_hpo_pairs),
            "query_disease_hpo_pairs_with_any_mouse_edge": int(
                query_hpo_pairs.hpo_id.isin(mouse_edges.hpo_id).sum()),
        },
        "source_qc": _json(data / "manifest.json")["qc"],
        "candidate_genes": len(candidates), "mouse_fraction": config["mouse_phenotype_expansion"]["mouse_fraction"],
        "metric_policy": "disease_macro; all reference positives in recall denominator; no candidate positive => MRR 0",
        "median_policy": "only queries with at least one candidate positive; count reported",
        "interpretation": "exploratory fixed-arm knowledge augmentation; not prospective/clinical/causal validation",
        "not_independent_of_hiphive": "source overlap with official knowledge not verified",
        "evaluation_inputs": {
            "reference_labels": source_fingerprint(processed / "cardiovascular_disease_genes.parquet"),
            "disease_families": source_fingerprint(folds / "disease_fold_assignments.parquet"),
        },
    }
    rows.to_parquet(outputs / "per_disease_metrics.parquet", index=False)
    positive_ranks.to_parquet(outputs / "reference_positive_ranks.parquet", index=False)
    pd.DataFrame(coverage).to_parquet(outputs / "coverage.parquet", index=False)
    pd.DataFrame(fold_metrics).to_parquet(outputs / "per_fold_metrics.parquet", index=False)
    _write_json(outputs / "comparison.json", result)
    labels = {
        "mrr": "MRR", "hit_at_10": "Hit@10", "hit_at_20": "Hit@20",
        "recall_at_10": "Recall@10", "recall_at_20": "Recall@20", "recall_at_500": "Recall@500",
        "median_first_positive_rank": "Median first-positive rank", "queries": "Diseases",
        "queries_with_candidate_positive": "Diseases with a candidate positive",
        "reference_positive_relations": "Reference relations", "candidate_positive_relations": "Candidate relations",
    }
    lines = ["# Mouse phenotype expansion: measured results", "",
             "Same strict expanded background, 451 diseases, 16,606 candidates, five folds; only mouse evidence added.",
             "", "| Metric | Strict expanded RWR | Mouse-augmented RWR |", "|---|---:|---:|"]
    for metric, label in labels.items():
        values = [absolute[arm][metric] for arm in ARMS]
        lines.append(f"| {label} | " + " | ".join(f"{value:.8f}" if isinstance(value, float) else str(value)
                                                  for value in values) + " |")
    lines.extend(["", "## Exploratory paired family-bootstrap differences", "",
                  "| Metric | Mouse minus control | 95% interval |", "|---|---:|---|"])
    for metric, entry in intervals["delta_95_percentile_ci"].items():
        lines.append(f"| {metric} | {entry['delta']:+.8f} | [{entry['low']:+.8f}, {entry['high']:+.8f}] |")
    lines.extend(["", "## Limits", "",
                  "- Frozen IMPC release 24.0 experimental assertions, not human disease-model scores.",
                  "- MGI one-to-one orthologs; manual MP-HPO exact matches with confidence >=0.9.",
                  f"- Supplied policy: {manifest['identity'].get('supplied_policy', 'exclude')}; "
                  "nonzero p<=1e-4; binary deduplicated evidence.",
                  f"- Optional trailing mapping field repair: "
                  f"{manifest['identity'].get('repair_trailing_optional', False)}; raw unchanged.",
                  "- Mouse source share fixed at 0.2 inside each HPO/gene relation; missing-source share redistributed.",
                  "- IC, candidates, alpha, PPI/pathways, query seeds and relation budgets unchanged.",
                  "- Mapping coverage is incomplete and theme-biased; mouse absence is not a negative label.",
                  "- The benchmark has been examined repeatedly. No independent patient or temporal validation.",
                  "- Original-anchor bootstrap clusters may overlap biologically; CIs are exploratory.",
                  "- HiPhive source overlap is not verified; this is not an independent validation of HiPhive.",
                  "- Human label embargoes remain in place. Mouse knockout evidence does not prove human causality.", ""])
    (outputs / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Mouse comparison: control_MRR=%.8f mouse_MRR=%.8f control_Recall500=%.8f mouse_Recall500=%.8f",
                absolute[ARMS[0]]["mrr"], absolute[ARMS[1]]["mrr"],
                absolute[ARMS[0]]["recall_at_500"], absolute[ARMS[1]]["recall_at_500"])


def main() -> None:
    """Run immutable acquisition, auditable preparation, propagation and reporting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] /
                        "configs/mouse_phenotype_expansion.yaml")
    parser.add_argument("--stage", choices=("download", "prepare", "run", "report", "all"), default="all")
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    _check_destinations(config)
    logger = configure_logging(logger_name=__name__)
    folds = list(range(int(config["number_of_folds"]))) if args.fold is None else [args.fold]
    if any(fold < 0 or fold >= int(config["number_of_folds"]) for fold in folds):
        raise ValueError("--fold outside configured range")
    if args.stage in ("download", "all"):
        download_sources(config, logger=logger)
    if args.stage in ("prepare", "all"):
        prepare(config, logger=logger)
    if args.stage in ("run", "all"):
        run_experiment(config, folds, logger=logger)
    if args.stage in ("report", "all"):
        report(config, logger=logger)


if __name__ == "__main__":
    main()
