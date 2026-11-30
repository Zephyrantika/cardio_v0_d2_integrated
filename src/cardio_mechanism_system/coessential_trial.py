"""Bounded official coessentiality resource inspection and sparse fixed-seed trials."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy import sparse

from cardio_mechanism_system.io import configure_logger, file_hash
from cardio_mechanism_system.bridge_cycle import resolve_symbols
from cardio_mechanism_system.context_effect import complete_metrics

LOGGER = logging.getLogger(__name__)
RUN_ID = "alternative_methods_20261126_v1"
SOURCES = {
    "author_readme": "https://raw.githubusercontent.com/kundajelab/coessentiality/master/README.md",
    "author_repository_tree": "https://api.github.com/repos/kundajelab/coessentiality/git/trees/master?recursive=1",
    "author_webtool": "http://coessentiality.net",
}


def exclusive_json(path: Path, value: Any) -> None:
    """Create provenance without overwriting a previous raw object or receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def capture_resource(name: str, url: str, raw: Path, *, opener: Callable[..., Any] = urlopen,
                     maximum_bytes: int = 5_000_000, timeout: float = 25., byte_range: tuple[int, int] | None = None) -> dict[str, Any]:
    """Keep denied/empty bodies distinct from usable data, with at most two attempts."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("Invalid resource name")
    if not url.startswith(("https://", "http://")) or maximum_bytes > 500 * 1024**2 or maximum_bytes < 1:
        raise ValueError("Invalid resource URL or size budget")
    raw.mkdir(parents=True, exist_ok=True)
    receipt = raw / f"{name}.receipt.json"
    if receipt.exists():
        result = json.loads(receipt.read_text(encoding="utf-8"))
        if result["url"] != url or result.get("requested_range") != (list(byte_range) if byte_range else None):
            raise ValueError("Receipt URL changed")
        for a in result["attempts"]:
            if a.get("body_file") and file_hash(raw / a["body_file"]) != a["sha256"]:
                raise ValueError("Raw source changed")
        return result
    attempts = []
    for number in (1, 2):
        a: dict[str, Any] = {"attempt": number, "utc": datetime.now(timezone.utc).isoformat(), "status": "transport_error"}
        body = None
        try:
            headers = {"User-Agent": "CardioCoessentialTrial/1.0"}
            if byte_range is not None:
                if byte_range[0] < 0 or byte_range[1] < byte_range[0] or byte_range[1] - byte_range[0] + 1 > maximum_bytes:
                    raise ValueError("Invalid byte range")
                headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
            request = Request(url, headers=headers)
            with opener(request, timeout=timeout) as response:
                a.update(http_status=response.status, content_type=response.headers.get("Content-Type", ""),
                         content_range=response.headers.get("Content-Range"), content_length=response.headers.get("Content-Length"), final_url=response.geturl())
                body = response.read(maximum_bytes + 1)
            a["status"] = "usable_transport" if a["http_status"] == 200 and body else "empty_or_non200"
            if byte_range is not None:
                expected = f"bytes {byte_range[0]}-{byte_range[1]}/"
                a["status"] = "usable_byte_range" if a["http_status"] == 206 and str(a["content_range"]).startswith(expected) and len(body) == byte_range[1] - byte_range[0] + 1 else "range_not_honoured"
        except HTTPError as error:
            a.update(http_status=error.code, status="http_error", error=str(error), content_type=error.headers.get("Content-Type", ""))
            body = error.read(maximum_bytes + 1)
        except (URLError, TimeoutError, OSError) as error:
            a["error"] = f"{type(error).__name__}: {error}"
        if body is not None:
            a["truncated"] = len(body) > maximum_bytes
            body = body[:maximum_bytes]
            path = raw / f"{name}.attempt{number}.bin"
            with path.open("xb") as stream:
                stream.write(body)
            a.update(body_file=path.name, bytes=len(body), sha256=file_hash(path))
            if a["truncated"]:
                a["status"] = "size_limit"
        attempts.append(a)
        if a["status"] != "transport_error" or a.get("http_status") in {401, 403, 404, 429}:
            break
    result = {"name": name, "url": url, "requested_range": list(byte_range) if byte_range else None,
              "attempts": attempts, "status": attempts[-1]["status"]}
    exclusive_json(receipt, result)
    return result


def source_text(receipt: dict[str, Any], raw: Path) -> str:
    """Return only nonempty complete HTTP200 text; schema validation follows."""
    a = receipt["attempts"][-1]
    if a.get("status") != "usable_transport" or a.get("truncated") or a.get("http_status") != 200:
        return ""
    return (raw / a["body_file"]).read_text(encoding="utf-8", errors="replace")


def parse_tree(text: str) -> pd.DataFrame:
    """Retain all repository files and annotate candidate data without fetching them."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("Repository response is not JSON") from error
    if not isinstance(value, dict) or not isinstance(value.get("tree"), list) or value.get("truncated"):
        raise ValueError("Incomplete repository tree")
    rows = []
    for item in value["tree"]:
        p = str(item.get("path", ""))
        rows.append({"path": p, "type": item.get("type"), "bytes": item.get("size"), "sha": item.get("sha"),
                     "possible_precomputed_data": p.lower().endswith((".tsv", ".csv", ".txt", ".gz", ".zip", ".h5", ".hdf5", ".parquet", ".npy", ".pkl")),
                     "reason": "official_repository_inventory_not_a_qualified_network"})
    return pd.DataFrame(rows)


def positive_network(edges: pd.DataFrame, candidates: list[str]) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Use only explicit positive similarities, auditing invalid, duplicate and self edges."""
    if len(candidates) != len(set(candidates)) or not {"source_gene_id", "target_gene_id", "weight"} <= set(edges):
        raise ValueError("Duplicate catalogue or missing edge fields")
    ix = {g: i for i, g in enumerate(candidates)}
    audit = edges.copy().reset_index(drop=True)
    audit["source_row"] = np.arange(1, len(audit) + 1)
    audit["weight"] = pd.to_numeric(audit.weight, errors="coerce")
    audit["reason"] = np.select([
        ~np.isfinite(audit.weight), ~audit.source_gene_id.isin(ix) | ~audit.target_gene_id.isin(ix),
        audit.source_gene_id.eq(audit.target_gene_id), audit.weight.le(0)],
        ["malformed_weight", "unresolved_identifier", "self_edge", "nonpositive_similarity"], default="")
    key = pd.Series(["|".join(sorted((str(a), str(b)))) for a, b in zip(audit.source_gene_id, audit.target_gene_id)])
    audit["pair_key"] = key
    good = audit.loc[audit.reason.eq("")].sort_values(["pair_key", "weight", "source_row"], ascending=[True, False, True])
    keep = good.drop_duplicates("pair_key").index
    audit.loc[audit.reason.eq("") & ~audit.index.isin(keep), "reason"] = "duplicate_pair_maximum_weight_retained"
    use = audit.loc[audit.reason.eq("")]
    r = np.array([ix[x] for x in use.source_gene_id], dtype=int)
    c = np.array([ix[x] for x in use.target_gene_id], dtype=int)
    w = use.weight.to_numpy(float)
    matrix = sparse.csr_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(len(candidates), len(candidates)))
    return matrix, audit


def fixed_scores(matrix: sparse.csr_matrix, seeds: np.ndarray, *, continuation: float = .7,
                 tolerance: float = 1e-12, maximum_iterations: int = 500) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return one-step and fixed restarted scores without fitting labels or deleting isolates."""
    seeds = np.asarray(seeds, float)
    if matrix.shape != (len(seeds), len(seeds)) or not 0 < continuation < 1 or seeds.sum() <= 0:
        raise ValueError("Invalid network or positive anchor vector")
    if (seeds < 0).any() or not np.isfinite(seeds).all() or (matrix.data < 0).any():
        raise ValueError("Expected finite nonnegative inputs")
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
    transition = sparse.diags(inverse) @ matrix
    u = seeds / seeds.sum()
    one = np.asarray(transition @ u).ravel()
    score = u.copy()
    residual = np.inf
    for iteration in range(1, maximum_iterations + 1):
        updated = continuation * (transition @ score) + (1 - continuation) * u
        residual = float(np.max(np.abs(updated - score)))
        score = updated
        if residual <= tolerance:
            break
    if residual > tolerance:
        raise ValueError("Coessentiality propagation did not converge")
    return one, score, {"iterations": iteration, "residual": residual,
                        "isolated_genes": int((degree == 0).sum()), "algorithm": "fixed_row_normalised_support_not_original_paper_model"}


def run_probe(root: Path) -> dict[str, Any]:
    """Inspect official files before any network score or functional label is opened."""
    root = root.resolve()
    relative = Path("cardio_alternative_methods") / RUN_ID / "coessential"
    raw, processed, output = [root / area / relative for area in ("data/raw", "data/processed", "outputs")]
    for path in (raw, processed, output):
        path.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        value = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        for name, digest in value["raw_sha256"].items():
            if file_hash(raw / name) != digest:
                raise ValueError("Coessentiality resource changed")
        return value
    if (output / "metadata_summary.json").exists():
        value = json.loads((output / "metadata_summary.json").read_text(encoding="utf-8"))
        for name, digest in value["raw_sha256"].items():
            if file_hash(raw / name) != digest:
                raise ValueError("Coessentiality metadata source changed")
        return value
    protocol = dict(paper_doi="10.1038/s41588-021-00840-z", seed=20261126,
        input_HPO="HP:0003141", anchors="positive_frozen_knowledge_edges_only_no_functional_labels",
        evidence_role="pan_cancer_fitness_coessentiality_not_LDL_causal_edges",
        similarity_rule="explicit_positive_only_no_outcome_based_threshold", continuation=.7,
        model_trained=False, new_independent_validation=False,
        data_entry_limit=3, attempts_per_url=2, raw_overwrite=False,
        new_default=False, retain_full_measured_universe=True)
    exclusive_json(output / "protocol.json", protocol)
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(lambda p: capture_resource(p[0], p[1], raw), SOURCES.items()))
    metadata = []
    inventory = pd.DataFrame(columns=["path", "type", "bytes", "sha", "possible_precomputed_data", "reason"])
    texts = {}
    for receipt in receipts:
        text = source_text(receipt, raw)
        texts[receipt["name"]] = text
        if receipt["name"] == "author_repository_tree" and text:
            try:
                inventory = parse_tree(text)
            except ValueError as error:
                metadata.append({"resource": receipt["name"], "reason": str(error)})
    inventory.to_parquet(processed / "official_repository_inventory.parquet", index=False)
    links = []
    for name, text in texts.items():
        for url in sorted(set(re.findall(r"https?://[^\s<>\"\)\]]+", text))):
            links.append({"source": name, "url": url, "qualification": "discovered_link_not_downloaded_or_validated"})
    pd.DataFrame(links, columns=["source", "url", "qualification"]).to_parquet(processed / "discovered_links.parquet", index=False)
    pd.DataFrame(metadata, columns=["resource", "reason"]).to_parquet(processed / "metadata_audit.parquet", index=False)
    summary = dict(status="official_metadata_inspected_network_not_yet_qualified", stop_reasons=["precomputed_network_requires_inventory_review"],
        acquired_network=False, rankings_generated=False, model_trained=False, new_independent_validation=False,
        paper_doi=protocol["paper_doi"], repository_inventory_rows=len(inventory),
        repository_data_candidates=int(inventory.possible_precomputed_data.sum()) if len(inventory) else 0,
        resource_receipts=len(receipts), input_records=len(receipts), output_records=len(inventory),
        unresolved_identifiers=None, removed_records=0,
        raw_sha256={p.name: file_hash(p) for p in raw.iterdir() if p.is_file()})
    if not (output / "metadata_summary.json").exists():
        exclusive_json(output / "metadata_summary.json", summary)
    return summary


def parse_modules(text: str, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Map every author module symbol, preserving all unknown and duplicate rows."""
    rows = list(csv.reader(text.splitlines(), delimiter="\t"))
    if not rows or len(rows[0]) < 12 or rows[0][0] != "Cluster number" or rows[0][11] != "Genes":
        raise ValueError("Unexpected author module schema")
    records, modules = [], []
    seen = set()
    for source_row, row in enumerate(rows[1:], start=2):
        if len(row) < 12 or not row[0].isdigit() or row[0] in seen:
            raise ValueError("Malformed or duplicate author module")
        seen.add(row[0])
        symbols = [x.strip() for x in row[11:] if x.strip()]
        modules.append({"module_id": row[0], "source_row": source_row, "author_symbol_count": len(set(symbols)),
                        "heatmap_url": row[1], "GO_annotation_not_used_to_score": row[2]})
        for column, symbol in enumerate(row[11:], start=12):
            if symbol.strip():
                records.append({"module_id": row[0], "source_row": source_row, "source_column": column,
                                "source_symbol": symbol.strip()})
    audit = pd.DataFrame(records)
    mapped = resolve_symbols(audit.source_symbol, catalog)
    audit["gene_id"] = mapped.gene_id
    audit["mapping_status"] = mapped.mapping_status
    audit["reason"] = np.where(audit.gene_id.isna(), audit.mapping_status, "")
    duplicate = audit.gene_id.notna() & audit.duplicated(["module_id", "gene_id"])
    audit.loc[duplicate, "reason"] = "duplicate_canonical_membership"
    membership = audit.loc[audit.reason.eq(""), ["module_id", "gene_id"]].copy()
    return membership, audit, pd.DataFrame(modules)


def module_support(membership: pd.DataFrame, modules: pd.DataFrame, candidates: list[str],
                   anchor_weights: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Size-corrected co-module support; exclude each focal gene's self support."""
    if membership.duplicated(["module_id", "gene_id"]).any() or len(candidates) != len(set(candidates)):
        raise ValueError("Duplicate co-module membership or candidate")
    if not np.isfinite(anchor_weights).all() or (anchor_weights < 0).any() or anchor_weights.sum() <= 0:
        raise ValueError("Invalid positive knowledge anchor weights")
    ix, mi = {g: i for i, g in enumerate(candidates)}, {str(m): i for i, m in enumerate(modules.module_id)}
    if not set(membership.gene_id) <= ix.keys():
        raise ValueError("Unmapped membership cannot enter projection")
    r = [ix[g] for g in membership.gene_id]
    c = [mi[str(m)] for m in membership.module_id]
    b = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ix), len(mi)))
    original_sizes = modules.set_index("module_id").reindex(list(mi)).author_symbol_count.to_numpy(float)
    factor = np.divide(1., original_sizes - 1, out=np.zeros_like(original_sizes), where=original_sizes > 1)
    u = anchor_weights.reindex(candidates).fillna(0).to_numpy(float)
    u = u / u.sum()
    anchor_mass = np.asarray(b.T @ u).ravel()
    support = np.asarray(b @ (anchor_mass * factor)).ravel() - u * np.asarray(b @ factor).ravel()
    support[np.abs(support) < 1e-15] = 0.
    if (support < -1e-12).any():
        raise ValueError("Negative co-module support")
    mapped_size = np.asarray(b.sum(axis=0)).ravel()
    degree = np.asarray(b @ ((mapped_size - 1) * factor)).ravel()
    scores = pd.DataFrame({"gene_id": candidates, "score": np.maximum(support, 0),
                           "co_module_degree": degree, "module_memberships": np.asarray(b.sum(axis=1)).ravel(),
                           "knowledge_anchor_weight": u, "in_author_modules": np.asarray(b.sum(axis=1)).ravel() > 0})
    info = modules.copy()
    info["mapped_genes"] = mapped_size.astype(int)
    info["normalised_anchor_mass"] = anchor_mass
    info["size_factor"] = factor
    info["used_for_scoring"] = original_sizes > 1
    return scores, info


def execute_module_trial(root: Path) -> dict[str, Any]:
    """Evaluate a named co-module adaptation after source and prediction freezing."""
    root = root.resolve()
    relative = Path("cardio_alternative_methods") / RUN_ID / "coessential"
    raw, processed, output = [root / area / relative for area in ("data/raw", "data/processed", "outputs")]
    summary_path = output / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for group, base in (("raw_sha256", raw), ("input_sha256", root), ("output_sha256", root)):
            for name, digest in summary[group].items():
                if file_hash(base / name) != digest:
                    raise ValueError("Completed coessential branch evidence changed")
        return summary
    modules_receipt = json.loads((raw / "author_modules.receipt.json").read_text(encoding="utf-8"))
    license_receipt = json.loads((raw / "author_license.receipt.json").read_text(encoding="utf-8"))
    text = source_text(modules_receipt, raw)
    license_text = source_text(license_receipt, raw)
    if not text or not license_text.startswith("MIT License"):
        raise ValueError("Official module table and repository license required")
    tree = json.loads((raw / "author_repository_tree.attempt1.bin").read_text(encoding="utf-8"))
    original = next(x for x in tree["tree"] if x["path"] == "clusterOne_clusters.tsv")
    body = (raw / modules_receipt["attempts"][-1]["body_file"]).read_bytes()
    git_sha = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
    if git_sha != original["sha"] or len(body) != original["size"]:
        raise ValueError("Official module Git identity mismatch")
    base = root / "data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet"
    anchors_path = root / "data/processed/evidence_channels/channels_20261023/fold_0/phenotype_gene_edges.parquet"
    facts_path = root / "data/processed/cardio_condition_recovery/condition_recovery_20261117_v2/repaired_facts.parquet"
    context_path = root / "data/processed/cardio_context_effect/context_effect_20261116_v1/context_features.parquet"
    baseline = root / "outputs/cardio_primary/primary_20261125_v1/acceptance/lipid"
    sources = [base, anchors_path, facts_path, context_path, baseline / "gene_rankings.parquet",
               baseline / "mechanism/gene_rankings.parquet", Path(__file__), root / "scripts/run_cardio_coessential_trial.py",
               root / "tests/cardio_system/test_coessential_trial.py"]
    protocol_path = output / "module_projection_protocol.json"
    protocol = {"source_git_commit": tree["sha"], "source_git_blob_verified": git_sha,
        "method": "project_adaptation_author_co_module_support_not_original_weighted_network",
        "formula": "sum_module((sum_anchor_u_in_module-u_focal)/(original_unique_symbol_count-1))",
        "weights": "normalised_existing_positive_HP0003141_edge_weights_no_functional_labels",
        "source_scope": "DepMap_18Q3_pan_cancer_fitness_association_not_LDL_direct_mechanism",
        "overlapping_modules": "summed_projected_support_not_independent_evidence_counts",
        "unmapped_members": "preserved_audit_original_size_denominator_not_reduced",
        "source_version_caveat": "repository_README_titles_preprint_2019;formal_2021_paper_links_same_repository;fixed_commit_resource_not_claimed_latest_paper_snapshot",
        "parameters_chosen_using_outcomes": False, "new_blind_validation": False,
        "new_default": False, "models": ["co_module_support", "co_module_degree", "C0", "HiPhive", "PPI_degree", "HuH7_expression"],
        "evaluation": {"LDL_rich": "author_any", "goedeke2021": "author_decrease"},
        "input_sha256": {p.relative_to(root).as_posix(): file_hash(p) for p in sources}}
    exclusive_json(protocol_path, protocol)
    catalog = pd.read_parquet(base)
    candidates = catalog.gene_id.astype(str).tolist()
    membership, mapping_audit, modules = parse_modules(text, catalog)
    membership.to_parquet(processed / "module_membership.parquet", index=False)
    mapping_audit.to_parquet(processed / "module_mapping_audit.parquet", index=False)
    known = pd.read_parquet(anchors_path)
    selected = known.loc[known.hpo_id.eq("HP:0003141") & np.isfinite(known.weight) & known.weight.gt(0)].copy()
    if selected.gene_id.duplicated().any() or not set(selected.gene_id) <= set(candidates):
        raise ValueError("Ambiguous frozen HPO anchor background")
    selected.to_parquet(processed / "knowledge_anchors.parquet", index=False)
    scores, module_audit = module_support(membership, modules, candidates, selected.set_index("gene_id").weight)
    module_audit.to_parquet(processed / "module_qualification.parquet", index=False)
    scores.to_parquet(processed / "gene_scores.parquet", index=False)
    matrix = scores.set_index("gene_id")
    context = pd.read_parquet(context_path).set_index("gene_id").reindex(candidates)
    c0 = pd.read_parquet(baseline / "mechanism/gene_rankings.parquet").set_index("gene_id").reindex(candidates)
    hiphive = pd.read_parquet(baseline / "gene_rankings.parquet").set_index("gene_id").reindex(candidates)
    compare = pd.DataFrame({"gene_id": candidates, "co_module_support": scores.score,
        "co_module_degree": scores.co_module_degree, "C0": c0.score.to_numpy(float),
        "HiPhive": hiphive.score.to_numpy(float), "PPI_degree": context.PPI_degree.fillna(0).to_numpy(float),
        "HuH7_expression": context.expression_percentile_HuH7.fillna(.5).to_numpy(float),
        "expression_unknown": context.expression_percentile_HuH7.isna().to_numpy(),
        "HiPhive_published_rank": hiphive['rank'].to_numpy(int)})
    compare.to_parquet(processed / "predictions.parquet", index=False)
    exclusive_json(output / "predictions_frozen.json", {"prediction_sha256": file_hash(processed / "predictions.parquet"),
        "protocol_sha256": file_hash(protocol_path), "created_utc": datetime.now(timezone.utc).isoformat(),
        "outcomes_used_to_choose_parameters": False, "functional_facts_not_yet_parsed_in_this_run": True,
        "new_blind_validation": False, "source_independence_from_functional_knowledge": "unknown"})
    # Previously exposed outcomes are read only after all scores and controls freeze.
    facts = pd.read_parquet(facts_path)
    records, top_rows = [], []
    for assay, direction in (("LDL_rich", "any"), ("goedeke2021", "decrease")):
        part = facts.loc[facts.assay_id.eq(assay)].copy()
        if part.gene_id.duplicated().any() or not set(part.gene_id) <= set(candidates):
            raise ValueError("Full measured assay background was not preserved")
        labels = part.detected_decrease.fillna(False).to_numpy(bool)
        if direction == "any":
            labels |= part.detected_increase.fillna(False).to_numpy(bool)
        prediction = compare.set_index("gene_id").reindex(part.gene_id)
        for method in protocol["models"]:
            values = prediction[method].to_numpy(float)
            metric = complete_metrics(part.gene_id.to_numpy(), labels, values, top_k=[10, 20, 100, 500])
            order = np.argsort(prediction.HiPhive_published_rank.to_numpy(int), kind="stable") if method == "HiPhive" else np.lexsort((part.gene_id.to_numpy().astype(np.int64), -values))
            hit_ranks = np.flatnonzero(labels[order]) + 1
            metric["first_hit_rank"] = int(hit_ranks[0]) if len(hit_ranks) else None
            for k in (10, 20, 100, 500):
                hit = int(labels[order[:k]].sum())
                metric[f"top{k}_hits"] = hit
                metric[f"recall_at_{k}"] = hit / int(labels.sum())
            records.append({"assay_id": assay, "study_id": str(part.study_id.iloc[0]), "direction": direction,
                "method": method, "scope": "full_measured", "previously_exposed": True, "new_independent_validation": False, **metric})
            if method == "co_module_support":
                for pos in order[:500]:
                    gene = str(part.gene_id.iloc[pos])
                    top_rows.append({"assay_id": assay, "gene_id": gene, "score": float(values[pos]),
                        "author_hit": bool(labels[pos]), "source_role": "post_prediction_evaluation_only"})
    metrics = pd.DataFrame(records)
    metrics.to_parquet(processed / "metrics.parquet", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(top_rows).to_parquet(processed / "top500_measured_audit.parquet", index=False)
    counts = {"modules_input": len(modules), "modules_output": len(module_audit), "module_rows_removed": 0,
        "membership_input": len(mapping_audit), "membership_output": len(membership),
        "membership_removed": len(mapping_audit) - len(membership), "unresolved_identifier_rows": int(mapping_audit.gene_id.isna().sum()),
        "duplicate_canonical_memberships": int(mapping_audit.reason.eq("duplicate_canonical_membership").sum()),
        "candidate_input": len(candidates), "candidate_output": len(scores), "candidate_removed": 0,
        "positive_knowledge_anchors": len(selected), "anchors_in_author_modules": int(selected.gene_id.isin(membership.gene_id).sum()),
        "genes_in_author_modules": int(scores.in_author_modules.sum()), "positive_scored_genes": int(scores.score.gt(0).sum())}
    exclusive_json(output / "transformation_counts.json", counts)
    reference = metrics.loc[metrics.method.eq("C0")].set_index("assay_id")
    new = metrics.loc[metrics.method.eq("co_module_support")].set_index("assay_id")
    deltas = [{"assay_id": a, "AP_delta_vs_C0": float(new.loc[a, "AP"] - reference.loc[a, "AP"]),
               "top500_hit_delta_vs_C0": int(new.loc[a, "top500_hits"] - reference.loc[a, "top500_hits"])} for a in new.index]
    summary = {"status": "completed_author_co_module_adaptation", "stop_reasons": ["original_weighted_matrices_unavailable_TLS;co_module_adaptation_evaluated_separately"],
        "acquired_network": False, "acquired_author_modules": True, "rankings_generated": True,
        "model_trained": False, "new_independent_validation": False, "new_default": False,
        "original_paper_weighted_network_reproduced": False, "ranker": protocol["method"],
        "license": "MIT_repository_license_acquired_resource_from_same_fixed_repository",
        "source_git_commit": tree["sha"], "counts": counts, "comparison": deltas,
        "mechanism_validated": False,
        "raw_sha256": {p.name: file_hash(p) for p in raw.iterdir() if p.is_file()},
        "input_sha256": protocol["input_sha256"],
        "output_sha256": {p.relative_to(root).as_posix(): file_hash(p) for folder in (processed, output) for p in folder.rglob("*") if p.is_file() and p != summary_path}}
    lines = ["# 共依赖作者模块：实际固定投影对照", "", "2026-11-26。取得作者固定Git版本的预计算模块并完成本项目共模块投影，未训练模型。原加权矩阵及基因顺序表请求失败，因此没有复现作者完整网络，也没有进行全网络传播。", "",
        "仅用28个已有脂质HPO知识锚。每模块按原唯一符号数量减1校正，排除自身锚贡献；重叠模块累加不是独立实验证据。预测和对照封存后读取既有功能终点。", "", metrics[["assay_id", "method", "measured_genes", "assay_hits", "AP", "top100_hits", "top500_hits", "recall_at_500"]].to_csv(index=False), "",
        "功能评价保留完整实测总体，未映射/无模块者保留零支持并报告同分边界期望。共依赖来自跨癌细胞适应性筛选，不能当作LDL作用、因果调控或独立心血管机制。", "",
        "原加权矩阵TLS失败、作者webtool403记录均保留；没有关闭证书验证或绕过挑战。仓库README标注早期预印本，固定资源与正式论文链接同仓库，但不宣称是最新正式版重算。默认HiPhive与C0未修改。"]
    (output / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["output_sha256"][(output / "report_zh.md").relative_to(root).as_posix()] = file_hash(output / "report_zh.md")
    exclusive_json(summary_path, summary)
    LOGGER.info("stage=co_module_trial modules=%d memberships=%d positive_scores=%d", len(modules), len(membership), counts["positive_scored_genes"])
    return summary
