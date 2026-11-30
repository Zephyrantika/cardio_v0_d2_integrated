"""Independently check a frozen unlabelled case; never contact external services."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_files(folder: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or _hash(path) != expected:
            raise ValueError(f"Output checksum differs: {name}")


def verify(folder: Path) -> dict[str, Any]:
    """Recalculate candidate, selection, overlap and complete-family ORA checks."""
    folder = folder.resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("labels_used") is not False:
        raise ValueError("Comparison is incomplete or used labels")
    _check_files(folder, manifest["output_sha256"])
    if _hash(folder / "contract.json") != manifest["contract_sha256"]:
        raise ValueError("Case contract checksum differs")
    report = Path(manifest["report_directory"])
    if _hash(report / "manifest.json") != manifest["report_manifest_sha256"]:
        raise ValueError("Report manifest checksum differs")
    source = json.loads((report / "manifest.json").read_text(encoding="utf-8"))
    _check_files(report, source["output_sha256"])
    if source.get("known_labels_read_after_prediction_freeze") is not False or (report / "metrics.json").exists():
        raise ValueError("Unlabelled case must not compute recovery metrics")
    contract = json.loads((folder / "contract.json").read_text(encoding="utf-8"))
    root = Path(source["source_data_root"])
    for name, expected in contract["graph"]["input_sha256"].items():
        if _hash(root / name) != expected:
            raise ValueError(f"Graph input checksum differs: {name}")
    primary = pd.read_parquet(report / "primary_ranking.parquet")
    rwr = pd.read_parquet(report / "rwr_ranking.parquet")
    network = pd.read_parquet(report / "mechanism_ranking.parquet")
    if not network.equals(rwr):
        raise ValueError("Zero feedback does not reproduce RWR")
    if set(primary.gene_id) != set(network.gene_id) or primary.gene_id.duplicated().any():
        raise ValueError("Candidate universes differ")
    if primary["rank"].tolist() != list(range(1, len(primary) + 1)):
        raise ValueError("Primary ranks are not complete")
    ordered = primary.assign(numeric_id=primary.gene_id.astype("int64")).sort_values(
        ["scored", "score", "numeric_id"], ascending=[False, False, True], kind="stable",
    )
    if ordered.gene_id.tolist() != primary.gene_id.tolist():
        raise ValueError("Score/tie ordering differs")
    top_k = contract["ordinary_top_k"]
    selected = primary.loc[primary.scored & primary.score.gt(0)].head(top_k)
    frozen = pd.read_parquet(folder / "ordinary_selected_genes.parquet")
    if not selected.reset_index(drop=True).equals(frozen.reset_index(drop=True)):
        raise ValueError("Ordinary gene selection differs")
    metadata = json.loads((folder / "ordinary_enrichment_metadata.json").read_text(encoding="utf-8"))
    tests = pd.read_parquet(folder / "ordinary_enrichment.parquet")
    checks = 0
    for resource, filename, id_column, names_file in (
        ("Reactome", "reactome_gene_pathway.parquet", "pathway_id", "reactome_pathways.parquet"),
        ("GO", "go_gene_annotations.parquet", "go_id", "go_terms.parquet"),
    ):
        settings = metadata["resources"][resource]
        if settings["status"] == "missing":
            if (root / "data/processed" / filename).exists():
                raise ValueError("Previously missing annotation resource changed")
            continue
        path = root / "data/processed" / filename
        if _hash(path) != settings["annotation_sha256"]:
            raise ValueError("Annotation version differs")
        annotations = pd.read_parquet(path)
        annotations["gene_id"] = annotations.gene_id.astype(str)
        clean = annotations.loc[annotations.gene_id.isin(primary.gene_id), ["gene_id", id_column]].drop_duplicates()
        names_path = path.parent / names_file
        if names_path.exists():
            if _hash(names_path) != settings["names_sha256"]:
                raise ValueError("Annotation term version differs")
            terms = pd.read_parquet(names_path)
            flag = "obsolete" if "obsolete" in terms else "is_obsolete"
            if flag in terms:
                clean = clean.loc[~clean[id_column].isin(terms.loc[terms[flag], id_column])]
        background = set(clean.gene_id)
        query = set(selected.gene_id) & background
        groups = {
            str(term): set(rows.gene_id) for term, rows in clean.groupby(id_column)
            if rows.gene_id.nunique() >= contract["effective_parameters"]["statistics"]["annotation_minimum_genes"]
        }
        rows = tests.loc[tests.resource.eq(resource)].set_index("term_id")
        if set(rows.index) != set(groups) or len(background) != settings["annotated_candidate_background"]:
            raise ValueError("Incomplete hypothesis family/background")
        p_values = []
        for term, genes in groups.items():
            row = rows.loc[term]
            overlap = query & genes
            p = float(hypergeom.sf(len(overlap) - 1, len(background), len(genes), len(query))) if query else 1.
            if (
                set(row.overlap_gene_ids) != overlap or row.overlap_gene_count != len(overlap)
                or row.module_eligible_gene_count != len(query)
                or row.term_background_count != len(genes) or row.background_gene_count != len(background)
                or not np.isclose(row.p_value, p, atol=1e-12, rtol=0)
            ):
                raise ValueError("Ordinary enrichment values differ")
            p_values.append((term, p))
        ordered_p = sorted(p_values, key=lambda item: item[1])
        running = 1.
        for index in range(len(ordered_p) - 1, -1, -1):
            term, p = ordered_p[index]
            running = min(running, p * len(ordered_p) / (index + 1))
            if not np.isclose(rows.loc[term].q_value, running, atol=1e-12, rtol=0):
                raise ValueError("Full-family BH adjustment differs")
        checks += len(rows)
    direct = pd.read_parquet(folder / "direct_train_seed_evidence.parquet")
    direct_expected = pd.read_parquet(root / f"data/folds/fold_{source['fold']}/phenotype_gene_edges.parquet")
    direct_expected = direct_expected.loc[direct_expected.hpo_id.isin(contract["hpo_ids"])]
    if not direct.reset_index(drop=True).equals(direct_expected.reset_index(drop=True)):
        raise ValueError("Direct evidence is not the complete query-HPO selection")
    train = set((root / f"data/folds/fold_{source['fold']}/train_diseases.txt").read_text().splitlines())
    if source["disease_id"] in train or any(not set(values) <= train for values in direct.contributing_disease_ids):
        raise ValueError("Direct evidence has non-training disease lineage")
    if not set(direct.hpo_id) <= set(contract["hpo_ids"]):
        raise ValueError("Direct seed evidence uses different HPOs")
    overlap = len(set(selected.gene_id) & set(network.loc[network.score.gt(0)].head(top_k).gene_id))
    if overlap != manifest["diagnostics"]["top_k_gene_overlap"]:
        raise ValueError("Top-K overlap differs")
    store_folder = Path(source["effective_ranking"]["store"])
    store = json.loads((store_folder / "manifest.json").read_text(encoding="utf-8"))
    if (
        _hash(store_folder / "manifest.json") != source["ranking"]["manifest_sha256"]
        or _hash(store_folder / "scores.parquet") != store["scores_sha256"]
    ):
        raise ValueError("Frozen score store checksum differs")
    expected_candidates = sorted(
        pd.read_parquet(root / f"data/folds/fold_{source['fold']}/candidate_gene_universe.parquet")
        .gene_id.astype(str).tolist(), key=int,
    )
    if store["gene_ids"] != expected_candidates or set(expected_candidates) != set(primary.gene_id):
        raise ValueError("Frozen candidate order differs from the fold universe")
    table = pd.read_parquet(
        store_folder / "scores.parquet", columns=["disease_id", "hpo_ids", "hiphive_scores", "scored"],
    )
    query_rows = table.loc[table.disease_id.eq(contract["disease_id"])]
    if len(query_rows) != 1 or list(query_rows.iloc[0].hpo_ids) != contract["hpo_ids"]:
        raise ValueError("Frozen query HPO input differs")
    query_row = query_rows.iloc[0]
    aligned = primary.set_index("gene_id").loc[expected_candidates]
    if (
        not np.array_equal(aligned.score.to_numpy(), np.asarray(query_row.hiphive_scores, dtype=float))
        or not np.array_equal(aligned.scored.to_numpy(), np.asarray(query_row.scored, dtype=bool))
    ):
        raise ValueError("Frozen scores/mapping differ from the complete primary ranking")
    response_checks = 0
    response_path = store_folder / "official_response.json"
    if "official_response_sha256" in store:
        if _hash(response_path) != store["official_response_sha256"]:
            raise ValueError("Official response checksum differs")
        response = json.loads(response_path.read_text(encoding="utf-8"))
        values = {}
        universe = set(primary.gene_id)
        for row in response["results"]:
            gene = str(row.get("geneId"))
            if gene in universe:
                values[gene] = max(values.get(gene, -np.inf), float(row["score"]))
        for row in primary.itertuples():
            if row.scored != (row.gene_id in values) or row.score != values.get(row.gene_id, 0.):
                raise ValueError("Frozen primary score differs from official raw response")
            response_checks += 1
    elif response_path.exists():
        raise ValueError("Official raw response lacks a declared checksum")
    return {
        "status": "complete", "labels_read": False, "external_service_called": False,
        "candidate_count": len(primary), "independent_ordinary_enrichment_checks": checks,
        "frozen_score_candidate_checks": len(primary),
        "raw_response_candidate_checks": response_checks, "top_k_gene_overlap": overlap,
        "bootstrap_or_biological_validation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    args = parser.parse_args()
    destination = args.comparison_dir / "independent_verification.json"
    if destination.exists():
        raise FileExistsError("Refusing to overwrite an existing verification")
    result = verify(args.comparison_dir)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
