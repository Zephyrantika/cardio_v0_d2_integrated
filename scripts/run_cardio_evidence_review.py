"""Audit public evidence reuse and screen the frozen CAD top-100 candidates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from cardio_mechanism_system.evidence_review import (
    audit_publications, canonical_pmid, hiphive_evidence, module_membership,
    numeric_field, publication_role, screen_groups, significant_programs, table_csv,
)
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.evaluation.cardio_optimization import (
    gene_lookups, read_xlsx_sheet, resolve_published_gene, sheet_table,
)

ROOT = Path(__file__).resolve().parents[1]


def document(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def source_table(raw: Path, key: str, sheet: str, required: set[str]) -> pd.DataFrame:
    """Read declared fields and retain source row and workbook identity."""
    result = sheet_table(read_xlsx_sheet(raw / (key + ".xlsx"), sheet), required)
    result["source_key"], result["source_sheet"] = key, sheet
    return result


def map_symbols(frame: pd.DataFrame, column: str, symbols: dict[str, set[str]]) -> pd.DataFrame:
    """Preserve every source row, with unresolved or ambiguous symbols explicit."""
    result = frame.copy()
    mapped = [resolve_published_gene("", str(x), {}, symbols) for x in result[column]]
    result["gene_id"] = [x[0] for x in mapped]
    result["mapping_status"] = [x[1] for x in mapped]
    return result


def sources(raw: Path, data: Path, settings: dict, symbols: dict[str, set[str]],
            studies: pd.DataFrame, lineage: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Extract assays within their measured universe and retain provenance."""
    registry = []
    qc: dict[str, Any] = {}
    used = {canonical_pmid(x) for x in lineage.pmid} - {""}
    inventory = {canonical_pmid(x) for x in studies.pubmedId} - {""}
    for source in settings["sources"]:
        key = source["key"]
        metadata = document(raw / (key + "_metadata.json"))["resultList"]["result"]
        matches = [x for x in metadata if x.get("doi", "").lower() == source["doi"].lower()
                   and x.get("id") == source["pmid"]]
        if len(matches) != 1:
            raise ValueError("Source DOI/PMID not verified: " + key)
        item = matches[0]
        registry.append({**source, "verified_title": item["title"],
            "publication_date": item.get("firstPublicationDate", ""),
            "doi_pmid_metadata_verified": True,
            "overlap_status": publication_role(source["pmid"], used, inventory),
            "disease_gene_validation_approved": False,
            "cohort_overlap": "GWAS_locus_ascertainment_or_genetic_integration_reuses_existing_CAD_studies",
            "pretrained_source_overlap": "not_fully_audited",
            "article_xml_available": (raw / (key + ".xml")).exists(),
            "supplement_available": (raw / (key + ".xlsx")).exists()})
        if (raw / (key + ".xml")).exists():
            tree = ET.parse(raw / (key + ".xml"))
            ids = {x.attrib.get("pub-id-type"): x.text for x in tree.findall(".//article-id")}
            if ids.get("doi") != source["doi"] or ids.get("pmid") != source["pmid"]:
                raise ValueError("Full-text identity mismatch")
    # Direct perturbation readouts and the targeted universe, not inferred CAD genes.
    key = "endothelial_perturbseq_2024"
    endo = map_symbols(source_table(raw, key, "Suppl.Table.8", {"Symbol (in design)",
        "TPM in TeloHAEC control", "FDR DE gene # enrich", "FDR fitness effect"}),
        "Symbol (in design)", symbols)
    for source_column, new in [("TPM in TeloHAEC control", "endothelial_TPM"),
        ("FDR DE gene # enrich", "transcriptome_effect_FDR"),
        ("l2fc DE gene# enrich  (v non-expr.)", "transcriptome_effect_log2fc"),
        ("FDR fitness effect", "fitness_effect_FDR"),
        ("l2fc KD target (edgeR, avg. across all 15 guides)", "knockdown_log2fc")]:
        endo[new] = numeric_field(endo[source_column])
    endo["assay_role"] = "TeloHAEC_CRISPRi_effect_not_CAD_gene_label"
    endo.to_parquet(data / "endothelial_perturbation_universe.parquet", index=False)
    program = map_symbols(source_table(raw, key, "Suppl.Table.12", {
        "Perturbation", "ProgramsRegulated", "ExperimentWideFDR", "IsMultiTarget"}), "Perturbation", symbols)
    program["unambiguous_single_target"] = program.IsMultiTarget.str.lower().eq("false")
    program["significant_program_ids"] = [significant_programs(row.ProgramsRegulated,
        row.ExperimentWideFDR, bool(row.unambiguous_single_target)) for row in program.itertuples(index=False)]
    program["significant_program_readout"] = program.significant_program_ids.map(bool)
    program.to_parquet(data / "endothelial_program_readouts.parquet", index=False)
    qc["endothelial"] = {"input_rows": len(endo), "output_rows": len(endo),
        "unresolved_rows": int(endo.gene_id.isna().sum()), "removed_rows": 0,
        "unique_resolved_genes": int(endo.gene_id.nunique()),
        "program_rows": len(program), "program_unresolved_rows": int(program.gene_id.isna().sum()),
        "multi_target_or_unannotated_program_rows": int((~program.unambiguous_single_target).sum()),
        "published_NA_error_cells_preserved_in_source_columns": int(endo.astype(str).eq("#N/A").sum().sum())}
    # Full cell-specific detected universe, preserving FALSE as assay noninteraction.
    ppi = map_symbols(source_table(raw, "vascular_ppi_2024", "Supplementary Data 8b",
        {"Network name", "Gene", "IsInteractor"}), "Gene", symbols)
    if not ppi.IsInteractor.isin(["TRUE", "FALSE"]).all():
        raise ValueError("Unrecognized PPI assay status")
    ppi["is_interactor"] = ppi.IsInteractor.eq("TRUE")
    ppi["scope"] = "IPMS_interaction_not_CAD_truth_FALSE_is_not_disease_negative"
    ppi.to_parquet(data / "vascular_ppi_detected_universe.parquet", index=False)
    pairs = map_symbols(source_table(raw, "vascular_ppi_2024", "Supplementary Data 8c",
        {"Bait", "GeneName", "CellTypes"}), "GeneName", symbols)
    pairs["bait_gene_id"] = [resolve_published_gene("", str(x), {}, symbols)[0] for x in pairs.Bait]
    graph = ROOT / "data/graphs/evidence_channels/channels_20261023/fold_0/human_complete"
    nodes = pd.read_parquet(graph / "node_map.parquet")
    lookup = {str(row.node_id): i for i, row in enumerate(nodes.itertuples(index=False)) if row.node_type == "gene"}
    adjacency = load_npz(graph / "A_gene_gene.npz").tocsr()
    overlap = []
    for row in pairs.itertuples(index=False):
        a, b = lookup.get(row.bait_gene_id), lookup.get(row.gene_id)
        overlap.append(None if a is None or b is None else bool(adjacency[a, b] > 0 or adjacency[b, a] > 0))
    pairs["pair_present_in_prediction_graph"] = pd.array(overlap, dtype="boolean")
    pairs["same_publication_graph_source_known"] = False
    pairs.to_parquet(data / "vascular_ppi_pair_overlap.parquet", index=False)
    qc["vascular_ppi"] = {"input_rows": len(ppi), "output_rows": len(ppi),
        "removed_rows": 0, "unresolved_rows": int(ppi.gene_id.isna().sum()),
        "pair_rows": len(pairs), "pair_overlap_checked": int(pairs.pair_present_in_prediction_graph.notna().sum()),
        "pairs_already_in_prediction_graph": int(pairs.pair_present_in_prediction_graph.sum()),
        "pair_overlap_unknown": int(pairs.pair_present_in_prediction_graph.isna().sum())}
    # Human gene-level summary from the new paper is derived from MVP genetics.
    smc = map_symbols(source_table(raw, "smc_trajectories_2026", "S-Data 16", {
        "Gene", "TRAIT", "spredixcan_zscore", "tissues_list"}), "Gene", symbols)
    smc["scope"] = "MVP_SPrediXcan_derived_genetic_context_NOT_new_assay_or_independent_GTEx_validation"
    smc["independent_validation"] = False
    smc.to_parquet(data / "smc2026_reused_genetic_context.parquet", index=False)
    qc["smc2026"] = {"input_rows": len(smc), "output_rows": len(smc), "removed_rows": 0,
        "unresolved_rows": int(smc.gene_id.isna().sum()), "independent_validation_records": 0}
    # Candidate joins use measured fields and do not treat absent records as negatives.
    mapped = endo[endo.gene_id.notna()]
    if mapped.gene_id.duplicated().any():
        raise ValueError("Duplicated mapped perturbation targets require review")
    features = mapped[["gene_id", "endothelial_TPM", "transcriptome_effect_FDR",
        "transcriptome_effect_log2fc", "fitness_effect_FDR", "knockdown_log2fc"]].copy()
    features["endothelial_assayed"] = True
    pg = program[program.gene_id.notna() & program.significant_program_readout].groupby("gene_id").agg(
        significant_single_target_programs=("significant_program_ids", lambda x: sorted({n for names in x for n in names})))
    features = features.merge(pg, on="gene_id", how="left", validate="one_to_one")
    for network, prefix in [("COMBINED_EC", "ppi_EC"), ("COMBINED_SMC", "ppi_SMC")]:
        subset = ppi[ppi["Network name"].eq(network) & ppi.gene_id.notna()]
        if subset.gene_id.duplicated().any():
            raise ValueError("Duplicate genes in combined PPI universe")
        subset = subset[["gene_id", "is_interactor"]].rename(columns={"is_interactor": prefix + "_interactor"})
        subset[prefix + "_detected"] = True
        features = features.merge(subset, on="gene_id", how="outer", validate="one_to_one")
    return pd.DataFrame(registry), {"qc": qc, "features": features}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cardio_evidence_review.yaml")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out, data, raw = (ROOT / settings[x] for x in ("output", "processed", "raw"))
    if (out / "screening_freeze.json").exists():
        raise FileExistsError("Evidence review already frozen")
    # Only incomplete attempts can resume; the freeze above prohibits overwrites.
    data.mkdir(parents=True, exist_ok=True)
    parent, fd, baseline = (ROOT / settings[x] for x in ("fusion_run", "fusion_data", "baseline_run"))
    protocol = document(out / "protocol.json")
    if file_hash(parent / "completion_manifest.json") != protocol["fusion_completion_sha256"]:
        raise ValueError("Parent completion manifest changed")
    # Verify every frozen parent artifact and source file before use.
    for section in ("code_sha256", "artifact_sha256"):
        for path, digest in document(parent / "completion_manifest.json")[section].items():
            if file_hash(Path(path)) != digest:
                raise ValueError("Changed parent artifact: " + path)
    candidates = pd.read_parquet(ROOT / settings["candidates"])
    _, symbols = gene_lookups(candidates)
    methods = settings["candidate_methods"]
    ranks = [pd.read_parquet(parent / "rankings" / (method + "_top100.parquet")) for method in methods]
    combined = pd.concat([d.assign(method=m) for d, m in zip(ranks, methods)], ignore_index=True)
    genes = set(combined.gene_id.astype(str))
    studies = pd.read_parquet(fd / "l2g_study_inventory.parquet")
    lineage = pd.read_parquet(fd / "l2g_record_lineage.parquet")
    validation = pd.read_parquet(ROOT / settings["legacy_validation"])
    publication = audit_publications(validation, studies, lineage)
    publication.to_parquet(data / "validation_publication_audit.parquet", index=False)
    roles = studies.copy()
    used_counts = lineage.groupby("study_id").size()
    roles["prediction_lineage_rows"] = roles.id.map(used_counts).fillna(0).astype(int)
    roles["source_role"] = np.where(roles.prediction_lineage_rows.gt(0),
        "consumed_prediction_source_not_validation", "inventory_only_not_independently_cleared")
    roles["independent_validation_approved"] = False
    roles.to_parquet(data / "all_l2g_study_roles.parquet", index=False)
    response = document(ROOT / settings["hiphive_response"])
    anchors = hiphive_evidence(response, genes, "HP:0001677")
    anchors.to_parquet(data / "hiphive_returned_evidence_anchors.parquet", index=False)
    registry, external = sources(raw, data, settings, symbols, studies, lineage)
    registry.to_parquet(data / "functional_source_registry.parquet", index=False)
    frame = candidates[candidates.gene_id.isin(genes)][["gene_id", "gene_symbol"]].copy()
    for solver, name in [("clamped", "all_candidate_modules.parquet"), ("rwr", "rwr_candidate_modules.parquet")]:
        frame = frame.merge(module_membership(pd.read_parquet(baseline / name), solver), on="gene_id", how="left", validate="one_to_one")
        bg = pd.read_parquet(parent / (solver + "_background_adjusted.parquet"))
        bg = bg.rename(columns={x: solver + "_" + x for x in bg.columns if x != "gene_id"})
        frame = frame.merge(bg, on="gene_id", how="left", validate="one_to_one")
    paths = pd.read_parquet(parent / "fusion_mechanism_paths.parquet")
    frame = frame.merge(paths[["gene_id", "node_ids", "path_cost", "scope"]].rename(columns={
        "node_ids": "model_path", "scope": "model_path_scope"}), on="gene_id", how="left", validate="one_to_one")
    frame["has_model_path"] = frame.model_path.map(lambda x: isinstance(x, (list, np.ndarray)))
    audit = pd.read_parquet(parent / "fusion_mechanism_path_audit.parquet").set_index("gene_id").reason
    frame["path_missing_reason"] = frame.gene_id.map(audit)
    sensitivity = pd.read_parquet(baseline / "node_sensitivity.parquet")[["gene_id", "signed_support_delta", "relative_support_delta"]]
    frame = frame.merge(sensitivity, on="gene_id", how="left", validate="one_to_one")
    frame["node_sensitivity_measured"] = frame.relative_support_delta.notna()
    frame = frame.merge(external["features"], on="gene_id", how="left", validate="one_to_one")
    direct = anchors[(anchors.evidence_channel == "phenotypeEvidence") &
                     (anchors.organism == "HUMAN") & anchors.query_exact_phenotype_match]
    frame["hiphive_existing_human_exact_match"] = frame.gene_id.isin(direct.gene_id)
    frame["hiphive_exact_match_disease_ids"] = frame.gene_id.map(direct.groupby("gene_id").disease_id.agg(lambda x: sorted(set(x))))
    frame["screen_group"] = screen_groups(frame)
    frame["independent_validation_approved"] = False
    frame["tissue_support_scope"] = "assay_context_only_not_independent_GTEx_validation"
    # Preserve the original method ranks and channel contributions without reranking.
    long = combined.merge(frame.drop(columns="gene_symbol"), on="gene_id", how="left", validate="many_to_one")
    long = long.sort_values(["method", "rank"], kind="stable")
    long.to_parquet(data / "candidate_screening_long.parquet", index=False)
    wide = frame.copy()
    for method, rank in zip(methods, ranks):
        wide[method + "_rank"] = wide.gene_id.map(rank.set_index("gene_id")["rank"])
    wide.to_parquet(data / "candidate_screening_union.parquet", index=False)
    for method in methods:
        table_csv(long[long.method.eq(method)]).to_csv(out / (method + "_top100_screening.csv"), index=False, encoding="utf-8-sig")
    table_csv(wide).to_csv(out / "candidate_screening_union.csv", index=False, encoding="utf-8-sig")
    table_csv(publication).to_csv(out / "validation_publication_audit.csv", index=False, encoding="utf-8-sig")
    summary = {"candidate_rows": len(combined), "candidate_union": len(genes),
        "removed_candidate_rows": 0, "unresolved_candidate_ids": int(long.gene_symbol.isna().sum()),
        "same_publication_validation_papers_blocked": int(publication.independence_decision.str.startswith("blocked").sum()),
        "validation_papers_pending": int(publication.independence_decision.str.startswith("pending").sum()),
        "validation_papers_total": len(publication), "approved_independent_validation_records": 0,
        "new_recall_or_accuracy_claim": False, "rankings_modified": False,
        "candidate_union_path_coverage": int(frame.has_model_path.sum()),
        "candidate_union_existing_human_exact_matches": int(frame.hiphive_existing_human_exact_match.sum()),
        "candidate_union_node_sensitivity_measured": int(frame.node_sensitivity_measured.sum()),
        "assay_qc": external["qc"], "by_method": {}}
    for method in methods:
        f = long[long.method.eq(method)]
        summary["by_method"][method] = {"candidates": len(f), "groups": f.screen_group.value_counts().to_dict(),
            "paths": int(f.has_model_path.sum()), "existing_human_exact_matches": int(f.hiphive_existing_human_exact_match.sum()),
            "endothelial_assayed": int(f.endothelial_assayed.fillna(False).sum()),
            "endothelial_significant_single_target_program_readout": int(f.significant_single_target_programs.map(lambda x: isinstance(x, (list, np.ndarray)) and len(x) > 0).sum()),
            "ppi_EC_interactors": int(f.ppi_EC_interactor.fillna(False).sum()),
            "ppi_SMC_interactors": int(f.ppi_SMC_interactor.fillna(False).sum())}
    write_json(out / "summary.json", summary)
    code = [args.config, Path(__file__), ROOT / "scripts/fetch_cardio_review_sources.py",
            ROOT / "src/cardio_mechanism_system/evidence_review.py"]
    inputs = list(raw.glob("*")) + [ROOT / settings[x] for x in ("candidates", "hiphive_response", "legacy_validation")]
    inputs += [parent / "completion_manifest.json", out / "protocol.json"]
    write_json(out / "screening_freeze.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": {str(p.resolve()): file_hash(p) for p in code},
        "input_sha256": {str(p.resolve()): file_hash(p) for p in inputs if p.is_file()},
        "artifact_sha256": {str(p.resolve()): file_hash(p) for p in [*data.glob("*.parquet"), *out.glob("*.csv"), out / "summary.json"]},
        "independent_validation_records": 0, "no_new_ranking": True})
    configure_logger().info("stage=cardio_evidence_review_frozen candidates=%s papers=%s", len(genes), len(publication))


if __name__ == "__main__":
    main()
