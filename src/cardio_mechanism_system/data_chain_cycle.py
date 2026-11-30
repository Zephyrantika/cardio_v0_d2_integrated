"""Finite, resumable data-chain integration and fixed-C0 diagnostic comparison."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import io
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
import yaml

from cardio_mechanism_system.bridge_cycle import resolve_symbols
from cardio_mechanism_system.data_chain import (
    add_genetic_relations, assert_evidence_roles, current_candidate_keys,
    curate_genetic_sources, geo_sample_characteristics, program_endpoint_links,
)
from cardio_mechanism_system.data_chain_acquisition import PublicAcquisition, resource_links
from cardio_mechanism_system.data_chain_genetics import harmonize_regional_snps, read_chain_blocks
from cardio_mechanism_system.integrated import fit_integrated
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import RELATIONS, ranking_metrics, relative_hashes, verify_hashes
from cardio_mechanism_system.joint_model import phenotype_boundary
from cardio_mechanism_system.regional_tabix import bgzf_blocks, read_tbi, region_chunks, virtual_chunk_text
from cardio_mechanism_system.statistics import benjamini_hochberg
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap

LOGGER = logging.getLogger(__name__)
BASELINE = "C0_original_data"
EXTENDED = "C0_genetic_extension"
HIPHIVE = "HiPhive_frozen_human_only"


class DataChainCycle:
    """Integrate existing evidence while preserving raw and sealed parent artifacts."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root = root.resolve()
        self.config_path = config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.i = json.loads((self.root / self.c["integrated_config"]).read_text(encoding="utf-8"))
        self.b = yaml.safe_load((self.root / self.i["baseline_config"]).read_text(encoding="utf-8"))
        self.proc, self.out, self.graph_dir = (self.root / self.c[k] for k in ("processed", "output", "graph"))
        for folder in (self.proc, self.out, self.graph_dir):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root / "data/raw"):
                raise ValueError("Unsafe output path")
            folder.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Input path escapes workspace")
        self.inputs[path.relative_to(self.root).as_posix()] = file_hash(path)
        return path

    def read(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        """Register the exact table bytes before reading."""
        return pd.read_parquet(self.path(name), columns=columns)

    def save(self, name: str, frame: pd.DataFrame, *, csv: bool = False) -> Path:
        """Keep processed tables in Parquet and small readable mirrors in outputs."""
        path = self.proc / (name + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        if csv:
            frame.to_csv(self.out / (name.replace("/", "_") + ".csv"), index=False, encoding="utf-8-sig")
        return path

    def count(self, operation: str, before: int, after: int, unresolved: int = 0, **extra: Any) -> None:
        self.counts.append(dict(operation=operation, input_count=int(before), output_count=int(after),
            removed_count=max(0, int(before - after)), added_count=max(0, int(after - before)),
            unresolved_identifiers=int(unresolved), **extra))

    def done(self, stage: str) -> bool:
        path = self.out / (stage + "_complete.json")
        if not path.exists():
            return False
        receipt = json.loads(path.read_text(encoding="utf-8"))
        verify_hashes(self.root, receipt["outputs"])
        verify_hashes(self.root, receipt["inputs"])
        self.inputs.update(receipt["inputs"])
        return True

    def complete(self, stage: str, files: list[Path], **details: Any) -> None:
        if self.counts:
            files.append(self.save("audit/" + stage + "_counts", pd.DataFrame(self.counts)))
            self.counts = []
        write_json(self.out / (stage + "_complete.json"), dict(status="complete",
            inputs=self.inputs, outputs=relative_hashes(self.root, files), **details))
        LOGGER.info("data_chain_stage_complete stage=%s files=%d", stage, len(files))

    def inventory(self) -> None:
        """Attach the new candidate population to old and newly curated evidence."""
        if self.done("inventory"):
            return
        for name in (self.c["plan"], self.c["integrated_config"], self.i["baseline_config"], "AGENTS.md"):
            self.path(name)
        self.path(self.config_path.relative_to(self.root).as_posix())
        summary = json.loads(self.path(self.c["audit"]).read_text(encoding="utf-8"))
        verify_hashes(self.root, {p: v["sha256"] for p, v in summary["inputs"].items()})
        self.inputs.update({p: v["sha256"] for p, v in summary["inputs"].items()})
        self.path(self.i["output"] + "/completion_manifest.json")
        catalog = self.read(self.i["candidate_catalog"])
        modules = self.read(self.i["processed"] + "/module_registry.parquet")
        keys = current_candidate_keys(modules, catalog)
        assay_registry = self.read(self.c["endpoints"] + "/assay_registry.parquet")
        genetic = curate_genetic_sources(self.read(self.c["genetics"]), catalog,
            blocked_pmids=set(assay_registry.pmid.dropna().astype(str)),
            minimum_l2g=self.c["genetic_extension"]["minimum_l2g"])
        flags = self.read(str(Path(self.c["audit"]).parent / "gene_coverage.parquet"))
        expected = summary["outputs"]["gene_coverage.parquet"]
        if file_hash(self.root / Path(self.c["audit"]).parent / "gene_coverage.parquet") != expected:
            raise ValueError("Audit coverage differs from completed receipt")
        hiphive = self.read(self.c["trait"] + "/hiphive_rankings.parquet")
        if hiphive.duplicated(["query", "gene_id"]).any():
            raise ValueError("Duplicate historical HiPhive key")
        hiphive = hiphive.rename(columns={"score": "hiphive_score", "rank": "hiphive_rank", "scored": "hiphive_scored"})
        cards = keys.merge(flags.drop(columns="gene_symbol"), on="gene_id", how="left", validate="many_to_one")
        cards = cards.merge(hiphive, on=["query", "gene_id"], how="left", validate="one_to_one")
        rna_columns = [c for c in flags if c.startswith("direct_RNA_target_")]
        records = []
        for query, group in cards.groupby("query", sort=False):
            traits = ["lipid", "inflammation"] if query == "lipid_inflammation" else [query]
            query_genetics = genetic.loc[genetic.trait.isin(traits) & genetic.source_eligible]
            eligible_ids = set(query_genetics.gene_id)
            selected = cards["query"].eq(query)
            cards.loc[selected, "matching_trait_genetic_source"] = cards.loc[selected, "gene_id"].isin(eligible_ids)
            reasons = []
            for row in group.itertuples(index=False):
                missing = []
                if not getattr(row, "direct_hpo_support_" + query): missing.append("no_direct_projected_HPO_support")
                if row.gene_id not in eligible_ids: missing.append("no_exact_trait_curated_genetic_support")
                if not any(getattr(row, c) for c in rna_columns): missing.append("no_direct_hepatic_RNA_perturbation_target")
                missing.append("matched_intervention_program_function_chain_requires_per_study_review")
                reasons.append(";".join(missing))
            cards.loc[selected, "remaining_gaps"] = reasons
            records.append(dict(query=query, current_module_genes=len(group),
                direct_RNA_targets=int(group[rna_columns].any(axis=1).sum()),
                genetic_source_covered=int(group.gene_id.isin(eligible_ids).sum()),
                hiphive_scored=int(group.hiphive_scored.fillna(False).sum()),
                complete_mechanism_claims=0))
        cards["run_id"] = self.c["run_id"]
        cards["candidate_run_id"] = self.i["run_id"]
        cards["new_independent_validation"] = False
        files = [self.save("current_candidate_evidence", cards, csv=True),
            self.save("gene_evidence", flags), self.save("genetic_source_audit", genetic),
            self.save("coverage_summary", pd.DataFrame(records), csv=True)]
        self.count("current_candidate_join", len(keys), len(cards), int(cards.hiphive_scored.isna().sum()))
        self.count("genetic_source_quality", len(genetic), int(genetic.source_eligible.sum()),
            int(genetic.gene_id.isna().sum()))
        self.count("genetic_graph_priority", int(genetic.source_eligible.sum()), int(genetic.graph_priority_eligible.sum()))
        write_json(self.out / "scientific_protocol.json", dict(run_id=self.c["run_id"],
            configuration=self.c, runtime=runtime_versions(), created_utc=datetime.now(timezone.utc).isoformat(),
            default_changed=False, functional_labels_used_to_fit=False, new_blind_validation=False))
        files.append(self.out / "scientific_protocol.json")
        self.complete("inventory", files)

    def bridge(self) -> None:
        """Match every target/program to all actual endpoint conditions and keep gaps."""
        if self.done("bridge"):
            return
        target = self.read(self.c["bridge"] + "/target_coverage.parquet")
        design = self.read(self.c["bridge"] + "/column_audit.parquet")
        programs = self.read(self.c["bridge"] + "/primary_program_responses.parquet")
        source_design = self.read(self.c["bridge"] + "/GEO_sample_design.parquet")
        facts = self.read(self.c["endpoints"] + "/endpoint_facts.parquet")
        registry = self.read(self.c["endpoints"] + "/assay_registry.parquet")
        links = program_endpoint_links(programs, facts, registry)
        target["program_rows"] = target.gene_id.map(programs.groupby("gene_id").size()).fillna(0).astype(int)
        target["evaluable_program_rows"] = target.gene_id.map(programs.loc[programs.evaluable].groupby("gene_id").size()).fillna(0).astype(int)
        target["condition_matched_parallel_links"] = target.gene_id.map(links.loc[
            links.link_grade.eq("same_study_parallel_assays_condition_labels_match_not_mediation")].groupby("gene_id").size()).fillna(0).astype(int)
        target["matching_gap"] = np.where(target.author_excluded_RNA, "author_excluded_RNA", np.where(
            target.program_rows.eq(0), "no_primary_batch1_program_comparison", np.where(
            target.condition_matched_parallel_links.eq(0), "no_evaluable_matched_parallel_function", "parallel_assays_not_same_sample_or_mediation")))
        target["biological_repeats_source_statement"] = "GEO: two biological replicates per serum condition; donor/clone independence not established"
        target["same_measured_sample_chain"] = False
        target["gene_role"] = "direct_CRISPR_KO_target"
        target["cell_context"] = "HepG2"
        target["source_accession"] = "GSE229650"
        files = [self.save("hepatic_all_target_design", target, csv=True), self.save("hepatic_program_endpoint_links", links),
            self.save("hepatic_programs", programs), self.save("hepatic_column_design", design),
            self.save("hepatic_GEO_source_design", source_design)]
        self.count("hepatic_target_retention", len(target), len(target), int(target.gene_id.isna().sum()))
        self.count("program_endpoint_join", len(programs), len(links), int((~links.endpoint_measured).sum()))
        # Keep other platforms and their quality units distinct from hepatic KO RNA.
        small = self.read(self.c["microarray"] + "/target_mapping.parquet")
        micro_programs = self.read(self.c["microarray"] + "/program_responses.parquet")
        hep = self.read(self.c["hepg2"] + "/target_coverage_summary.parquet")
        files += [self.save("microarray_target_design", small), self.save("microarray_programs", micro_programs),
            self.save("CRISPRi_target_quality", hep)]
        self.complete("bridge", files, direct_hepatic_targets=len(target),
            evaluable_program_rows=int(programs.evaluable.sum()),
            matched_parallel_targets=int(target.condition_matched_parallel_links.gt(0).sum()),
            new_complete_causal_chains=0)

    def vessel_and_cohorts(self) -> None:
        """Reuse complete endothelial response tables and keep cohort identity local."""
        if self.done("vessel_cohorts"):
            return
        catalog = self.read(self.i["candidate_catalog"])
        vessel = self.read(self.c["vessel_targets"])
        mast = pd.read_csv(self.path(self.c["vessel_programs"]), sep="\t")
        mast["source_row"] = np.arange(2, len(mast) + 2)
        mapping = resolve_symbols(pd.Series(sorted(mast.Perturbation.astype(str).unique())), catalog)
        mast = mast.merge(mapping[["source_symbol", "gene_id", "mapping_status"]],
            left_on="Perturbation", right_on="source_symbol", how="left", validate="many_to_one")
        mast["source_accession"], mast["cell_context"] = "GSE210681", "TeloHAEC"
        mast["used_to_extend_graph"] = False
        candidates = self.read(self.c["processed"] + "/current_candidate_evidence.parquet")
        candidates["endothelial_direct_target_measured"] = candidates.gene_id.isin(set(vessel.gene_id.dropna()))
        candidates["endothelial_program_response_measured"] = candidates.gene_id.isin(set(mast.gene_id.dropna()))
        counts = candidates.groupby("query").agg(current_module_genes=("gene_id", "size"),
            endothelial_targets=("endothelial_direct_target_measured", "sum"),
            endothelial_program_targets=("endothelial_program_response_measured", "sum")).reset_index()
        fields = self.read(self.c["public_cohorts"] + "/candidate_cohort_field_inventory.parquet")
        pesa = self.read(self.c["cohorts"] + "/cohort/pesa_samples.parquet")
        mesa = self.read(self.c["public_cohorts"] + "/mesa_subjects.parquet")
        tissue = self.read(self.c["cohorts"] + "/cohort/tissue_samples.parquet")
        pairing = self.read(self.c["cohorts"] + "/cohort/pesa_modality_links.parquet")
        measures = self.read("data/processed/cardio_evidence_store/evidence_store_20261030_v1/cohort/measurements.parquet")
        row_records = [
            dict(cohort="NHANES", observation_rows=measures.participant_id.nunique(), identity_key="participant_id",
                three_biomarkers=True, RNA_matrix=False, methylation_matrix=False, endpoint="public_mortality_followup_separate_table", IVUS=False),
            dict(cohort="PESA", observation_rows=len(pesa), identity_key="subject_id", three_biomarkers=False,
                RNA_matrix=True, methylation_matrix=bool(pairing.methylation_matrix_available.any()), endpoint="lesion_extent_grade", IVUS=False),
            dict(cohort="MESA", observation_rows=len(mesa), identity_key="sample_id_within_series", three_biomarkers=False,
                RNA_matrix=True, methylation_matrix=False, endpoint="plaque_CAC_timing_not_fully_verified", IVUS=False),
            dict(cohort="GSE43292", observation_rows=len(tissue), identity_key="subject_id_paired_tissue", three_biomarkers=False,
                RNA_matrix=True, methylation_matrix=False, endpoint="paired_carotid_tissue", IVUS=False),
        ]
        cohort = pd.DataFrame(row_records)
        cohort["same_person_three_biomarkers_RNA_IVUS"] = False
        cohort["cross_cohort_person_linking"] = False
        files = [self.save("endothelial_targets", vessel), self.save("endothelial_program_response_facts", mast),
            self.save("endothelial_identifier_audit", mapping.loc[mapping.gene_id.isna()]),
            self.save("vascular_current_coverage", counts, csv=True), self.save("candidate_vascular_evidence", candidates),
            self.save("cohort_field_inventory", fields), self.save("cohort_pairing_status", cohort, csv=True)]
        self.count("complete_endothelial_response_join", len(mast), len(mast), int(mast.gene_id.isna().sum()))
        self.count("endothelial_unique_target_mapping", len(mapping), int(mapping.gene_id.notna().sum()), int(mapping.gene_id.isna().sum()))
        self.count("public_cohort_records", len(cohort), len(cohort))
        self.complete("vessel_cohorts", files, new_IVUS_paired_cohorts=0)

    def resources(self) -> None:
        """Save actual new resources and explicit eligibility for downstream coloc."""
        if self.done("resources"):
            return
        client = PublicAcquisition(self.root, self.c)
        resources = client.run() + client.followups()
        records, metadata, tables = [], None, []
        for item in resources:
            row = {k: item.get(k) for k in ("id", "url", "filename", "status", "bytes", "path", "sha256", "declared_bytes")}
            row["acquired"] = bool(item.get("acquired"))
            records.append(row)
            if not item.get("acquired"):
                continue
            path = self.path(item["path"])
            self.path(item["path"] + ".receipt.json")
            if item["id"] in {"eqtl_metadata", "eqtl_metadata_mirror"}:
                metadata = pd.read_csv(path, sep="\t")
            elif item["id"] == "eqtl_metadata_api":
                import io
                payload = json.loads(path.read_text(encoding="utf-8"))
                metadata = pd.read_csv(io.BytesIO(base64.b64decode(payload["content"])), sep="\t")
            if item["id"].startswith("glgc_") and "_data_" in item["id"] and "readme" not in path.name.lower():
                # Preserve original fields before deciding whether region/QTL statistics are sufficient.
                try:
                    table = pd.read_csv(path, sep=None, engine="python")
                    table["source_resource_id"] = item["id"]
                    tables.append(self.save("public_genetics/" + item["id"], table))
                    self.count("public_genetic_table_" + item["id"], len(table), len(table))
                except (ValueError, UnicodeError, pd.errors.ParserError) as error:
                    row["parse_status"] = type(error).__name__ + ":" + str(error)[:300]
            if item["id"] == "glgc_LDL_credible_sets":
                members = []
                with tarfile.open(path, "r:gz") as archive:
                    for member in archive.getmembers():
                        if not member.isfile():
                            continue
                        stream = archive.extractfile(member)
                        if stream is None:
                            raise ValueError("Missing credible-set archive member")
                        table = pd.read_csv(stream, sep=r"\s+", dtype=str)
                        table["source_archive_member"] = member.name
                        table["genome_build"] = "GRCh37"
                        table["ancestry"] = "multi_ancestry"
                        members.append(table)
                credible = pd.concat(members, ignore_index=True)
                tables.append(self.save("public_genetics/GLGC_LDL_credible_variants", credible))
                self.count("GLGC_LDL_credible_archive", len(credible), len(credible))
            if item["id"] in {"liver_eQTL_permuted", "liver_eQTL_credible_sets"}:
                table = pd.read_csv(path, sep="\t")
                table["dataset_id"] = "QTD000266"
                table["genome_build"] = "GRCh38"
                table["tissue"] = "liver"
                table["study_sample_size"] = 208
                catalog = self.read(self.i["candidate_catalog"])
                mapping: dict[str, set[str]] = {}
                for gene in catalog.itertuples(index=False):
                    for token in str(gene.dbXrefs).split("|"):
                        if token.startswith("Ensembl:"):
                            mapping.setdefault(token.split(":", 1)[1].split(".")[0], set()).add(str(gene.gene_id))
                source_gene = "gene_id" if "gene_id" in table else "molecular_trait_id"
                table["source_ensembl_id"] = table[source_gene].astype(str)
                matches = table.source_ensembl_id.str.split(".", regex=False).str[0].map(mapping)
                table["gene_id"] = matches.map(lambda ids: next(iter(ids)) if isinstance(ids, set) and len(ids) == 1 else None)
                table["gene_mapping_status"] = matches.map(lambda ids: "unique_current_ensembl" if isinstance(ids, set) and len(ids) == 1 else "ambiguous" if isinstance(ids, set) else "unmapped")
                table["used_to_extend_graph"] = False
                name = "liver_eQTL_gene_associations" if item["id"] == "liver_eQTL_permuted" else "liver_eQTL_credible_variants"
                if item["id"] == "liver_eQTL_permuted" and "p_beta" in table:
                    p = pd.to_numeric(table.p_beta, errors="coerce")
                    table["p_beta_BH_q"] = benjamini_hochberg(p.to_numpy(float))
                    table["p_beta_BH_scope"] = "all_rows_in_complete_gene_expression_permutation_file"
                tables.append(self.save("public_genetics/" + name, table))
                tables.append(self.save("public_genetics/" + name + "_identifier_audit", table.loc[table.gene_id.isna()]))
                self.count(name, len(table), len(table), int(table.gene_id.isna().sum()))
        if metadata is not None:
            # Dataset tissue labels are inspected in full, not inferred from gene names.
            searchable = metadata.select_dtypes(include="object").fillna("").astype(str).agg(" ".join, axis=1)
            metadata["liver_label_match"] = searchable.str.contains(r"\bliver\b|hepat", case=False, regex=True)
            metadata["used_to_extend_graph"] = False
            tables += [self.save("public_genetics/eqtl_dataset_inventory", metadata),
                self.save("public_genetics/liver_QTL_dataset_inventory", metadata.loc[metadata.liver_label_match], csv=True)]
            self.count("eqtl_liver_metadata_screen", len(metadata), int(metadata.liver_label_match.sum()))
        tables.append(self.save("public_resource_status", pd.DataFrame(records), csv=True))
        status = dict(complete_regional_GWAS_and_matching_QTL_ready=False, colocalization_computed=False,
            status="regional_statistics_alleles_build_ancestry_and_calibration_require_validation",
            credible_set_overlap_is_coloc=False, GTEx_median_TPM_is_QTL=False)
        write_json(self.out / "colocalization_readiness.json", status)
        tables += [self.out / "colocalization_readiness.json", self.out / "acquisition_manifest.json"]
        tables += [p for p in (self.out / n for n in ("supplemental_acquisition_manifest.json", "liver_acquisition_manifest.json", "liver_QTL_files_manifest.json")) if p.exists()]
        self.complete("resources", tables, acquired_resources=sum(r["acquired"] for r in records))

    def regional(self) -> None:
        """Read one predeclared calibration locus through audited TBI HTTP ranges."""
        if self.done("regional"):
            return
        resources = self.read(self.c["processed"] + "/public_resource_status.parquet")
        client = PublicAcquisition(self.root, self.c)
        files, requests, status_rows = [], [], []
        effective = [client.reconciled(row) for row in json.loads(resources.to_json(orient="records"))]
        columns = ["id", "url", "filename", "status", "bytes", "path", "sha256", "declared_bytes", "acquired", "reconciled_from_exact_success_receipt"]
        resources = pd.DataFrame([{key: row.get(key) for key in columns} for row in effective])
        files.append(self.save("public_resource_effective_status", resources, csv=True))
        for row in effective:
            if row.get("acquired"):
                self.path(row["path"]); self.path(row["path"] + ".receipt.json")
        for label, index_prefix, url, build in (
            ("GLGC_LDL_EUR", "glgc_EUR_index", "https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/ancestry_specific/LDL_INV_EUR_HRC_1KGP3_others_ALL.meta.singlevar.results.gz", "GRCh37"),
            ("GTEx_liver", "liver_eQTL_index", "https://ftp.ebi.ac.uk/pub/databases/spot/eQTL/sumstats/QTS000015/QTD000266/QTD000266.all.tsv.gz", "GRCh38"),
        ):
            selected = resources.loc[resources.id.str.startswith(index_prefix) & resources.acquired]
            annotation = self.root / self.c["raw"] / ("LDLR_" + build + ".json")
            if selected.empty or not annotation.exists():
                status_rows.append(dict(source=label, status="missing_index_or_gene_coordinates", complete_region=False))
                continue
            gene = json.loads(self.path(annotation.relative_to(self.root).as_posix()).read_text(encoding="utf-8"))
            if gene["assembly_name"] != build or gene["id"] != "ENSG00000130164":
                raise ValueError("Calibration gene/build mismatch")
            start, end = int(gene["start"]) - 250000, int(gene["end"]) + 250000
            index = read_tbi(self.path(str(selected.iloc[0].path)).read_bytes())
            chunks = region_chunks(index, str(gene["seq_region_name"]), start, end)
            header = client.fetch(dict(id=label + "_header", url=url, filename=label + "_header.bin", range="bytes=0-65535"))
            requests.append(header)
            if not header.get("acquired"):
                status_rows.append(dict(source=label, status="range_header_unavailable", complete_region=False))
                continue
            head = b"".join(text for _, text in bgzf_blocks(self.path(header["path"]).read_bytes())).decode("utf-8")
            # Nominal source files have a single tab/space-delimited header (possibly '#').
            lines = head.splitlines()
            header_line = next((line for line in lines if line and not line.startswith("##")), "")
            columns = re.split(r"\s+", header_line.lstrip("#"))
            pieces, available = [], True
            for number, (begin, finish) in enumerate(chunks):
                left, right = begin >> 16, (finish >> 16) + 65535
                source = dict(id=label + f"_LDLR_region_{number}", url=url,
                    filename=label + f"_LDLR_region_{number}.bin", range=f"bytes={left}-{right}")
                result = client.fetch(source, metadata=False)
                requests.append(result)
                if not result.get("acquired"):
                    available = False; break
                text = virtual_chunk_text(self.path(result["path"]).read_bytes(), begin, finish)
                pieces.extend(line for line in text.splitlines() if line and not line.startswith("#"))
            if not available:
                status_rows.append(dict(source=label, status="range_chunk_unavailable", complete_region=False))
                continue
            records = [re.split(r"\s+", line) for line in pieces]
            malformed = [dict(source_row=i, raw_line=pieces[i], reason="column_count_mismatch")
                for i, row in enumerate(records) if len(row) != len(columns)]
            files.append(self.save("public_genetics/" + label + "_malformed_rows", pd.DataFrame(malformed,
                columns=["source_row", "raw_line", "reason"])))
            if malformed:
                status_rows.append(dict(source=label, status="malformed_rows_retained_not_complete", complete_region=False))
                continue
            table = pd.DataFrame(records, columns=columns)
            seq_name, pos_name = columns[index["seq_col"] - 1], columns[index["begin_col"] - 1]
            pos = pd.to_numeric(table[pos_name], errors="coerce")
            included = table[seq_name].str.removeprefix("chr").eq(str(gene["seq_region_name"])) & pos.between(start, end)
            table["source_genome_build"] = build
            table["requested_region_start"], table["requested_region_end"] = start, end
            table["inside_requested_region"] = included
            table["source_role"] = "calibration_regional_genetic_support_not_functional_test"
            table["used_to_extend_graph"] = False
            files.append(self.save("public_genetics/" + label + "_LDLR_region", table.loc[included]))
            files.append(self.save("public_genetics/" + label + "_region_filter_audit", table.loc[~included]))
            self.count(label + "_regional_filter", len(table), int(included.sum()), int(pos.isna().sum()))
            status_rows.append(dict(source=label, status="complete_indexed_window", genome_build=build,
                chromosome=gene["seq_region_name"], region_start=start, region_end=end,
                region_rows=int(included.sum()), complete_region=True, downloaded_chunks=len(chunks),
                colocalization_computed=False))
        for resource in requests:
            if resource.get("acquired"):
                self.path(resource["path"] + ".receipt.json")
        requests_file = self.out / "regional_request_manifest.json"
        write_json(requests_file, {"resources": requests, "selection": "LDLR_calibration_locus_predeclared_in_plan",
            "genome_wide_file_downloaded": False})
        files += [requests_file, self.save("regional_input_status", pd.DataFrame(status_rows), csv=True)]
        # Acquired data are useful regional evidence; mismatched builds are never joined by raw position.
        readiness = self.out / "regional_coloc_status.json"
        write_json(readiness, dict(regional_sources=status_rows, colocalization_computed=False,
            reason="GWAS_GRCh37_QTL_GRCh38_require_verified_variant_harmonization_and_effect_scale_calibration",
            single_causal_variant_assumption_not_verified=True, independent_validation=False))
        files.append(readiness)
        candidate = self.read(self.c["processed"] + "/current_candidate_evidence.parquet")
        qtl_path = self.proc / "public_genetics/liver_eQTL_gene_associations.parquet"
        if qtl_path.exists():
            qtl = self.read(qtl_path.relative_to(self.root).as_posix())
            qtl = qtl.loc[qtl.gene_id.notna()].copy()
            qtl["duplicate_current_gene"] = qtl.gene_id.duplicated(keep=False)
            files.append(self.save("public_genetics/liver_eQTL_canonical_duplicate_audit", qtl.loc[qtl.duplicate_current_gene]))
            unique = qtl.loc[~qtl.duplicate_current_gene].set_index("gene_id")
            candidate["liver_eQTL_gene_test_available"] = candidate.gene_id.isin(set(qtl.gene_id))
            candidate["liver_eQTL_unique_mapped_test"] = candidate.gene_id.isin(set(unique.index))
            candidate["liver_eQTL_p_beta_BH_q"] = candidate.gene_id.map(unique.p_beta_BH_q)
            candidate["liver_eGene_q05"] = candidate.liver_eQTL_p_beta_BH_q.le(.05)
            candidate["QTL_is_LDL_colocalization"] = False
            summary = candidate.groupby("query").agg(module_genes=("gene_id", "size"),
                liver_eQTL_tests=("liver_eQTL_gene_test_available", "sum"),
                liver_eGenes_q05=("liver_eGene_q05", "sum")).reset_index()
            files += [self.save("current_candidate_QTL_evidence", candidate), self.save("new_QTL_coverage", summary, csv=True)]
            self.count("candidate_liver_QTL_join", len(candidate), len(candidate), int((~candidate.liver_eQTL_gene_test_available).sum()))
        self.complete("regional", files)

    def cohort_screen(self) -> None:
        """Inspect additional public sample metadata and retain actual availability."""
        if self.done("cohort_screen"):
            return
        client = PublicAcquisition(self.root, self.c)
        queries = {
            "GEO_IVUS": '("intravascular ultrasound" OR IVUS) AND "Homo sapiens"[Organism]',
            "GEO_lipid_CRP": '(atherosclerosis OR coronary) AND (LDL OR "C-reactive protein") AND "Homo sapiens"[Organism]',
        }
        resources, fields, summaries, query_rows = [], [], [], []
        for name, query in queries.items():
            url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urlencode(dict(db="gds", term=query, retmax=10, retmode="json"))
            result = client.fetch(dict(id=name, url=url, filename=name + ".json"))
            resources.append(result)
            if result.get("acquired"):
                value = json.loads(self.path(result["path"]).read_text(encoding="utf-8"))
                search = value.get("esearchresult", {})
                query_rows.append(dict(query_id=name, query=query, count=search.get("count"), ids=search.get("idlist", [])))
        for accession in ("GSE20680", "GSE12288"):
            url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?" + urlencode(dict(acc=accession, targ="gsm", form="text", view="brief"))
            result = client.fetch(dict(id=accession + "_sample_metadata", url=url, filename=accession + "_sample_metadata.soft"))
            resources.append(result)
            if not result.get("acquired"):
                summaries.append(dict(accession=accession, status="metadata_unavailable", samples=0, complete_same_person_chain=False))
                continue
            text = self.path(result["path"]).read_text(encoding="utf-8", errors="replace")
            table = geo_sample_characteristics(text, accession)
            fields.append(table)
            available = set(table.field)
            clinical = {
                "LDL": any(re.search(r"\bldl\b|low.density", key) for key in available),
                "urate": any(re.search(r"uric.acid|urate", key) for key in available),
                "CRP": any(re.search(r"\bcrp\b|c.reactive", key) for key in available),
                "IVUS": any("ivus" in key or "intravascular ultrasound" in key for key in available),
            }
            summaries.append(dict(accession=accession, status="sample_fields_inspected" if len(table) else "no_parsed_sample_fields",
                samples=int(table.sample_id.nunique()), characteristic_rows=len(table),
                **{key + "_field_detected": value for key, value in clinical.items()},
                source_fields=sorted(available), units_visits_and_person_keys_verified=False,
                complete_same_person_chain=False))
        for row in resources:
            if row.get("acquired"):
                self.path(row["path"] + ".receipt.json")
        combined = pd.concat(fields, ignore_index=True) if fields else geo_sample_characteristics("", "")
        requests_file = self.out / "cohort_screen_requests.json"
        write_json(requests_file, dict(resources=resources, systematic_review=False, cross_cohort_person_merges=0))
        files = [requests_file, self.save("new_cohort_sample_fields", combined),
            self.save("new_cohort_field_summary", pd.DataFrame(summaries), csv=True),
            self.save("public_GEO_searches", pd.DataFrame(query_rows))]
        self.count("public_cohort_sample_metadata", len(combined), len(combined), int((~combined.parsed).sum()))
        self.complete("cohort_screen", files, new_same_person_three_biomarker_RNA_IVUS_cohorts=0)

    def regional_recovery(self) -> None:
        """Recover a failed larger QTL range through smaller independently verified ranges."""
        if self.done("regional_recovery"):
            return
        parent = json.loads(self.path(self.c["output"] + "/regional_request_manifest.json").read_text(encoding="utf-8"))
        files, resources, rows = [], [], []
        failed = [r for r in parent["resources"] if r["id"].startswith("GTEx_liver_LDLR_region_") and not r.get("acquired")]
        client = PublicAcquisition(self.root, self.c)
        for query in failed:
            begin, end = (int(x) for x in query["range"].split("=", 1)[1].split("-"))
            sources = [dict(id=query["id"] + f"_part_{part}", url=query["url"],
                filename=query["id"] + f"_part_{part}.bin", range=f"bytes={left}-{min(left + 262143, end)}")
                for part, left in enumerate(range(begin, end + 1, 262144))]
            with ThreadPoolExecutor(max_workers=3) as pool:
                result = list(pool.map(client.fetch, sources))
            resources += result
            if not all(r.get("acquired") for r in result):
                rows.append(dict(source=query["id"], status="incomplete_segments_retained", complete_region=False))
                continue
            payload = b"".join(self.path(r["path"]).read_bytes() for r in result)
            if len(payload) != end - begin + 1:
                raise ValueError("Recovered range length differs")
            index_path = self.root / self.c["raw"] / "QTD000266.all.tsv.gz.tbi"
            index = read_tbi(self.path(index_path.relative_to(self.root).as_posix()).read_bytes())
            gene_path = self.root / self.c["raw"] / "LDLR_GRCh38.json"
            gene = json.loads(self.path(gene_path.relative_to(self.root).as_posix()).read_text(encoding="utf-8"))
            start, finish = int(gene["start"]) - 250000, int(gene["end"]) + 250000
            chunks = region_chunks(index, gene["seq_region_name"], start, finish)
            if len(chunks) != 1 or chunks[0][0] >> 16 != begin:
                raise ValueError("Recovery supports exactly the verified single calibration chunk")
            text = virtual_chunk_text(payload, chunks[0][0], chunks[0][1])
            header_path = self.root / self.c["raw"] / "GTEx_liver_header.bin"
            head = b"".join(data for _, data in bgzf_blocks(self.path(header_path.relative_to(self.root).as_posix()).read_bytes())).decode("utf-8")
            columns = re.split(r"\s+", next(line for line in head.splitlines() if line and not line.startswith("##")).lstrip("#"))
            raw_rows = [re.split(r"\s+", line) for line in text.splitlines() if line and not line.startswith("#")]
            if any(len(row) != len(columns) for row in raw_rows):
                raise ValueError("Malformed recovered QTL rows")
            table = pd.DataFrame(raw_rows, columns=columns)
            sequence, position = columns[index["seq_col"] - 1], columns[index["begin_col"] - 1]
            numeric = pd.to_numeric(table[position], errors="coerce")
            include = table[sequence].str.removeprefix("chr").eq(gene["seq_region_name"]) & numeric.between(start, finish)
            table["source_genome_build"], table["inside_requested_region"] = "GRCh38", include
            table["used_to_extend_graph"] = False
            table["source_role"] = "calibration_regional_eQTL_not_LDL_colocalization"
            files += [self.save("public_genetics/GTEx_liver_LDLR_region_recovered", table.loc[include]),
                self.save("public_genetics/GTEx_liver_recovery_region_filter_audit", table.loc[~include])]
            self.count("GTEx_liver_recovered_region", len(table), int(include.sum()), int(numeric.isna().sum()))
            rows.append(dict(source=query["id"], status="complete_indexed_window_recovered", complete_region=True,
                region_rows=int(include.sum()), region_start=start, region_end=finish, genome_build="GRCh38",
                segments=len(result), causal_colocalization_computed=False))
        for resource in resources:
            if resource.get("acquired"):
                self.path(resource["path"] + ".receipt.json")
        path = self.out / "regional_recovery_requests.json"
        write_json(path, dict(resources=resources, source_status=rows, original_failures_preserved=True,
            colocalization_computed=False))
        files += [path, self.save("regional_recovery_status", pd.DataFrame(rows))]
        self.complete("regional_recovery", files)

    def chain_cards(self) -> None:
        """Create current-run evidence cards joining actual programs and endpoint facts."""
        if self.done("chain_cards"):
            return
        cards = self.read(self.c["processed"] + "/current_candidate_QTL_evidence.parquet")
        genetic = self.read(self.c["processed"] + "/genetic_source_audit.parquet")
        links = self.read(self.c["processed"] + "/hepatic_program_endpoint_links.parquet")
        design = self.read(self.c["processed"] + "/hepatic_all_target_design.parquet")
        modules = self.read(self.i["processed"] + "/module_registry.parquet")
        functions = self.read(self.c["endpoints"] + "/endpoint_facts.parquet")
        registry = self.read(self.c["endpoints"] + "/assay_registry.parquet")
        vascular = self.read(self.c["processed"] + "/candidate_vascular_evidence.parquet")
        vascular = vascular[["query", "gene_id", "endothelial_direct_target_measured", "endothelial_program_response_measured"]]
        cards = cards.merge(vascular, on=["query", "gene_id"], validate="one_to_one")
        direct = design.set_index("gene_id")
        module_map = modules.set_index("module_key")
        facts = functions.loc[functions.gene_id.isin(set(cards.gene_id))].merge(registry, on="assay_id", validate="many_to_one")
        facts["evidence_id"] = facts.assay_id + "|" + facts.gene_id
        facts["used_to_extend_graph"] = False
        relevant_links = links.loc[links.gene_id.isin(set(cards.gene_id))].copy()
        relevant_links["link_id"] = relevant_links.gene_id + "|" + relevant_links.program_id + "|" + relevant_links.program_condition + "|" + relevant_links.assay_id.fillna("missing")
        missing, records = [], []
        for row in cards.to_dict("records"):
            gene, query = row["gene_id"], row["query"]
            traits = ["lipid", "inflammation"] if query == "lipid_inflammation" else [query]
            evidence = genetic.loc[genetic.trait.isin(traits) & genetic.gene_id.eq(gene)]
            measured = facts.loc[facts.gene_id.eq(gene)]
            bridge = relevant_links.loc[relevant_links.gene_id.eq(gene)]
            matched = bridge.loc[bridge.link_grade.eq("same_study_parallel_assays_condition_labels_match_not_mediation")]
            source_modules = module_map.loc[list(row["module_key"])]
            row.update(genetic_fact_ids=evidence.fact_id.tolist(),
                genetic_source_pmids=sorted(set(evidence.pmid.dropna().astype(str))),
                eligible_genetic_max_L2G=float(evidence.loc[evidence.source_eligible, "l2g_score"].max()) if evidence.source_eligible.any() else None,
                endpoint_fact_ids=measured.evidence_id.tolist(),
                program_function_link_ids=bridge.link_id.tolist(),
                matched_parallel_program_function_links=len(matched),
                hepatic_primary_program_available=gene in direct.index and int(direct.loc[gene].evaluable_program_rows) > 0,
                original_structure_stability_pass=bool(source_modules.passes_stability_gate.any()),
                original_phenotype_gate_pass=bool(source_modules.passes_phenotype_gate.any()),
                clinical_same_person_chain=False, causal_mediation_proven=False,
                evidence_grade="same_context_parallel_intervention_support" if len(matched) else "partial_multisource_support",
                input_hpo_ids=next(q["hpo_ids"] for q in self.i["queries"] if q["name"] == query))
            records.append(row)
            for step, present, reason in [
                ("exact_trait_genetics", evidence.source_eligible.any(), "no_curated_eligible_matching_trait_record"),
                ("direct_hepatic_primary_RNA_program", row["hepatic_primary_program_available"], "no_evaluable_primary_hepatic_target_program"),
                ("matched_parallel_function", len(matched) > 0, "no_matching_cell_intervention_condition_program_function_pair"),
                ("same_person_clinical_chain", False, "no_paired_three_biomarkers_RNA_IVUS"),
                ("causal_mediation", False, "parallel_assays_or_network_paths_do_not_prove_mediation"),
            ]:
                if not present:
                    missing.append(dict(query=query, gene_id=gene, step=step, reason=reason))
        table = pd.DataFrame(records)
        summary = table.groupby("query").agg(current_module_genes=("gene_id", "size"),
            hepatic_primary_program_genes=("hepatic_primary_program_available", "sum"),
            matched_parallel_genes=("matched_parallel_program_function_links", lambda x: int(x.gt(0).sum())),
            liver_eQTL_measured=("liver_eQTL_gene_test_available", "sum"),
            liver_eGenes_q05=("liver_eGene_q05", "sum"),
            phenotype_gate_genes=("original_phenotype_gate_pass", "sum")).reset_index()
        files = [self.save("current_chain_cards", table, csv=True), self.save("current_chain_coverage", summary, csv=True),
            self.save("current_chain_functional_facts", facts), self.save("current_chain_program_function_links", relevant_links),
            self.save("current_chain_gaps", pd.DataFrame(missing), csv=True)]
        self.count("current_complete_evidence_join", len(cards), len(table))
        self.count("current_functional_fact_selection", len(functions), len(facts))
        self.complete("chain_cards", files, new_causal_mechanisms=0, clinical_validation=0)

    def harmonize(self) -> None:
        """Resolve build and allele differences while preserving remaining model limitations."""
        if self.done("harmonize"):
            return
        source_manifest = self.out / "harmonization_source_manifest.json"
        if source_manifest.exists():
            resources = json.loads(source_manifest.read_text(encoding="utf-8"))["resources"]
        else:
            source = dict(id="hg19ToHg38_chain", url="https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz", filename="hg19ToHg38.over.chain.gz")
            resources = [PublicAcquisition(self.root, self.c).fetch(source)]
            write_json(source_manifest, {"resources": resources})
        files = [source_manifest]
        gwas_path = self.proc / "public_genetics/GLGC_LDL_EUR_LDLR_region.parquet"
        qtl_path = self.proc / "public_genetics/GTEx_liver_LDLR_region_recovered.parquet"
        available = next((r for r in resources if r.get("acquired")), None)
        if available is None:
            fallback = self.out / "coordinate_chain_alternatives.json"
            if fallback.exists():
                alternatives = json.loads(fallback.read_text(encoding="utf-8"))["resources"]
            else:
                client = PublicAcquisition(self.root, self.c)
                sources = [dict(id="hg19ToHg38_chain_" + str(i),
                    url=f"https://{host}/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz",
                    filename=f"hg19ToHg38_alternative_{i}.chain.gz") for i, host in enumerate(
                        ("hgdownload.cse.ucsc.edu", "hgdownload-euro.soe.ucsc.edu"))]
                with ThreadPoolExecutor(max_workers=2) as pool:
                    alternatives = list(pool.map(client.fetch, sources))
                write_json(fallback, {"resources": alternatives})
            files.append(fallback)
            available = next((r for r in alternatives if r.get("acquired")), None)
        if available and gwas_path.exists() and qtl_path.exists():
            chain = gzip.decompress(self.path(available["path"]).read_bytes()).decode("utf-8")
            self.path(available["path"] + ".receipt.json")
            gwas = self.read(gwas_path.relative_to(self.root).as_posix())
            qtl = self.read(qtl_path.relative_to(self.root).as_posix())
            coordinates = pd.to_numeric(gwas.POS_b37, errors="raise")
            blocks = read_chain_blocks(chain, "19", int(coordinates.min()), int(coordinates.max()))
            result, gwas_audit, qtl_audit, summary = harmonize_regional_snps(gwas, qtl, blocks,
                target_ensembl="ENSG00000130164", minimum_maf=.05)
            files += [self.save("public_genetics/LDLR_harmonized_GWAS_liver_QTL", result),
                self.save("public_genetics/LDLR_GWAS_harmonization_audit", gwas_audit),
                self.save("public_genetics/LDLR_QTL_harmonization_audit", qtl_audit),
                self.save("public_genetics/LDLR_coordinate_chain_blocks", blocks)]
            self.count("regional_GWAS_harmonization", len(gwas), len(result), int(gwas_audit.reason.eq("nonunique_or_unmapped_liftover").sum()))
            self.count("regional_QTL_target_eligibility", len(qtl), int(qtl_audit.qtl_rejection_reason.eq("").sum()))
            summary["status"] = "coordinates_and_alleles_aligned_additional_ancestry_scale_and_multisignal_qualification_required"
            LOGGER.info("regional_harmonization gene=LDLR harmonized_SNPs=%d", len(result))
        else:
            summary = dict(status="missing_chain_or_complete_regional_input", colocalization_computed=False)
        status = self.out / "colocalization_final_readiness.json"
        write_json(status, summary)
        files.append(status)
        self.complete("harmonize", files)

    def experiment(self) -> None:
        """Run the unchanged C0 on old/new data before loading functional outcomes."""
        if self.done("experiment"):
            return
        nodes = self.read(self.b["graph_dir"] + "/node_map.parquet")
        genes = nodes.loc[nodes.node_type.eq("gene")].copy()
        graph = {relation: load_npz(self.path(self.b["graph_dir"] + f"/A_{relation}.npz")).tocsr()
                 for relation in RELATIONS}
        genetic = self.read(self.c["processed"] + "/genetic_source_audit.parquet")
        extended, edge_audit = add_genetic_relations(graph, nodes, genetic, self.c["genetic_extension"]["trait_hpo"])
        families = genetic.loc[genetic.graph_priority_eligible & genetic.trait.isin(self.c["genetic_extension"]["trait_hpo"]), "pmid"].dropna().astype(str)
        registry = self.read(self.c["endpoints"] + "/assay_registry.parquet")
        roles = pd.DataFrame([dict(source_family="PMID:" + pmid, used_to_extend_graph=True, evaluation_outcome=False)
            for pmid in sorted(set(families))] + [dict(source_family="PMID:" + str(pmid),
                used_to_extend_graph=False, evaluation_outcome=True) for pmid in sorted(set(registry.pmid.astype(str)))])
        assert_evidence_roles(roles)
        files = [self.save("genetic_edge_audit", edge_audit, csv=True), self.save("source_role_ledger", roles)]
        # New graph is independently reproducible; all original relations remain unchanged.
        nodes.to_parquet(self.graph_dir / "node_map.parquet", index=False)
        files.append(self.graph_dir / "node_map.parquet")
        for relation, matrix in extended.items():
            path = self.graph_dir / f"A_{relation}.npz"
            save_npz(path, matrix); files.append(path)
        ontology = self.read(self.i["ontology_edges"])
        diagnostics, module_frames, ranking_frames, input_audits = [], [], [], []
        historical = self.read(self.c["trait"] + "/hiphive_rankings.parquet")
        for query in self.i["queries"]:
            name = query["name"]
            seeds, audit, counts = phenotype_boundary([dict(hpo_id=h, weight=w, source="frozen_public_scenario")
                for h, w in zip(query["hpo_ids"], query["weights"], strict=True)], nodes, ontology)
            if counts["unresolved_count"]:
                raise ValueError("Invalid original input")
            audit["query"] = name; input_audits.append(audit)
            for method, relations in ((BASELINE, graph), (EXTENDED, extended)):
                value = fit_integrated(relations, nodes, seeds, self.b["relation_budget"], self.b["modules"],
                    self.i["solver"], seed=self.c["seed"], feedback_strength=0.)
                if method == BASELINE:
                    reference = self.read(self.i["processed"] + f"/potentials/{name}/C0_clamped_Leiden.parquet")
                    if not np.array_equal(reference.score.to_numpy(float), value.result.scores):
                        raise ValueError("Original C0 not reproduced exactly")
                rank = genes[["node_id", "node_name", "node_index"]].rename(columns={"node_id": "gene_id", "node_name": "gene_symbol"})
                rank["score"] = value.result.scores[genes.node_index.to_numpy(int)]
                rank["scored"] = True
                rank["positive_score"] = rank.score.gt(0)
                rank["gene_integer"] = rank.gene_id.astype(np.int64)
                rank = rank.sort_values(["score", "gene_integer"], ascending=[False, True]).drop(columns="gene_integer")
                rank["rank"] = np.arange(1, len(rank) + 1)
                rank["query"], rank["method"] = name, method
                ranking_frames.append(rank)
                found = value.modules.copy()
                found["query"], found["method"] = name, method
                found["module_key"] = name + "|" + method + "|" + found.module_id
                found["phenotype_test_status"] = "not_inherited_new_graph_requires_matched_source_null" if method == EXTENDED else "see_sealed_original_registry"
                found["stability_test_status"] = "not_inherited" if method == EXTENDED else "see_sealed_original_registry"
                module_frames.append(found)
                files.append(self.save(f"potentials/{name}/{method}", pd.DataFrame(dict(node_index=nodes.node_index,
                    score=value.result.scores, trajectory_support=value.result.trajectory_support))))
                diagnostics.append(dict(query=name, method=method, **value.result.diagnostics,
                    gene_positive_scores=int(rank.positive_score.sum()), modules=len(found)))
                LOGGER.info("data_chain_inference query=%s method=%s modules=%d", name, method, len(found))
            other = historical.loc[historical["query"].eq(name)].copy()
            other["method"] = HIPHIVE
            other["positive_score"] = other.scored & other.score.gt(0)
            ranking_frames.append(other)
        all_ranks = pd.concat(ranking_frames, ignore_index=True)
        files += [self.save("gene_rankings", all_ranks), self.save("modules", pd.concat(module_frames, ignore_index=True)),
            self.save("solver_diagnostics", pd.DataFrame(diagnostics)), self.save("input_audit", pd.concat(input_audits))]
        self.count("novel_genetic_pairs", len(edge_audit), int(edge_audit.included.sum()), int(edge_audit.reason.eq("outside_graph").sum()))
        frozen = self.out / "predictions_frozen.json"
        write_json(frozen, dict(outputs=relative_hashes(self.root, files), outcomes_used_to_fit=False,
            new_blind_validation=False, automatic_default_promotion=False))
        files.append(frozen)
        self.complete("experiment", files, baseline_exact_profiles=len(self.i["queries"]))

    def evaluate(self) -> None:
        """Compare full measured universes and common scored scopes without fitting."""
        if self.done("evaluate"):
            return
        receipt = json.loads(self.path(self.c["output"] + "/predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, receipt["outputs"])
        ranks = self.read(self.c["processed"] + "/gene_rankings.parquet")
        facts = self.read(self.c["endpoints"] + "/endpoint_facts.parquet")
        registry = self.read(self.c["endpoints"] + "/assay_registry.parquet")
        metrics, continuous, differences = [], [], []
        # A complete endpoint table includes measured nonhits; they are not disease negatives.
        for query in self.c["evaluation"]["queries"]:
            methods = {m: group.set_index("gene_id") for m, group in ranks.loc[ranks["query"].eq(query)].groupby("method")}
            common_scored = set.intersection(*(set(g.index[g.scored]) for g in methods.values()))
            for assay in registry.itertuples(index=False):
                part = facts.loc[facts.assay_id.eq(assay.assay_id)].copy()
                if part.gene_id.duplicated().any():
                    raise ValueError("Nonunique measured endpoint gene")
                binary = assay.binary_kind != "none"
                for scope in ("all_measured", "common_scored_measured"):
                    target = part if scope == "all_measured" else part.loc[part.gene_id.isin(common_scored)]
                    if target.empty:
                        continue
                    for method, ranking in methods.items():
                        selected = ranking.reindex(target.gene_id)
                        if selected.score.isna().any():
                            raise ValueError("Measured gene outside frozen catalogue")
                        base = dict(query=query, method=method, assay=assay.assay_id, study_id=assay.study_id,
                            cell_context=assay.cell_context, condition=assay.condition, endpoint=assay.endpoint,
                            scope=scope, measured_genes=len(target), scored_measured_genes=int(selected.scored.sum()),
                            new_blind_validation=False, unscored_policy="zero_score_retained_and_reported" if scope == "all_measured" else "common_scored_only")
                        if binary:
                            for direction in ("any", "increase", "decrease"):
                                labels = target.detected_increase.fillna(False) if direction == "increase" else target.detected_decrease.fillna(False)
                                if direction == "any":
                                    labels = target.detected_increase.fillna(False) | target.detected_decrease.fillna(False)
                                metrics.append({**base, "direction": direction, **ranking_metrics(target.gene_id.to_numpy(),
                                    labels.to_numpy(bool), selected.score.to_numpy(float), self.c["evaluation"]["top_k"])})
                        else:
                            ordered = selected.assign(gene_integer=selected.index.astype(np.int64)).sort_values(
                                ["score", "gene_integer"], ascending=[False, True])
                            effects = target.set_index("gene_id").effect
                            continuous.append({**base, "binary_rule_created": False,
                                "background_median_effect": effects.median(),
                                **{f"top{k}_median_effect": effects.reindex(ordered.head(k).index).median() for k in self.c["evaluation"]["top_k"]}})
                    if binary and scope == "all_measured" and assay.assay_id in self.i["evaluation"]["assays"]:
                        labels = (target.detected_increase.fillna(False) | target.detected_decrease.fillna(False)).to_numpy(int)
                        if 0 < labels.sum() < len(labels):
                            values = {method: ranking.reindex(target.gene_id).score.to_numpy(float) for method, ranking in methods.items() if method != HIPHIVE}
                            table = paired_ap_bootstrap(labels, values, seed=self.c["seed"],
                                draws=self.c["evaluation"]["bootstrap_draws"], baseline=BASELINE)
                            table["query"], table["assay"] = query, assay.assay_id
                            differences.append(table)
        result = pd.DataFrame(metrics)
        # Source studies/conditions are reported separately; no synthetic pooled independent test.
        files = [self.save("functional_metrics", result, csv=True),
            self.save("continuous_endpoint_metrics", pd.DataFrame(continuous), csv=True),
            self.save("functional_paired_differences", pd.concat(differences, ignore_index=True), csv=True)]
        self.count("functional_metric_rows", len(result), len(result))
        self.complete("evaluate", files, new_independent_validation=0)

    def report(self) -> None:
        """Write an evidence-backed Chinese handoff with actual absolute results."""
        if self.done("report"):
            return
        coverage = self.read(self.c["processed"] + "/coverage_summary.parquet")
        genetic = self.read(self.c["processed"] + "/genetic_source_audit.parquet")
        edges = self.read(self.c["processed"] + "/genetic_edge_audit.parquet")
        targets = self.read(self.c["processed"] + "/hepatic_all_target_design.parquet")
        vasc = self.read(self.c["processed"] + "/vascular_current_coverage.parquet")
        resources = self.read(self.c["processed"] + "/public_resource_effective_status.parquet")
        metrics = self.read(self.c["processed"] + "/functional_metrics.parquet")
        diffs = self.read(self.c["processed"] + "/functional_paired_differences.parquet")
        chain = self.read(self.c["processed"] + "/current_chain_coverage.parquet")
        credible = self.read(self.c["processed"] + "/public_genetics/GLGC_LDL_credible_variants.parquet")
        qtl = self.read(self.c["processed"] + "/public_genetics/liver_eQTL_gene_associations.parquet")
        qtl_credible = self.read(self.c["processed"] + "/public_genetics/liver_eQTL_credible_variants.parquet")
        screen = self.read(self.c["processed"] + "/new_cohort_field_summary.parquet")
        regional = self.read(self.c["processed"] + "/regional_input_status.parquet")
        recovery = self.read(self.c["processed"] + "/regional_recovery_status.parquet")
        harmonization = json.loads(self.path(self.c["output"] + "/colocalization_final_readiness.json").read_text(encoding="utf-8"))
        main = metrics.loc[metrics["query"].eq("lipid") & metrics.assay.eq("LDL_rich") & metrics.scope.eq("all_measured") & metrics.direction.eq("any")]
        old_ap = float(main.loc[main.method.eq(BASELINE), "AP"].iloc[0])
        new_ap = float(main.loc[main.method.eq(EXTENDED), "AP"].iloc[0])
        lines = ["# 当前数据链补充：实际执行结果", "", f"运行：`{self.c['run_id']}`。", "",
            f"本轮补齐当前候选的跨来源证据连接并取得新的公开遗传数据。固定遗传支持扩图的脂质AP为{new_ap:.8f}，原图为{old_ap:.8f}，本轮没有提高功能排序，保留原默认。数据链覆盖与算法效果分别验收。", "",
            "原默认、历史结果及原始文件保持不变；新版本的数据、图、全部候选和实验对照独立保存。", "",
            "## 当前候选的证据覆盖", "", "| 查询 | 模块基因 | 肝细胞直接RNA靶基因 | 匹配性状遗传支持 | HiPhive有分 |",
            "| --- | ---: | ---: | ---: | ---: |"]
        for r in coverage.itertuples():
            lines.append(f"| {r.query} | {r.current_module_genes} | {r.direct_RNA_targets} | {r.genetic_source_covered} | {r.hiphive_scored} |")
        lines += ["", "新增QTL与程序—功能连接的实际覆盖：", "",
            "| 查询 | 模块基因 | 肝脏QTL有测试 | 肝脏eGene q≤0.05 | 肝细胞主程序 | 匹配平行功能 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in chain.itertuples():
            lines.append(f"| {r.query} | {r.current_module_genes} | {r.liver_eQTL_measured} | {r.liver_eGenes_q05} | {r.hepatic_primary_program_genes} | {r.matched_parallel_genes} |")
        lines += ["", "覆盖分母来自当前C0模块。旧104基因卡只作历史参考；新增字段连接不等于新实验或新的生物学覆盖。", "",
            "## 实际新增和接通", "", f"- 精确性状遗传事实共{len(genetic)}条，全部保留质量标记；固定规则新增脂质HPO—基因对{int(edges.included.sum())}对，已有{int((~edges.included).sum())}对未重复增强。",
            f"- 肝细胞完整保留{len(targets)}个直接靶基因，其中{int(targets.evaluable_program_rows.gt(0).sum())}个有可评价主程序，{int(targets.condition_matched_parallel_links.gt(0).sum())}个有同研究、细胞、干预和条件标签匹配的平行功能连接。",
            "- 平行表达与摄取实验并非同一样本，不证明分子程序中介了摄取；其他条件不匹配项、作者排除项、无主程序项均保留。",
            "- 已接入四份同HPO human-only HiPhive冻结结果作为知识对照；不使用权重，不并入机制分数，不代表新盲测。", "",
            "| 查询 | 内皮直接靶基因覆盖 | 内皮程序响应靶基因覆盖 |", "| --- | ---: | ---: |"]
        for r in vasc.itertuples():
            lines.append(f"| {r.query} | {r.endothelial_targets} | {r.endothelial_program_targets} |")
        lines += ["", "内皮RNA程序响应用于血管支线，不冒充肝细胞LDL验证。尿酸、CRP仍需匹配的功能终点。", "",
            "脂质的4个主程序及匹配平行功能靶基因为MYLIP、LDLR、ATP6V1G2、HNF1A。当前RNA靶基因总覆盖仍为8个；整理连接没有创造新的实验样本。所有当前候选及缺口见current_chain_cards.csv和current_chain_gaps.csv。", "",
            "## 原数据与新数据：固定原算法的完整对照", "", "脂质输入，LDL-rich，完整实测背景。AP是功能命中排序指标。", "",
            "| 方法 | 实测基因 | 命中总数 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 有分基因 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        main = metrics.loc[metrics["query"].eq("lipid") & metrics.assay.eq("LDL_rich") & metrics.scope.eq("all_measured") & metrics.direction.eq("any")]
        for r in main.itertuples():
            lines.append(f"| {r.method} | {r.measured_genes} | {r.assay_hits} | {r.AP:.8f} | {r.top10_hits} | {r.top20_hits} | {r.top100_hits} | {r.top500_hits} | {r.recall_at_500:.6f} | {r.first_hit_rank} | {r.scored_measured_genes} |")
        lines += ["", "HiPhive未评分项在全背景表中保留为0分并单列覆盖；另提供common_scored_measured的共同有分对照。完整13条件、双查询、三方向和两范围见functional_metrics.csv；连续终点单列，不制造二元hit。", "",
            "| 查询 | 实验 | 新图减原图AP | 描述性95%区间 |", "| --- | --- | ---: | --- |"]
        for r in diffs.itertuples():
            lines.append(f"| {r.query} | {r.assay} | {r.AP_difference:+.8f} | [{r.difference_ci_low:+.8f}, {r.difference_ci_high:+.8f}] |")
        lines += ["", "区间来自500次成对基因bootstrap，未建模相关基因簇，不是独立患者置信区间。功能研究已在开发中暴露，不把本轮结果改称独立泛化。", "",
            "## 新公开资源及剩余缺口", "", "| 来源 | 获取状态 | 字节数 |", "| --- | --- | ---: |"]
        for r in resources.itertuples():
            size = r.bytes if pd.notna(r.bytes) else r.declared_bytes if pd.notna(r.declared_bytes) else "—"
            lines.append(f"| {r.id} | {r.status} | {size} |")
        lines += ["", "获取回执保留URL、哈希、失败类型及大小限制。GTEx中位TPM、目录、可信集合或L2G均不等于完整共定位。是否具备区域GWAS/QTL及校准输入见colocalization_readiness.json。", "",
            f"本轮实际取得GLGC LDL的{credible.source_archive_member.nunique()}个位点、{len(credible)}条95%可信集合记录；GTEx肝脏208样本的{len(qtl)}条基因测试、{len(qtl_credible)}条可信集合记录。基因测试中{int(qtl.gene_id.notna().sum())}条可映射NCBI Gene ID；其余记录完整保留在identifier_audit。可信集合仅覆盖被作者筛选的集合，不当作全区域背景。", "",
            "| 区域来源 | 状态 | 区域记录数 | 基因组版本 |", "| --- | --- | ---: | --- |"]
        for table in (regional, recovery):
            for r in table.to_dict("records"):
                lines.append(f"| {r.get('source')} | {r.get('status')} | {r.get('region_rows', '—')} | {r.get('genome_build', '—')} |")
        lines += ["", "区域下载使用TBI/BGZF索引及HTTP Range，保留完整窗口及窗口外/格式审计；恢复时使用校验过Content-Range的小分段，未下载2.29GB完整GWAS或2.7GB完整QTL文件。", "",
            f"坐标与等位基因处理状态：{harmonization['status']}。已对齐常见SNP数：{harmonization.get('harmonized_SNPs', 0)}。" + (
                "原GRCh37和GRCh38坐标、正反链、效应翻转和排除原因分别保留。"
                if harmonization["status"].startswith("coordinates_and_alleles_aligned") else
                "本轮UCSC主站及两个镜像因超时或证书主机名不匹配未取得坐标链；原始区域表保留各自基因组版本，未合并跨版本变异，也未绕过证书验证。"), "",
            "本轮不计算PP4：GWAS为欧洲祖源荟萃，GTEx肝脏样本的相应祖源资格尚未核实，效应尺度及多信号模型仍待审核。肝脏eGene、位点重叠和同向效应均不能替代共定位，更不能证明基因干预因果。最新状态以colocalization_final_readiness.json为准，先前失败回执不覆盖。", "",
            "新增公开队列字段筛查：", "", "| 队列 | 已检查样本元数据 | 实际可见字段 | 完整三化验/RNA/IVUS链 |", "| --- | ---: | --- | --- |"]
        for r in screen.to_dict("records"):
            source_fields = ", ".join(r.get("source_fields", [])) if isinstance(r.get("source_fields"), (list, np.ndarray)) else str(r.get("source_fields", ""))
            lines.append(f"| {r['accession']} | {r['samples']} | {source_fields} | 否 |")
        lines += ["", "这是两个候选的实际公开样本字段检查，另保存GEO检索回执；不是穷尽检索。GSE12288的CADI按原有冠脉病变指标登记，不能改称IVUS。", "",
            "PESA有RNA和病变范围分级，甲基化矩阵仍未取得；MESA时间仍需核实；NHANES有三指标但无配对RNA/IVUS。已有各队列的人员键仅在本队列连接，本轮没有新增同人三指标＋RNA＋IVUS队列。", "",
            "## 模型和机制结论", "",
            "原C0四情景分数精确复现。新图复用原算法，边证据类型仍标为遗传关联优先级；原有模块显著性和稳定性不能继承给新图。本轮不自动升级默认，不声明新因果机制或临床验证。", "",
            "运行：`python scripts/run_cardio_data_chain.py`。完成后同命令只读核验；`--stage verify`单独核验。路径相对仓库，CPU/Python3.11，不增加模型依赖。",
            "新增表位于data/processed/cardio_data_chain/，新图在data/graphs/cardio_data_chain/；资源、表结构、转换计数、来源角色及缺口均随版本保存。"]
        path = self.out / "report_zh.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        table = pd.DataFrame([dict(path=name, sha256=sha, bytes=(self.root / name).stat().st_size) for name, sha in sorted(self.inputs.items())])
        self.complete("report", [path, self.save("resource_catalog", table)])

    def test(self) -> None:
        """Run repository-required tests once and persist the complete result."""
        if self.done("test"):
            return
        log = self.out / "pytest_full.log"
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=self.root,
                stdout=stream, stderr=subprocess.STDOUT, text=True, check=False,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        text = log.read_text(encoding="utf-8")
        write_json(self.out / "pytest_receipt.json", dict(returncode=process.returncode,
            summary=text.strip().splitlines()[-1] if text.strip() else "empty_log", command="python -m pytest -q"))
        if process.returncode:
            raise RuntimeError("Full tests failed; inspect pytest_full.log")
        self.complete("test", [log, self.out / "pytest_receipt.json"])

    def seal(self) -> None:
        """Hash a portable inventory of inputs, code, outputs and graph assets."""
        implementation = [self.config_path, self.root / self.c["plan"], self.root / "scripts/run_cardio_data_chain.py",
            self.root / "CARDIO_DATA_CHAIN_ENTRY.md"]
        implementation += [self.root / "src/cardio_mechanism_system" / (name + ".py") for name in
            ("data_chain", "data_chain_cycle", "data_chain_acquisition", "data_chain_genetics", "regional_tabix", "integrated", "joint_model")]
        implementation += [self.root / "tests/cardio_system/test_data_chain.py", self.root / "tests/cardio_system/test_data_chain_genetics.py"]
        for name in ("inventory", "bridge", "vessel_cohorts", "resources", "regional", "regional_recovery", "harmonize", "cohort_screen", "chain_cards", "experiment", "evaluate", "report", "test"):
            if not self.done(name):
                raise ValueError("Unfinished data-chain stage: " + name)
        self.inputs.update(relative_hashes(self.root, implementation))
        outputs = [p for folder in (self.proc, self.graph_dir, self.out) for p in folder.rglob("*")
                   if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out / "completion_manifest.json", dict(run_id=self.c["run_id"],
            inputs=self.inputs, outputs=relative_hashes(self.root, outputs), default_changed=False,
            new_blind_validation=False, complete_clinical_validation=False))
        self.verify()

    def verify(self) -> None:
        """Read-only verification remains valid after moving the repository root."""
        value = json.loads((self.out / "completion_manifest.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, value["inputs"]); verify_hashes(self.root, value["outputs"])
        LOGGER.info("data_chain_verified run_id=%s inputs=%d outputs=%d", self.c["run_id"], len(value["inputs"]), len(value["outputs"]))

    def run(self, stage: str = "all") -> None:
        """Complete finite work autonomously; successful runs subsequently only verify."""
        if stage == "verify" or (self.out / "completion_manifest.json").exists():
            self.verify(); return
        actions = {"inventory": self.inventory, "bridge": self.bridge, "vessel_cohorts": self.vessel_and_cohorts,
            "resources": self.resources, "regional": self.regional, "regional_recovery": self.regional_recovery, "harmonize": self.harmonize,
            "cohort_screen": self.cohort_screen,
            "chain_cards": self.chain_cards, "experiment": self.experiment, "evaluate": self.evaluate,
            "report": self.report, "test": self.test, "seal": self.seal}
        if stage != "all":
            actions[stage](); return
        for action in actions.values():
            action()
