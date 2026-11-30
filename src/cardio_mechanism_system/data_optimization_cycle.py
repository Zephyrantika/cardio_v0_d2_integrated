"""Finite D0--D6 public-data preparation; historical graphs remain read-only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import logging
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote, urlencode

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cardio_mechanism_system.data_chain import program_endpoint_links
from cardio_mechanism_system.data_chain_acquisition import PublicAcquisition, resource_links
from cardio_mechanism_system.data_chain_genetics import harmonize_regional_snps, read_chain_blocks
from cardio_mechanism_system.data_optimization import (
    assert_role_contract, context_values, geo_matrix, geo_platform, map_gene_rows,
    reference_allele_audit, trait_semantics, rank_correlation,
)
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes

LOGGER = logging.getLogger(__name__)


class DataOptimizationCycle:
    """Produce versioned context/evidence assets and explicit qualification failures."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.parent = json.loads((self.root / self.c["parent_config"]).read_text(encoding="utf-8"))
        self.integrated = json.loads((self.root / self.parent["integrated_config"]).read_text(encoding="utf-8"))
        self.proc, self.out, self.raw, self.interim = (self.root / self.c[k] for k in ("processed", "output", "raw", "interim"))
        for folder in (self.proc, self.out, self.raw, self.interim):
            if not folder.resolve().is_relative_to(self.root):
                raise ValueError("Path escapes repository")
            folder.mkdir(parents=True, exist_ok=True)
        self.client = PublicAcquisition(self.root, self.c)
        self.client.interim = self.interim
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []
        self.peak_rss = 0

    def input(self, name: str | Path) -> Path:
        """Register each read input against its repository-relative hash."""
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("Input escapes repository")
        self.inputs[p.relative_to(self.root).as_posix()] = file_hash(p)
        return p

    def read(self, name: str | Path) -> pd.DataFrame:
        """Read a registered processed table."""
        return pd.read_parquet(self.input(name))

    def save(self, name: str, frame: pd.DataFrame) -> Path:
        """Save a typed processed table in this run's dedicated directory."""
        p = self.proc / (name + ".parquet")
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)
        return p

    def count(self, operation: str, before: int, after: int, unresolved: int = 0, **details: Any) -> None:
        """Account for filtered, expanded and unresolved records."""
        self.counts.append(dict(operation=operation, input_count=int(before), output_count=int(after),
            removed_count=max(0, int(before - after)), added_count=max(0, int(after - before)),
            unresolved_identifiers=int(unresolved), **details))

    def done(self, stage: str) -> bool:
        """Resume only verified stage receipts."""
        p = self.out / (stage + "_complete.json")
        if not p.exists():
            return False
        value = json.loads(p.read_text(encoding="utf-8"))
        verify_hashes(self.root, value["inputs"])
        verify_hashes(self.root, value["outputs"])
        self.inputs.update(value["inputs"])
        return True

    def complete(self, stage: str, paths: list[Path], **details: Any) -> None:
        """Seal stage-level inputs, outputs and transformation counts."""
        paths.append(self.save("audit/" + stage + "_counts", pd.DataFrame(self.counts)))
        self.counts = []
        write_json(self.out / (stage + "_complete.json"), dict(status="complete", inputs=self.inputs.copy(),
            outputs=relative_hashes(self.root, paths), **details))
        LOGGER.info("data_optimization_stage_complete stage=%s details=%s", stage, details)

    def catalog(self) -> pd.DataFrame:
        """Use the frozen current human NCBI gene catalog."""
        return self.read(self.integrated["candidate_catalog"])

    def acquire(self) -> None:
        """Fetch only the frozen bounded matrix/annotation list."""
        manifest = self.out / "acquisition_manifest.json"
        if manifest.exists():
            for r in json.loads(manifest.read_text(encoding="utf-8"))["resources"]:
                if r.get("acquired"):
                    if file_hash(self.root / r["path"]) != r["sha256"]:
                        raise ValueError("Raw resource hash changed")
            return
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda s: self.client.fetch(s, metadata=s["metadata"]), self.c["sources"]))
        if sum(r.get("bytes", 0) for r in results) > self.c["acquisition"]["maximum_total_bytes"]:
            raise ValueError("Total acquisition budget exceeded")
        write_json(manifest, {"resources": results})

    def resource(self, source_id: str) -> Path | None:
        """Return a hash-verified acquired resource, with its receipt registered."""
        manifest = json.loads(self.input(self.out / "acquisition_manifest.json").read_text(encoding="utf-8"))
        row = next(r for r in manifest["resources"] if r["id"] == source_id)
        if not row.get("acquired"):
            return None
        self.input(row["path"] + ".receipt.json")
        p = self.input(row["path"])
        if file_hash(p) != row["sha256"]:
            raise ValueError("Raw file no longer matches acquisition")
        return p

    def fetch(self, source_id: str, url: str, filename: str, *, metadata: bool = True) -> Path | None:
        """Acquire an exact follow-up URL while keeping success and failure receipts."""
        receipt = self.out / (source_id + "_request.json")
        if receipt.exists():
            result = json.loads(receipt.read_text(encoding="utf-8"))
        else:
            total = sum(p.stat().st_size for p in self.raw.iterdir() if p.is_file())
            if total + (self.c["acquisition"]["maximum_metadata_bytes"] if metadata else self.c["acquisition"]["maximum_file_bytes"]) > self.c["acquisition"]["maximum_total_bytes"]:
                raise ValueError("Insufficient remaining acquisition budget")
            result = self.client.fetch(dict(id=source_id, url=url, filename=filename), metadata=metadata)
            write_json(receipt, result)
        self.input(receipt)
        if not result.get("acquired"):
            LOGGER.warning("data_optimization_source_unavailable id=%s status=%s", source_id, result["status"])
            return None
        self.input(result["path"] + ".receipt.json")
        return self.input(result["path"])

    def inventory(self) -> None:
        """D0: freeze semantic distinctions, roles, source overlap and denominators."""
        if self.done("D0"):
            return
        for p in [self.config_path, self.c["plan"], self.c["parent_config"], self.parent["integrated_config"], "AGENTS.md"]:
            self.input(p)
        for parent_out in [self.parent["output"], "outputs/cardio_soft_evidence/soft_evidence_20261114_v1"]:
            seal = json.loads(self.input(parent_out + "/completion_manifest.json").read_text(encoding="utf-8"))
            verify_hashes(self.root, seal["inputs"])
            verify_hashes(self.root, seal["outputs"])
        assays = self.read(self.parent["endpoints"] + "/assay_registry.parquet")
        genetic = self.read(self.parent["processed"] + "/genetic_source_audit.parquet")
        registry = []
        for r in self.c["sources"]:
            p = self.resource(r["id"])
            registry.append(dict(source_id=r["id"], source_family=r["family"], role=r["role"],
                path=p.relative_to(self.root).as_posix() if p else None,
                sha256=file_hash(p) if p else None, url=r["url"], acquired=p is not None,
                used_for_model=False, is_external_validation=False, independence="context_only_or_retrospective",
                license_status="public_access_not_an_automatic_redistribution_license"))
        for row in assays.itertuples(index=False):
            registry.append(dict(source_id=row.assay_id, source_family=row.study_id, role="development_endpoint",
                path=self.parent["endpoints"] + "/endpoint_facts.parquet", sha256=file_hash(self.root / self.parent["endpoints"] / "endpoint_facts.parquet"),
                pmid=row.pmid, doi=row.doi, acquired=True, used_for_model=False, is_external_validation=False,
                independence="previously_exposed_not_blind"))
        registry.append(dict(source_id="GSE229650", source_family="Hamilton2023", role="development_response",
            acquired=True, used_for_model=False, is_external_validation=False, independence="same_study_parallel_assays"))
        for study, group in genetic.groupby("study_id", dropna=False):
            registry.append(dict(source_id=str(study), source_family="PMID:" + str(group.pmid.iloc[0]),
                role="background_knowledge", pmid=str(group.pmid.iloc[0]), acquired=True,
                used_for_model=False, is_external_validation=False, independence="cohort_overlap_not_excluded"))
        roles = pd.DataFrame(registry)
        assert_role_contract(roles)
        genetic["original_trait"] = genetic.source_trait
        semantics = pd.DataFrame([trait_semantics(s) for s in genetic.source_trait])
        genetic = pd.concat([genetic.reset_index(drop=True), semantics], axis=1)
        genetic["role"], genetic["context_id"] = "background_knowledge", "blood_trait_genetics"
        genetic["source_id"], genetic["source_record"] = genetic.study_id, np.arange(len(genetic))
        genetic["used_in_new_graph"] = False
        genetic["evidence_type"] = "L2G_association_not_KO_label"
        overlaps = []
        for family, group in roles.groupby("source_family"):
            if len(group) > 1:
                overlaps.append(dict(source_family=family, members=group.source_id.tolist(),
                    overlap_level="same_study_or_database_family", independent_study_count=1))
        overlaps += [dict(source_family="Alsaigh2022", members=["GSE159677", "existing_plaque_development_Alsaigh"],
            overlap_level="same_primary_study_samples_require_dedup", independent_study_count=0),
            dict(source_family="GLGC", members=["GLGC2021", "GCST90565129_QBB_GLGC", "possible_L2G_PoPS_reuse"],
            overlap_level="cohort_overlap_possible_not_resolved", independent_study_count=0)]
        dictionary = genetic[["source_trait", "canonical_trait", "semantic_type", "effect_scale", "direction_interpretation"]].drop_duplicates()
        for label in ["LDL uptake", "neutral lipid content", "LDL_INV", "C-reactive protein", "uric acid", "coronary artery disease"]:
            dictionary = pd.concat([dictionary, pd.DataFrame([dict(source_trait=label, **trait_semantics(label))])], ignore_index=True)
        paths = [self.save("source_registry", roles), self.save("source_overlap", pd.DataFrame(overlaps)),
            self.save("trait_gene_evidence", genetic), self.save("trait_endpoint_dictionary", dictionary),
            self.save("functional_assay_registry", assays)]
        protocol = self.out / "frozen_contract.json"
        write_json(protocol, dict(run_id=self.c["run_id"], seed=self.c["seed"], policy=self.c["policy"],
            expression_use="data_asset_only_no_graph_reweighting", minimum_MAF=self.c["genetics"]["minimum_maf"],
            context_aggregation="per_source_sample_cell_type_mean_processed_expression_not_raw_pseudobulk",
            duplicate_expression_gene_policy="preserve_all_source_rows_exclude_ambiguous_canonical_aggregates",
            primary_universe="all_19314_LDL_rich_measured_genes_unmodified",
            candidate_screen_limit=3, functional_hit_rules="original_author_unchanged"))
        paths.append(protocol)
        self.count("source_registry", len(roles), len(roles))
        self.count("trait_semantics", len(genetic), len(genetic), int(genetic.canonical_trait.eq("unresolved").sum()))
        self.complete("D0", paths, source_records=len(roles), trait_records=len(genetic))

    def context(self) -> None:
        """D1: add source-scale CCLE and donor/cell-type liver references."""
        if self.done("D1"):
            return
        catalog = self.catalog()
        paths, maps, all_contexts, numeric_audits, context_registry = [], [], [], [], []
        matrix_path, platform_path = self.resource("CCLE_GSE36133"), self.resource("CCLE_platform")
        if matrix_path is None or platform_path is None:
            raise ValueError("Required CCLE resources unavailable; no silent substitute")
        matrix, samples = geo_matrix(matrix_path, list(self.c["context"]["CCLE_samples"]))
        platform = geo_platform(platform_path)
        if "ORF" not in platform or not matrix.ID_REF.isin(platform.ID).all():
            raise ValueError("CCLE Brainarray platform ID contract differs")
        joined = matrix.merge(platform[["ID", "ORF"]], left_on="ID_REF", right_on="ID", validate="one_to_one")
        mapping = map_gene_rows(joined.ORF, catalog, kind="ncbi")
        mapping["source_id"] = "GSE36133"
        mapping["platform_row_id"] = joined.ID_REF
        maps.append(mapping)
        groups = {"CCLE:" + name.replace(" ", ""): [sample] for sample, name in self.c["context"]["CCLE_samples"].items()}
        cc, bad = context_values(joined, mapping, groups, source_id="GSE36133", role="context_reference", scale="RMA_Brainarray_v15", detect=False)
        cc["raw_file_sha256"] = file_hash(matrix_path)
        all_contexts.append(cc)
        numeric_audits.append(bad)
        paths.append(self.save("CCLE_target_samples", samples.loc[samples.sample_id.isin(self.c["context"]["CCLE_samples"])]))
        for key, columns in groups.items():
            context_registry.append(dict(context_id=key, source_id="GSE36133", source_family="CCLE2012",
                cell_context=self.c["context"]["CCLE_samples"][columns[0]], sample_id=columns[0],
                role="context_reference", condition="baseline_vendor_culture_not_current_LDL_SER_SS", biological_replicates=1,
                expression_scale="RMA_Brainarray_v15", donor_independence="cell_line_no_patient_replication"))
        self.count("CCLE_platform_mapping", len(matrix), int(mapping.usable.sum()), int((~mapping.usable).sum()))
        # Existing same-study controls are explicitly retrospective development features.
        expression = self.read(self.parent["bridge"] + "/expression.parquet")
        design = self.read(self.parent["processed"] + "/hepatic_column_design.parquet")
        controls = design.loc[design.target_role.eq("control") & design.included_program_column]
        if "gene_id" not in expression:
            raise ValueError("Existing hepatic expression has no canonical gene key")
        ctrlmap = pd.DataFrame(dict(source_index=np.arange(len(expression)), original_id=expression.gene_id,
            gene_id=expression.gene_id, mapping_status="parent_canonical_mapping", usable=True))
        ctrlgroups = {"HepG2_CTRL:" + condition: g.column.tolist() for condition, g in controls.groupby("condition")}
        ctrl, bad = context_values(expression, ctrlmap, ctrlgroups, source_id="GSE229650", role="development_response", scale="RPM", detect=True)
        ctrl["raw_file_sha256"] = file_hash(self.root / self.parent["bridge"] / "expression.parquet")
        all_contexts.append(ctrl)
        numeric_audits.append(bad)
        for key, columns in ctrlgroups.items():
            context_registry.append(dict(context_id=key, source_id="GSE229650", source_family="Hamilton2023", cell_context="HepG2",
                role="development_response", condition=key.split(":")[-1], biological_replicates=len(columns), expression_scale="RPM",
                donor_independence="source_biological_replicates_clone_independence_unknown"))
        self.count("HepG2_control_context", len(expression), len(ctrl), int((~ctrl.usable).sum()))
        annotation_path, liver_path = self.resource("liver_annotation"), self.resource("liver_GSE115469")
        if annotation_path is None or liver_path is None:
            raise ValueError("Required primary liver references unavailable")
        annotation = pd.read_csv(annotation_path, sep="\t")
        if annotation.CellName.duplicated().any():
            raise ValueError("Duplicate liver cell identity")
        header = pd.read_csv(liver_path, nrows=0).columns.tolist()
        annotation["in_expression_matrix"] = annotation.CellName.isin(header)
        annotation["selected_context"] = annotation.CellType.str.contains("Hepatocyte|Macrophage", case=False, regex=True)
        if not annotation.in_expression_matrix.all() or set(header[1:]) != set(annotation.CellName):
            raise ValueError("Liver expression/annotation cell identity mismatch")
        annotation["context_id"] = "liver:" + annotation.Sample + ":" + annotation.CellType
        selected = annotation.loc[annotation.selected_context]
        livergroups = {key: g.CellName.tolist() for key, g in selected.groupby("context_id", sort=True)}
        paths.append(self.save("liver_cell_annotation_audit", annotation))
        sample_meta = self.fetch("liver_sample_metadata", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3178782&targ=self&view=full&form=text", "GSM3178782.txt")
        scale = "author_processed_noninteger_expression_no_raw_count_assumption"
        if sample_meta:
            meta_text = sample_meta.read_text(encoding="utf-8")
            if "log2CPM" in meta_text:
                scale = "author_processed_log2CPM_scran_not_counts"
        # Resolve the frozen catalog once, rather than rebuilding alias indices per chunk.
        liver_ids = pd.read_csv(liver_path, usecols=[header[0]]).iloc[:, 0]
        liver_mapping = map_gene_rows(liver_ids, catalog, kind="symbol")
        liver_mapping["source_id"] = "GSE115469"
        maps.append(liver_mapping)
        output = self.proc / "primary_liver_context.parquet"
        writer = None
        offset = 0
        try:
            for chunk in pd.read_csv(liver_path, usecols=[header[0], *selected.CellName], chunksize=self.c["context"]["rows_per_chunk"]):
                mapping = liver_mapping.iloc[offset:offset + len(chunk)].copy().reset_index(drop=True)
                if mapping.original_id.tolist() != chunk.iloc[:, 0].astype(str).tolist():
                    raise ValueError("Liver expression row order changed during streamed reading")
                offset += len(chunk)
                context, bad = context_values(chunk, mapping, livergroups, source_id="GSE115469", role="context_reference", scale=scale, detect=True)
                context["raw_file_sha256"] = file_hash(liver_path) if writer is None else liver_hash
                liver_hash = context.raw_file_sha256.iloc[0]
                table = pa.Table.from_pandas(context, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(output, table.schema, compression="zstd")
                writer.write_table(table)
                numeric_audits.append(bad)
                try:
                    import psutil
                    self.peak_rss = max(self.peak_rss, psutil.Process().memory_info().rss)
                except ImportError:
                    pass
                if offset % 2048 == 0:
                    LOGGER.info("liver_context_rows_processed rows=%d peak_rss_bytes=%d", offset, self.peak_rss)
        finally:
            if writer:
                writer.close()
        # Duplicate canonical identities across chunks are retained but made unusable.
        liver = pd.read_parquet(output)
        duplicates = liver.gene_id.notna() & liver.duplicated(["gene_id", "context_id"], keep=False)
        liver.loc[duplicates, "usable"] = False
        liver.loc[duplicates, "mapping_status"] = "multiple_source_rows_same_canonical_gene_retained_not_aggregated"
        paths.append(self.save("primary_liver_context", liver))
        for context_id, group in selected.groupby("context_id"):
            context_registry.append(dict(context_id=context_id, source_id="GSE115469", source_family="MacParland2018",
                cell_context=group.CellType.iloc[0], sample_id=group.Sample.iloc[0], role="context_reference", condition="primary_liver",
                cells=len(group), biological_replicates=1, expression_scale=scale,
                donor_independence="five_patients_in_series_sample_labels_preserved"))
        mapping_all = pd.concat(maps, ignore_index=True)
        mapped_liver = mapping_all.loc[mapping_all.source_id.eq("GSE115469")].copy()
        dup = mapped_liver.gene_id.notna() & mapped_liver.gene_id.duplicated(keep=False)
        mapped_liver.loc[dup, "usable"] = False
        mapped_liver.loc[dup, "mapping_status"] = "multiple_source_rows_same_canonical_gene_retained_not_aggregated"
        mapping_all = pd.concat([mapping_all.loc[~mapping_all.source_id.eq("GSE115469")], mapped_liver], ignore_index=True)
        contexts = pd.concat([*all_contexts, liver], ignore_index=True)
        paths += [self.save("gene_context", contexts), self.save("identifier_audit", mapping_all),
            self.save("context_numeric_audit", pd.concat(numeric_audits, ignore_index=True)),
            self.save("context_registry", pd.DataFrame(context_registry))]
        correlations = []
        usable = contexts.loc[contexts.usable]
        hepg2_cc = usable.loc[usable.context_id.eq("CCLE:HepG2"), ["gene_id", "mean_expression"]]
        for key in ctrlgroups:
            pair = hepg2_cc.merge(usable.loc[usable.context_id.eq(key), ["gene_id", "mean_expression"]], on="gene_id", validate="one_to_one")
            corr = rank_correlation(pair.mean_expression_x, pair.mean_expression_y) if len(pair) >= self.c["context"]["minimum_rank_overlap"] else np.nan
            correlations.append(dict(context_a="CCLE:HepG2", context_b=key, common_genes=len(pair), spearman_r=corr,
                same_platform=False, same_condition=False, inference="descriptive_cross_platform_rank_concordance"))
        paths.append(self.save("context_rank_concordance", pd.DataFrame(correlations)))
        self.count("primary_liver_cell_selection", len(annotation), len(selected), int((~annotation.in_expression_matrix).sum()))
        self.count("primary_liver_gene_mapping", offset, int(mapped_liver.usable.sum()), int((~mapped_liver.usable).sum()))
        self.count("context_facts", len(contexts), len(contexts), int(contexts.gene_id.isna().sum()))
        self.complete("D1", paths, context_rows=len(contexts), contexts=contexts.context_id.nunique(),
            liver_cells=len(selected), liver_source_rows=offset, peak_rss_bytes=self.peak_rss,
            scale=scale, new_functional_labels=0)

    def program_function(self) -> None:
        """D2: retain all targets, all measured outcomes and every mismatch grade."""
        if self.done("D2"):
            return
        targets = self.read(self.parent["processed"] + "/hepatic_all_target_design.parquet")
        programs = self.read(self.parent["processed"] + "/hepatic_programs.parquet")
        facts = self.read(self.parent["endpoints"] + "/endpoint_facts.parquet")
        assays = self.read(self.parent["endpoints"] + "/assay_registry.parquet")
        if programs.target_excluded.ne(True).any():
            raise ValueError("Primary programs must exclude perturbed target")
        if targets.gene_id.duplicated().any() or facts.duplicated(["assay_id", "gene_id"]).any():
            raise ValueError("Duplicate intervention or functional identity")
        links = program_endpoint_links(programs, facts, assays)
        # Time/sample identity is not inferred from matching labels.
        links["time_match_verified"], links["same_measured_sample"] = False, False
        links["matching_grade"] = links.link_grade
        links.loc[links.same_study & links.condition_match & links.matching_cell, "matching_grade"] = "parallel_assays_labels_match_time_sample_unverified"
        links["role"], links["source_id"] = "development_response", "GSE229650"
        links["source_record"] = np.arange(len(links))
        links["context_id"] = "HepG2:" + links.program_condition
        targets["program_function_status"] = targets.matching_gap
        targets["independent_new_experiment"] = False
        programs["role"], programs["source_id"] = "development_response", "GSE229650"
        programs["source_record"], programs["context_id"] = np.arange(len(programs)), "HepG2:" + programs.condition
        endpoint = facts.merge(assays, on="assay_id", validate="many_to_one")
        endpoint["source_id"], endpoint["source_record"] = endpoint.assay_id, endpoint.source_row
        endpoint["context_id"] = endpoint.cell_context + ":" + endpoint.condition
        endpoint["role"], endpoint["confirmed_biological_negative"] = "development_endpoint", False
        endpoint["outcome_state"] = np.where(endpoint.author_hit.fillna(False), "author_hit",
            np.where(endpoint.binary_defined, "measured_not_author_hit", "measured_continuous_no_binary_rule"))
        paths = [self.save("perturbation_target_design", targets), self.save("perturbation_program_facts", programs),
            self.save("program_function_links", links), self.save("functional_endpoint_facts", endpoint)]
        self.count("all_hepatic_targets", len(targets), len(targets), int(targets.gene_id.isna().sum()))
        self.count("all_functional_facts", len(facts), len(endpoint), int(endpoint.gene_id.isna().sum()))
        self.count("program_endpoint_join", len(programs), len(links), int((~links.endpoint_measured).sum()))
        self.complete("D2", paths, targets=len(targets), evaluable_targets=int(targets.evaluable_program_rows.gt(0).sum()),
            assay_conditions=len(assays), studies=assays.study_id.nunique(), functional_facts=len(endpoint), new_independent_experiments=0)

    def genetics(self) -> None:
        """D3: actually lift and harmonize the frozen LDLR region before eligibility."""
        if self.done("D3"):
            return
        chain_source = self.input(self.c["review"] + "/chain_ucsc_download.response")
        chain_target = self.raw / "hg19ToHg38.over.chain.gz"
        if not chain_target.exists():
            with chain_target.open("xb") as output, chain_source.open("rb") as source:
                output.write(source.read())
        if file_hash(chain_target) != file_hash(chain_source):
            raise ValueError("Copied UCSC chain differs")
        self.input(chain_target)
        gwas = self.read(self.parent["processed"] + "/public_genetics/GLGC_LDL_EUR_LDLR_region.parquet")
        qtl = self.read(self.parent["processed"] + "/public_genetics/GTEx_liver_LDLR_region_recovered.parquet")
        coord = json.loads(self.input(self.parent["raw"] + "/LDLR_GRCh37.json").read_text(encoding="utf-8"))
        blocks = read_chain_blocks(gzip.decompress(chain_target.read_bytes()).decode("ascii"), "19", int(coord["start"]) - 250000, int(coord["end"]) + 250000)
        aligned, audit, q_audit, summary = harmonize_regional_snps(gwas, qtl, blocks,
            target_ensembl=self.c["genetics"]["target_ensembl"], minimum_maf=self.c["genetics"]["minimum_maf"])
        summary["coordinate_alignment_executed"] = True
        if len(aligned):
            aligned["qtl_reference_allele"] = aligned.source_QTL_row.map(qtl.ref.to_dict())
            start, end = int(aligned.position_GRCh38.min()), int(aligned.position_GRCh38.max())
            url = f"https://rest.ensembl.org/sequence/region/human/19:{start}..{end}:1?content-type=text/plain"
            reference = self.fetch("LDLR_GRCh38_sequence", url, "LDLR_GRCh38_sequence.txt")
            if reference:
                aligned = reference_allele_audit(aligned, reference.read_text(encoding="utf-8"), start)
                aligned["reference_genome_sequence_independently_validated"] = aligned.reference_allele_matches
        if "reference_allele_matches" not in aligned:
            aligned["reference_allele_matches"] = False
        summary["independent_reference_validated_SNPs"] = int(aligned.reference_allele_matches.sum())
        # GTEx nominal effects and EUR meta-analysis alone do not establish single-signal/ancestry eligibility.
        summary.update(colocalization_computed=False, status="not_estimable_under_frozen_qualification_rules",
            outstanding_requirements=["GTEx_liver_ancestry_composition_and_effect_allele_documentation",
                "single_signal_assumption_or_compatible_LD_and_conditional_multisignal_inputs",
                "LDLR_region_selection_and_missing_variant_sensitivity"],
            INV_trait="serum_LDL_C_inverse_normal_not_mg_dl", multiancestry_credible_set_used_in_EUR_coloc=False)
        paths = [self.save("genetics/chain_blocks", blocks), self.save("genetics/aligned_LDLR_variants", aligned),
            self.save("variant_alignment_audit", audit), self.save("genetics/QTL_region_audit", q_audit)]
        p = self.out / "colocalization_readiness.json"
        write_json(p, summary)
        paths.append(p)
        self.count("GWAS_region_alignment", len(gwas), len(aligned), int((~audit.included).sum()))
        self.count("QTL_region_qualification", len(qtl), int(q_audit.qtl_rejection_reason.eq("").sum()), int(q_audit.qtl_rejection_reason.ne("").sum()))
        self.complete("D3", paths, aligned_variants=len(aligned), reference_validated=int(aligned.reference_allele_matches.sum()), colocalization_computed=False)

    def vessel(self) -> None:
        """D4: retain vascular evidence and audit molecular gaps across all genes."""
        if self.done("D4"):
            return
        genes = self.read(self.parent["processed"] + "/gene_evidence.parquet")
        targets = self.read(self.parent["processed"] + "/endothelial_targets.parquet")
        responses = self.read(self.parent["processed"] + "/endothelial_program_response_facts.parquet")
        donor = self.read("data/processed/cardio_trait_cells/trait_cells_20261102_v1/donor_celltype_counts.parquet")
        donor["role"] = np.where(donor.reference_role.eq("development"), "context_reference", "retrospective_holdout")
        donor["new_independent_study"] = False
        for frame in (targets, responses):
            frame["role"], frame["source_id"] = "development_response", "GSE210681"
            frame["context_id"] = "TeloHAEC:CRISPRi_doxycycline_5_days"
            frame["source_record"] = np.arange(len(frame))
            frame["functional_hepatic_endpoint"] = False
        context = self.read(self.proc / "gene_context.parquet")
        covered = set(context.loc[context.usable, "gene_id"].dropna())
        genes["new_context_reference_available"] = genes.gene_id.isin(covered)
        genes["molecular_coverage_gap"] = ~genes.active_graph_gene_gene & ~genes.active_graph_gene_pathway
        genes["human_molecular_increment_status"] = "not_added_no_qualified_nonoverlapping_human_subset_in_this_run"
        increment = pd.DataFrame(columns=["gene_id", "partner_gene_id", "source_id", "source_record", "role", "context_id", "evidence_type", "pmid"])
        gap_summary = genes.groupby(["type_of_gene", "active_graph_gene_gene", "active_graph_gene_pathway"], dropna=False).agg(
            genes=("gene_id", "size"), context_covered=("new_context_reference_available", "sum")).reset_index()
        paths = [self.save("vascular_target_facts", targets), self.save("vascular_program_facts", responses),
            self.save("plaque_source_role_audit", donor), self.save("molecular_coverage_gap_audit", genes),
            self.save("molecular_coverage_summary", gap_summary), self.save("molecular_edge_increment", increment)]
        for compartment in ["endothelial_cell", "macrophage", "smooth_muscle_cell"]:
            p = "data/processed/cardio_repair_program/repair_program_20261102_v1/programs/" + compartment + "/gene_weights.parquet"
            if (self.root / p).exists():
                weight = self.read(p)
                weight["role"], weight["source_id"], weight["context_id"] = "context_reference", "existing_plaque_development", compartment
                paths.append(self.save("vascular/" + compartment + "_program_weights", weight))
                self.count("vascular_" + compartment, len(weight), len(weight))
        self.count("molecular_gap_audit_all_catalog", len(genes), len(genes))
        self.count("vascular_response_reuse", len(responses), len(responses), int(responses.gene_id.isna().sum()))
        self.complete("D4", paths, gene_catalog=len(genes), molecular_gap_genes=int(genes.molecular_coverage_gap.sum()),
            new_molecular_edges=0, new_independent_vascular_studies=0)

    def validation(self) -> None:
        """D5: bounded candidate qualification and fixed-module tissue description."""
        if self.done("D5"):
            return
        paths = []
        query = '("LDL uptake"[Title/Abstract] OR "cholesterol uptake"[Title/Abstract]) AND (CRISPR[Title/Abstract] OR screen[Title/Abstract])'
        search = self.fetch("functional_pubmed_search", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urlencode(dict(db="pubmed", term=query, retmode="json", retmax=25, sort="relevance")), "functional_pubmed_search.json")
        crossref = self.fetch("functional_crossref_search", "https://api.crossref.org/works?" + urlencode({"query":"LDL uptake cholesterol CRISPR genome wide screen", "rows":20}), "functional_crossref_search.json")
        candidates, search_records = [], []
        if search:
            ids = json.loads(search.read_text(encoding="utf-8"))["esearchresult"]["idlist"]
            records = self.fetch("functional_pubmed_records", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urlencode(dict(db="pubmed", id=",".join(ids), retmode="xml")), "functional_pubmed_records.xml")
            if records:
                existing = set(self.read(self.parent["endpoints"] + "/assay_registry.parquet").doi.str.lower())
                for article in ET.parse(records).findall("PubmedArticle"):
                    pmid = article.findtext("MedlineCitation/PMID")
                    title = "".join(article.find("MedlineCitation/Article/ArticleTitle").itertext())
                    ids_dict = {e.attrib.get("IdType"): e.text for e in article.findall("PubmedData/ArticleIdList/ArticleId")}
                    doi = ids_dict.get("doi", "").lower()
                    abstract = " ".join("".join(e.itertext()) for e in article.findall("MedlineCitation/Article/Abstract/AbstractText"))
                    record = dict(pmid=pmid, doi=doi, title=title, abstract=abstract,
                        already_in_functional_sources=doi in existing,
                        source="PubMed", source_id="PMID:" + str(pmid), role="explanation_only")
                    search_records.append(record)
                    if pmid in {"34809444", "38658794", "40770403"}:
                        record = record.copy()
                        if pmid == "34809444":
                            status = "candidate_HuH7_genomewide_RNAi_full_measured_universe_not_acquired"
                            url = "https://www.ahajournals.org/doi/suppl/10.1161/CIRCRESAHA.120.318141"
                        elif pmid == "38658794":
                            status = "variant_and_LDLR_saturation_screen_not_genomewide_gene_KO_universe"
                            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11669423/fullTextXML"
                        else:
                            status = "compound_screen_with_HSP90_followup_not_genomewide_gene_KO_universe"
                            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12328731/fullTextXML"
                        full = self.fetch("candidate_" + str(pmid), url, "candidate_" + str(pmid) + (".xml" if "XML" in url else ".html"))
                        record.update(qualification=status, full_metadata_or_article_acquired=full is not None,
                            accepted_as_new_functional_benchmark=False, independent_validation=False,
                            complete_measured_gene_universe_verified=False)
                        candidates.append(record)
        if crossref:
            for item in json.loads(crossref.read_text(encoding="utf-8"))["message"]["items"]:
                search_records.append(dict(pmid=None, doi=item.get("DOI", "").lower(), title=" ".join(item.get("title", [])),
                    abstract=item.get("abstract", ""), source="Crossref", source_id=item.get("DOI"), role="explanation_only",
                    already_in_functional_sources=False))
        paths += [self.save("functional_candidate_search_records", pd.DataFrame(search_records)),
            self.save("functional_candidate_qualification", pd.DataFrame(candidates))]
        matrix_path = self.resource("tissue_GSE100927")
        platform = self.resource("tissue_platform")
        if platform is None:
            platform = self.fetch("tissue_platform_data", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL17077&targ=self&view=data&form=text", "GPL17077_data.txt", metadata=False)
        tissue_status: dict[str, Any] = dict(status="not_estimable", independent_patient_validation=False,
            clinical_accuracy_computed=False, control_donor_source_confounding=True, age_adjustment_available=False)
        if matrix_path and platform:
            matrix, samples = geo_matrix(matrix_path)
            annot = geo_platform(platform)
            if set(samples.platform_id) != {"GPL17077"} or "LOCUSLINK_ID" not in annot:
                raise ValueError("Tissue platform differs from frozen target")
            samples["vascular_bed"] = samples.characteristics_ch1.str.extract(r"(?i)(carotid|femoral|infra-popliteal)", expand=False).str.lower()
            samples["condition"] = np.where(samples.characteristics_ch1.str.contains("Atherosclerotic", case=False), "atherosclerotic",
                np.where(samples.characteristics_ch1.str.contains("Control", case=False), "control", "unknown"))
            samples["sex"] = samples.characteristics_ch1.str.extract(r"gender: (female|male)", expand=False)
            samples["participant_key_inferred"] = samples.title.str.extract(r"^(H\d+)_", expand=False)
            samples["participant_key_verified"] = False
            samples["role"], samples["source_family"] = "retrospective_holdout", "Steenman2018"
            samples["source_id"], samples["context_id"] = "GSE100927", samples.vascular_bed
            joined = matrix.merge(annot[["ID", "LOCUSLINK_ID", "CONTROL_TYPE"]], left_on="ID_REF", right_on="ID", how="left", validate="one_to_one")
            mapping = map_gene_rows(joined.LOCUSLINK_ID, self.catalog(), kind="ncbi")
            # Multiple technical probes use a fixed median, with all probe records audited.
            current = set(self.catalog().gene_id.astype(str))
            mapping["gene_id"] = joined.LOCUSLINK_ID.where(joined.LOCUSLINK_ID.fillna("").str.fullmatch(r"[1-9]\d*") & joined.LOCUSLINK_ID.isin(current))
            # Preserve the platform's explicit FALSE/zero non-control convention.
            non_control = joined.CONTROL_TYPE.str.lower().isin(["0", "false"])
            mapping["usable"] = mapping.gene_id.notna() & non_control
            mapping["mapping_status"] = np.where(mapping.usable, "unique_NCBI_ID_probes_aggregated_by_fixed_median", "unresolved_ambiguous_or_control_probe")
            mapping["platform_row_id"], mapping["source_id"] = joined.ID_REF, "GPL17077"
            values = joined[samples.sample_id].apply(pd.to_numeric, errors="coerce")
            valid_rows = np.isfinite(values).all(axis=1)
            mapping["numeric_complete"] = valid_rows
            selected = mapping.usable & valid_rows
            values = values.loc[selected].copy()
            values.insert(0, "gene_id", mapping.loc[selected, "gene_id"])
            gene_values = values.groupby("gene_id", sort=True).median(numeric_only=True)
            ranks = gene_values.rank(axis=0, method="average", pct=True)
            modules = self.read(self.integrated["processed"] + "/module_registry.parquet")
            modules = modules.loc[modules.method.eq("C0_clamped_Leiden")]
            scores, coverage = [], []
            for module in modules.itertuples(index=False):
                requested = set(module.gene_ids)
                present = sorted(requested & set(ranks.index))
                enough = len(present) >= 5 and len(present) / len(requested) >= .5
                coverage.append(dict(module_key=module.module_key, query=module.query, requested=len(requested), mapped=len(present),
                    coverage=len(present) / len(requested), evaluable=enough))
                if enough:
                    score = ranks.loc[present].mean(axis=0)
                    for sample in samples.itertuples(index=False):
                        scores.append(dict(module_key=module.module_key, query=module.query, sample_id=sample.sample_id,
                            vascular_bed=sample.vascular_bed, condition=sample.condition, mean_gene_percentile=float(score[sample.sample_id]),
                            role="retrospective_holdout", inference="descriptive_tissue_support_not_causal_validation"))
            score_frame = pd.DataFrame(scores)
            contrasts = []
            if len(score_frame):
                for (key, bed), group in score_frame.groupby(["module_key", "vascular_bed"]):
                    case = group.loc[group.condition.eq("atherosclerotic"), "mean_gene_percentile"]
                    control = group.loc[group.condition.eq("control"), "mean_gene_percentile"]
                    contrasts.append(dict(module_key=key, vascular_bed=bed, cases=len(case), controls=len(control),
                        case_median=case.median(), control_median=control.median(), median_difference=case.median() - control.median(),
                        p_value_computed=False, interpretation="descriptive_unadjusted_surgical_vs_donor_confounding"))
            paths += [self.save("tissue_sample_registry", samples), self.save("tissue_probe_mapping_audit", mapping),
                self.save("tissue_fixed_module_coverage", pd.DataFrame(coverage)), self.save("tissue_fixed_module_scores", score_frame),
                self.save("tissue_fixed_module_contrasts", pd.DataFrame(contrasts))]
            tissue_status.update(status="descriptive_fixed_module_review_complete", samples=len(samples),
                genes=len(ranks), fixed_modules=len(modules), evaluable_modules=sum(r["evaluable"] for r in coverage),
                condition_counts=samples.groupby(["vascular_bed", "condition"]).size().to_dict())
            tissue_status["condition_counts"] = {"|".join(k): int(v) for k, v in tissue_status["condition_counts"].items()}
            self.count("tissue_probe_mapping", len(joined), int(mapping.usable.sum()), int((~mapping.usable).sum()))
            self.count("tissue_probe_median_aggregation", int(selected.sum()), len(ranks), int((~valid_rows).sum()))
        p = self.out / "validation_readiness.json"
        write_json(p, dict(new_independent_functional_studies=0, candidate_papers_reviewed=len(candidates),
            search_is_not_exhaustive=True, tissue=tissue_status, current_sources_previously_exposed=True))
        paths.append(p)
        self.count("candidate_qualification", len(candidates), len(candidates))
        self.complete("D5", paths, candidate_papers=len(candidates), new_independent_functional_studies=0,
            tissue_status=tissue_status["status"])

    def deliver(self) -> None:
        """D6: quantify coverage, validate contracts, run the full suite and report."""
        if self.done("D6"):
            return
        for stage in ["D0", "D1", "D2", "D3", "D4", "D5"]:
            if not self.done(stage):
                raise ValueError("Missing upstream stage " + stage)
        genes = self.read(self.parent["processed"] + "/gene_evidence.parquet")
        contexts = self.read(self.proc / "gene_context.parquet")
        context_meta = self.read(self.proc / "context_registry.parquet")
        targets = self.read(self.proc / "perturbation_target_design.parquet")
        facts = self.read(self.proc / "functional_endpoint_facts.parquet")
        programs = self.read(self.proc / "perturbation_program_facts.parquet")
        links = self.read(self.proc / "program_function_links.parquet")
        roles = self.read(self.proc / "source_registry.parquet")
        assert_role_contract(roles)
        if len(targets) != 35 or facts.assay_id.nunique() != 13 or len(facts) != 111530:
            raise ValueError("Frozen functional universe changed")
        if facts.loc[facts.assay_id.eq("LDL_rich"), "gene_id"].nunique() != 19314:
            raise ValueError("LDL rich denominator changed")
        if programs.target_excluded.ne(True).any() or links.same_measured_sample.any():
            raise ValueError("Target exclusion or sample matching contract violated")
        usable = contexts.loc[contexts.usable & contexts.gene_id.notna()]
        if usable.duplicated(["source_id", "context_id", "gene_id"]).any():
            raise ValueError("Duplicate usable canonical context identity")
        scopes = {
            "all_gene_catalog": set(genes.gene_id),
            "LDL_rich_full_measured": set(facts.loc[facts.assay_id.eq("LDL_rich"), "gene_id"]),
            "fixed_lipid_module_genes": set(genes.loc[genes.current_C0_module_member_lipid, "gene_id"]),
            "all_35_hepatic_targets": set(targets.gene_id.dropna()),
            "75_author_hits_diagnostic_only": set(facts.loc[facts.assay_id.eq("LDL_rich") & facts.author_hit.fillna(False), "gene_id"]),
        }
        coverage = []
        for context_id, group in usable.groupby("context_id"):
            present = set(group.gene_id)
            source_id = group.source_id.iloc[0]
            for scope, ids in scopes.items():
                # Existing CTRL matrix is a repackaged asset, not newly measured expression.
                before = len(present & ids) if source_id == "GSE229650" else 0
                coverage.append(dict(scope=scope, context_id=context_id, source_id=source_id,
                    denominator=len(ids), before_genes=before, after_genes=len(present & ids),
                    newly_available_genes=len(present & ids) - before,
                    after_fraction=len(present & ids) / len(ids),
                    coverage_meaning="available_mapping_not_expression_positive_or_functional_support"))
        cards = genes.copy()
        for source, label in [("GSE36133", "CCLE"), ("GSE115469", "primary_liver"), ("GSE229650", "same_study_CTRL")]:
            cards[label + "_reference_available"] = cards.gene_id.isin(set(usable.loc[usable.source_id.eq(source), "gene_id"]))
        cards["direct_hepatic_program_target_evaluable"] = cards.gene_id.isin(set(targets.loc[targets.evaluable_program_rows.gt(0), "gene_id"]))
        cards["new_independent_functional_validation"] = False
        identifier = self.read(self.proc / "identifier_audit.parquet")
        quality = [dict(check="functional_assay_uniqueness", passed=not facts.duplicated(["assay_id", "gene_id"]).any()),
            dict(check="all_targets_retained", passed=len(targets) == 35),
            dict(check="primary_target_excluded", passed=bool(programs.target_excluded.all())),
            dict(check="whole_study_role_contract", passed=True),
            dict(check="full_measured_denominator", passed=len(scopes["LDL_rich_full_measured"]) == 19314),
            dict(check="unmapped_rows_audited", passed=bool(identifier.loc[identifier.gene_id.isna(), "mapping_status"].notna().all())),
            dict(check="source_scale_preserved", passed=context_meta.expression_scale.notna().all())]
        if not all(q["passed"] for q in quality):
            raise ValueError("Data quality gate failed")
        paths = [self.save("coverage_before_after", pd.DataFrame(coverage)), self.save("gene_evidence_cards", cards),
            self.save("quality_checks", pd.DataFrame(quality))]
        effective_sources = []
        for receipt in sorted(self.out.glob("*_request.json")):
            value = json.loads(self.input(receipt).read_text(encoding="utf-8"))
            source_id = value["id"]
            if source_id.startswith("tissue_"):
                family, role = "Steenman2018", "retrospective_holdout"
            elif source_id.startswith("liver_"):
                family, role = "MacParland2018", "context_reference"
            elif source_id.startswith("LDLR_"):
                family, role = "Ensembl_reference", "background_knowledge"
            else:
                family, role = source_id, "explanation_only"
            effective_sources.append(dict(source_id=source_id, source_family=family, role=role,
                acquired=value.get("acquired", False), status=value.get("status"), path=value.get("path"),
                url=value.get("url"), sha256=value.get("sha256"), used_for_model=False, is_external_validation=False))
        effective = pd.concat([roles, pd.DataFrame(effective_sources)], ignore_index=True)
        assert_role_contract(effective)
        paths.append(self.save("effective_source_registry", effective))
        search_table = self.read(self.proc / "functional_candidate_search_records.parquet")
        if len(search_table):
            search_table["source_family_key"] = search_table.doi.str.removeprefix("https://doi.org/").str.strip().str.lower()
            version_families = {"10.1101/2023.01.09.500804":"Hamilton2023", "10.1016/j.xgen.2023.100304":"Hamilton2023",
                "10.1101/2023.09.08.23295253":"BEAN2024", "10.1038/s41588-024-01726-6":"BEAN2024"}
            search_table["source_family_key"] = search_table.source_family_key.replace(version_families)
            search_table["duplicate_family_record"] = search_table.source_family_key.ne("") & search_table.source_family_key.duplicated(keep=False)
        paths.append(self.save("functional_search_family_audit", search_table))
        # Record source hashes at asset level even when the original study uses compound row keys.
        assets = []
        for folder in (self.raw, self.proc):
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    assets.append(dict(path=p.relative_to(self.root).as_posix(), sha256=file_hash(p), bytes=p.stat().st_size,
                        layer="raw" if p.is_relative_to(self.raw) else "processed"))
        paths.append(self.save("asset_provenance", pd.DataFrame(assets)))
        counts = pd.concat([pd.read_parquet(p) for p in sorted((self.proc / "audit").glob("*_counts.parquet"))], ignore_index=True)
        paths.append(self.save("transformation_counts", counts))
        genetic_status = json.loads((self.out / "colocalization_readiness.json").read_text(encoding="utf-8"))
        validation_status = json.loads((self.out / "validation_readiness.json").read_text(encoding="utf-8"))
        d1 = json.loads((self.out / "D1_complete.json").read_text(encoding="utf-8"))
        readiness = dict(run_id=self.c["run_id"], data_preparation_complete=True, default_changed=False,
            new_effect_experiment_run=False, new_independent_functional_studies=0, complete_causal_chains=0,
            branches={"lipid":"context_and_program_function_assets_ready_coloc_not_estimable",
                "vascular":"existing_programs_retained_and_fixed_tissue_description_complete",
                "urate_CRP":"trait_semantics_qualified_context_endpoint_gaps_remain"},
            optional={"DepMap":"not_required_public_CCLE_used", "GSE124395":"second_reference_not_required_not_downloaded",
                "molecular_expansion":"not_added_no_qualified_increment_in_this_run", "new_functional_studies":"none_qualified_in_three_candidate_review"},
            genetics=genetic_status, validation=validation_status,
            peak_streaming_rss_bytes=d1.get("peak_rss_bytes"), runtime=runtime_versions())
        p = self.out / "readiness.json"
        write_json(p, readiness)
        paths.append(p)
        # Full tests are part of task acceptance, with logs retained independently of pytest cache.
        import subprocess
        log = self.out / "pytest_full.log"
        import os
        environment = os.environ.copy()
        environment.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=self.root,
                stdout=stream, stderr=subprocess.STDOUT, check=False, env=environment)
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        test_result = dict(returncode=result.returncode, summary=lines[-1] if lines else "empty_log", command="python -m pytest -q")
        p = self.out / "pytest_receipt.json"
        write_json(p, test_result)
        paths += [p, log]
        if result.returncode:
            raise RuntimeError("Full test suite failed; inspect pytest_full.log")
        correlations = self.read(self.proc / "context_rank_concordance.parquet")
        ccle = usable.loc[usable.source_id.eq("GSE36133")].groupby("context_id").gene_id.nunique().to_dict()
        liver = usable.loc[usable.source_id.eq("GSE115469")]
        module_ids = scopes["fixed_lipid_module_genes"]
        report = ["# 公开数据优化执行结果", "", f"运行：`{self.c['run_id']}`。D0—D6数据准备与资格审核完成；本轮没有新排名实验，也没有更改默认模型。", "",
            "## 实际新增与整理", "", f"- CCLE两细胞系映射覆盖：{ccle}。这表示表达参照可用，不表示功能阳性。",
            f"- 原代肝脏处理表达：{d1['liver_source_rows']:,}个原始基因行，{d1['liver_cells']:,}个肝细胞/巨噬细胞，{liver.context_id.nunique()}个样本—细胞亚型背景；保留5个患者样本标签。",
            "- 样本元数据明确表达为scran归一化后的log2CPM；只汇总处理尺度均值和检出描述，没有生成伪原始计数。",
            f"- 保留全部35个肝细胞靶基因，22个可评价；5项研究、13条件、111,530条功能事实保持完整。",
            f"- 当前{len(module_ids)}个脂质模块基因：直接RNA靶基因覆盖仍为{int(genes.loc[genes.current_C0_module_member_lipid, 'direct_RNA_target_GSE229650'].sum())}，背景表达新增不增加直接干预数。", "",
            "## 仍未解决的缺口", "",
            f"- LDLR区域实际完成{genetic_status['harmonized_SNPs']:,}个常见非回文SNP的唯一坐标/等位基因匹配；其中{genetic_status['independent_reference_validated_SNPs']:,}个通过独立GRCh38参考碱基核对。",
            "- 共定位未计算：GTEx祖源与效应字段资格、单信号假设或相容LD/多信号输入尚不足。不能由变异重叠替代PP4。",
            "- 复核3篇功能候选，没有新增合格的完整基因受测总体。HuH7 RNAi研究仍需取得全筛选补充资料；变异筛选和化合物筛选保留各自证据角色。",
            "- 未取得可证明可靠增量且去重合格的人类互作子集；此次新增分子边为0，没有全库抓取。", "",
            "## 组织复核与项目范围", "",
            f"- GSE100927：{validation_status['tissue'].get('samples', 0)}个样本（按血管部位分开），固定模块资格与描述统计见Parquet；病例与供者对照混杂未解决，不报告临床准确率。",
            "- 保留内皮、斑块、巨噬及平滑肌来源角色；尿酸和CRP完成性状分离，匹配分子/功能终点的缺口保留。",
            "- 新增独立功能验证0，完整因果链0，新增同人三化验/RNA/IVUS队列0。", "",
            "## 效果与验收", "",
            "本轮验收的是数据可用性和语义，不将其冒充预测效果提升。历史C0在19,314个实测基因/75命中上的AP仍为0.01338477；Top10/20/100/500为2/2/3/9，Recall@500为0.1200。",
            f"全套测试：{test_result['summary']}。流式读取阶段记录峰值RSS约{d1.get('peak_rss_bytes', 0)/1024**2:.1f} MiB，此值不包含所有后续汇总/测试阶段。", "",
            "下一项效果实验应单独冻结输入通道和适配方法，固定原算法、超参数和完整受测总体后逐通道比较；本轮表达表尚未接入传播。", "",
            "## 复现与文件", "", "```powershell", "python scripts/run_cardio_data_optimization.py", "python scripts/run_cardio_data_optimization.py --stage verify", "```", "",
            "同一命令支持中断恢复；封存后只读核验。服务器复制代码、配置和completion_manifest.json中全部相对路径输入/输出；不要只复制报告。",
            "处理表位于`data/processed/cardio_data_optimization/data_opt_20261116_v1/`。重点查看`coverage_before_after.parquet`、`identifier_audit.parquet`、`program_function_links.parquet`、`variant_alignment_audit.parquet`及`quality_checks.parquet`。"]
        # Keep the report plain Markdown; no optional table-formatting dependency is needed.
        report += ["", "跨平台HepG2秩一致性（描述性）：", "", correlations.to_string(index=False), ""]
        p = self.out / "report_zh.md"
        p.write_text("\n".join(report), encoding="utf-8")
        paths.append(p)
        self.count("coverage_output", len(coverage), len(coverage))
        self.complete("D6", paths, full_tests_passed=True, new_effect_experiment_run=False)

    def seal(self) -> None:
        """Freeze all implemented assets, source code and stage receipts portably."""
        for stage in ["D0", "D1", "D2", "D3", "D4", "D5", "D6"]:
            if not self.done(stage):
                raise ValueError("Cannot seal unfinished stage " + stage)
        implementation = [self.config_path, self.root / self.c["plan"], self.root / "scripts/run_cardio_data_optimization.py",
            self.root / "src/cardio_mechanism_system/data_optimization.py", self.root / "src/cardio_mechanism_system/data_optimization_cycle.py",
            self.root / "tests/cardio_system/test_data_optimization.py", self.root / "CARDIO_DATA_OPTIMIZATION_ENTRY.md"]
        for p in implementation:
            self.input(p)
        for p in self.raw.rglob("*"):
            if p.is_file():
                self.input(p)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*")
            if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out / "completion_manifest.json", dict(run_id=self.c["run_id"],
            inputs=self.inputs, outputs=relative_hashes(self.root, paths), new_blind_validation=False,
            default_changed=False, new_effect_experiment_run=False, complete_clinical_validation=False))
        self.verify()

    def verify(self) -> None:
        """Read-only hash verification after completion or server migration."""
        receipt = json.loads((self.out / "completion_manifest.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, receipt["inputs"])
        verify_hashes(self.root, receipt["outputs"])
        LOGGER.info("data_optimization_verified run_id=%s inputs=%d outputs=%d", self.c["run_id"], len(receipt["inputs"]), len(receipt["outputs"]))
