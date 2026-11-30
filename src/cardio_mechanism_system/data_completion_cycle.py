"""Bounded public functional-source recovery with immutable historical assets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any
from urllib.parse import quote, urlparse
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

import pandas as pd

from cardio_mechanism_system.data_chain_acquisition import PublicAcquisition
from cardio_mechanism_system.data_chain_acquisition import resource_links
from cardio_mechanism_system.data_completion import batch_program_responses, content_qualification, supplemental_hit_rows
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet

LOGGER = logging.getLogger(__name__)


class DataCompletionCycle:
    """Keep data recovery, source qualification and model evaluation distinct."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root = root.resolve()
        self.config_path = config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.raw, self.interim, self.proc, self.out = (self.root / self.c[k] for k in ("raw", "interim", "processed", "output"))
        for folder in (self.raw, self.interim, self.proc, self.out):
            if not folder.resolve().is_relative_to(self.root):
                raise ValueError("Path escapes repository")
            folder.mkdir(parents=True, exist_ok=True)
        self.client = PublicAcquisition(self.root, self.c)
        self.client.interim = self.interim
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def input(self, name: str | Path) -> Path:
        """Register the bytes of every source actually used."""
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Input escapes repository")
        self.inputs[path.relative_to(self.root).as_posix()] = file_hash(path)
        return path

    def read(self, name: str | Path) -> pd.DataFrame:
        """Read a registered processed table."""
        return pd.read_parquet(self.input(name))

    def save(self, name: str, frame: pd.DataFrame) -> Path:
        """Save new processed tables separately from all historical versions."""
        path = self.proc / (name + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return path

    def count(self, operation: str, before: int, after: int, unresolved: int = 0, **extra: Any) -> None:
        """Track each transform's denominator, exclusions and unresolved identities."""
        self.counts.append(dict(operation=operation, input_count=before, output_count=after,
            removed_count=max(0, before-after), added_count=max(0, after-before),
            unresolved_identifiers=unresolved, **extra))

    def fetch(self, source_id: str, url: str, filename: str, *, metadata: bool = True) -> Path | None:
        """Attempt an exact public URL once, preserving the request and raw bytes."""
        if "zora.uzh.ch" in url:
            raise ValueError("Known verification route must not be automatically retried")
        request = self.out / (source_id + "_request.json")
        if request.exists():
            result = json.loads(request.read_text(encoding="utf-8"))
        else:
            used = sum(p.stat().st_size for p in self.raw.iterdir() if p.is_file())
            maximum = self.c["acquisition"]["maximum_metadata_bytes" if metadata else "maximum_file_bytes"]
            if used + maximum > self.c["acquisition"]["maximum_total_bytes"]:
                raise ValueError("Acquisition total cap reached")
            if len(list(self.out.glob("*_request.json"))) >= len(self.c["sources"]) + self.c["acquisition"]["maximum_dynamic_files"]:
                raise ValueError("Dynamic resource budget reached")
            # Once observed, verification pages prohibit further automated requests on that host.
            for old_request in self.out.glob("*_request.json"):
                old = json.loads(old_request.read_text(encoding="utf-8"))
                if old.get("acquired") and urlparse(old["url"]).netloc == urlparse(url).netloc:
                    if content_qualification(self.root / old["path"])["verification_page"]:
                        write_json(request, dict(id=source_id, url=url, filename=filename, acquired=False,
                            status="do_not_auto_retry_host_verification"))
                        return None
            result = self.client.fetch(dict(id=source_id, url=url, filename=filename), metadata=metadata)
            write_json(request, result)
        self.input(request)
        if not result.get("acquired"):
            LOGGER.warning("source_unavailable id=%s status=%s", source_id, result["status"])
            return None
        path = self.input(result["path"])
        self.input(result["path"] + ".receipt.json")
        if file_hash(path) != result["sha256"]:
            raise ValueError("Acquired source hash differs")
        return path

    def acquire(self) -> None:
        """Use exact metadata first; do not download hit-only lists as benchmarks."""
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda s: self.fetch(s["id"], s["url"], s["filename"]), self.c["sources"]))
        for study in ("U2", "Smith", "Hamilton"):
            path = self.raw / (study + "_EPMC.json")
            if not path.exists():
                continue
            value = json.loads(self.input(path).read_text(encoding="utf-8"))
            results = value.get("resultList", {}).get("result", [])
            if len(results) != 1:
                LOGGER.warning("paper_identity_not_unique study=%s results=%d", study, len(results))
                continue
            pmcid = results[0].get("pmcid")
            if pmcid:
                self.fetch(study + "_fulltext", f"https://www.ebi.ac.uk/europepmc/webservices/rest/{quote(pmcid)}/fullTextXML", study + "_fulltext.xml")
        followups = [
            ("Smith_NCBI_XML", "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id=PMC10174261", "Smith_OA.xml"),
            ("Smith_PMC_efetch", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=10174261", "Smith_PMC.xml"),
            ("U2_sgul_index", "https://openaccess.sgul.ac.uk/id/eprint/113907/", "U2_sgul_index.html"),
            ("U2_UCL_index", "https://discovery.ucl.ac.uk/id/eprint/10142022/", "U2_UCL_index.html"),
            ("U2_HAL_metadata", "https://api.archives-ouvertes.fr/search/?q=halId_s:hal-03554168&wt=json&fl=title_s,doiId_s,fileMain_s,files_s,uri_s", "U2_HAL_metadata.json"),
            ("Smith_escholarship", "https://escholarship.org/uc/item/41x481zw", "Smith_escholarship.html"),
            ("functional_openalex_search", "https://api.openalex.org/works?search=LDL%20uptake%20genome-wide%20screen&per_page=8", "functional_openalex_search.json"),
        ]
        for args in followups:
            self.fetch(*args)
        page = self.raw / "U2_UCL_index.html"
        if page.exists():
            links = resource_links(self.input(page).read_text(encoding="utf-8"), "https://discovery.ucl.ac.uk/id/eprint/10142022/")
            files = [u for u in links if "/7/" in u and u.endswith(".pdf")]
            if files:
                self.fetch("U2_UCL_supplement", files[0], "U2_UCL_supplement.pdf", metadata=False)
        # Exact file names come from PMC XML, never guessed attachment suffixes.
        smith = self.raw / "Smith_PMC.xml"
        if smith.exists():
            tree = ET.parse(self.input(smith))
            files = [e.get("{http://www.w3.org/1999/xlink}href") for e in tree.findall(".//media")][:5]
            for i, name in enumerate(files):
                self.fetch("Smith_" + str(i), "https://pmc.ncbi.nlm.nih.gov/articles/instance/10174261/bin/" + name, name, metadata=False)
        base = "https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-021-26787-7/MediaObjects/"
        for i in (3, 4, 6):
            suffix = "docx" if i == 3 else "xlsx"
            self.fetch("Goedeke_S" + str(i), base + f"41467_2021_26787_MOESM{i}_ESM.{suffix}", f"Goedeke_MOESM{i}.{suffix}", metadata=False)
        LOGGER.info("source_acquisition_complete requests=%d", len(list(self.out.glob("*_request.json"))))

    def audit(self) -> None:
        """Compare original source labels and retain unresolvable QC fields."""
        rows = []
        for p in sorted(self.out.glob("*_request.json")):
            r = json.loads(self.input(p).read_text(encoding="utf-8"))
            row = dict(source_id=r["id"], url=r["url"], transport_acquired=bool(r.get("acquired")),
                transport_status=r["status"], acquired_data_not_equal_qualified_benchmark=True)
            if r.get("acquired"):
                source = self.input(r["path"])
                self.input(r["path"] + ".receipt.json")
                if file_hash(source) != r["sha256"]:
                    raise ValueError("Raw receipt mismatch")
                row.update(content_qualification(source))
            rows.append(row)
        self.save("source_content_audit", pd.DataFrame(rows))
        self.count("source_content_qualification", len(rows), sum(bool(r.get("expected_content_matches")) for r in rows),
            unavailable=sum(not r["transport_acquired"] for r in rows))
        raw = self.read(self.c["label_audit"] + "/raw_audit/goedeke2021.parquet")
        differences = self.read(self.c["label_audit"] + "/classification_disagreements.parquet")
        path = self.input(self.raw / "Goedeke_MOESM4.xlsx")
        source_rows = read_xlsx_sheet(path, "siRNA Screen Hits")
        hits = supplemental_hit_rows(source_rows)
        self.save("goedeke_paper_hit_list", hits)
        rejected = [r for r in source_rows if int(r["excel_row"]) not in set(hits.source_excel_row)]
        self.save("goedeke_non_gene_sheet_rows", pd.DataFrame(dict(source_excel_row=r["excel_row"],
            reason="header_blank_or_section_not_gene_record", cells_json=json.dumps(r["cells"], ensure_ascii=False)) for r in rejected))
        self.count("paper_hit_list_gene_rows", len(source_rows), len(hits), int((~hits.numeric_valid).sum()))
        lookup = hits.loc[~hits.duplicate_source_gene].set_index("original_gene_id")
        raw["paper_listed_hit"] = raw.original_explicit_id.isin(lookup.index)
        raw["paper_z_values_complete"] = raw.original_explicit_id.map(lookup.numeric_valid).fillna(False).astype(bool)
        errors = []
        for k in (1, 2, 3):
            a = pd.to_numeric(raw[f"Robust Z-Score {k}"], errors="coerce")
            b = pd.to_numeric(raw.original_explicit_id.map(lookup["z" + str(k)]), errors="coerce")
            errors.append((a-b).abs())
        raw["paper_database_max_abs_z_difference"] = pd.concat(errors, axis=1).max(axis=1, skipna=False)
        raw["paper_database_z_agree_1e_6"] = raw.paper_z_values_complete & raw.paper_database_max_abs_z_difference.le(1e-6)
        raw["paper_hit_but_database_inactive"] = raw.paper_listed_hit & raw.PUBCHEM_ACTIVITY_OUTCOME.eq("Inactive")
        raw["database_active_not_in_paper_list"] = raw.PUBCHEM_ACTIVITY_OUTCOME.eq("Active") & ~raw.paper_listed_hit
        self.save("goedeke_paper_database_comparison", raw[["source_record", "PUBCHEM_SID", "original_explicit_id", "gene_id",
            "PUBCHEM_ACTIVITY_OUTCOME", "eligible_audit", "paper_listed_hit", "paper_z_values_complete",
            "paper_database_max_abs_z_difference", "paper_database_z_agree_1e_6", "paper_hit_but_database_inactive", "database_active_not_in_paper_list"]])
        join = differences.merge(raw[["source_record", "paper_listed_hit", "paper_database_max_abs_z_difference",
            "paper_database_z_agree_1e_6"]], how="left", on="source_record", validate="one_to_one")
        if len(join) != 197:
            raise ValueError("Historical disagreement population changed")
        self.save("goedeke_disagreement_followup", join)
        self.count("historical_disagreement_followup", len(differences), len(join))
        fields = []
        for field, available, scope, note in [
            ("three_replicate_robust_z", True, "all_PubChem_source_rows", "existing_source_values"),
            ("siRNA_identifiers_and_sequences", True, "all_PubChem_source_rows", "present_not_new_independent_validation"),
            ("plate_and_well", True, "all_PubChem_source_rows", "preserved_original_coordinates"),
            ("valid_cell_counts", False, "inspected_PubChem_and_supplementary_tables", "not_recoverable_from_available_fields"),
            ("final_toxicity_exclusion_flags", False, "inspected_PubChem_and_supplementary_tables", "cannot_reconstruct_author_filter"),
            ("published_positive_source_list", True, "paper_Supplementary_Data1_only", "hit_only_not_full_measured_universe"),
        ]:
            fields.append(dict(field=field, available=available, scope=scope, note=note, labels_overridden=False))
        self.save("goedeke_QC_field_availability", pd.DataFrame(fields))
        available = raw.loc[raw.eligible_audit]
        summary = dict(paper_hit_rows=len(hits), paper_unique_source_genes=hits.original_gene_id.nunique(),
            paper_rule_disagreements=int((~hits.literal_two_replicate_hit & hits.numeric_valid).sum()),
            paper_matches_database_rows=int(raw.paper_listed_hit.sum()),
            matched_numeric_agreement=int(raw.paper_database_z_agree_1e_6.sum()),
            eligible_paper_hit_database_inactive=int(available.paper_hit_but_database_inactive.sum()),
            eligible_database_active_not_in_paper=int(available.database_active_not_in_paper_list.sum()),
            original_197_paper_listed=int(join.paper_listed_hit.sum()),
            valid_cell_counts_recovered=False, toxicity_flags_recovered=False, author_labels_changed=False)
        write_json(self.out / "QC_recovery.json", summary)
        # Quote/page anchors retain the distinction between a supplement and its absent data table.
        import pymupdf
        doc = pymupdf.open(self.input(self.raw / "U2_UCL_supplement.pdf"))
        passages = []
        for i, page in enumerate(doc):
            text = page.get_text()
            if any(s in text.lower() for s in ("complete screening dataset", "lower ranking threshold", "plate", "cell number", "rsa analysis")):
                passages.append(dict(study="U2_2021", page=i+1, text=text, source_sha256=file_hash(self.raw / "U2_UCL_supplement.pdf")))
        self.save("new_method_source_passages", pd.DataFrame(passages))
        self.count("U2_supplement_relevant_pages", len(doc), len(passages))
        doc.close()
        qualification = [dict(study="U2_2021", endpoint="cellular_LDL_uptake", complete_universe=False,
            role="methods_only", reason="PDF_describes_separate_complete_Table_I_file_not_contained_in_PDF", accepted_new_benchmark=False),
            dict(study="Smith2022", endpoint="surface_LDLR_abundance", complete_universe=False,
            role="methods_only", reason="PMC_attachment_responses_are_verification_HTML", accepted_new_benchmark=False),
            dict(study="Goedeke2021_Supp_Data1", endpoint="cellular_LDL_uptake", complete_universe=False,
            role="same_study_source_QC", reason="positive_only_list_same_existing_source_family", accepted_new_benchmark=False)]
        self.save("new_functional_source_qualification", pd.DataFrame(qualification))
        self.save("audit/source_counts", pd.DataFrame(self.counts))
        self.counts = []
        write_json(self.out / "audit_inputs.json", dict(inputs=self.inputs))
        LOGGER.info("QC_recovery_complete details=%s", summary)

    def programs(self) -> None:
        """Expand within-batch RNA readouts without changing any functional labels."""
        bridge = self.c["bridge"]
        expression = self.read(bridge + "/expression.parquet").set_index("gene_id")
        columns = self.read(bridge + "/column_audit.parquet")
        targets = self.read(bridge + "/target_mapping.parquet")
        membership = self.read(bridge + "/pathway_membership.parquet")
        pathways = self.read(bridge + "/pathway_registry.parquet")
        all_programs, members, design = batch_program_responses(expression, columns, targets, membership, pathways)
        primary = all_programs.loc[all_programs.target_excluded].copy()
        historical = self.read(self.c["previous"] + "/perturbation_program_facts.parquet")
        keys = ["target", "condition", "pathway_id"]
        paired = historical.merge(primary.loc[primary.batch.eq("1")], on=keys, suffixes=("_old", "_new"), validate="one_to_one")
        if len(paired) != len(historical) or not np.allclose(paired.mean_log2_expression_delta_old,
                paired.mean_log2_expression_delta_new, rtol=0, atol=0, equal_nan=True):
            raise ValueError("Old batch1 program values did not reproduce")
        from cardio_mechanism_system.data_chain import program_endpoint_links
        facts = self.read(self.c["recovery"] + "/repaired_facts.parquet")
        registry = self.read(self.c["recovery"] + "/assay_registry.parquet")
        # The previous export already contains registry metadata; the link helper joins it itself.
        facts = facts.drop(columns=[c for c in registry if c != "assay_id" and c in facts])
        all_links = []
        for batch, part in primary.groupby("batch", sort=True):
            linked = program_endpoint_links(part, facts, registry)
            linked["program_batch"] = batch
            linked["culture_condition_verified"] = linked.program_condition.isin(["SER", "SS"])
            linked["time_match_verified"] = False
            linked["same_measured_sample"] = False
            linked["role"] = "development_response"
            all_links.append(linked)
        links = pd.concat(all_links, ignore_index=True)
        self.save("all_batch_sample_design", design)
        self.save("all_batch_program_responses", all_programs)
        self.save("primary_target_excluded_programs", primary)
        self.save("program_member_contributions", members)
        self.save("program_function_links", links)
        target_summary = self.read(self.c["previous"] + "/perturbation_target_design.parquet")
        ev = primary.loc[primary.evaluable]
        known = ev.loc[ev.culture_condition_verified]
        target_summary["new_evaluable_program_rows"] = target_summary.gene_id.map(ev.groupby("gene_id").size()).fillna(0).astype(int)
        target_summary["new_known_condition_program_rows"] = target_summary.gene_id.map(known.groupby("gene_id").size()).fillna(0).astype(int)
        target_summary["unknown_culture_only"] = target_summary.new_evaluable_program_rows.gt(0) & target_summary.new_known_condition_program_rows.eq(0)
        target_summary["RNA_program_does_not_prove_function_or_mediation"] = True
        self.save("target_coverage_before_after", target_summary)
        self.count("expression_columns_for_all_batches", len(columns), len(design))
        self.count("all_target_retention", len(targets), len(target_summary), int(targets.gene_id.isna().sum()))
        self.count("target_excluded_programs", len(all_programs), len(primary), int(primary.gene_id.isna().sum()))
        self.count("all_program_function_links", len(primary), len(links), int((~links.endpoint_measured).sum()))
        # Retain the other two sources' existing experimental units and QC.
        for name, origin in [
            ("GSE221582_design", "data/processed/cardio_perturbation_transcriptome/perturbation_transcriptome_20261106_v1/sample_design.parquet"),
            ("GSE264667_quality", "data/processed/cardio_hepg2_followup/hepg2_followup_20261106_v1/target_coverage_summary.parquet"),
        ]:
            frame = self.read(origin)
            self.save(name, frame)
            self.count(name, len(frame), len(frame))
        summary = dict(targets_retained=len(target_summary), old_evaluable_targets=int(target_summary.evaluable_program_rows.gt(0).sum()),
            new_descriptively_evaluable_targets=int(target_summary.new_evaluable_program_rows.gt(0).sum()),
            new_known_condition_evaluable_targets=int(target_summary.new_known_condition_program_rows.gt(0).sum()),
            unknown_culture_only_targets=int(target_summary.unknown_culture_only.sum()),
            old_primary_program_rows=len(historical), new_primary_program_rows=len(primary),
            new_evaluable_primary_rows=int(primary.evaluable.sum()), old_batch1_exactly_reproduced=True,
            independent_studies_added=0, clinical_validation_added=0, default_changed=False)
        write_json(self.out / "program_coverage.json", summary)
        self.save("audit/program_counts", pd.DataFrame(self.counts))
        self.counts = []
        write_json(self.out / "program_inputs.json", dict(inputs=self.inputs))
        LOGGER.info("program_data_completion_complete details=%s", summary)

    def tests(self) -> None:
        """Execute the full offline synthetic test suite and keep the actual result."""
        result = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q"], cwd=self.root,
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        (self.out / "full_test.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        write_json(self.out / "test_result.json", dict(command="python -m pytest -q", returncode=result.returncode,
            completed_utc=datetime.now(timezone.utc).isoformat()))
        LOGGER.info("full_tests_complete returncode=%d tail=%s", result.returncode, result.stdout[-900:])
        if result.returncode:
            raise RuntimeError("Full tests failed; see full_test.log")

    def report(self) -> None:
        """Report actual gains, remaining external dependencies and all input hashes."""
        tests = json.loads(self.input(self.out / "test_result.json").read_text(encoding="utf-8"))
        if tests["returncode"]:
            raise ValueError("Cannot seal a failing test run")
        for stage in ("audit", "program"):
            value = json.loads(self.input(self.out / (stage + "_inputs.json")).read_text(encoding="utf-8"))
            verify_hashes(self.root, value["inputs"])
            self.inputs.update(value["inputs"])
        for parent in self.c["parents"]:
            receipt = json.loads(self.input(parent).read_text(encoding="utf-8"))
            verify_hashes(self.root, receipt["inputs"])
            verify_hashes(self.root, receipt["outputs"])
            self.inputs.update(receipt["inputs"])
            self.inputs.update(receipt["outputs"])
        for path in (self.config_path, self.c["plan"], "docs/cardio_dataset_inventory_20261118.md", "CARDIO_DATA_COMPLETION_ENTRY.md", "AGENTS.md",
                "src/cardio_mechanism_system/data_completion.py", "src/cardio_mechanism_system/data_completion_cycle.py",
                "scripts/run_cardio_data_completion.py", "tests/cardio_system/test_data_completion.py"):
            self.input(path)
        qc = json.loads(self.input(self.out / "QC_recovery.json").read_text(encoding="utf-8"))
        coverage = json.loads(self.input(self.out / "program_coverage.json").read_text(encoding="utf-8"))
        differences = self.read("data/processed/cardio_data_completion/" + self.c["run_id"] + "/goedeke_disagreement_followup.parquet")
        matched_active = differences.author_active & differences.paper_listed_hit & differences.paper_database_z_agree_1e_6
        readiness = dict(run_id=self.c["run_id"], source_QC_completed=True, full_benchmark_added=0,
            author_labels_changed=False, valid_cell_counts_recovered=False, toxicity_flags_recovered=False,
            RNA_program_coverage=coverage, historical_disagreements=197,
            historical_active_disagreements_with_identical_paper_z=int(matched_active.sum()),
            new_ranking_metrics_computed=False, default_changed=False, independent_clinical_validation=False,
            lipid_module_genes=296, direct_hepatic_RNA_targets_in_lipid_modules=8,
            why_no_new_ranking="no_qualified_new_complete_functional_universe; RNA_readouts_are_same_study_development_evidence")
        write_json(self.out / "readiness.json", readiness)
        self.save("transformation_counts", pd.concat([
            self.read(self.proc / "audit/source_counts.parquet"), self.read(self.proc / "audit/program_counts.parquet")], ignore_index=True))
        summary = self.read(self.proc / "target_coverage_before_after.parquet")
        summary.to_csv(self.out / "target_coverage_before_after.csv", index=False, encoding="utf-8-sig")
        log = self.input(self.out / "full_test.log").read_text(encoding="utf-8")
        lines = ["# 功能数据补全：执行结果", "", "本轮补全数据，不改默认 C0、图或原作者分类。旧封存逐项核验；所有旧结果保留。", "",
            "## 实际新增", "", "| 项目 | 原来 | 本轮 |", "| --- | ---: | ---: |",
            f"| GSE229650 保留靶点 | 35 | {coverage['targets_retained']} |",
            f"| 有描述性可评价 RNA 程序的靶点 | 22 | {coverage['new_descriptively_evaluable_targets']} |",
            f"| 条件明确且可评价的靶点 | 22 | {coverage['new_known_condition_evaluable_targets']} |",
            f"| 单独保留的未知培养条件靶点 | 0 | {coverage['unknown_culture_only_targets']} |",
            f"| 去靶点自身的程序记录 | 176 | {coverage['new_primary_program_rows']} |",
            "| 当前脂质模块直接肝细胞干预 RNA 覆盖 | 8/296 | 8/296 |",
            "| 新完整功能研究 / 独立临床验证 | 0 / 0 | 0 / 0 |", "",
            "新增 OTX2 的 SER/SS 同批次 uCd8 对照及批次3的 ARID1A、CARM1、DENND4C、EGLN2、EIF4A1、IGF2R、RPS6、RRBP1、TGIF1、ZC3H18。后10个保留 unknown，不认定与现有摄取条件相同。RNA 变化只作描述，不产生 p 值、通量或中介因果结论。", "",
            "原批次1的176条主程序效应逐项精确复现。RAB10 作者排除、DDX28 重复不足、合并重复和药物/基因对照区分均保留。GSE221582 与 GSE264667 沿用既有平台及质量资格，不将培养孔或单细胞当新患者。", "",
            "## Goedeke 来源核查", "",
            f"新取得论文 Supplementary Data1、Data3 和附件说明。主命中表解析出 {qc['paper_hit_rows']} 条带数字基因ID的源记录、{qc['paper_unique_source_genes']} 个不同原始ID，保留重复和非基因行审计。正文写1491包含控制的命中；源表行数与正文不完全一致，不能把源行数直接当合格唯一基因数。", "",
            f"与 PubChem 共有的无重复原始ID对应 {qc['paper_matches_database_rows']} 条记录，其中 {qc['matched_numeric_agreement']} 条三次 Z 值在1e-6内一致。历史197条分类规则差异中，{int(matched_active.sum())} 条作者Active记录也在论文命中表且Z值一致；差异已见于原论文命中来源，不能简单归因数据库导出错误。", "",
            "有效细胞数、最终毒性排除旗标仍未获得，不能认定所有分类差异均由毒性造成，也不重写任何作者标签。论文命中表不包含完整受测总体，未列出的基因保持未知；Data3是选择后的去卷积实验，不是全基因组独立验证。", "",
            "## 新研究获取结果", "",
            "U2研究的UCL公开补充PDF已取得并核验，共49页；第31页明确完整筛选Table I另以Excel提供，PDF本身未含该完整表，HAL元数据也只列主文档。既知ZORA验证路径未重试。本轮不能据摘要54个命中建立全基因组金标准。", "",
            "Smith研究通过NCBI合法获取了完整XML及精确附件文件名，但附件返回的是验证HTML；未当CSV/DOCX入库。Europe PMC XML服务500、eScholarship403及OpenAlex关键词检索429均写明失败，不声称穷尽公开来源。Smith的LDLR表面丰度与LDL摄取保持不同终点。", "",
            "因此本轮新增合格完整功能研究为0，不做新的排序或训练，不将未完成数据获取包装成精度提高。原Emmer历史总体Top500=9、Goedeke降低方向Top500=13仍是既有C0封存结果，未在本轮重新估计；表达重排的15属于另一实验。", "",
            "## 数据构成和使用", "", "逐数据集用途、规模和问题见 docs/cardio_dataset_inventory_20261118.md。处理表位于本轮processed目录；source_content_audit区分传输成功与内容合格；source/QC/program输入和输出均登记相对路径哈希。", "",
            "执行 python scripts/run_cardio_data_completion.py；完成封存后相同命令自动只读核验。服务器复制清单所列文件，在Python3.11 CPU环境运行 --stage verify。", "",
            "## 验收", "", log.strip(), ""]
        (self.out / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
        outputs = [p for folder in (self.out, self.proc) for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        # Generated artifacts belong to outputs, even when read again by a later local stage.
        output_hashes = relative_hashes(self.root, outputs)
        inputs = {p: h for p, h in self.inputs.items() if p not in output_hashes}
        write_json(self.out / "completion_manifest.json", dict(run_id=self.c["run_id"], status="complete",
            inputs=inputs, outputs=output_hashes, runtime=runtime_versions(), default_changed=False,
            completed_utc=datetime.now(timezone.utc).isoformat(), new_independent_functional_studies=0))
        self.verify()

    def verify(self) -> None:
        """Check the final input/output seal without rewriting any artifacts."""
        seal = json.loads((self.out / "completion_manifest.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, seal["inputs"])
        verify_hashes(self.root, seal["outputs"])
        LOGGER.info("data_completion_verified inputs=%d outputs=%d", len(seal["inputs"]), len(seal["outputs"]))

    def run(self, stage: str) -> None:
        """Run explicit stages; an existing final seal makes the entry read-only."""
        if stage == "verify" or (self.out / "completion_manifest.json").exists():
            self.verify()
            return
        for name in ("acquire", "audit", "programs", "tests", "report") if stage == "all" else (stage,):
            getattr(self, name)()
