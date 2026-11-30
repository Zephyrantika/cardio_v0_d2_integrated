"""Bounded public-evidence qualification, separate from every training graph."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json

LOGGER = logging.getLogger(__name__)


def canonical_doi(value: object) -> str:
    """Preserve one normalized publication identity for cross-source deduplication."""
    text = str(value or "").strip().lower()
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    """Restore OpenAlex token positions without inventing missing text."""
    if not inverted:
        return ""
    tokens = {position: word for word, positions in inverted.items() for position in positions}
    return " ".join(tokens[key] for key in sorted(tokens))


def qualify_functional_candidates(candidates: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Qualify metadata only; no unobserved measurement matrix is called available."""
    old_dois = {canonical_doi(x) for x in existing.doi.dropna()}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in candidates.to_dict("records"):
        doi = canonical_doi(row.get("doi"))
        text = (str(row.get("title", "")) + " " + str(row.get("abstract", ""))).lower()
        identity = doi or str(row.get("openalex_id", ""))
        if identity in seen:
            decision = "duplicate_discovery_record"
        elif doi in old_dois:
            decision = "existing_publication_family"
        elif "lp(a)" in text or "lipoprotein(a)" in text:
            decision = "different_lipoprotein_endpoint"
        elif str(row.get("title", "")).lower().startswith("abstract "):
            decision = "conference_abstract_without_measured_universe"
        elif "previously identified" in text and "screen" in text:
            decision = "followup_of_existing_screen_not_new_universe"
        else:
            decision = "full_measured_universe_and_condition_not_established"
        seen.add(identity)
        rows.append({**row, "canonical_doi": doi, "decision": decision,
            "complete_measured_universe_available": False,
            "independence_established": False, "eligible_independent_validation": False,
            "training_inclusion": False, "outcomes_loaded": False,
            "proposed_role": "external_candidate_qualification_only"})
    columns = list(candidates.columns) + ["canonical_doi", "decision", "complete_measured_universe_available",
        "independence_established", "eligible_independent_validation", "training_inclusion",
        "outcomes_loaded", "proposed_role"]
    return pd.DataFrame(rows, columns=columns)


def qualify_genetic_records(records: pd.DataFrame, hgnc: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Keep locus-to-gene inference distinct from direct functional evidence."""
    mapping: dict[str, set[str]] = {}
    for row in hgnc.loc[hgnc.status.eq("Approved")].itertuples(index=False):
        ensembl, ncbi = str(row.ensembl_gene_id), str(row.entrez_id)
        if ensembl and ensembl != "nan" and ncbi.isdigit():
            mapping.setdefault(ensembl, set()).add(ncbi)
    old = set(zip(existing.ensembl_id.astype(str), existing.study_id.astype(str), existing.study_locus_id.astype(str)))
    old_pmids = set(existing.pmid.dropna().astype(str))
    seen: set[tuple[str, str, str]] = set()
    result: list[dict[str, Any]] = []
    for row in records.to_dict("records"):
        genes = mapping.get(str(row["ensembl_id"]), set())
        key = str(row["ensembl_id"]), str(row["study_id"]), str(row["study_locus_id"])
        source_duplicate = key in old
        repeated = key in seen
        pmid = str(row.get("pmid") or "")
        mapped = next(iter(genes)) if len(genes) == 1 else ""
        if repeated:
            decision = "duplicate_source_assertion"
        elif len(genes) != 1:
            decision = "unresolved_or_ambiguous_approved_gene"
        elif source_duplicate:
            decision = "existing_exact_study_locus_gene_assertion"
        elif not pmid or not str(row.get("study_id") or "") or not str(row.get("study_locus_id") or ""):
            decision = "incomplete_original_study_provenance"
        elif not str(row.get("source_trait") or "") or not str(row.get("ancestry") or ""):
            decision = "incomplete_trait_or_ancestry"
        else:
            decision = "provenance_resolved_l2g_candidate_not_functional_or_colocalized"
        seen.add(key)
        result.append({**row, "gene_id": mapped, "decision": decision,
            "existing_exact_assertion": source_duplicate, "existing_publication": pmid in old_pmids,
            "colocalization_established": False, "cellular_function_established": False,
            "independence_established": False, "training_inclusion": False,
            "strong_evidence_eligible_for_new_graph": False,
            "raw_redistribution_license_verified": False,
            "proposed_role": "external_candidate_genetic_support_qualification_only"})
    return pd.DataFrame(result)


class NextEvidenceCycle:
    """Run at most the frozen discovery budget and preserve each HTTP response."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root = root.resolve()
        self.config = config.resolve()
        self.c = json.loads(self.config.read_text(encoding="utf-8"))
        if self.c.get("schema_version") != 1 or self.c["maximum_rounds"] != 2:
            raise ValueError("Unsupported evidence contract")
        if self.c["maximum_candidates_per_round"] > 3 or len(self.c["functional_queries"]) > 2:
            raise ValueError("Discovery budget exceeded")
        self.raw, self.proc, self.out = [self.root / self.c[key] for key in ("raw", "processed", "output")]
        for folder in (self.raw, self.proc, self.out):
            if not folder.resolve().is_relative_to(self.root):
                raise ValueError("Run path escapes workspace")
            folder.mkdir(parents=True, exist_ok=True)
        self.requests: list[dict[str, Any]] = []

    def freeze(self) -> None:
        """Protect contract and exact implementation before loading new evidence."""
        path = self.out / "frozen_inputs.json"
        files = [self.config, Path(__file__), self.root / self.c["plan"],
                 self.root / self.c["existing_functional_sources"], self.root / self.c["hgnc"],
                 self.root / self.c["existing_l2g_lineage"],
                 self.root / self.c["existing_exact_trait_genetics"],
                 self.root / "scripts/run_cardio_next_evidence.py",
                 self.root / "tests/cardio_system/test_next_evidence.py"]
        hashes = {p.resolve().relative_to(self.root).as_posix(): file_hash(p) for p in files}
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8"))["inputs"] != hashes:
                raise ValueError("Frozen evidence implementation or input changed")
        else:
            write_json(path, {"inputs": hashes, "contract_sha256": file_hash(self.config),
                "frozen_utc": datetime.now(timezone.utc).isoformat(), "outcomes_in_training": False})

    def fetch(self, request_id: str, url: str, payload: dict[str, Any] | None = None) -> Any:
        """Cache immutable responses, including failed transport and parse audit."""
        if not re.fullmatch(r"[a-z0-9_]+", request_id):
            raise ValueError("Unsafe request identity")
        body_path = self.raw / (request_id + ".response")
        receipt_path = self.raw / (request_id + ".receipt.json")
        method = "POST" if payload is not None else "GET"
        request_digest = hashlib.sha256(json.dumps([url, payload], sort_keys=True).encode()).hexdigest()
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt["request_sha256"] != request_digest:
                raise ValueError("Request changed under existing raw identity")
            content = body_path.read_bytes() if body_path.exists() else b""
            if hashlib.sha256(content).hexdigest() != receipt["response_sha256"]:
                raise ValueError("Cached response bytes changed")
        else:
            headers = {"User-Agent": "cardio-phenotype-evidence-audit/1.0", "Accept": "application/json"}
            data = json.dumps(payload).encode() if payload is not None else None
            if data is not None:
                headers["Content-Type"] = "application/json"
            content, transport, status, error = b"", "urllib", None, ""
            try:
                request = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(request, timeout=12) as response:
                    status = response.status
                    content = response.read(self.c["maximum_response_bytes"] + 1)
            except (OSError, urllib.error.URLError, TimeoutError) as exc:
                error = type(exc).__name__
                transport = "curl_existing_local_proxy"
                proxy = os.environ.get("CARDIO_EVIDENCE_PROXY", "http://127.0.0.1:17890")
                command = ["curl.exe" if os.name == "nt" else "curl", "--silent", "--show-error",
                    "--location", "--max-time", "25", "--proxy", proxy, "--noproxy", "not.a.real.host",
                    "--write-out", "\n%{http_code}", "--header", "Accept: application/json"]
                if data is not None:
                    command += ["--header", "Content-Type: application/json", "--data-binary", "@-"]
                command.append(url)
                try:
                    result = subprocess.run(command, input=data, capture_output=True, timeout=30, check=False)
                    content, _, code = result.stdout.rpartition(b"\n")
                    status = int(code) if code.isdigit() else None
                    error = "" if result.returncode == 0 else "curl_exit_" + str(result.returncode)
                except (OSError, subprocess.TimeoutExpired) as exc2:
                    content, error = b"", type(exc2).__name__
            if len(content) > self.c["maximum_response_bytes"]:
                raise ValueError("Response exceeds frozen byte budget")
            if body_path.exists():
                raise ValueError("Raw response exists without receipt; refusing overwrite")
            if content:
                with body_path.open("xb") as stream:
                    stream.write(content)
            receipt = {"request_id": request_id, "url": url, "method": method,
                "payload": payload, "request_sha256": request_digest, "transport": transport,
                "http_status": status, "transport_error": error, "response_bytes": len(content),
                "response_sha256": hashlib.sha256(content).hexdigest(),
                "retrieved_utc": datetime.now(timezone.utc).isoformat()}
            with receipt_path.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        try:
            value = json.loads(content)
            parse_status = "graphql_errors" if isinstance(value, dict) and value.get("errors") else "parsed_json"
        except (ValueError, UnicodeDecodeError):
            value, parse_status = None, "unavailable_or_non_json"
        self.requests.append({**{k: v for k, v in receipt.items() if k != "payload"},
                              "parse_status": parse_status})
        LOGGER.info("evidence_request id=%s status=%s bytes=%d parse=%s", request_id,
                    receipt["http_status"], receipt["response_bytes"], parse_status)
        return value

    def discover(self) -> pd.DataFrame:
        """Retain the fixed six discovery rows, including cross-round duplicates."""
        rows: list[dict[str, Any]] = []
        for index, query in enumerate(self.c["functional_queries"], 1):
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"search": query,
                "per-page": self.c["maximum_candidates_per_round"], "mailto": "1020621773@qq.com"})
            data = self.fetch("functional_round_" + str(index), url)
            for rank, work in enumerate((data or {}).get("results", []), 1):
                source = (work.get("primary_location") or {}).get("source") or {}
                rows.append({"round": index, "result_rank": rank, "query": query,
                    "openalex_id": work.get("id", ""), "title": work.get("title", ""),
                    "doi": canonical_doi(work.get("doi")), "year": work.get("publication_year"),
                    "journal": source.get("display_name", ""),
                    "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
                    "pmid_url": (work.get("ids") or {}).get("pmid", ""),
                    "first_author": (((work.get("authorships") or [{}])[0].get("author") or {}).get("display_name", "")),
                    "source": "OpenAlex_official_API_discovery_not_measurement"})
        return pd.DataFrame(rows)

    def graphql(self, identity: str, query: str) -> Any:
        """Make an audited read-only official API query."""
        return self.fetch(identity, self.c["opentargets_graphql"], {"query": query})

    def probe_genetics(self) -> pd.DataFrame:
        """Resolve trait identities; raw evidence qualification follows schema checks."""
        rows: list[dict[str, Any]] = []
        for i, trait in enumerate(self.c["genetic_traits"], 1):
            query = '{search(queryString:' + json.dumps(trait) + ',entityNames:["disease"]){hits{id name entity}}}'
            value = self.graphql("trait_search_" + str(i), query)
            for hit in (((value or {}).get("data") or {}).get("search") or {}).get("hits", []):
                rows.append({"query_trait": trait, "disease_id": hit.get("id"),
                             "label": hit.get("name"), "entity": hit.get("entity")})
        return pd.DataFrame(rows, columns=["query_trait", "disease_id", "label", "entity"])

    def genetic_records(self, identities: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch bounded raw assertions, never treating aggregate scores as evidence."""
        records, sample_audit = [], []
        for i, (trait, efo) in enumerate(self.c["genetic_trait_identities"].items(), 1):
            resolved = identities.loc[identities.query_trait.eq(trait) & identities.disease_id.eq(efo)]
            if len(resolved) != 1:
                sample_audit.append({"query_trait": trait, "disease_id": efo,
                    "decision": "exact_trait_identity_not_resolved", "fetched_assertions": 0})
                continue
            query = '{disease(efoId:' + json.dumps(efo) + '){id name associatedTargets(enableIndirect:false,page:{index:0,size:25}){count rows{target{id approvedSymbol}}}}}'
            target_response = self.graphql("genetic_targets_" + str(i), query)
            target_group = ((((target_response or {}).get("data") or {}).get("disease") or {}).get("associatedTargets") or {})
            genes = [row["target"]["id"] for row in target_group.get("rows", [])]
            if not genes:
                sample_audit.append({"query_trait": trait, "disease_id": efo,
                    "decision": "no_target_sample_available", "fetched_assertions": 0})
                continue
            fields = ('id datasourceId datatypeId studyId literature publicationYear ancestry pValueMantissa pValueExponent beta score '
                'target{id approvedSymbol} credibleSet{studyLocusId studyId finemappingMethod chromosome position pValueMantissa pValueExponent beta confidence '
                'qualityControls study{pubmedId traitFromSource initialSampleSize publicationTitle hasSumstats qualityControls cohorts discoverySamples{ancestry sampleSize}}}')
            query = ('{disease(efoId:' + json.dumps(efo) + '){id name evidences(ensemblIds:' + json.dumps(genes)
                + ',enableIndirect:false,datasourceIds:["gwas_credible_sets"],size:'
                + str(self.c["maximum_genetic_rows_per_trait"]) + '){count rows{' + fields + '}}}}')
            data = self.graphql("genetic_raw_expanded_" + str(i), query)
            disease = (((data or {}).get("data") or {}).get("disease") or {})
            group = disease.get("evidences") or {}
            for index, record in enumerate(group.get("rows", []), 1):
                cs = record.get("credibleSet") or {}
                study = cs.get("study") or {}
                samples = study.get("discoverySamples") or []
                ancestry = record.get("ancestry") or ";".join(sorted({str(s.get("ancestry")) for s in samples if s.get("ancestry")}))
                literature = record.get("literature") or []
                pmid = study.get("pubmedId") or (literature[0] if len(literature) == 1 else "")
                records.append({"query_trait": trait, "disease_id": efo, "disease_label": disease.get("name", ""),
                    "source_row": index, "evidence_id": record.get("id", ""),
                    "datasource_id": record.get("datasourceId", ""), "datatype_id": record.get("datatypeId", ""),
                    "ensembl_id": record["target"]["id"], "source_symbol": record["target"].get("approvedSymbol", ""),
                    "study_id": cs.get("studyId") or record.get("studyId", ""), "study_locus_id": cs.get("studyLocusId", ""),
                    "pmid": pmid, "literature_json": json.dumps(literature),
                    "source_trait": study.get("traitFromSource", ""), "ancestry": ancestry,
                    "initial_sample_size": study.get("initialSampleSize", ""),
                    "publication_title": study.get("publicationTitle", ""), "publication_year": record.get("publicationYear"),
                    "pvalue_mantissa": cs.get("pValueMantissa", record.get("pValueMantissa")),
                    "pvalue_exponent": cs.get("pValueExponent", record.get("pValueExponent")),
                    "beta": cs.get("beta", record.get("beta")), "l2g_score": record.get("score"),
                    "chromosome": cs.get("chromosome", ""), "position": cs.get("position"),
                    "finemapping_method": cs.get("finemappingMethod", ""),
                    "has_summary_statistics": study.get("hasSumstats"),
                    "study_quality_controls_json": json.dumps(study.get("qualityControls") or []),
                    "cohorts_json": json.dumps(study.get("cohorts") or []),
                    "quality_controls_json": json.dumps(cs.get("qualityControls") or []),
                    "raw_record_json": json.dumps(record, sort_keys=True)})
            sample_audit.append({"query_trait": trait, "disease_id": efo, "decision": "bounded_sample_not_complete_resource",
                "resource_associated_targets": target_group.get("count"), "sample_targets": len(genes),
                "matching_resource_assertions": group.get("count"), "fetched_assertions": len(group.get("rows", [])),
                "whole_resource_downloaded": False, "sampling": self.c["genetic_sampling"]})
        return pd.DataFrame(records), pd.DataFrame(sample_audit)

    def verify_publications(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Use official CrossRef metadata to verify discovered publication identities."""
        rows: list[dict[str, Any]] = []
        dois = sorted(set(candidates.doi) - {""}) if len(candidates) else []
        for index, doi in enumerate(dois, 1):
            data = self.fetch("publication_crossref_" + str(index), "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe=""))
            message = (data or {}).get("message") or {}
            rows.append({"canonical_doi": doi, "returned_doi": canonical_doi(message.get("DOI")),
                "title_json": json.dumps(message.get("title") or []),
                "journal_json": json.dumps(message.get("container-title") or []),
                "publication_type": message.get("type", ""),
                "identity_verified": canonical_doi(message.get("DOI")) == doi,
                "citation_metadata_not_measured_universe": True})
        return pd.DataFrame(rows)

    def save(self, name: str, table: pd.DataFrame) -> Path:
        """Write generated processed audits outside immutable raw storage."""
        path = self.proc / (name + ".parquet")
        table.to_parquet(path, index=False)
        return path

    def request_audit(self) -> pd.DataFrame:
        """Include all immutable probes and failed schema requests, not only successes."""
        rows = []
        for receipt_path in sorted(self.raw.glob("*.receipt.json")):
            value = json.loads(receipt_path.read_text(encoding="utf-8"))
            body_path = self.raw / (value["request_id"] + ".response")
            body = body_path.read_bytes() if body_path.exists() else b""
            if hashlib.sha256(body).hexdigest() != value["response_sha256"]:
                raise ValueError("Raw probe changed: " + value["request_id"])
            try:
                response = json.loads(body)
                state = "graphql_errors" if isinstance(response, dict) and response.get("errors") else "parsed_json"
            except (ValueError, UnicodeDecodeError):
                state = "unavailable_or_non_json"
            rows.append({**{k: v for k, v in value.items() if k != "payload"}, "parse_status": state})
        return pd.DataFrame(rows)

    def seal(self, qualified: pd.DataFrame, genetics: pd.DataFrame, decisions: pd.DataFrame,
             sample_audit: pd.DataFrame, publications: pd.DataFrame) -> None:
        """Summarize source eligibility without claiming new model performance."""
        genetic_new = decisions.loc[~decisions.existing_exact_assertion] if len(decisions) else decisions
        unique_pairs = genetics[["disease_id", "ensembl_id"]].drop_duplicates() if len(genetics) else pd.DataFrame()
        counts = [{"transformation": "functional_metadata_qualification", "input_count": len(qualified),
            "output_count": 0, "removed_count": len(qualified),
            "unresolved_identifiers": int(qualified.canonical_doi.eq("").sum()) if len(qualified) else 0,
            "audit_rows": len(qualified)},
            {"transformation": "genetic_identifier_mapping", "input_count": len(genetics),
             "output_count": int(decisions.gene_id.ne("").sum()) if len(decisions) else 0,
             "removed_count": int(decisions.gene_id.eq("").sum()) if len(decisions) else 0,
             "unresolved_identifiers": int(decisions.gene_id.eq("").sum()) if len(decisions) else 0,
             "audit_rows": len(decisions)},
            {"transformation": "new_strong_training_evidence_selection", "input_count": len(genetics),
             "output_count": 0, "removed_count": len(genetics), "unresolved_identifiers": 0,
             "audit_rows": len(decisions)}]
        self.save("transformation_counts", pd.DataFrame(counts))
        summary = {"status": "complete", "run_id": self.c["run_id"],
            "functional_discovery_rows": len(qualified),
            "functional_unique_dois": int(qualified.canonical_doi.nunique()) if len(qualified) else 0,
            "functional_decisions": {str(k): int(v) for k, v in qualified.decision.value_counts().items()},
            "new_independent_functional_studies": 0,
            "genetic_raw_assertions": len(genetics), "genetic_unique_trait_gene_pairs": len(unique_pairs),
            "genetic_unique_studies": int(genetics.study_id.nunique()) if len(genetics) else 0,
            "genetic_unique_publications": int(genetics.pmid.nunique()) if len(genetics) else 0,
            "genetic_source_decisions": {str(k): int(v) for k, v in decisions.decision.value_counts().items()} if len(decisions) else {},
            "genetic_exact_assertions_already_present": int(decisions.existing_exact_assertion.sum()) if len(decisions) else 0,
            "genetic_exact_assertions_not_previously_present": len(genetic_new),
            "genetic_assertions_with_existing_publication": int(decisions.existing_publication.sum()) if len(decisions) else 0,
            "genetic_assertions_with_locus_QC_flags": int(genetics.quality_controls_json.ne("[]").sum()) if len(genetics) else 0,
            "genetic_assertions_without_available_summary_statistics": int(genetics.has_summary_statistics.eq(False).sum()) if len(genetics) else 0,
            "genetic_trait_samples": sample_audit.to_dict("records"),
            "crossref_verified_publications": int(publications.identity_verified.sum()) if len(publications) else 0,
            "new_training_assertions": 0, "graph_changed": False, "new_independent_validation_claimed": False,
            "new_model_metrics": None, "raw_redistribution_license_verified": False,
            "license_status": "official_API_retrieval_for_local_qualification_only; upstream_redistribution_not_verified",
            "runtime": runtime_versions(),
            "next_action": "retain_audited_external_candidates; no_graph_augmentation_or_performance_claim_from_this_sample"}
        write_json(self.out / "summary.json", summary)
        lines = ["# 有限公开证据资格核对", "", f"运行：`{self.c['run_id']}`。", "",
            "## 结论", "",
            "本轮实际获取了公开文献元数据和Open Targets原始遗传断言，不只是列资源网站。没有找到满足完整实测总体、条件和独立性要求的新LDL摄取验证研究；新遗传样本保留为外部候选，不写入训练图，不据此声称性能改善。", "",
            "## 固定预算和资料用途", "",
            "功能研究检索两轮、每轮至多3个候选结果；保留跨轮重复。遗传接口另限定3个预定性状、每性状25个关联靶点样本及25条原始断言，不是完整数据库，也不是75项独立研究。文献MCP未挂载，采用nature-academic-search的OpenAlex备用发现及官方CrossRef、Open Targets结构化核对。", "",
            f"功能发现{len(qualified)}行、{summary['functional_unique_dois']}个DOI；CrossRef确认{summary['crossref_verified_publications']}个出版物身份。", "",
            "| DOI | 决定 |", "| --- | --- |"]
        for row in qualified.drop_duplicates("canonical_doi").itertuples(index=False):
            lines.append(f"| {row.canonical_doi} | {row.decision} |")
        lines += ["", "会议摘要没有完整基因测量总体；Lp(a)摄取不是LDL摄取；PROX1/CHD7后续研究摘要明确回溯既有screen，不能当新的全基因组验证。Lucero会议摘要也不在未核实研究族前升级为独立。上述排除不代表论文无生物学价值。", "",
            "## 实际遗传数据", "",
            f"取得{len(genetics)}条原始`gwas_credible_sets`断言，涉及{len(unique_pairs)}个性状—基因对、{summary['genetic_unique_studies']}个study ID、{summary['genetic_unique_publications']}个PMID。保留原始证据ID、性状、HGNC获准NCBI映射、研究/位点/PMID/祖源、p值、beta缺失、fine-mapping方法与QC。", "",
            "| 性状 | 全资源关联靶点数（接口返回） | 本轮原始断言 |", "| --- | ---: | ---: |"]
        for row in sample_audit.to_dict("records"):
            lines.append(f"| {row['query_trait']} | {row.get('resource_associated_targets', '不可用')} | {row['fetched_assertions']} |")
        lines += ["", f"相对既有CAD/精确性状L2G台账，{summary['genetic_exact_assertions_already_present']}条为已存在的精确研究—位点—基因断言，{summary['genetic_exact_assertions_not_previously_present']}条不在该台账；后者只是新增候选断言，不能都算独立研究或可入图证据。{summary['genetic_assertions_with_existing_publication']}条与既有资料共享PMID，{summary['genetic_assertions_with_locus_QC_flags']}条带位点QC提示，{summary['genetic_assertions_without_available_summary_statistics']}条无可用汇总统计。", "",
            "样本由官方关联顺序截取，有选择偏向，不能用它估计全库覆盖或证明补齐了389个命中。血液LDL-C、urate、CRP遗传关联不等于特定细胞KO/RNAi的LDL摄取功能；普通L2G不等于共定位，也不是因果结论。CRP测量不自动等于经过临床标定的hs-CRP输入。", "",
            "## 取舍与交付", "",
            "图新增0条，模型参数未改变，新独立验证0项，没有新AP/MRR。按预定停止条件结束本轮获取，不追加整库和同类弱证据。保留这些资料用于后续逐研究、队列重叠、汇总统计和共定位核查。", "",
            "所有原始响应和失败schema请求有不可覆盖receipt；处理表包含完整去留决定和输入/输出/移除/未解析计数。原始响应许可没有独立核清，不纳入公开训练包。迁移保留相对路径；Python3.11和CPU即可只读verify。", "",
            "命令：`python scripts/run_cardio_next_evidence.py --stage verify`。", ""]
        (self.out / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
        frozen = json.loads((self.out / "frozen_inputs.json").read_text(encoding="utf-8"))["inputs"]
        inputs = {**frozen, **{p.relative_to(self.root).as_posix(): file_hash(p) for p in self.raw.iterdir() if p.is_file()}}
        outputs = {p.relative_to(self.root).as_posix(): file_hash(p) for folder in (self.proc, self.out)
                   for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"}
        write_json(self.out / "completion_manifest.json", {"status": "complete", "run_id": self.c["run_id"],
            "inputs": inputs, "outputs": outputs, "defaults_changed": False,
            "completed_utc": datetime.now(timezone.utc).isoformat()})
        self.verify()

    def verify(self) -> None:
        """Verify all registered bytes with root-relative portable identities."""
        manifest = json.loads((self.out / "completion_manifest.json").read_text(encoding="utf-8"))
        for group in ("inputs", "outputs"):
            for name, digest in manifest[group].items():
                path = (self.root / name).resolve()
                if not path.is_relative_to(self.root) or not path.is_file() or file_hash(path) != digest:
                    raise ValueError("Evidence artifact changed: " + name)
        LOGGER.info("next_evidence_verified inputs=%d outputs=%d", len(manifest["inputs"]), len(manifest["outputs"]))

    def run(self) -> None:
        """Bounded source qualification; never modifies graph or model inputs."""
        if (self.out / "completion_manifest.json").exists():
            self.verify()
            return
        self.freeze()
        candidates = self.discover()
        existing = pd.read_parquet(self.root / self.c["existing_functional_sources"])
        qualified = qualify_functional_candidates(candidates, existing)
        publications = self.verify_publications(candidates)
        traits = self.probe_genetics()
        genetics, genetic_sample_audit = self.genetic_records(traits)
        hgnc = pd.read_csv(self.root / self.c["hgnc"], sep="\t", dtype=str)
        lineage = pd.concat([pd.read_parquet(self.root / self.c[key]) for key in
            ("existing_l2g_lineage", "existing_exact_trait_genetics")], ignore_index=True)
        genetic_decisions = qualify_genetic_records(genetics, hgnc, lineage) if len(genetics) else pd.DataFrame()
        self.save("functional_candidates", qualified)
        self.save("publication_verification", publications)
        self.save("trait_identity_candidates", traits)
        self.save("genetic_source_records", genetics)
        self.save("genetic_decisions", genetic_decisions)
        self.save("genetic_sample_audit", genetic_sample_audit)
        self.save("request_audit", self.request_audit())
        self.seal(qualified, genetics, genetic_decisions, genetic_sample_audit, publications)
        LOGGER.info("evidence_qualification_probe_complete candidates=%d trait_hits=%d", len(qualified), len(traits))

